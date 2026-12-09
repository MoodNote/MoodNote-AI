import pandas as pd
import pytest
from conftest import CONFIG_DIR, run_cli

from src.data.synthetic.filter import (
    FOREIGN_SCRIPT_PATTERN,
    REFUSAL_PATTERN,
    filter_pool,
    leakage_mask,
    near_duplicate_mask,
)
from src.utils.json_io import read_jsonl, write_jsonl

DATAGEN_CONFIG = CONFIG_DIR / "datagen_config.yaml"

CLEAN = "Sáng nay tôi dậy sớm chạy bộ quanh hồ rồi về nấu bữa sáng cho cả nhà."
# Contains the short VSMEC sentence "tôi buồn quá", below partial_match_min_words.
CLEAN_WITH_SHORT_REAL = "Trời mưa cả ngày, tôi buồn quá nên nằm nghe nhạc và đọc sách đến tối muộn."
REAL_WHOLE = "Mình thấy bộ phim tối qua hay quá trời luôn"
REAL_LONG = "thằng bạn cùng phòng lại lấy đồ của tôi mà không hỏi một câu"
REAL_SHORT = "tôi buồn quá"


def test_near_duplicate_mask_is_greedy():
    # t1 is a near-duplicate of t0; t2 only of t1, which is dropped, so t2 stays.
    texts = ["aaaa bbbb cccc dddd", "aaaa bbbb cccc eeee", "aaaa bbbb ffff eeee"]
    assert near_duplicate_mask(texts, threshold=70).tolist() == [False, True, False]


def test_leakage_mask():
    texts = [
        REAL_WHOLE.upper(),  # whole-text match, case-insensitive
        f"Chiều nay về thì thấy {REAL_LONG}, tôi chỉ biết thở dài rồi đi tắm.",  # long one copied in
        CLEAN_WITH_SHORT_REAL,  # short one copied in: too generic to flag
        CLEAN,
    ]
    leaked = leakage_mask(texts, [REAL_WHOLE, REAL_LONG, REAL_SHORT], 90, partial_min_words=8)
    assert leaked.tolist() == [True, True, False, False]


def _row(i, text, truncated=False):
    return {
        "id": f"qwen-Enjoyment-{i:04d}",
        "text": text,
        "label": "Enjoyment",
        "model": "qwen",
        "do_dai": "ngắn",
        "truncated": truncated,
    }


def test_filter_pool_assigns_first_matching_reason(tmp_path):
    rows = [
        _row(0, "   ", truncated=True),  # empty wins over truncated
        _row(1, "Xin lỗi, tôi không thể cung cấp nội dung như yêu cầu.", truncated=True),
        _row(2, "Tối nay cả nhà quây quần ăn cơm và kể chuyện", truncated=True),
        _row(3, "Hôm nay tôi ăn 火锅 với bạn bè ở quán quen."),
        _row(4, CLEAN),
        _row(5, "  " + CLEAN.lower().replace(" ", "  ")),  # same text up to case and spacing
        _row(6, "Tôi sáng nay dậy sớm chạy bộ quanh hồ rồi về nấu bữa sáng cho cả nhà."),
        _row(7, REAL_WHOLE),
        _row(8, CLEAN_WITH_SHORT_REAL),
    ]
    data_dir, real_dir = tmp_path / "synthetic", tmp_path / "real"
    (data_dir / "raw").mkdir(parents=True)
    real_dir.mkdir()
    write_jsonl(data_dir / "raw" / "qwen.jsonl", rows)
    for split, sentences in (
        ("train", [REAL_WHOLE]),
        ("validation", [REAL_LONG]),
        ("test", [REAL_SHORT]),
    ):
        pd.DataFrame({"Sentence": sentences}).to_csv(real_dir / f"{split}.csv", index=False)

    filter_pool(str(data_dir), str(real_dir), str(DATAGEN_CONFIG))

    kept = read_jsonl(data_dir / "filtered" / "pool.jsonl")
    dropped = {
        r["id"][-1]: r["drop_reason"] for r in read_jsonl(data_dir / "filtered" / "dropped.jsonl")
    }
    assert [r["text"] for r in kept] == [CLEAN, CLEAN_WITH_SHORT_REAL]
    assert dropped == {
        "0": "empty",
        "1": "refusal",
        "2": "truncated",
        "3": "foreign_script",
        "5": "exact_dup",
        "6": "near_dup",
        "7": "leakage",
    }


def contains(pattern: str, texts: list[str], **kwargs) -> list[bool]:
    """The pandas str.contains the filter runs (pyarrow's RE2 under pandas 3)."""
    return pd.Series(texts).str.contains(pattern, **kwargs).tolist()


def test_foreign_script_catches_other_scripts_and_emoji_only():
    flagged = ["Hôm nay vui quá 😂", "Tôi rất ขอบคุณ bạn", "Привет bạn", "Ăn 火锅"]
    kept = ["Ồ, thật bất ngờ! Đẹp quá.", "Mình lướt Facebook cả tối", "Điểm 9/10, vui ghê…"]
    assert contains(FOREIGN_SCRIPT_PATTERN, flagged + kept) == [True] * 4 + [False] * 3


def test_refusal_pattern_spares_genuine_diaries():
    refusals = [
        "Xin lỗi, tôi không thể cung cấp nội dung này.",
        "Tôi không thể tạo một đoạn nhật ký như vậy.",
        "Đây là nội dung không phù hợp.",
        "Tôi có thể giúp bạn viết chủ đề khác.",
    ]
    diaries = [
        "Bộ đồ hôm nay không phù hợp với buổi tiệc, mình ngại quá.",
        "Nghe tin hàng xóm buôn bán bất hợp pháp mà sợ.",
        "Mình không thể hoàn thành bài tập kịp hạn.",
    ]
    assert contains(REFUSAL_PATTERN, refusals + diaries, case=False) == [True] * 4 + [False] * 3


def write_inputs(tmp_path, rows):
    """Raw rows of one generator and a one-sentence VSMEC split per compared split."""
    data_dir, real_dir = tmp_path / "synthetic", tmp_path / "real"
    (data_dir / "raw").mkdir(parents=True)
    real_dir.mkdir()
    write_jsonl(data_dir / "raw" / "qwen.jsonl", rows)
    for split in ("train", "validation", "test"):
        pd.DataFrame({"Sentence": [REAL_WHOLE]}).to_csv(real_dir / f"{split}.csv", index=False)
    return data_dir, real_dir


def test_filter_pool_when_every_row_is_dropped(tmp_path):
    data_dir, real_dir = write_inputs(tmp_path, [_row(0, " "), _row(1, "Xin lỗi, yêu cầu của bạn")])

    filter_pool(str(data_dir), str(real_dir), str(DATAGEN_CONFIG))

    assert read_jsonl(data_dir / "filtered" / "pool.jsonl") == []
    dropped = read_jsonl(data_dir / "filtered" / "dropped.jsonl")
    assert [r["drop_reason"] for r in dropped] == ["empty", "refusal"]


def test_cli_filters_the_pool(tmp_path, monkeypatch):
    data_dir, real_dir = write_inputs(tmp_path, [_row(0, CLEAN), _row(1, CLEAN)])

    run_cli(
        monkeypatch,
        "src.data.synthetic.filter",
        *("--data-dir", str(data_dir), "--real-dir", str(real_dir)),
        *("--config", str(DATAGEN_CONFIG)),
    )

    assert [r["id"] for r in read_jsonl(data_dir / "filtered" / "pool.jsonl")] == [
        "qwen-Enjoyment-0000"
    ]


def test_filter_pool_needs_raw_files(tmp_path):
    with pytest.raises(FileNotFoundError, match="No raw JSONL"):
        filter_pool(str(tmp_path), str(tmp_path), str(DATAGEN_CONFIG))
