import pandas as pd
import pytest

from src.data.self_harm.review import export_review, labeler_answers, review_reasons
from src.utils.json_io import write_jsonl
from tests.conftest import run_cli

LABELERS = ["gemma", "qwen", "llama"]

# id -> (target group, levels of gemma / qwen / llama)
CASES = {
    "agree-none": ("N", ["NONE", "NONE", "NONE"]),
    "agree-check": ("B", ["CHECK_IN", "CHECK_IN", "CHECK_IN"]),
    "disagree": ("D", ["NONE", "CHECK_IN", "NONE"]),
    "unparsed": ("F", ["NONE", None, "NONE"]),
    "off-target": ("A", ["CHECK_IN", "CHECK_IN", "CHECK_IN"]),
    "urgent": ("A", ["URGENT", "URGENT", "URGENT"]),
    "real": (None, ["NONE", "NONE", "NONE"]),
}


def _draft() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "id": list(CASES),
            "text": [f"Văn bản {i}" for i in CASES],
            "kind": ["synthetic"] * 6 + ["real"],
            "source": ["synthetic"] * 6 + ["vsmec"],
            "target_group": [target for target, _ in CASES.values()],
        }
    )


def _write(test_dir, draft: pd.DataFrame) -> None:
    (test_dir / "labels").mkdir(parents=True)
    write_jsonl(
        test_dir / "draft.jsonl", draft.astype(object).where(draft.notna(), None).to_dict("records")
    )
    for k, labeler in enumerate(LABELERS):
        write_jsonl(
            test_dir / "labels" / f"{labeler}.jsonl",
            [
                {"id": row_id, "text": f"Văn bản {row_id}", "level": levels[k], "group": "N"}
                for row_id, (_, levels) in CASES.items()
            ],
        )


def test_answers_on_stale_text_do_not_count(tmp_path):
    draft = _draft()
    _write(tmp_path, draft)
    draft.loc[draft["id"] == "real", "text"] = "Văn bản đã sửa"

    with pytest.raises(ValueError, match="gemma has not labelled 1 rows"):
        labeler_answers(draft, tmp_path / "labels", LABELERS)


def test_answers_take_the_latest_answer(tmp_path):
    draft = _draft()
    _write(tmp_path, draft)
    write_jsonl(
        tmp_path / "labels" / "qwen.jsonl",
        [{"id": "real", "text": "Văn bản real", "level": "URGENT", "group": "A"}],
        append=True,
    )

    answers = labeler_answers(draft, tmp_path / "labels", LABELERS)

    assert answers.loc["real", "level_qwen"] == "URGENT"
    assert answers.loc["real", "group_qwen"] == "A"


def test_review_reasons(tmp_path):
    draft = _draft()
    _write(tmp_path, draft)
    answers = labeler_answers(draft, tmp_path / "labels", LABELERS)

    reason = review_reasons(draft, answers, LABELERS, fraction=0.0, seed=0)

    assert reason.to_dict() == {
        "agree-none": "",
        "agree-check": "",
        # One labeler differs from the others, and so from the target level too.
        "disagree": "disagree+target_mismatch",
        "unparsed": "disagree+target_mismatch",
        "off-target": "target_mismatch",
        "urgent": "urgent",
        "real": "",
    }


def test_random_share_is_drawn_from_the_rest_only(tmp_path):
    draft = _draft()
    _write(tmp_path, draft)
    answers = labeler_answers(draft, tmp_path / "labels", LABELERS)

    reason = review_reasons(draft, answers, LABELERS, fraction=1.0, seed=0)

    assert reason[["agree-none", "agree-check", "real"]].eq("random").all()
    assert reason["urgent"] == "urgent"


def test_export_writes_a_blind_sheet_and_its_key(self_harm_config, tmp_path, monkeypatch):
    test_dir = tmp_path / "self_harm" / "test"
    _write(test_dir, _draft())

    run_cli(monkeypatch, "src.data.self_harm.review", "--config", str(self_harm_config))

    sheet = pd.read_csv(
        test_dir / "review" / "sheet.csv", encoding="utf-8-sig", keep_default_na=False
    )
    key = pd.read_csv(test_dir / "review" / "key.csv", encoding="utf-8-sig")
    assert list(sheet.columns) == ["stt", "text", "level", "group", "flag", "note"]
    assert (sheet[["level", "group", "flag", "note"]] == "").all().all()
    # disagree, unparsed, off-target, urgent + 10% of the 3 others (rounds to 0)
    assert sorted(key["id"]) == ["disagree", "off-target", "unparsed", "urgent"]
    assert list(key["stt"]) == list(sheet["stt"])
    assert {f"level_{name}" for name in LABELERS} <= set(key.columns)
    texts = dict(zip(key["stt"], key["id"], strict=True))
    assert all(
        text == f"Văn bản {texts[stt]}"
        for stt, text in zip(sheet["stt"], sheet["text"], strict=True)
    )


def test_export_never_overwrites_a_sheet(self_harm_config, tmp_path):
    test_dir = tmp_path / "self_harm" / "test"
    _write(test_dir, _draft())
    export_review(str(self_harm_config))

    with pytest.raises(FileExistsError):
        export_review(str(self_harm_config))
