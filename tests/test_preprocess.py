import shutil

import pandas as pd
import pytest
from conftest import CONFIG_DIR, run_cli

from src.data.real.preprocess import VietnamesePreprocessor, preprocess_frame, preprocess_vsmec

MODEL_CONFIG = CONFIG_DIR / "model_config.yaml"


@pytest.fixture(scope="module")
def preprocessor():
    return VietnamesePreprocessor()


def test_only_pyvi_is_supported():
    with pytest.raises(ValueError, match="Unsupported segmenter"):
        VietnamesePreprocessor(segmenter="vncorenlp")


def test_segments_compound_words(preprocessor):
    assert preprocessor.preprocess_text("  Hôm nay tôi rất vui ") == "Hôm_nay tôi rất vui"


def test_lowercase(preprocessor):
    assert preprocessor.preprocess_text("Hôm nay", lowercase=True) == "hôm_nay"


def test_preprocess_frame_maps_labels_case_insensitively(preprocessor):
    raw = pd.DataFrame(
        {"Sentence": ["Hôm nay tôi rất vui", "Tôi sợ"], "Emotion": [" enjoyment", "FEAR "]}
    )
    out = preprocess_frame(raw, "Sentence", "Emotion", preprocessor)
    assert out["text"].tolist() == ["Hôm_nay tôi rất vui", "Tôi sợ"]
    assert out["label"].tolist() == [0, 3]


def test_preprocess_frame_rejects_unknown_label(preprocessor):
    raw = pd.DataFrame({"Sentence": ["a", "b"], "Emotion": ["Enjoyment", "Joy"]})
    with pytest.raises(ValueError, match="Joy"):
        preprocess_frame(raw, "Sentence", "Emotion", preprocessor)


def _write_raw(raw_dir, test_sentence="Tôi sợ quá"):
    raw_dir.mkdir(exist_ok=True)
    for split in ("train", "validation"):
        pd.DataFrame({"Sentence": ["Hôm nay tôi rất vui"], "Emotion": ["Enjoyment"]}).to_csv(
            raw_dir / f"{split}.csv", index=False
        )
    pd.DataFrame({"Sentence": [test_sentence], "Emotion": ["Fear"]}).to_csv(
        raw_dir / "test.csv", index=False
    )


def test_preprocess_vsmec_writes_every_split(tmp_path):
    _write_raw(tmp_path / "raw")
    preprocess_vsmec(str(tmp_path / "raw"), str(tmp_path / "out"), str(MODEL_CONFIG))
    for split in ("train", "validation", "test"):
        assert set(pd.read_csv(tmp_path / "out" / f"{split}.csv").columns) == {"text", "label"}


def test_test_split_is_write_once(tmp_path):
    raw_dir, out_dir = tmp_path / "raw", tmp_path / "out"
    _write_raw(raw_dir)
    preprocess_vsmec(str(raw_dir), str(out_dir), str(MODEL_CONFIG))
    written = (out_dir / "test.csv").read_bytes()

    # Identical output: re-run is fine and leaves test.csv untouched.
    preprocess_vsmec(str(raw_dir), str(out_dir), str(MODEL_CONFIG))
    assert (out_dir / "test.csv").read_bytes() == written

    _write_raw(raw_dir, test_sentence="Một câu khác hẳn")
    with pytest.raises(RuntimeError, match="fixed test set"):
        preprocess_vsmec(str(raw_dir), str(out_dir), str(MODEL_CONFIG))
    assert (out_dir / "test.csv").read_bytes() == written


def test_cli_preprocesses_the_default_paths(tmp_path, monkeypatch):
    (tmp_path / "data" / "real").mkdir(parents=True)
    _write_raw(tmp_path / "data" / "real" / "raw")
    (tmp_path / "configs").mkdir()
    shutil.copy(MODEL_CONFIG, tmp_path / "configs")
    monkeypatch.chdir(tmp_path)

    run_cli(monkeypatch, "src.data.real.preprocess")

    test = pd.read_csv(tmp_path / "data" / "real" / "processed" / "test.csv")
    assert test.to_dict("records") == [{"text": "Tôi sợ quá", "label": 3}]
