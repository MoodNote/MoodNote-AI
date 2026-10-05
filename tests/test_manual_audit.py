import pandas as pd
import pytest
from conftest import make_pool, write_pool

from src.qa.manual_audit import draw_audit_sample, export_audit_sheets
from src.utils.config_schema import ManualAuditParams, QAConfig

CFG = ManualAuditParams(
    sample_size=20, seed=43, raters=["rater_a", "rater_b"], min_cohens_kappa=0.6
)


def test_draw_audit_sample_is_seeded():
    pool = make_pool()
    sample = draw_audit_sample(pool, CFG)
    assert len(sample) == 20
    assert sample.equals(draw_audit_sample(pool, CFG))


def test_export_writes_one_blank_sheet_per_rater(tmp_path, write_config):
    config = write_config("qa_config.yaml", manual_audit={"sample_size": 20})
    pool = make_pool()
    write_pool(tmp_path, pool)

    export_audit_sheets(str(tmp_path), str(config))

    sample = draw_audit_sample(pool, QAConfig.from_yaml(config).manual_audit)
    for rater in ("rater_a", "rater_b"):
        path = tmp_path / "audit" / f"{rater}.csv"
        assert path.read_bytes().startswith(b"\xef\xbb\xbf")  # BOM, so Excel reads UTF-8
        sheet = pd.read_csv(path, encoding="utf-8-sig", keep_default_na=False)
        assert sheet.columns.tolist() == ["stt", "text", "label"]
        assert sheet["stt"].tolist() == list(range(1, 21))
        assert sheet["text"].tolist() == sample["text"].tolist()
        assert (sheet["label"] == "").all()


def test_export_never_overwrites_a_sheet(tmp_path, write_config):
    config = write_config("qa_config.yaml", manual_audit={"sample_size": 20})
    write_pool(tmp_path, make_pool())
    (tmp_path / "audit").mkdir()
    (tmp_path / "audit" / "rater_b.csv").write_text("labels in progress", encoding="utf-8")

    with pytest.raises(FileExistsError, match="rater_b"):
        export_audit_sheets(str(tmp_path), str(config))
    assert (tmp_path / "audit" / "rater_b.csv").read_text(encoding="utf-8") == "labels in progress"
