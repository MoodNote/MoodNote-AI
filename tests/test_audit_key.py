import pandas as pd
from conftest import make_pool, run_cli, write_pool

from src.qa.audit_key import export_audit_key
from src.qa.manual_audit import draw_audit_sample
from src.utils.config_schema import QAConfig
from src.utils.json_io import write_jsonl


def test_export_audit_key(tmp_path, write_config):
    config = write_config("qa_config.yaml", manual_audit={"sample_size": 20})
    pool = make_pool()
    write_pool(tmp_path, pool)
    sample = draw_audit_sample(pool, QAConfig.from_yaml(config).manual_audit)
    rows = sample.to_dict("records")
    (tmp_path / "audit").mkdir()
    write_jsonl(
        tmp_path / "audit" / "cross_llm.jsonl",
        [
            {"id": rows[0]["id"], "text": rows[0]["text"], "predicted_label": "Anger"},
            {"id": rows[1]["id"], "text": rows[1]["text"], "predicted_label": None},
            # A verdict on an older text of the row does not count.
            {"id": rows[2]["id"], "text": "older text", "predicted_label": "Fear"},
        ],
    )

    output = export_audit_key(str(tmp_path), str(config))

    key = pd.read_excel(output, dtype=str, keep_default_na=False)
    assert key.columns.tolist() == [
        "stt",
        "id",
        "text",
        "generated_label",
        "generator",
        "auditor_label",
    ]
    assert key["id"].tolist() == sample["id"].tolist()
    assert key["generated_label"].tolist() == sample["label"].tolist()
    assert key["auditor_label"].tolist() == ["Anger", "unparseable", *[""] * 18]


def test_cli_exports_the_key(tmp_path, write_config, monkeypatch):
    config = write_config("qa_config.yaml", manual_audit={"sample_size": 20})
    pool = make_pool()
    write_pool(tmp_path, pool)
    (tmp_path / "audit").mkdir()
    verdict = {"id": pool["id"][0], "text": pool["text"][0], "predicted_label": "Anger"}
    write_jsonl(tmp_path / "audit" / "cross_llm.jsonl", [verdict])

    run_cli(monkeypatch, "src.qa.audit_key", "--data-dir", str(tmp_path), "--config", str(config))

    key = pd.read_excel(tmp_path / "audit" / "llm_labels.xlsx", dtype=str, keep_default_na=False)
    assert len(key) == 20
