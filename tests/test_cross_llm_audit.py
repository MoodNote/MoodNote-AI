import pytest
from conftest import make_pool, run_cli, write_pool

from src.qa.cross_llm_audit import run_cross_llm_audit, select_cross_llm_rows
from src.utils.config_schema import CrossLLMAuditParams
from src.utils.json_io import read_jsonl

CFG = CrossLLMAuditParams(audit_fraction=0.5, seed=44, max_unnatural_rate=0.1, min_cohens_kappa=0.7)


def test_select_cross_llm_rows_is_a_seeded_fraction():
    pool = make_pool()
    selected = select_cross_llm_rows(pool, CFG)
    assert len(selected) == len(pool) // 2
    assert selected.equals(select_cross_llm_rows(pool, CFG))
    assert selected.index.isin(pool.index).all()


@pytest.fixture
def audit(tmp_path, write_config, monkeypatch):
    """
    run_cross_llm_audit over make_pool() with CFG's selection and a fake auditor that answers
    Sadness/natural; returns a function running it and returning the texts audited by that run.
    """
    datagen = write_config("datagen_config.yaml", generation={"batch_size": 4})
    qa = write_config("qa_config.yaml", cross_llm_audit=CFG.model_dump())
    audited = []

    class FakeClient:
        def __init__(self, model_id, load_in_4bit):
            pass

        def generate(self, batch_messages, max_new_tokens):
            audited.extend(messages[-1]["content"] for messages in batch_messages)
            return [('{"label": "sadness", "natural": true}', False)] * len(batch_messages)

    monkeypatch.setattr("src.qa.cross_llm_audit.HFClient", FakeClient)

    def run(auditor="qwen"):
        audited.clear()
        run_cross_llm_audit(auditor, str(tmp_path), str(datagen), str(qa))
        return list(audited)

    return run


def test_run_cross_llm_audit_rejects_an_unknown_auditor(audit):
    with pytest.raises(ValueError, match="Unknown auditor 'gpt'"):
        audit("gpt")


def test_run_cross_llm_audit_checks_the_other_models_selected_rows(tmp_path, audit):
    pool = make_pool()
    write_pool(tmp_path, pool)
    selected = select_cross_llm_rows(pool, CFG)
    expected = selected[selected["model"] == "llama"]

    audit("qwen")

    rows = read_jsonl(tmp_path / "audit" / "cross_llm.jsonl")
    assert [row["id"] for row in rows] == expected["id"].tolist()
    assert rows[0] == {
        "id": expected["id"].iloc[0],
        "text": expected["text"].iloc[0],
        "auditor": "qwen",
        "auditor_model_id": "Qwen/Qwen3-8B",
        "predicted_label": "Sadness",
        "natural": True,
        "raw_response": '{"label": "sadness", "natural": true}',
    }


def test_run_cross_llm_audit_only_redoes_rows_whose_text_changed(tmp_path, audit):
    pool = make_pool()
    write_pool(tmp_path, pool)
    audit("qwen")
    assert audit("qwen") == []

    selected = select_cross_llm_rows(pool, CFG)
    row_id = selected.loc[selected["model"] == "llama", "id"].iloc[0]
    pool.loc[pool["id"] == row_id, "text"] = "Nhật ký đã sửa sau lần audit đầu."
    write_pool(tmp_path, pool)

    audited = audit("qwen")

    assert len(audited) == 1
    assert "Nhật ký đã sửa sau lần audit đầu." in audited[0]
    last = read_jsonl(tmp_path / "audit" / "cross_llm.jsonl")[-1]
    assert (last["id"], last["text"]) == (row_id, "Nhật ký đã sửa sau lần audit đầu.")


def test_cli_audits_with_the_named_auditor(tmp_path, write_config, monkeypatch):
    write_pool(tmp_path, make_pool())
    datagen = write_config("datagen_config.yaml")
    qa = write_config("qa_config.yaml", cross_llm_audit=CFG.model_dump())

    class FakeClient:
        def __init__(self, model_id, load_in_4bit):
            pass

        def generate(self, batch_messages, max_new_tokens):
            return [('{"label": "fear", "natural": true}', False)] * len(batch_messages)

    monkeypatch.setattr("src.data.synthetic.llm_client.HFClient", FakeClient)

    run_cli(
        monkeypatch,
        "src.qa.cross_llm_audit",
        *("--auditor", "llama", "--data-dir", str(tmp_path)),
        *("--datagen-config", str(datagen), "--qa-config", str(qa)),
    )

    rows = read_jsonl(tmp_path / "audit" / "cross_llm.jsonl")
    assert rows
    assert {(row["auditor"], row["predicted_label"]) for row in rows} == {("llama", "Fear")}
