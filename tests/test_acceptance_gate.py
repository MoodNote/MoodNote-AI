import pandas as pd
import pytest
from conftest import CONFIG_DIR, make_pool, run_cli, write_pool

from src.qa.acceptance_gate import adjudicate, read_rater_sheet, run_acceptance_gate
from src.qa.cross_llm_audit import select_cross_llm_rows
from src.qa.manual_audit import draw_audit_sample
from src.utils.config_schema import QAConfig
from src.utils.emotion_constants import LABEL2ID
from src.utils.json_io import read_json, write_jsonl

MODEL_CONFIG = CONFIG_DIR / "model_config.yaml"


def test_adjudicate_cases():
    idx = ["a", "b", "c", "d"]
    generated = pd.Series(["Enjoyment"] * 4, index=idx)
    rater_a = pd.Series(["Enjoyment", "Sadness", "Enjoyment", "Sadness"], index=idx)
    rater_b = pd.Series(["Enjoyment", "Sadness", "Fear", "Fear"], index=idx)

    relabel, drop = adjudicate(rater_a, rater_b, generated)

    # a: both keep the generated label; b: both read another label; c, d: raters disagree.
    assert relabel.to_dict() == {"b": "Sadness"}
    assert drop == {"c", "d"}


def _sample():
    return pd.DataFrame({"id": ["x", "y", "z"], "text": ["Một ngày  vui.", "Buồn quá", "Sợ"]})


def _write_sheet(path, texts, labels):
    pd.DataFrame({"stt": range(1, len(texts) + 1), "text": texts, "label": labels}).to_csv(
        path, index=False, encoding="utf-8-sig"
    )


def test_read_rater_sheet_maps_rows_back_to_ids(tmp_path):
    path = tmp_path / "rater_a.csv"
    # Spreadsheet round trip: CRLF, collapsed and trailing spaces, label case.
    _write_sheet(path, ["Một ngày vui. ", "Buồn\r\nquá", "Sợ"], [" enjoyment", "SADNESS", "Fear"])
    labels = read_rater_sheet(path, _sample())
    assert labels.to_dict() == {"x": "Enjoyment", "y": "Sadness", "z": "Fear"}


def test_read_rater_sheet_rejects_edited_rows(tmp_path):
    path = tmp_path / "rater_a.csv"
    _write_sheet(path, ["Buồn quá", "Một ngày vui.", "Sợ"], ["Sadness", "Enjoyment", "Fear"])
    with pytest.raises(ValueError, match="does not match the seeded audit sample"):
        read_rater_sheet(path, _sample())


def test_read_rater_sheet_rejects_missing_or_unknown_labels(tmp_path):
    path = tmp_path / "rater_a.csv"
    _write_sheet(path, ["Một ngày vui.", "Buồn quá", "Sợ"], ["Enjoyment", "", "Joy"])
    with pytest.raises(ValueError, match=r"2 rows .* stt \['2', '3'\]"):
        read_rater_sheet(path, _sample())


@pytest.fixture
def gate(tmp_path, write_config):
    """A filtered pool, the QA config, and writers for the two audit layers."""
    config = write_config(
        "qa_config.yaml",
        manual_audit={"sample_size": 20},
        cross_llm_audit={"audit_fraction": 0.5},
    )
    qa = QAConfig.from_yaml(config)
    pool = make_pool()
    write_pool(tmp_path, pool)
    (tmp_path / "audit").mkdir()
    sample = draw_audit_sample(pool, qa.manual_audit)
    selected = select_cross_llm_rows(pool, qa.cross_llm_audit)

    def write_raters(labels_a, labels_b):
        for rater, labels in (("rater_a", labels_a), ("rater_b", labels_b)):
            _write_sheet(tmp_path / "audit" / f"{rater}.csv", sample["text"].tolist(), labels)

    def write_verdicts(rows):
        write_jsonl(
            tmp_path / "audit" / "cross_llm.jsonl",
            [
                {"id": r.id, "text": r.text, "predicted_label": r.label, "natural": True}
                for r in rows.itertuples()
            ],
        )

    def run():
        return run_acceptance_gate(
            str(tmp_path), tmp_path / "qa_report.json", str(config), str(MODEL_CONFIG)
        )

    return sample, selected, write_raters, write_verdicts, run


def test_gate_passes_and_writes_accepted_data(tmp_path, gate):
    sample, selected, write_raters, write_verdicts, run = gate
    generated = sample["label"].tolist()
    relabel_id, disagree_id = sample["id"].iloc[0], sample["id"].iloc[1]
    new_label = "Sadness" if generated[0] != "Sadness" else "Fear"
    labels_a = [new_label, *generated[1:]]
    labels_b = [new_label, "Other" if generated[1] != "Other" else "Fear", *generated[2:]]
    write_raters(labels_a, labels_b)
    write_verdicts(selected)

    assert run() is True

    accepted = pd.read_csv(tmp_path / "accepted" / "accepted.csv")
    processed = pd.read_csv(tmp_path / "accepted" / "processed.csv")
    assert len(accepted) == len(processed) == 69
    assert disagree_id not in set(accepted["id"])
    row = accepted.set_index("id").loc[relabel_id]
    assert (row["label"], row["label_source"]) == (new_label, "human_adjudicated")
    assert accepted["label_source"].value_counts()["generated"] == 68
    assert processed["label"].tolist() == accepted["label"].map(LABEL2ID).tolist()

    report = read_json(tmp_path / "qa_report.json")
    assert report["passed"] is True
    assert report["manual_audit"]["rows_with_rater_disagreement"] == 1
    assert report["manual_audit"]["rows_relabelled"] == 1
    assert report["cross_llm_audit"]["cohens_kappa"] == 1.0
    assert report["counts"]["accepted"] == 69


@pytest.mark.parametrize("agree_every", [3, None])
def test_gate_fails_on_low_rater_agreement(tmp_path, gate, agree_every):
    sample, selected, write_raters, write_verdicts, run = gate
    labels = list(LABEL2ID)
    generated = sample["label"].tolist()
    # Rater b agrees with rater a on every `agree_every`-th row only, or never.
    other = [
        g if agree_every and i % agree_every == 0 else labels[(labels.index(g) + 1) % 7]
        for i, g in enumerate(generated)
    ]
    write_raters(generated, other)
    write_verdicts(selected)

    assert run() is False

    report = read_json(tmp_path / "qa_report.json")
    assert report["passed"] is False
    consensus = report["manual_audit"]["cohens_kappa_with_generated_label"]["consensus"]
    assert (consensus is None) == (agree_every is None)
    assert not (tmp_path / "accepted").exists()


def other_label(label: str) -> str:
    labels = list(LABEL2ID)
    return labels[(labels.index(label) + 1) % len(labels)]


def write_custom_verdicts(tmp_path, selected, changes):
    """Right, natural verdicts on `selected`, with `changes` (row id -> fields) applied."""
    write_jsonl(
        tmp_path / "audit" / "cross_llm.jsonl",
        [
            {"id": r.id, "text": r.text, "predicted_label": r.label, "natural": True}
            | changes.get(r.id, {})
            for r in selected.itertuples()
        ],
    )


def test_gate_fails_on_low_cross_llm_kappa(tmp_path, gate):
    sample, selected, write_raters, _, run = gate
    write_raters(sample["label"].tolist(), sample["label"].tolist())
    wrong = {r.id: {"predicted_label": other_label(r.label)} for r in selected.itertuples()}
    write_custom_verdicts(tmp_path, selected, wrong)

    assert run() is False
    assert read_json(tmp_path / "qa_report.json")["cross_llm_audit"]["cohens_kappa"] < 0.7
    assert not (tmp_path / "accepted").exists()


def test_gate_fails_on_too_many_unnatural_rows(tmp_path, gate):
    sample, selected, write_raters, _, run = gate
    write_raters(sample["label"].tolist(), sample["label"].tolist())
    write_custom_verdicts(tmp_path, selected, {i: {"natural": False} for i in selected["id"][:5]})

    assert run() is False
    report = read_json(tmp_path / "qa_report.json")["cross_llm_audit"]
    assert report["unnatural_rate"] == pytest.approx(5 / 35)
    assert report["cohens_kappa"] == 1.0


def test_unparseable_verdicts_count_as_unnatural_and_are_dropped(tmp_path, gate):
    sample, selected, write_raters, _, run = gate
    write_raters(sample["label"].tolist(), sample["label"].tolist())
    unparseable = selected["id"][:2].tolist()
    nothing = {"predicted_label": None, "natural": None}
    write_custom_verdicts(tmp_path, selected, dict.fromkeys(unparseable, nothing))

    assert run() is True

    report = read_json(tmp_path / "qa_report.json")["cross_llm_audit"]
    assert report["unparseable"] == 2
    assert report["unnatural_rate"] == pytest.approx(2 / 35)
    assert report["flagged_rows"] == 2
    accepted = set(pd.read_csv(tmp_path / "accepted" / "accepted.csv")["id"])
    assert len(accepted) == 68
    assert not set(unparseable) & accepted


@pytest.mark.parametrize("drop_flagged", [True, False])
def test_raters_agreeing_outrank_the_auditor_label(tmp_path, gate, write_config, drop_flagged):
    write_config(
        "qa_config.yaml",
        manual_audit={"sample_size": 20},
        cross_llm_audit={"audit_fraction": 0.5},
        acceptance={"drop_cross_llm_flagged": drop_flagged},
    )
    sample, selected, write_raters, _, run = gate
    write_raters(sample["label"].tolist(), sample["label"].tolist())
    audited_by_raters = selected["id"].isin(sample["id"])
    both = selected.loc[audited_by_raters].iloc[0]  # the raters agree with its generated label
    auditor_only = selected.loc[~audited_by_raters].iloc[0]
    write_custom_verdicts(
        tmp_path,
        selected,
        {r.id: {"predicted_label": other_label(r.label)} for r in (both, auditor_only)},
    )

    assert run() is True

    assert read_json(tmp_path / "qa_report.json")["cross_llm_audit"]["flagged_rows"] == 1
    accepted = set(pd.read_csv(tmp_path / "accepted" / "accepted.csv")["id"])
    assert both["id"] in accepted
    assert (auditor_only["id"] in accepted) is not drop_flagged


def test_last_verdict_on_a_text_wins(tmp_path, gate):
    sample, selected, write_raters, _, run = gate
    write_raters(sample["label"].tolist(), sample["label"].tolist())
    first = selected.iloc[:1]
    write_custom_verdicts(tmp_path, selected, {})
    stale_then_fresh = [
        {"id": r.id, "text": r.text, "predicted_label": other_label(r.label), "natural": False}
        for r in first.itertuples()
    ] + [
        {"id": r.id, "text": r.text, "predicted_label": r.label, "natural": True}
        for r in first.itertuples()
    ]
    write_jsonl(tmp_path / "audit" / "cross_llm.jsonl", stale_then_fresh, append=True)

    assert run() is True
    report = read_json(tmp_path / "qa_report.json")["cross_llm_audit"]
    assert (report["n"], report["flagged_rows"]) == (35, 0)


@pytest.mark.parametrize(("raters_agree", "code"), [(True, 0), (False, 1)])
def test_cli_exit_code_is_the_verdict(tmp_path, gate, monkeypatch, raters_agree, code):
    sample, selected, write_raters, write_verdicts, _ = gate
    generated = sample["label"].tolist()
    write_raters(generated, generated if raters_agree else [other_label(g) for g in generated])
    write_verdicts(selected)

    with pytest.raises(SystemExit) as exit_info:
        run_cli(
            monkeypatch,
            "src.qa.acceptance_gate",
            *("--data-dir", str(tmp_path), "--report", str(tmp_path / "cli_report.json")),
            *("--qa-config", str(tmp_path / "qa_config.yaml")),
            *("--model-config", str(MODEL_CONFIG)),
        )

    assert exit_info.value.code == code
    assert read_json(tmp_path / "cli_report.json")["passed"] is raters_agree


def test_gate_needs_a_verdict_on_the_current_text_of_every_selected_row(gate):
    sample, selected, write_raters, write_verdicts, run = gate
    write_raters(sample["label"].tolist(), sample["label"].tolist())
    stale = selected.copy()
    stale.iloc[0, stale.columns.get_loc("text")] = "an older version of the text"
    write_verdicts(stale)

    with pytest.raises(ValueError, match="1 selected rows not cross-audited"):
        run()
