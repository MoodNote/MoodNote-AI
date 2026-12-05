import logging
import re
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from conftest import write_pool
from scipy.stats import binomtest
from sklearn.metrics import f1_score

from src.qa.report_stats import (
    LABELS,
    SEEDS,
    auditor_stats,
    main,
    per_label_stats,
    run_stability,
    significance,
    synthetic_stats,
    vsmec_stats,
)
from src.utils.emotion_constants import LABEL2ID
from src.utils.json_io import write_json, write_jsonl

ENJOYMENT, SADNESS, ANGER, FEAR, DISGUST, OTHER = (
    LABEL2ID[n] for n in ("Enjoyment", "Sadness", "Anger", "Fear", "Disgust", "Other")
)


@pytest.fixture
def logs(caplog):
    caplog.set_level(logging.INFO, logger="moodnote")
    return caplog


def test_vsmec_stats(tmp_path, logs):
    splits = {
        "train": (["a b", "c d e", "f"], [ENJOYMENT, ENJOYMENT, SADNESS]),
        "validation": (["g h"], [SADNESS]),
        "test": (["a b", "c d e", "g h"], [ENJOYMENT, ENJOYMENT, SADNESS]),
    }
    for name, (text, label) in splits.items():
        pd.DataFrame({"text": text, "label": label}).to_csv(tmp_path / f"{name}.csv", index=False)

    vsmec_stats(tmp_path)

    assert logs.messages == [
        "[1] train label share %: Enjoyment 66.7, Sadness 33.3",
        "[1] median words (segmented): 2",  # 1 2 2 2 2 3 3
        "[1] train-test identical texts: 2",
        "[1] validation-test identical texts: 1",
    ]


# (generated, auditor-predicted) label of each cross-audited row.
GENERATED_PREDICTED = [
    ("Anger", "Sadness"),
    ("Anger", "Sadness"),
    ("Anger", "Anger"),
    ("Fear", "Sadness"),
    ("Other", "Sadness"),
    ("Other", "Enjoyment"),
    ("Other", "Other"),
    ("Surprise", "Enjoyment"),
    ("Sadness", "Sadness"),
]


def write_audit(synthetic_dir):
    """A pool with GENERATED_PREDICTED's rows plus one never audited, and their verdicts."""
    ids = [f"row-{i}" for i in range(len(GENERATED_PREDICTED))]
    pool = [{"id": i, "label": g} for i, (g, _) in zip(ids, GENERATED_PREDICTED, strict=True)]
    write_pool(synthetic_dir, pd.DataFrame([*pool, {"id": "not-audited", "label": "Sadness"}]))
    (synthetic_dir / "audit").mkdir()
    write_jsonl(
        synthetic_dir / "audit" / "cross_llm.jsonl",
        [
            {"id": i, "predicted_label": p}
            for i, (_, p) in zip(ids, GENERATED_PREDICTED, strict=True)
        ],
    )


def test_auditor_stats(tmp_path, logs):
    write_audit(tmp_path)

    auditor_stats(tmp_path)

    counts = logs.messages[0]
    assert counts.startswith("[2.3] auditor predictions: ")
    assert "'Sadness': 5" in counts and "'Enjoyment': 2" in counts
    assert logs.messages[1:] == [
        "[2.3] generated Sadness: 1",
        "[2.3] Anger -> Sadness: 2",
        "[2.3] Fear -> Sadness: 1",
        "[2.3] Other -> Sadness: 1",
        "[2.3] Other -> Enjoyment: 1",
        "[2.3] Surprise -> Enjoyment: 1",
        "[2.3] Other recognised: 1/3",
    ]


def test_synthetic_stats(tmp_path, logs, monkeypatch):
    def tokenizer(texts):
        """One token per segmented word."""
        return {"input_ids": [t.split() for t in texts]}

    monkeypatch.setattr(
        "src.qa.report_stats.AutoTokenizer", SimpleNamespace(from_pretrained=lambda name: tokenizer)
    )
    accepted = tmp_path / "accepted"
    accepted.mkdir()
    short, long = "ngắn (2-3 câu, khoảng 3-4 chữ)", "dài (7-10 câu, khoảng 5-9 chữ)"
    pd.DataFrame(
        [
            ("llama", short, "Hôm nay vui quá", "Enjoyment"),  # 4 syllables: in range
            ("llama", short, "Hôm nay tôi rất là vui", "Enjoyment"),  # 6: too long
            ("qwen", long, "Tôi buồn", "Sadness"),  # 2: too short
            ("qwen", short, "Hôm nay mưa", "Sadness"),  # 3: in range
        ],
        columns=["model", "do_dai", "text", "label"],
    ).to_csv(accepted / "accepted.csv", index=False)
    pd.DataFrame({"text": ["w " * 2, "w " * 5, "w " * 130]}).to_csv(
        accepted / "processed.csv", index=False
    )

    synthetic_stats(tmp_path, "vinai/phobert-base-v2", max_len=4)

    median, truncated_max_len, truncated_128, compliance, opens = logs.messages
    assert median == "[2.4] median words (segmented): 5"
    assert truncated_max_len == "[2.4] truncated at 4 tokens: 66.7%"
    assert truncated_128 == "[2.4] truncated at 128 tokens: 33.3%"
    rows = compliance.splitlines()
    assert rows[0] == "[2.4] length-axis compliance %:"
    assert rows[-2].split() == ["llama", "NaN", "50.0"]
    assert rows[-1].split() == ["qwen", "0.0", "100.0"]
    assert opens == "[2.4] opens with 'Hôm nay' %: {'Enjoyment': 100.0, 'Sadness': 50.0}"


def per_class_run(confusion: np.ndarray, f1: float, anger_precision: float) -> dict:
    precision = [0.9] * len(LABELS)
    precision[ANGER] = anger_precision
    return {
        "confusion_matrix": confusion.tolist(),
        "per_class": {"f1": [f1] * len(LABELS), "precision": precision},
    }


def all_labels(value: str) -> str:
    return ", ".join(f"{name} {value}" for name in LABELS)


def test_per_label_stats(logs):
    real = np.eye(len(LABELS), dtype=int) * 10
    combined = real.copy()
    combined[OTHER, OTHER], combined[OTHER, ENJOYMENT] = 6, 4
    combined[FEAR, FEAR], combined[FEAR, SADNESS] = 7, 3
    combined[DISGUST, DISGUST], combined[DISGUST, ANGER] = 8, 2
    synthetic_only = np.zeros_like(real)
    synthetic_only[:, ANGER] = 5
    runs = {("synthetic_only", 42): {"test": per_class_run(synthetic_only, 0.3, 0.2)}}
    for seed, f1, synthetic_anger_f1 in zip(SEEDS, (0.5, 0.6, 0.7), (0.0, 0.05, 0.1), strict=True):
        runs["real_only", seed] = {
            "test": per_class_run(real, f1, 0.8),
            "synthetic_test": {"per_class": {"f1": [synthetic_anger_f1] * len(LABELS)}},
        }
        runs["combined", seed] = {"test": per_class_run(combined, f1 - 0.1, 0.7)}

    per_label_stats(runs)

    assert logs.messages == [
        f"[4.3] real_only F1: {all_labels('0.600')}",
        f"[4.3] combined F1: {all_labels('0.500')}",
        f"[4.3] synthetic_only F1: {all_labels('0.300')}",
        "[4.3] Other: recall -0.400, correct lost 4.0, -> Enjoyment +4.0, predicted 6 "
        "(real_only 10, true 10)",
        "[4.3] Fear: recall -0.300, correct lost 3.0",
        "[4.3] Anger: precision -0.100, predicted 12 (true 10), Disgust -> Anger +2.0",
        "[4.3] synthetic_only predicts Anger 35 times",
        "[4.3] real_only Anger F1 on synthetic test: 0.05",
    ]


def test_significance(logs, monkeypatch):
    monkeypatch.setattr("src.qa.report_stats.BOOTSTRAP_ROUNDS", 30)
    labels = np.arange(70) % len(LABELS)
    real, combined = labels.copy(), labels.copy()
    combined[:4] = (labels[:4] + 1) % len(LABELS)  # only real_only right on 4 texts
    real[4] = (labels[4] + 1) % len(LABELS)  # only combined right on 1
    real[5] = combined[5] = (labels[5] + 1) % len(LABELS)  # both wrong: not discordant
    runs = {
        (scenario, seed): {"test": {"predictions": predictions.tolist()}}
        for scenario, predictions in (("real_only", real), ("combined", combined))
        for seed in SEEDS
    }

    significance(runs, labels)

    def f1(predictions):
        return f1_score(labels, predictions, average="macro", labels=list(range(len(LABELS))))

    delta = f1(combined) - f1(real)
    assert len(logs.messages) == len(SEEDS)
    for seed, message in zip(SEEDS, logs.messages, strict=True):
        p_value = binomtest(4, 5, 0.5).pvalue
        assert message.startswith(f"[4.4] seed {seed}: McNemar p {p_value:.4f} (4 vs 1 discordant)")
        low, high = map(float, re.search(r"\[(\S+); (\S+)\]$", message).groups())
        assert low <= delta <= high


def stability_runs(f1: dict[str, list[float]], changed: int | None = None) -> dict:
    """Runs with these test F1-macro per seed; `changed` flips one prediction of that seed."""
    runs = {}
    for scenario, values in f1.items():
        for seed, value in zip(SEEDS, values, strict=True):
            predictions = [0, 1, 2, 3]
            if scenario == "combined" and seed == changed:
                predictions[0] = 6
            runs[scenario, seed] = {"test": {"f1_macro": value, "predictions": predictions}}
    return runs


def test_run_stability(logs):
    run1 = stability_runs({"real_only": [0.66, 0.67, 0.68], "combined": [0.65, 0.64, 0.66]})
    run2 = stability_runs(
        {"real_only": [0.66, 0.67, 0.68], "combined": [0.66, 0.65, 0.68]}, changed=43
    )

    run_stability(run1, run2)

    assert logs.messages == [
        "[5.1] run 1: mean dF1-macro combined - real_only -0.0200",
        "[5.1] run 2: mean dF1-macro combined - real_only -0.0067",
        "[5.3] run 1 vs run 2 identical predictions 75-100%, largest |dF1-macro| 0.020",
    ]


def test_main_prints_every_section(tmp_path, write_config, monkeypatch, logs):
    real_dir, synthetic_dir = tmp_path / "real", tmp_path / "synthetic"
    results_dir, run1_dir = tmp_path / "results", tmp_path / "run1"
    labels = np.arange(14) % len(LABELS)
    real_dir.mkdir()
    for split in ("train", "validation", "test"):
        frame = pd.DataFrame({"text": [f"câu số {i}" for i in range(14)], "label": labels})
        frame.to_csv(real_dir / f"{split}.csv", index=False)

    write_audit(synthetic_dir)
    (synthetic_dir / "accepted").mkdir()
    pd.DataFrame(
        [("qwen", "ngắn (2-3 câu, khoảng 3-4 chữ)", "Hôm nay vui quá", "Enjoyment")],
        columns=["model", "do_dai", "text", "label"],
    ).to_csv(synthetic_dir / "accepted" / "accepted.csv", index=False)
    pd.DataFrame({"text": ["Hôm_nay vui quá"]}).to_csv(
        synthetic_dir / "accepted" / "processed.csv", index=False
    )
    monkeypatch.setattr(
        "src.qa.report_stats.AutoTokenizer",
        SimpleNamespace(from_pretrained=lambda name: lambda texts: {"input_ids": texts}),
    )

    combined = labels.copy()
    combined[:2] = (labels[:2] + 1) % len(LABELS)  # 2 discordant texts for McNemar
    for directory in (results_dir, run1_dir):
        directory.mkdir()
        for scenario, predictions, seeds in (
            ("real_only", labels, SEEDS),
            ("combined", combined, SEEDS),
            ("synthetic_only", combined, (42,)),
        ):
            test = per_class_run(np.eye(len(LABELS), dtype=int) * 2, 0.6, 0.8)
            test |= {"predictions": predictions.tolist(), "f1_macro": 0.6}
            run = {"test": test, "synthetic_test": {"per_class": {"f1": [0.5] * len(LABELS)}}}
            for seed in seeds:
                write_json(directory / f"{scenario}_seed{seed}.json", run)

    write_config("model_config.yaml")
    write_config("api_config.yaml")
    write_config(
        "training_config.yaml",
        ablation={
            "real_dir": str(real_dir),
            "results_dir": str(results_dir),
            "test_path": str(real_dir / "test.csv"),
        },
    )

    # Called directly, not through the CLI: its 1000 bootstrap rounds take ~20 s here.
    monkeypatch.setattr("src.qa.report_stats.BOOTSTRAP_ROUNDS", 30)
    main(str(synthetic_dir), str(run1_dir), str(tmp_path))

    sections = [message.split("]")[0] + "]" for message in logs.messages]
    assert list(dict.fromkeys(sections)) == [
        "[1]",
        "[2.3]",
        "[2.4]",
        "[4.3]",
        "[4.4]",
        "[5.1]",
        "[5.3]",
    ]
