"""
Recompute the descriptive statistics and post-hoc tests quoted in the progress report.

    python -m src.qa.report_stats

Read-only: prints each number next to the report section that quotes it, from the data files and
the saved run JSONs. The Kappas and the accepted counts come from the acceptance gate report
(reports/qa_report.json) and the headline scores from reports/ablation/comparison.json,
so neither is repeated here.

  1    VSMEC: label share of train, median word count, test overlap with train / validation
  2.3  cross-LLM auditor: predicted label counts and the confusions the report names
  2.4  synthetic data: median word count, share truncated at max_seq_length and 128 tokens,
       length-axis compliance per generator, share of entries opening with "Hôm nay"
  4.3  per-label F1 (mean of the seeds) and how combined's predictions shift from real_only's
  4.4  per seed: exact McNemar on accuracy, paired bootstrap 95% CI of the F1-macro difference
  5.1  run 1 (LayerNorm load bug) vs run 2: mean F1-macro difference combined - real_only
  5.3  run 1 vs run 2, same seed: share of identical predictions, largest F1-macro gap

Word counts split on whitespace: segmented text (pyvi, as trained on) for words, raw text for the
"chữ" (syllables) the length axis asks for.
"""

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import f1_score
from transformers import AutoTokenizer

from ..utils.config_schema import load_validated_configs
from ..utils.emotion_constants import DEFAULT_EMOTION_LABELS
from ..utils.json_io import read_json, read_jsonl
from ..utils.logger import get_logger, setup_logger
from ..utils.metrics import LABEL_IDS

logger = get_logger("report_stats")

LABELS = list(DEFAULT_EMOTION_LABELS.values())
SEEDS = (42, 43, 44)
BOOTSTRAP_ROUNDS = 1000
BOOTSTRAP_SEED = 42


def _median_words(texts: pd.Series) -> float:
    return float(np.median([len(t.split()) for t in texts]))


def _recall(confusion: np.ndarray, i: int) -> float:
    return confusion[i, i] / confusion[i].sum()


def _f1_macro(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return f1_score(y_true, y_pred, average="macro", labels=LABEL_IDS)


def vsmec_stats(real_dir: Path) -> None:
    """Section 1."""
    split = {
        name: pd.read_csv(real_dir / f"{name}.csv") for name in ("train", "validation", "test")
    }
    share = split["train"]["label"].value_counts(normalize=True).sort_index() * 100
    shares = ", ".join(f"{LABELS[i]} {v:.1f}" for i, v in share.items())
    logger.info(f"[1] train label share %: {shares}")
    all_text = pd.concat([s["text"] for s in split.values()])
    logger.info(f"[1] median words (segmented): {_median_words(all_text):.0f}")
    test = set(split["test"]["text"])
    for name in ("train", "validation"):
        logger.info(f"[1] {name}-test identical texts: {len(test & set(split[name]['text']))}")


def auditor_stats(synthetic_dir: Path) -> None:
    """Section 2.3."""
    generated = {
        row["id"]: row["label"] for row in read_jsonl(synthetic_dir / "filtered/pool.jsonl")
    }
    audit = pd.DataFrame(read_jsonl(synthetic_dir / "audit/cross_llm.jsonl"))
    audit["generated"] = audit["id"].map(generated)
    counts = audit["predicted_label"].value_counts()
    logger.info(f"[2.3] auditor predictions: {counts.to_dict()}")
    logger.info(f"[2.3] generated Sadness: {(audit['generated'] == 'Sadness').sum()}")
    table = pd.crosstab(audit["generated"], audit["predicted_label"])
    for true, pred in (
        ("Anger", "Sadness"),
        ("Fear", "Sadness"),
        ("Other", "Sadness"),
        ("Other", "Enjoyment"),
        ("Surprise", "Enjoyment"),
    ):
        logger.info(f"[2.3] {true} -> {pred}: {table.loc[true, pred]}")
    logger.info(f"[2.3] Other recognised: {table.loc['Other', 'Other']}/{table.loc['Other'].sum()}")


def synthetic_stats(synthetic_dir: Path, tokenizer_name: str, max_len: int) -> None:
    """Section 2.4."""
    accepted = pd.read_csv(synthetic_dir / "accepted/accepted.csv")
    processed = pd.read_csv(synthetic_dir / "accepted/processed.csv")
    logger.info(f"[2.4] median words (segmented): {_median_words(processed['text']):.0f}")

    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
    lengths = np.array([len(ids) for ids in tokenizer(processed["text"].tolist())["input_ids"]])
    for limit in (max_len, 128):
        logger.info(f"[2.4] truncated at {limit} tokens: {(lengths > limit).mean() * 100:.1f}%")

    # do_dai reads e.g. "ngắn (2-3 câu, khoảng 30-60 chữ)": level = first word, range = the chữ span
    level = accepted["do_dai"].str.split().str[0]
    bounds = accepted["do_dai"].str.extract(r"(\d+)-(\d+) chữ").astype(int)
    syllables = accepted["text"].str.split().str.len()
    in_range = (syllables >= bounds[0]) & (syllables <= bounds[1])
    compliance = in_range.groupby([accepted["model"], level]).mean().unstack() * 100
    logger.info(f"[2.4] length-axis compliance %:\n{compliance.round(0).to_string()}")

    opens = accepted["text"].str.strip().str.startswith("Hôm nay")
    share = opens.groupby(accepted["label"]).mean() * 100
    logger.info(f"[2.4] opens with 'Hôm nay' %: {share.round(0).to_dict()}")


def _runs(results_dir: Path) -> dict[tuple[str, int], dict]:
    runs = {}
    for path in results_dir.glob("*_seed*.json"):
        scenario, seed = re.fullmatch(r"(.+)_seed(\d+)", path.stem).groups()
        runs[scenario, int(seed)] = read_json(path)
    return runs


def _confusion(runs: dict, scenario: str) -> np.ndarray:
    """Mean VSMEC test confusion matrix (rows true, columns predicted) over the seeds."""
    return np.mean([runs[scenario, s]["test"]["confusion_matrix"] for s in SEEDS], axis=0)


def per_label_stats(runs: dict) -> None:
    """Section 4.3."""
    for scenario, seeds in (("real_only", SEEDS), ("combined", SEEDS), ("synthetic_only", (42,))):
        f1 = np.mean([runs[scenario, s]["test"]["per_class"]["f1"] for s in seeds], axis=0)
        scores = ", ".join(f"{n} {v:.3f}" for n, v in zip(LABELS, f1, strict=True))
        logger.info(f"[4.3] {scenario} F1: {scores}")

    real, comb = _confusion(runs, "real_only"), _confusion(runs, "combined")
    other, fear, anger, disgust, enjoyment = (
        LABELS.index(n) for n in ("Other", "Fear", "Anger", "Disgust", "Enjoyment")
    )
    logger.info(
        f"[4.3] Other: recall {_recall(comb, other) - _recall(real, other):+.3f}, "
        f"correct lost {real[other, other] - comb[other, other]:.1f}, "
        f"-> Enjoyment {comb[other, enjoyment] - real[other, enjoyment]:+.1f}, "
        f"predicted {comb[:, other].sum():.0f} (real_only {real[:, other].sum():.0f}, "
        f"true {real[other].sum():.0f})"
    )
    logger.info(
        f"[4.3] Fear: recall {_recall(comb, fear) - _recall(real, fear):+.3f}, "
        f"correct lost {real[fear, fear] - comb[fear, fear]:.1f}"
    )
    precision = {
        scenario: np.mean(
            [runs[scenario, s]["test"]["per_class"]["precision"][anger] for s in SEEDS]
        )
        for scenario in ("real_only", "combined")
    }
    logger.info(
        f"[4.3] Anger: precision {precision['combined'] - precision['real_only']:+.3f}, "
        f"predicted {comb[:, anger].sum():.0f} (true {real[anger].sum():.0f}), "
        f"Disgust -> Anger {comb[disgust, anger] - real[disgust, anger]:+.1f}"
    )
    synthetic_only = np.array(runs["synthetic_only", 42]["test"]["confusion_matrix"])
    logger.info(f"[4.3] synthetic_only predicts Anger {synthetic_only[:, anger].sum()} times")
    anger_f1 = np.mean(
        [runs["real_only", s]["synthetic_test"]["per_class"]["f1"][anger] for s in SEEDS]
    )
    logger.info(f"[4.3] real_only Anger F1 on synthetic test: {anger_f1:.2f}")


def significance(runs: dict, labels: np.ndarray) -> None:
    """Section 4.4."""
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    for seed in SEEDS:
        real = np.array(runs["real_only", seed]["test"]["predictions"])
        comb = np.array(runs["combined", seed]["test"]["predictions"])
        only_real = int(((real == labels) & (comb != labels)).sum())
        only_comb = int(((real != labels) & (comb == labels)).sum())
        p_value = binomtest(only_real, only_real + only_comb, 0.5).pvalue
        deltas = []
        for _ in range(BOOTSTRAP_ROUNDS):
            idx = rng.integers(0, len(labels), len(labels))
            deltas.append(_f1_macro(labels[idx], comb[idx]) - _f1_macro(labels[idx], real[idx]))
        low, high = np.percentile(deltas, [2.5, 97.5])
        logger.info(
            f"[4.4] seed {seed}: McNemar p {p_value:.4f} ({only_real} vs {only_comb} discordant), "
            f"bootstrap 95% CI of dF1-macro [{low:+.3f}; {high:+.3f}]"
        )


def run_stability(run1: dict, run2: dict) -> None:
    """Sections 5.1 and 5.3."""
    for name, runs in (("run 1", run1), ("run 2", run2)):
        delta = [
            runs["combined", s]["test"]["f1_macro"] - runs["real_only", s]["test"]["f1_macro"]
            for s in SEEDS
        ]
        logger.info(f"[5.1] {name}: mean dF1-macro combined - real_only {np.mean(delta):+.4f}")
    agreement, gap = [], []
    for scenario in ("real_only", "combined"):
        for seed in SEEDS:
            a, b = run1[scenario, seed]["test"], run2[scenario, seed]["test"]
            agreement.append(np.mean(np.array(a["predictions"]) == np.array(b["predictions"])))
            gap.append(abs(a["f1_macro"] - b["f1_macro"]))
    logger.info(
        "[5.3] run 1 vs run 2 identical predictions "
        f"{min(agreement) * 100:.0f}-{max(agreement) * 100:.0f}%, "
        f"largest |dF1-macro| {max(gap):.3f}"
    )


def main(synthetic_dir: str, run1_dir: str, config_dir: str) -> None:
    model_cfg, config, _ = load_validated_configs(config_dir)
    ablation = config.ablation
    real_dir = Path(ablation.real_dir)
    vsmec_stats(real_dir)
    auditor_stats(Path(synthetic_dir))
    synthetic_stats(Path(synthetic_dir), model_cfg.model.name, model_cfg.model.max_seq_length)
    runs = _runs(Path(ablation.results_dir))
    per_label_stats(runs)
    test_labels = pd.read_csv(ablation.test_path)["label"].to_numpy()
    significance(runs, test_labels)
    run_stability(_runs(Path(run1_dir)), runs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--synthetic-dir", default="data/synthetic")
    parser.add_argument("--run1-dir", default="reports/ablation_run1_layernorm_bug")
    parser.add_argument("--config-dir", default="configs")
    args = parser.parse_args()

    setup_logger()
    main(args.synthetic_dir, args.run1_dir, args.config_dir)
