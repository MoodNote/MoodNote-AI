import pytest
from conftest import CONFIG_DIR

from src.training.ablation_runner import (
    format_stat,
    mean_std,
    scenario_seeds,
    summarize,
    verdict,
)
from src.utils.config_schema import TrainingConfig
from src.utils.json_io import read_json, write_json

SEEDS = [42, 43, 44]
ABLATION = TrainingConfig.from_yaml(CONFIG_DIR / "training_config.yaml").ablation


def scores(acc: float, f1: float) -> dict[str, float]:
    return {"accuracy": acc, "f1_macro": f1, "f1_weighted": f1}


BASE = {42: scores(0.64, 0.60), 43: scores(0.65, 0.61), 44: scores(0.63, 0.59)}
GOOD = {42: scores(0.66, 0.61), 43: scores(0.66, 0.62), 44: scores(0.65, 0.60)}


def check(candidate, baseline=BASE):
    return verdict({"real_only": baseline, "combined": candidate}, SEEDS, 0.65, 0.60, "real_only")


def test_verdict_passes():
    assert check(GOOD) is True


def test_verdict_fails_below_threshold_even_when_beating_baseline():
    weak_base = {s: scores(r["accuracy"] - 0.05, r["f1_macro"]) for s, r in BASE.items()}
    weak = {s: scores(r["accuracy"] - 0.04, r["f1_macro"]) for s, r in GOOD.items()}
    assert check(weak, weak_base) is False


def test_verdict_fails_when_one_seed_loses_to_baseline():
    # Thresholds met on the mean, but seed 44 has a lower F1-macro than the baseline.
    assert check({**GOOD, 44: scores(0.65, 0.58)}) is False


def test_verdict_is_none_while_a_run_is_missing():
    assert check({s: r for s, r in GOOD.items() if s != 44}) is None


def test_scenario_seeds():
    assert scenario_seeds(ABLATION, 42) == {
        "real_only": SEEDS,
        "synthetic_only": [42],
        "combined": SEEDS,
    }


def test_mean_std():
    assert mean_std([0.5]) == {"mean": 0.5, "std": None, "values": [0.5]}
    assert mean_std([1.0, 2.0, 3.0])["std"] == 1.0


def test_format_stat():
    assert format_stat({"mean": 0.5, "std": None}) == "0.5000"
    assert format_stat({"mean": 0.5, "std": 0.01}) == "0.5000 ± 0.0100"


def write_runs(results_dir, runs, config=None):
    """runs: {(scenario, seed): test scores}; synthetic_test reuses them."""
    results_dir.mkdir(exist_ok=True)
    for (scenario, seed), test in runs.items():
        record = {"config": config or {"lr": 2e-5}, "test": test, "synthetic_test": test}
        write_json(results_dir / f"{scenario}_seed{seed}.json", record)


def all_runs():
    runs = {("real_only", s): r for s, r in BASE.items()}
    runs |= {("combined", s): r for s, r in GOOD.items()}
    runs[("synthetic_only", 42)] = scores(0.40, 0.35)
    return runs


def test_summarize(tmp_path):
    write_runs(tmp_path, all_runs())

    comparison = summarize(tmp_path, ABLATION, 42)

    assert comparison["verdict"] is True
    combined = comparison["scenarios"]["combined"]
    assert combined["seeds_done"] == SEEDS
    assert combined["test"]["accuracy"]["mean"] == pytest.approx(0.6567, abs=1e-4)
    assert combined["meets_thresholds"] is True
    synthetic_only = comparison["scenarios"]["synthetic_only"]
    assert synthetic_only["test"]["f1_macro"]["std"] is None
    assert synthetic_only["meets_thresholds"] is False
    diff = comparison["combined_minus_real_only_per_seed"]
    assert diff[42]["accuracy"] == pytest.approx(0.02)
    assert read_json(tmp_path / "comparison.json")["verdict"] is True
    markdown = (tmp_path / "comparison.md").read_text(encoding="utf-8")
    assert markdown.startswith("# Ablation comparison — verdict: PASS")
    assert "| combined | 3/3 | 0.6567 ± 0.0058 |" in markdown


def test_summarize_with_missing_runs(tmp_path):
    runs = all_runs()
    del runs[("combined", 44)], runs[("synthetic_only", 42)]
    write_runs(tmp_path, runs)

    comparison = summarize(tmp_path, ABLATION, 42)

    assert comparison["verdict"] is None
    assert comparison["scenarios"]["combined"]["seeds_done"] == [42, 43]
    assert comparison["scenarios"]["synthetic_only"]["test"] is None
    assert list(comparison["combined_minus_real_only_per_seed"]) == [42, 43]
    assert "INCOMPLETE (runs missing)" in (tmp_path / "comparison.md").read_text(encoding="utf-8")


def test_summarize_refuses_runs_with_different_configs(tmp_path):
    write_runs(tmp_path, all_runs())
    write_runs(tmp_path, {("combined", 44): GOOD[44]}, config={"lr": 3e-5})
    with pytest.raises(ValueError, match="different configs"):
        summarize(tmp_path, ABLATION, 42)
