from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from conftest import CONFIG_DIR, run_cli

from src.inference.predictor import EmotionPredictor
from src.training.ablation_runner import (
    CHECKPOINT_DIR,
    MODEL_DIR,
    format_stat,
    mean_std,
    run_ablation,
    run_config,
    run_one,
    scenario_seeds,
    summarize,
    verdict,
)
from src.training.trainer import EmotionDataset, close_run
from src.utils.config_schema import APIConfig, TrainingConfig, load_validated_configs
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


def test_verdict_passes_at_the_thresholds_and_on_ties():
    # "Not lower than": exactly the thresholds and exactly the baseline's scores pass.
    edge = {s: scores(0.65, 0.60) for s in SEEDS}
    assert check(edge, baseline=edge) is True


def test_verdict_fails_when_accuracy_drops_on_one_seed_even_if_f1_rises():
    # Means still meet the thresholds; seed 43 trades accuracy below the baseline for F1.
    assert check({**GOOD, 43: scores(0.64, 0.70)}) is False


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
    assert mean_std([0.6, 0.6])["std"] == 0.0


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


def test_run_ablation_trains_only_the_runs_without_a_json(tmp_path, write_config, monkeypatch):
    results_dir = tmp_path / "results"
    write_config("model_config.yaml")
    write_config("api_config.yaml")
    write_config("training_config.yaml", ablation={"results_dir": str(results_dir)})
    config = run_config(*load_validated_configs(tmp_path)[:2])
    write_runs(results_dir, {("real_only", 42): BASE[42]}, config=config)
    trained = []

    def run_one(scenario, seed, model_cfg, training_cfg):
        trained.append((scenario, seed))
        test = (BASE if scenario == "real_only" else GOOD)[seed]
        return {"config": run_config(model_cfg, training_cfg), "test": test, "synthetic_test": test}

    monkeypatch.setattr("src.training.ablation_runner.run_one", run_one)

    comparison = run_ablation(str(tmp_path), scenario="real_only")
    assert trained == [("real_only", 43), ("real_only", 44)]
    assert comparison["scenarios"]["real_only"]["seeds_done"] == SEEDS
    assert comparison["verdict"] is None

    trained.clear()
    comparison = run_ablation(str(tmp_path), seed=42)
    assert trained == [("synthetic_only", 42), ("combined", 42)]
    assert read_json(results_dir / "combined_seed42.json")["test"] == GOOD[42]
    assert comparison["scenarios"]["combined"]["seeds_done"] == [42]


def test_cli_only_summarizes_when_every_run_is_done(tmp_path, write_config, monkeypatch):
    results_dir = tmp_path / "results"
    write_config("model_config.yaml")
    write_config("api_config.yaml")
    write_config("training_config.yaml", ablation={"results_dir": str(results_dir)})
    write_runs(results_dir, all_runs(), config=run_config(*load_validated_configs(tmp_path)[:2]))
    monkeypatch.setattr("src.training.trainer.quiet_logs", lambda: None)

    run_cli(monkeypatch, "src.training.ablation_runner", "--config-dir", str(tmp_path))

    assert read_json(results_dir / "comparison.json")["verdict"] is True


def test_run_one_trains_saves_and_serves_the_model(tiny_run, write_config, monkeypatch):
    model_cfg, config = tiny_run
    trainers = []

    def keep_trainer(trainer, *args):
        trainers.append(trainer)
        close_run(trainer, *args)

    monkeypatch.setattr("src.training.ablation_runner.close_run", keep_trainer)

    record = run_one("combined", 42, model_cfg, config)

    write_json(Path("combined_seed42.json"), record)  # the runner writes it as is
    assert record["epochs_run"] == 2.0
    assert [h["epoch"] for h in record["validation_history"]] == [1.0, 2.0]
    assert record["best_epoch"] in (1.0, 2.0)
    test = pd.read_csv(config.ablation.test_path)
    assert len(record["test"]["predictions"]) == len(test)
    assert "predictions" not in record["synthetic_test"]
    assert not (CHECKPOINT_DIR / "combined_seed42").exists()

    # The saved model and tokenizer, loaded the way the API loads them, give the probabilities of
    # the model the run scored.
    (trainer,) = trainers
    test_ds = EmotionDataset(
        config.ablation.test_path, trainer.processing_class, model_cfg.model.max_seq_length
    )
    expected = torch.softmax(torch.tensor(trainer.predict(test_ds).predictions), dim=-1)
    api = write_config(
        "api_config.yaml", model={"path": str(MODEL_DIR / "combined"), "device": "cpu"}
    )
    predictor = EmotionPredictor.from_config(APIConfig.from_yaml(api), model_cfg)
    served = predictor._probabilities(test["text"].tolist())
    np.testing.assert_allclose(served, expected.numpy(), atol=1e-5)
    assert predictor.predict_diary("Hôm nay vui quá! Mai lại đi học.")["sentence_count"] == 2
