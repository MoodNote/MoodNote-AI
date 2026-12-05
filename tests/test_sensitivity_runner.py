from pathlib import Path

import pytest
from conftest import CONFIG_DIR, run_cli

from src.training.ablation_runner import CHECKPOINT_DIR, MODEL_DIR, run_config
from src.training.sensitivity_runner import (
    AS_LOADED,
    HISTORY_METRICS,
    SCENARIO,
    VALIDATION_FILES,
    merge_history,
    pick_epoch,
    run_one,
    run_sensitivity,
    summarize,
)
from src.utils.config_schema import load_validated_configs
from src.utils.json_io import read_json, write_json

SEEDS = [42, 43, 44]
MODEL_CFG, TRAINING_CFG, _ = load_validated_configs(CONFIG_DIR)
ABLATION = TRAINING_CFG.ablation


def evals(epoch: float, **f1: float) -> list[dict]:
    """The Trainer's log entries for evaluating a dict of validation sets."""
    return [
        {
            f"eval_{name}_loss": 1 - value,
            f"eval_{name}_accuracy": value,
            f"eval_{name}_f1_macro": value,
            f"eval_{name}_runtime": 1.0,
            "epoch": epoch,
        }
        for name, value in f1.items()
    ]


def test_merge_history_and_pick_epoch():
    log = [
        {"loss": 1.2, "grad_norm": 3.0, "learning_rate": 1e-5, "epoch": 0.5},
        *evals(1.0, vsmec=0.40, synthetic=0.90, pooled=0.60),
        *evals(2.0, vsmec=0.45, synthetic=0.93, pooled=0.65),
        *evals(3.0, vsmec=0.45, synthetic=0.96, pooled=0.70),
        {"train_runtime": 10.0, "train_loss": 0.5, "epoch": 3.0},
    ]
    history = merge_history(log)

    assert [row["epoch"] for row in history] == [1.0, 2.0, 3.0]
    expected_keys = {"epoch"} | {f"{n}_{m}" for n in VALIDATION_FILES for m in HISTORY_METRICS}
    assert all(set(row) == expected_keys for row in history)
    assert history[0]["synthetic_loss"] == pytest.approx(0.10)
    # Tie at 0.45: the Trainer keeps the first epoch (it needs a strict gain), so must pick_epoch.
    assert pick_epoch(history, "vsmec_f1_macro") == 2.0
    assert pick_epoch(history, "pooled_f1_macro") == 3.0


def scores(f1: float, predictions: list[int] | None = None) -> dict:
    test = {"accuracy": f1 + 0.03, "f1_macro": f1, "f1_weighted": f1}
    return test | ({"predictions": predictions} if predictions is not None else {})


def write_baseline(directory, config=None):
    directory.mkdir(exist_ok=True)
    for scenario, f1 in (("real_only", 0.65), ("combined", 0.63)):
        for seed in SEEDS:
            run = {
                "config": config or {"lr": 2e-5},
                "test": scores(f1),
                "synthetic_test": scores(f1),
                "best_epoch": 5.0,
            }
            write_json(directory / f"{scenario}_seed{seed}.json", run)


def sensitivity_run(config=None):
    return {
        "config": config or {"lr": 2e-5},
        "test": scores(0.64, [0, 1, 2, 3]),
        "synthetic_test": scores(0.80),
        "test_as_loaded": scores(0.635, [0, 1, 2, 2]),
        "synthetic_test_as_loaded": scores(0.80),
        "validation_history": [
            {"epoch": 1.0, "vsmec_f1_macro": 0.50},
            {"epoch": 2.0, "vsmec_f1_macro": 0.60},
        ],
        "best_epoch": 2.0,
        "pooled_pick_epoch": 1.0,
        "epochs_run": 6.0,
    }


def write_sensitivity(directory, seeds=SEEDS, config=None):
    directory.mkdir(exist_ok=True)
    for seed in seeds:
        write_json(directory / f"{SCENARIO}_seed{seed}.json", sensitivity_run(config))


def test_summarize(tmp_path):
    baseline_dir, results_dir = tmp_path / "ablation", tmp_path / "sensitivity"
    write_baseline(baseline_dir)
    write_sensitivity(results_dir, seeds=[42, 43])

    record = summarize(results_dir, baseline_dir, ABLATION)

    assert record["ablation_verdict"] is False  # combined below real_only on every seed
    assert record["same_rule_post_hoc"] is None  # seed 44 not run yet
    assert record["scenarios"][SCENARIO]["seeds_done"] == [42, 43]
    assert record["scenarios"][SCENARIO]["test_as_loaded"]["f1_macro"]["mean"] == 0.635
    assert "test_as_loaded" not in record["scenarios"]["real_only"]
    assert list(record["per_seed"]) == [42, 43]
    assert record["per_seed"][42]["minus_real_only"]["f1_macro"] == pytest.approx(-0.01)
    assert record["per_seed"][42]["minus_combined"]["f1_macro"] == pytest.approx(0.01)
    assert record["checkpoint_selection"][42] == {
        "combined_best_epoch": 5.0,
        "best_epoch": 2.0,
        "pooled_pick_epoch": 1.0,
        "vsmec_f1_at_best_epoch": 0.60,
        "vsmec_f1_at_pooled_pick_epoch": 0.50,
    }
    load = record["best_checkpoint_load"][42]
    assert load["predictions_changed"] == 1
    assert load["fixed_minus_as_loaded"]["f1_macro"] == pytest.approx(0.005)
    assert read_json(results_dir / "sensitivity.json")["same_rule_post_hoc"] is None
    markdown = (results_dir / "sensitivity.md").read_text(encoding="utf-8")
    assert markdown.startswith(f"# Sensitivity: {SCENARIO} (post-hoc, report-only)")
    assert f"| {SCENARIO} (as loaded) | 2 |" in markdown


def test_summarize_before_any_sensitivity_run(tmp_path):
    baseline_dir, results_dir = tmp_path / "ablation", tmp_path / "sensitivity"
    write_baseline(baseline_dir)
    results_dir.mkdir()

    record = summarize(results_dir, baseline_dir, ABLATION)

    assert record["scenarios"][SCENARIO] == {
        "seeds_done": [],
        "test": None,
        "synthetic_test": None,
        "test_as_loaded": None,
        "synthetic_test_as_loaded": None,
    }
    assert record["per_seed"] == {}


def test_summarize_refuses_runs_with_different_configs(tmp_path):
    baseline_dir, results_dir = tmp_path / "ablation", tmp_path / "sensitivity"
    write_baseline(baseline_dir, config={"lr": 3e-5})
    write_sensitivity(results_dir)
    with pytest.raises(ValueError, match="different configs"):
        summarize(results_dir, baseline_dir, ABLATION)


def test_run_sensitivity_needs_every_baseline_run(tmp_path):
    with pytest.raises(FileNotFoundError, match=r"real_only_seed42\.json not found"):
        run_sensitivity(str(CONFIG_DIR), baseline_dir=str(tmp_path), results_dir=tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_run_sensitivity_needs_the_baseline_config(tmp_path):
    write_baseline(tmp_path, config=run_config(MODEL_CFG, TRAINING_CFG))
    write_json(tmp_path / "combined_seed44.json", {"config": {"lr": 3e-5}})
    with pytest.raises(ValueError, match=r"combined_seed44\.json used a different config"):
        run_sensitivity(str(CONFIG_DIR), baseline_dir=str(tmp_path), results_dir=tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_run_sensitivity_trains_only_the_seeds_without_a_json(tmp_path, monkeypatch):
    baseline_dir, results_dir = tmp_path / "ablation", tmp_path / "sensitivity"
    config = run_config(MODEL_CFG, TRAINING_CFG)
    write_baseline(baseline_dir, config=config)
    write_sensitivity(results_dir, seeds=[42], config=config)
    trained = []

    def run_one(seed, model_cfg, training_cfg):
        trained.append(seed)
        return sensitivity_run(run_config(model_cfg, training_cfg))

    monkeypatch.setattr("src.training.sensitivity_runner.run_one", run_one)

    def run(seed=None):
        return run_sensitivity(str(CONFIG_DIR), seed, str(baseline_dir), results_dir)

    assert run(seed=43)["scenarios"][SCENARIO]["seeds_done"] == [42, 43]
    assert trained == [43]
    assert run()["scenarios"][SCENARIO]["seeds_done"] == SEEDS
    assert trained == [43, 44]
    assert read_json(results_dir / f"{SCENARIO}_seed44.json")["config"] == config


def test_cli_only_summarizes_when_every_seed_is_done(tmp_path, monkeypatch):
    baseline_dir, results_dir = tmp_path / "ablation", tmp_path / "sensitivity"
    config = run_config(MODEL_CFG, TRAINING_CFG)
    write_baseline(baseline_dir, config=config)
    write_sensitivity(results_dir, config=config)
    monkeypatch.setattr("src.training.trainer.quiet_logs", lambda: None)

    run_cli(
        monkeypatch,
        "src.training.sensitivity_runner",
        *("--config-dir", str(CONFIG_DIR), "--baseline-dir", str(baseline_dir)),
        *("--results-dir", str(results_dir)),
    )

    record = read_json(results_dir / "sensitivity.json")
    assert record["scenarios"][SCENARIO]["seeds_done"] == SEEDS


def test_run_one_selects_on_vsmec_val_and_scores_both_loads(tiny_run):
    record = run_one(42, *tiny_run)

    write_json(Path("run.json"), record)  # the runner writes it as is
    history = record["validation_history"]
    assert [row["epoch"] for row in history] == [1.0, 2.0]
    expected_keys = {"epoch"} | {f"{n}_{m}" for n in VALIDATION_FILES for m in HISTORY_METRICS}
    assert all(set(row) == expected_keys for row in history)
    assert record["best_epoch"] == pick_epoch(history, "vsmec_f1_macro")
    best = next(row for row in history if row["epoch"] == record["best_epoch"])
    assert record["best_validation_f1_macro"] == best["vsmec_f1_macro"]
    for split in ("test", "synthetic_test"):
        assert {split, f"{split}{AS_LOADED}"} <= set(record)
    assert len(record["test"]["predictions"]) == len(record[f"test{AS_LOADED}"]["predictions"])
    assert (MODEL_DIR / SCENARIO / "config.json").is_file()
    assert not (CHECKPOINT_DIR / f"{SCENARIO}_seed42").exists()
