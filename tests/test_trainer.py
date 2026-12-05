import logging
import os
import sys
from types import SimpleNamespace

import huggingface_hub.utils
import numpy as np
import pandas as pd
import pytest
import torch
import torch.nn.functional as F
import transformers
from conftest import load_config, tiny_model
from safetensors.torch import save_file
from transformers import EarlyStoppingCallback, PrinterCallback

from src.training.trainer import (
    EmotionDataset,
    EpochLogger,
    balanced_class_weights,
    build_trainer,
    close_run,
    focal_loss,
    quiet_logs,
    reload_best,
    score,
)
from src.utils.config_schema import TrainingConfig


@pytest.fixture
def batch():
    generator = torch.Generator().manual_seed(0)
    return torch.randn(8, 7, generator=generator), torch.randint(0, 7, (8,), generator=generator)


def test_focal_loss_with_gamma_zero_is_cross_entropy(batch):
    logits, labels = batch
    assert torch.allclose(focal_loss(logits, labels, 0.0), F.cross_entropy(logits, labels))


def test_focal_loss_down_weights_easy_examples(batch):
    logits, labels = batch
    assert focal_loss(logits, labels, 2.0) < focal_loss(logits, labels, 0.0)


def test_focal_loss_num_items_in_batch_gives_the_batch_mean(batch):
    logits, labels = batch
    assert torch.allclose(
        focal_loss(logits, labels, 2.0, num_items_in_batch=8), focal_loss(logits, labels, 2.0)
    )


def test_class_weight_scales_loss_but_not_the_modulating_factor(batch):
    logits, labels = batch
    weight = torch.arange(1.0, 8.0)
    ce = F.cross_entropy(logits, labels, reduction="none")
    expected = (weight[labels] * (1 - torch.exp(-ce)) ** 2 * ce).mean()
    assert torch.allclose(focal_loss(logits, labels, 2.0, weight), expected)


def test_balanced_class_weights():
    assert torch.equal(balanced_class_weights(list(range(7)) * 3), torch.ones(7))
    # 13 labels, class 0 seven times: n / (7 * count).
    weights = balanced_class_weights([0] * 7 + list(range(1, 7)))
    assert weights.dtype == torch.float32
    assert torch.allclose(weights, torch.tensor([13 / 49] + [13 / 7] * 6))


def test_emotion_dataset(tmp_path):
    path = tmp_path / "train.csv"
    pd.DataFrame({"text": ["hôm_nay vui", "buồn quá đi mất"], "label": [0, 1]}).to_csv(
        path, index=False
    )

    def tokenizer(texts, truncation, max_length):
        assert truncation
        return {"input_ids": [[1] * min(len(t.split()), max_length) for t in texts]}

    ds = EmotionDataset(path, tokenizer, max_length=3)
    assert len(ds) == 2
    assert ds[1] == {"input_ids": [1, 1, 1], "labels": 1}


def test_score_keeps_predictions_of_the_test_set_only():
    prefixes = []

    def predict(ds, metric_key_prefix):
        prefixes.append(metric_key_prefix)
        return SimpleNamespace(predictions=np.eye(7)[ds.labels])  # perfect logits

    datasets = {
        "test": SimpleNamespace(labels=[0, 1, 2, 2]),
        "synthetic_test": SimpleNamespace(labels=[3, 4]),
    }
    record = score(SimpleNamespace(predict=predict), datasets, suffix="_as_loaded")

    assert prefixes == ["test_as_loaded", "synthetic_test_as_loaded"]
    assert record["test_as_loaded"]["predictions"] == [0, 1, 2, 2]
    assert "predictions" not in record["synthetic_test_as_loaded"]
    matrix = np.array(record["test_as_loaded"]["confusion_matrix"])
    assert matrix.shape == (7, 7)
    assert np.array_equal(matrix, np.diag([1, 1, 2, 0, 0, 0, 0]))
    assert record["synthetic_test_as_loaded"]["accuracy"] == 1.0


def training_config(wandb: bool = False) -> TrainingConfig:
    config = load_config("training_config.yaml")
    config["wandb"]["enabled"] = wandb
    return TrainingConfig.model_validate(config)


def test_reload_best_restores_a_checkpoint_saved_with_legacy_layernorm_names(tmp_path):
    torch.manual_seed(0)
    best = tiny_model()
    with torch.no_grad():
        for param in best.parameters():
            param.uniform_()  # LayerNorm starts at 1/0 in every model: make the best one differ
    best.config.save_pretrained(tmp_path)
    # transformers 5.3 writes PhoBERT's LayerNorm as gamma/beta; a raw load_state_dict skips them.
    legacy = {
        key.replace("LayerNorm.weight", "LayerNorm.gamma").replace(
            "LayerNorm.bias", "LayerNorm.beta"
        ): value
        for key, value in best.state_dict().items()
    }
    assert any(key.endswith("LayerNorm.gamma") for key in legacy)
    save_file(legacy, tmp_path / "model.safetensors", metadata={"format": "pt"})
    last_epoch = tiny_model()

    reload_best(
        SimpleNamespace(
            model=last_epoch, state=SimpleNamespace(best_model_checkpoint=str(tmp_path))
        )
    )

    for key, value in best.state_dict().items():
        assert torch.equal(last_epoch.state_dict()[key], value), key


def test_build_trainer_wires_the_loss_selection_and_callbacks(tmp_path, batch):
    config = training_config()
    weights = torch.arange(1.0, 8.0)
    trainer = build_trainer(
        tiny_model(),
        None,
        [],
        {},
        config,
        2.0,
        weights,
        42,
        tmp_path,
        "run",
        metric_for_best_model="eval_vsmec_f1_macro",
    )

    assert trainer.args.metric_for_best_model == "eval_vsmec_f1_macro"
    assert trainer.args.report_to == []
    callbacks = trainer.callback_handler.callbacks
    assert not any(isinstance(c, PrinterCallback) for c in callbacks)
    assert any(isinstance(c, EpochLogger) for c in callbacks)
    early = next(c for c in callbacks if isinstance(c, EarlyStoppingCallback))
    assert early.early_stopping_patience == config.training.early_stopping_patience
    logits, labels = batch
    loss = trainer.compute_loss_func(SimpleNamespace(logits=logits), labels)
    assert torch.allclose(loss, focal_loss(logits, labels, 2.0, weights))


def unset_env(monkeypatch, name):
    """Remove `name` from the environment and restore it after the test, even if code sets it."""
    monkeypatch.setenv(name, "")
    monkeypatch.delenv(name)


def test_build_trainer_names_the_wandb_project(tmp_path, monkeypatch):
    unset_env(monkeypatch, "WANDB_PROJECT")
    config = training_config(wandb=True)

    trainer = build_trainer(tiny_model(), None, [], {}, config, 2.0, None, 42, tmp_path, "run")

    assert trainer.args.report_to == ["wandb"]
    assert os.environ["WANDB_PROJECT"] == config.wandb.project


def test_quiet_logs_silences_transformers_and_wandb(monkeypatch):
    unset_env(monkeypatch, "WANDB_SILENT")
    verbosity = transformers.logging.get_verbosity()
    try:
        quiet_logs()
        assert transformers.logging.get_verbosity() == transformers.logging.ERROR
        assert not transformers.logging.is_progress_bar_enabled()
        assert huggingface_hub.utils.are_progress_bars_disabled()
        assert os.environ["WANDB_SILENT"] == "true"
    finally:
        transformers.logging.set_verbosity(verbosity)
        transformers.logging.enable_progress_bar()
        huggingface_hub.utils.enable_progress_bars()


@pytest.mark.parametrize(("seed", "saved"), [(42, True), (43, False)])
def test_close_run_saves_only_the_default_seed_model(tmp_path, seed, saved):
    config = training_config()
    output_dir = tmp_path / "checkpoints"
    (output_dir / "checkpoint-1").mkdir(parents=True)
    saves = []

    close_run(
        SimpleNamespace(save_model=saves.append), config, seed, tmp_path / "model", output_dir
    )

    assert saves == ([str(tmp_path / "model")] if saved else [])
    assert not output_dir.exists()


def test_close_run_finishes_the_wandb_run(tmp_path, monkeypatch):
    finished = []
    monkeypatch.setitem(sys.modules, "wandb", SimpleNamespace(finish=lambda: finished.append(1)))
    close_run(SimpleNamespace(), training_config(wandb=True), 43, tmp_path, tmp_path / "ckpt")
    assert finished == [1]


@pytest.fixture
def epoch_logs(caplog):
    caplog.set_level(logging.INFO, logger="moodnote")
    return caplog


@pytest.mark.parametrize(("prefix", "name"), [("eval_", "val"), ("eval_vsmec_", "vsmec")])
def test_epoch_logger_on_evaluate(epoch_logs, prefix, name):
    metrics = {f"{prefix}{m}": v for m, v in (("loss", 0.5), ("accuracy", 0.6), ("f1_macro", 0.55))}
    EpochLogger().on_evaluate(
        SimpleNamespace(num_train_epochs=12),
        SimpleNamespace(epoch=3.0),
        None,
        metrics={**metrics, f"{prefix}runtime": 1.0},
    )
    assert epoch_logs.messages == [
        f"epoch 3/12 {name}: loss 0.5000 accuracy 0.6000 f1_macro 0.5500"
    ]


@pytest.mark.parametrize("metric", ["f1_macro", "eval_f1_macro"])
def test_epoch_logger_on_train_end(epoch_logs, metric):
    state = SimpleNamespace(
        epoch=4.0,
        best_metric=0.6,
        log_history=[
            {"loss": 1.0, "epoch": 0.5},
            {"eval_f1_macro": 0.5, "epoch": 1.0},
            {"eval_f1_macro": 0.6, "epoch": 2.0},
            {"eval_f1_macro": 0.6, "epoch": 3.0},
        ],
    )
    args = SimpleNamespace(metric_for_best_model=metric, num_train_epochs=12)
    EpochLogger().on_train_end(args, state, None)
    assert epoch_logs.messages == ["best epoch 2 (f1_macro 0.6000), stopped at epoch 4/12"]
