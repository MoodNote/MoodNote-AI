import logging
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch
import torch.nn.functional as F
from conftest import load_config

from src.training.trainer import (
    EmotionDataset,
    EpochLogger,
    balanced_class_weights,
    close_run,
    focal_loss,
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


@pytest.mark.parametrize(("seed", "saved"), [(42, True), (43, False)])
def test_close_run_saves_only_the_default_seed_model(tmp_path, seed, saved):
    config = load_config("training_config.yaml")
    config["wandb"]["enabled"] = False
    config = TrainingConfig.model_validate(config)
    output_dir = tmp_path / "checkpoints"
    (output_dir / "checkpoint-1").mkdir(parents=True)
    saves = []

    close_run(
        SimpleNamespace(save_model=saves.append), config, seed, tmp_path / "model", output_dir
    )

    assert saves == ([str(tmp_path / "model")] if saved else [])
    assert not output_dir.exists()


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
