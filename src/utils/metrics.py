"""
Evaluation metrics for emotion classification.
"""

from typing import Any

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support
from transformers import EvalPrediction

from .emotion_constants import DEFAULT_EMOTION_LABELS

# Passed as `labels=` to every per-class sklearn call (here and the runners' confusion matrices).
# Without it sklearn infers the class set from the labels present in y_true and y_pred, so a
# class absent from an eval split silently drops out: per-class arrays get shorter (misaligning
# them with the label names), the confusion matrix shrinks, and f1_macro changes denominator
# between runs — which would make the ablation scenarios and seeds incomparable.
LABEL_IDS = sorted(DEFAULT_EMOTION_LABELS)


def compute_metrics(predictions: np.ndarray, labels: np.ndarray) -> dict[str, Any]:
    """
    Compute evaluation metrics.

    Args:
        predictions: Model predictions (logits or class indices)
        labels: True labels

    Returns:
        accuracy, f1_macro, f1_weighted and per_class precision/recall/f1/support lists, one
        entry per LABEL_IDS entry even for classes absent from this split
    """
    preds = np.argmax(predictions, axis=1) if predictions.ndim > 1 else predictions
    precision, recall, f1, support = (
        np.asarray(x)
        for x in precision_recall_fscore_support(
            labels, preds, labels=LABEL_IDS, average=None, zero_division=0
        )
    )
    return {
        "accuracy": accuracy_score(labels, preds),
        "f1_macro": f1_score(labels, preds, labels=LABEL_IDS, average="macro", zero_division=0),
        "f1_weighted": f1_score(
            labels, preds, labels=LABEL_IDS, average="weighted", zero_division=0
        ),
        "per_class": {
            "precision": precision.tolist(),
            "recall": recall.tolist(),
            "f1": f1.tolist(),
            "support": support.tolist(),
        },
    }


def compute_metrics_for_trainer(eval_pred: EvalPrediction) -> dict[str, float]:
    """Scalar metrics for the Hugging Face Trainer (it logs and selects checkpoints on them)."""
    predictions, labels = eval_pred
    metrics = compute_metrics(predictions, labels)
    return {key: metrics[key] for key in ("accuracy", "f1_macro", "f1_weighted")}


if __name__ == "__main__":
    # Classes 4, 5 and 6 appear in neither y_true nor y_pred: without labels= sklearn drops
    # them and per_class comes back with 4 entries.
    y_true = np.array([0, 0, 1, 1, 2, 3])
    y_pred = np.array([0, 1, 1, 1, 2, 3])

    result = compute_metrics(y_pred, y_true)
    assert len(result["per_class"]["f1"]) == len(LABEL_IDS), result["per_class"]
    assert result["per_class"]["support"][6] == 0, result["per_class"]["support"]
    print("metrics self-check OK")
