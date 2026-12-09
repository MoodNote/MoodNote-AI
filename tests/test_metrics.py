import warnings

import numpy as np
from sklearn.exceptions import UndefinedMetricWarning
from sklearn.metrics import accuracy_score, f1_score
from transformers import EvalPrediction

from src.utils.metrics import LABEL_IDS, compute_metrics, compute_metrics_for_trainer

Y_TRUE = np.array([0, 0, 1, 1, 2, 3])
Y_PRED = np.array([0, 1, 1, 1, 2, 3])


def test_per_class_covers_classes_absent_from_split():
    # Classes 4, 5 and 6 appear in neither y_true nor y_pred: without labels= sklearn drops
    # them and per_class comes back with 4 entries.
    per_class = compute_metrics(Y_PRED, Y_TRUE)["per_class"]
    assert all(len(values) == len(LABEL_IDS) for values in per_class.values())
    assert per_class["support"] == [2, 2, 1, 1, 0, 0, 0]


def test_scores_match_sklearn_over_all_labels():
    metrics = compute_metrics(Y_PRED, Y_TRUE)
    assert metrics["accuracy"] == accuracy_score(Y_TRUE, Y_PRED)
    assert metrics["f1_macro"] == f1_score(
        Y_TRUE, Y_PRED, labels=LABEL_IDS, average="macro", zero_division=0
    )


def test_accepts_logits():
    logits = np.eye(len(LABEL_IDS))[Y_PRED] * 5.0
    assert compute_metrics(logits, Y_TRUE) == compute_metrics(Y_PRED, Y_TRUE)


def test_single_class_predictions_score_zero_without_warnings():
    with warnings.catch_warnings():
        warnings.simplefilter("error", UndefinedMetricWarning)
        metrics = compute_metrics(np.zeros_like(Y_TRUE), Y_TRUE)
    assert metrics["per_class"]["f1"] == [0.5] + [0.0] * 6
    assert metrics["f1_macro"] == 0.5 / 7


def test_trainer_metrics_are_the_scalar_ones():
    logits = np.eye(len(LABEL_IDS))[Y_PRED]
    metrics = compute_metrics_for_trainer(EvalPrediction(predictions=logits, label_ids=Y_TRUE))
    assert set(metrics) == {"accuracy", "f1_macro", "f1_weighted"}
