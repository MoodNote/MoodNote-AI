from src.utils.emotion_constants import (
    DEFAULT_EMOTION_LABELS,
    DEFAULT_SENTIMENT_SCORES,
    LABEL2ID,
    LABEL_BY_LOWERCASE,
)


def test_label2id_inverts_labels():
    assert {idx: name for name, idx in LABEL2ID.items()} == DEFAULT_EMOTION_LABELS


def test_label_by_lowercase_maps_to_canonical_name():
    assert LABEL_BY_LOWERCASE["anger"] == "Anger"
    assert sorted(LABEL_BY_LOWERCASE.values()) == sorted(DEFAULT_EMOTION_LABELS.values())


def test_every_label_has_a_sentiment_score():
    assert set(DEFAULT_SENTIMENT_SCORES) == set(DEFAULT_EMOTION_LABELS.values())
