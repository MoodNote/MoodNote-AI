from types import SimpleNamespace

import numpy as np
import pytest
import torch
from conftest import FakeModel, FakeTokenizer, load_config
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from src.inference.predictor import (
    LABEL_NAMES,
    EmotionPredictor,
    expression_level,
    intensity,
    sentiment_score,
    split_sentences,
)
from src.utils.config_schema import APIConfig, ModelConfig
from src.utils.emotion_constants import (
    DEFAULT_EMOTION_LABELS,
    DEFAULT_SENTIMENT_SCORES,
    LABEL2ID,
)

# FakeModel's probability for the label FakeTokenizer encoded, and for each of the other six.
P_TOP = np.exp(3) / (np.exp(3) + 6)
P_REST = (1 - P_TOP) / 6


def distribution(**probs: float) -> np.ndarray:
    out = np.zeros(len(LABEL_NAMES))
    for label, p in probs.items():
        out[LABEL2ID[label]] = p
    return out


def test_intensity_scales_the_emotion_probability_by_the_level():
    assert intensity(distribution(Other=1.0), 0.95) == 0.0
    assert intensity(distribution(Fear=1.0), 0.55) == 55.0
    assert intensity(distribution(Other=0.25, Sadness=0.5, Anger=0.25), 0.75) == 56.25


@pytest.mark.parametrize(
    ("text", "segmented", "level"),
    [
        ("Mình hơi buồn", "Mình hơi buồn", 0.35),
        ("Có vẻ mình buồn", "Có vẻ mình buồn", 0.35),
        ("Mình buồn", "Mình buồn", 0.55),
        ("Hơi thở dài", "Hơi_thở dài", 0.55),
        ("Mình rất buồn", "Mình rất buồn", 0.75),
        ("Mình buồn!", "Mình buồn !", 0.75),
        ("Mình buồn 😭", "Mình buồn 😭", 0.75),
        ("Mình buồn quáaaa", "Mình buồn quáaaa", 0.75),
        ("Mình BUỒN", "Mình BUỒN", 0.75),
        ("Mình hơi buồn quá", "Mình hơi buồn quá", 0.75),
        ("Mình rất buồn, rất mệt", "Mình rất buồn , rất mệt", 0.75),  # one distinct word
        ("Vui cực kỳ", "Vui cực_kỳ", 0.75),
        ("Mình buồn!!!", "Mình buồn !!!", 0.75),
        ("Mình rất buồn!", "Mình rất buồn !", 0.95),
        ("Buồn quá trời, buồn kinh khủng", "Buồn quá trời , buồn kinh_khủng", 0.95),
    ],
)
def test_expression_level_counts_emphasis_cues(text, segmented, level):
    assert expression_level(text, segmented) == level


def test_sentiment_score_averages_label_scores():
    assert sentiment_score(distribution(Anger=1.0)) == DEFAULT_SENTIMENT_SCORES["Anger"]
    assert sentiment_score(distribution(Enjoyment=0.5, Sadness=0.5)) == pytest.approx(0.1)


def test_split_sentences_keeps_every_non_empty_sentence():
    text = "Hôm nay vui. Mai đi học!\nTối nay... buồn quá\r\nOk\n\n"
    assert split_sentences(text) == ["Hôm nay vui.", "Mai đi học!", "Tối nay", "buồn quá", "Ok"]


@pytest.mark.parametrize(
    ("text", "sentences"),
    [
        ("Ừ… buồn", ["Ừ…", "buồn"]),
        ("Thật sao?! Ừ", ["Thật sao?!", "Ừ"]),
        ("!!!", ["!!!"]),
        ("vui\rbuồn", ["vui", "buồn"]),
    ],
)
def test_split_sentences_edge_cases(text, sentences):
    assert split_sentences(text) == sentences


def test_predict_reads_scores_off_the_probabilities(predictor):
    result = predictor.predict("Hôm nay tôi rất vui")
    assert result["emotion"] == "Enjoyment"
    assert result["confidence"] == pytest.approx(P_TOP)
    assert sum(result["probabilities"].values()) == pytest.approx(1.0)
    # "rất" is one emphasis cue, level 0.75.
    assert result["intensity"] == pytest.approx((1 - P_REST) * 100 * 0.75, abs=0.01)
    assert result["sentiment_score"] == pytest.approx(
        P_TOP * 1.0 + P_REST * (sum(DEFAULT_SENTIMENT_SCORES.values()) - 1.0), abs=1e-4
    )
    assert not any("_" in keyword for keyword in result["keywords"])


def test_short_texts_go_through_the_model(predictor):
    results = predictor.predict_batch(["Buồn.", "12/05"])
    assert [r["emotion"] for r in results] == ["Sadness", "Other"]
    assert predictor.model.batch_sizes == [2]


def test_predict_batch_keeps_order_across_forward_passes(predictor):
    texts = ["vui quá đi", "buồn quá đi", "trời hôm nay mưa", "vui ghê luôn", "buồn ghê"]
    results = predictor.predict_batch(texts)
    assert [r["text"] for r in results] == texts
    assert [r["emotion"] for r in results] == [
        "Enjoyment",
        "Sadness",
        "Other",
        "Enjoyment",
        "Sadness",
    ]
    assert predictor.model.batch_sizes == [2, 2, 1]


def test_predict_diary_reads_the_overall_emotion_off_the_whole_text(predictor):
    text = "Sáng nay buồn lắm. Chiều đi chơi vui. Tối buồn tiếp.\n12/05"
    result = predictor.predict_diary(text)
    whole = predictor.predict(text)
    # FakeTokenizer labels a text holding both keywords Enjoyment; most sentences are Sadness.
    assert result["overall_emotion"] == whole["emotion"] == "Enjoyment"
    assert result["overall_confidence"] == round(whole["confidence"], 4)
    assert result["overall_sentiment"] == whole["sentiment_score"]
    assert result["emotion_distribution"] == {
        name: round(p, 2) for name, p in whole["probabilities"].items()
    }


def test_predict_diary_scores_each_sentence(predictor):
    result = predictor.predict_diary("Sáng nay buồn lắm. Chiều đi chơi vui. Tối buồn tiếp.\n12/05")
    assert result["sentence_count"] == 4
    assert [s["index"] for s in result["sentences"]] == [0, 1, 2, 3]
    assert [s["emotion"] for s in result["sentences"]] == [
        "Sadness",
        "Enjoyment",
        "Sadness",
        "Other",
    ]
    # Intensity weights: confidence (equal here) * (1 - p(Other)), so the date line barely counts.
    emotional, neutral = 1 - P_REST, 1 - P_TOP
    weighted = [(emotional, 0.75), (emotional, 0.55), (emotional, 0.55), (neutral, 0.55)]
    expected = sum(e * e * 100 * lv for e, lv in weighted) / sum(e for e, _ in weighted)
    assert result["overall_intensity"] == pytest.approx(expected, abs=0.01)


def test_long_diary_is_cut_into_blocks_weighted_by_length(predictor, monkeypatch):
    predictor.max_length = 6  # 4 tokens per block, besides <s> and </s>
    sad = distribution(Sadness=0.6, Other=0.4)
    happy = distribution(Enjoyment=0.9, Other=0.1)
    calls = []

    def probabilities(segmented):
        calls.append(segmented)
        return np.stack([sad, happy])

    monkeypatch.setattr(predictor, "_probabilities", probabilities)

    # 2 blocks and 2 sentences, so the stub also fits the per-sentence pass.
    result = predictor.predict_diary("a b c. d e")

    assert calls[0] == ["a b c .", "d e"]
    mean = (4 * sad + 2 * happy) / 6
    assert result["overall_emotion"] == "Sadness"  # the plain mean says Enjoyment
    assert result["overall_confidence"] == round(mean[LABEL2ID["Sadness"]], 4)
    assert result["emotion_distribution"] == {
        name: round(p, 2) for name, p in zip(LABEL_NAMES, mean, strict=True)
    }


def test_long_diary_blocks_fit_the_model_with_no_word_lost(tiny_phobert, monkeypatch):
    predictor = tiny_predictor(tiny_phobert)
    blocks = []
    run = predictor._probabilities
    monkeypatch.setattr(
        predictor, "_probabilities", lambda segmented: blocks.append(segmented) or run(segmented)
    )
    words = ["vui"] * 200 + ["met"] * 200  # 3 letter tokens each, no punctuation

    predictor.predict_diary(" ".join(words))

    diary = blocks[0]
    assert len(diary) == 5  # 1200 tokens, 254 per block
    assert all(len(predictor.tokenizer.tokenize(b)) <= 256 for b in diary)
    letters = "".join(diary).replace(" ", "").replace("@@", "").replace("_", "")
    assert letters == "".join(words)


def tiny_predictor(path):
    """EmotionPredictor over the tiny_phobert checkpoint, with its real tokenizer."""
    return EmotionPredictor(
        AutoModelForSequenceClassification.from_pretrained(path).eval(),
        AutoTokenizer.from_pretrained(path),
        ModelConfig.model_validate(load_config("model_config.yaml")),
        device="cpu",
        max_batch_size=2,
        model_path=str(path),
    )


def test_long_text_is_truncated_to_max_seq_length(tiny_phobert):
    predictor = tiny_predictor(tiny_phobert)
    # ~1200 letter tokens: past the model's 258 positions unless cut at max_seq_length (256).
    result = predictor.predict("vui " * 400)
    assert sum(result["probabilities"].values()) == pytest.approx(1.0)


def test_diary_of_only_whitespace_raises(predictor):
    with pytest.raises(ValueError, match="câu hợp lệ"):
        predictor.predict_diary("  \n \r\n ")


def test_diary_of_sentences_certainly_other_has_zero_intensity(predictor, monkeypatch):
    other = np.eye(len(LABEL_NAMES))[LABEL2ID["Other"]]
    monkeypatch.setattr(
        predictor, "_probabilities", lambda segmented: np.tile(other, (len(segmented), 1))
    )
    result = predictor.predict_diary("12/05. Trời mưa.")
    assert result["overall_emotion"] == "Other"
    assert result["overall_intensity"] == 0.0


@pytest.fixture
def load_model(monkeypatch):
    """
    Stub the Hugging Face loaders of from_config with FakeModel / FakeTokenizer. Returns a function
    taking the model's id2label and returning the (path, kwargs) of every load.
    """
    loads = []

    def stub(id2label):
        def model(path, **kwargs):
            loads.append((path, kwargs))
            fake = FakeModel()
            fake.config = SimpleNamespace(id2label=id2label)
            return fake

        def tokenizer(path, **kwargs):
            loads.append((path, kwargs))
            return FakeTokenizer()

        monkeypatch.setattr(
            "src.inference.predictor.AutoModelForSequenceClassification",
            SimpleNamespace(from_pretrained=model),
        )
        monkeypatch.setattr(
            "src.inference.predictor.AutoTokenizer", SimpleNamespace(from_pretrained=tokenizer)
        )
        return loads

    return stub


def configs(device: str) -> tuple[APIConfig, ModelConfig]:
    api = load_config("api_config.yaml")
    api["model"] |= {"path": "models/fake", "device": device}
    return APIConfig.model_validate(api), ModelConfig.model_validate(
        load_config("model_config.yaml")
    )


def test_from_config_falls_back_to_cpu_and_loads_local_files_only(load_model, monkeypatch):
    # A saved config.json gives id2label string keys.
    loads = load_model({str(i): name for i, name in DEFAULT_EMOTION_LABELS.items()})
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    predictor = EmotionPredictor.from_config(*configs("cuda"))

    assert predictor.device == "cpu"
    assert predictor.model_path == "models/fake"
    assert loads == [("models/fake", {"local_files_only": True})] * 2
    assert not predictor.model.training
    assert predictor.predict("vui quá")["emotion"] == "Enjoyment"


def test_from_config_refuses_a_model_with_other_labels(load_model):
    load_model({0: "positive", 1: "negative"})
    with pytest.raises(ValueError, match="predicts labels"):
        EmotionPredictor.from_config(*configs("cpu"))
