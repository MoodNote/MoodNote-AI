"""
Emotion inference for the API: word-segment -> PhoBERT -> softmax, per text or per diary sentence.
"""

import itertools
import re
import threading
import unicodedata
from typing import Any, Self

import numpy as np
import torch
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    PreTrainedModel,
    PreTrainedTokenizerBase,
)

from ..data.real.preprocess import VietnamesePreprocessor
from ..utils.config_schema import APIConfig, ModelConfig
from ..utils.emotion_constants import DEFAULT_EMOTION_LABELS, DEFAULT_SENTIMENT_SCORES, LABEL2ID
from ..utils.keyword_extractor import VietnameseKeywordExtractor
from ..utils.logger import get_logger

logger = get_logger("predictor")

# Keywords returned per text by predict / predict_batch.
DEFAULT_KEYWORD_COUNT = 5

LABEL_NAMES = list(DEFAULT_EMOTION_LABELS.values())  # position = class id
OTHER_ID = LABEL2ID["Other"]
SENTIMENT_WEIGHTS = np.array([DEFAULT_SENTIMENT_SCORES[name] for name in LABEL_NAMES])

_SENT_SPLIT_RE = re.compile(r"(?<=[.!?…])\s+|\.\.\.\s+|\n+")

# Words that strengthen or soften how an emotion is expressed, as pyvi tokens (a two-token phrase
# is written with a space).
INTENSIFIERS = {
    "rất", "quá", "lắm", "cực", "cực_kỳ", "cực_kì", "vô_cùng", "siêu", "kinh_khủng", "khủng_khiếp",
    "hết_sức", "thật_sự", "dã_man", "ghê_gớm", "tột_cùng", "điên", "xỉu", "nhất", "vl", "vcl", "vãi",
}  # fmt: skip
SOFTENERS = {
    "hơi", "khá", "chút", "một_chút", "chút_xíu", "một_tí", "tí", "hình_như", "đôi_chút", "có vẻ",
}  # fmt: skip


def sentiment_score(probs: np.ndarray) -> float:
    """-1..+1: the labels' sentiment scores averaged under the predicted distribution."""
    return round(float(probs @ SENTIMENT_WEIGHTS), 4)


def expression_level(text: str, segmented: str) -> float:
    """
    How strongly a text is worded, from 0.35 (softened) to 0.95 (strongly emphasised).

    Emphasis cues: each distinct intensifier word, an exclamation mark, an emoji, a letter typed
    three times in a row ("quáaaa") and a fully capitalised word of 3+ letters.

    Args:
        text: The text as written
        segmented: The same text segmented by pyvi

    Returns:
        0.95 for two or more cues, 0.75 for one, else 0.35 with a softener and 0.55 without
    """
    tokens = segmented.lower().split()
    words = set(tokens) | {f"{a} {b}" for a, b in itertools.pairwise(tokens)}
    cues = len(words & INTENSIFIERS)
    cues += "!" in text
    cues += any(unicodedata.category(c) == "So" for c in text)
    cues += any(
        a.isalpha() and a.lower() == b.lower() == c.lower()
        for a, b, c in zip(text, text[1:], text[2:], strict=False)
    )
    cues += any(len(w) >= 3 and w.isalpha() and w.isupper() for w in text.split())
    # With p(Other) near 0 these levels land mid-band in SRS FR-12's Very strong, Strong, Weak
    # and Medium intensity bands.
    if cues >= 2:
        return 0.95
    if cues == 1:
        return 0.75
    return 0.35 if words & SOFTENERS else 0.55


def intensity(probs: np.ndarray, level: float) -> float:
    """0..100: the probability that the text carries an emotion (not Other) times its level."""
    return round(float(1 - probs[OTHER_ID]) * 100 * level, 2)


def split_sentences(text: str) -> list[str]:
    """Split a diary into its non-empty sentences, on . ! ? … and line breaks."""
    parts = _SENT_SPLIT_RE.split(text.replace("\r\n", "\n").replace("\r", "\n"))
    return [p.strip() for p in parts if p.strip()]


class EmotionPredictor:
    """PhoBERT emotion classifier with the training-time preprocessing, plus keyword extraction."""

    def __init__(
        self,
        model: PreTrainedModel,
        tokenizer: PreTrainedTokenizerBase,
        model_cfg: ModelConfig,
        *,
        device: str,
        max_batch_size: int,
        model_path: str,
    ) -> None:
        """
        Args:
            model: Sequence classifier in eval mode, already on `device`
            tokenizer: Its tokenizer
            model_cfg: Model config; its preprocessing and max_seq_length are the training ones
            device: Device the model runs on
            max_batch_size: Most texts per forward pass
            model_path: Where the model was loaded from
        """
        self.model = model
        self.tokenizer = tokenizer
        self.device = device
        self.max_batch_size = max_batch_size
        self.model_path = model_path
        self.max_length = model_cfg.model.max_seq_length
        self.lowercase = model_cfg.preprocessing.lowercase
        self.preprocessor = VietnamesePreprocessor(segmenter=model_cfg.preprocessing.segmenter)
        # pyvi's CRF tagger keeps the sequence between two C calls (set, then viterbi), so two
        # threads of the API's pool must not segment at the same time.
        self._segment_lock = threading.Lock()
        self.keyword_extractor = VietnameseKeywordExtractor(max_keywords=10)

    @classmethod
    def from_config(cls, api: APIConfig, model_cfg: ModelConfig) -> Self:
        """
        Load the model saved at api.model.path (Hugging Face format, with its tokenizer).

        Args:
            api: API config (model path, device, batch size)
            model_cfg: Model config the model was trained with

        Returns:
            The predictor, on CPU if CUDA is asked for but unavailable

        Raises:
            ValueError: If the model's labels are not DEFAULT_EMOTION_LABELS
        """
        device = api.model.device
        if device == "cuda" and not torch.cuda.is_available():
            logger.warning("CUDA not available, using CPU")
            device = "cpu"
        path = api.model.path
        model = AutoModelForSequenceClassification.from_pretrained(path, local_files_only=True)
        labels = {int(k): v for k, v in model.config.id2label.items()}
        if labels != DEFAULT_EMOTION_LABELS:
            raise ValueError(f"{path} predicts labels {labels}, expected {DEFAULT_EMOTION_LABELS}")
        tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
        logger.info(f"Model loaded from {path} on {device}")
        return cls(
            model.to(device).eval(),
            tokenizer,
            model_cfg,
            device=device,
            max_batch_size=api.model.max_batch_size,
            model_path=path,
        )

    def _segment(self, text: str) -> str:
        """Word-segment a text the way the training data was."""
        with self._segment_lock:
            return self.preprocessor.preprocess_text(text, self.lowercase)

    def _probabilities(self, segmented: list[str]) -> np.ndarray:
        """Label probabilities (n, num_labels) of word-segmented texts, batched."""
        chunks = []
        for start in range(0, len(segmented), self.max_batch_size):
            batch = self.tokenizer(
                segmented[start : start + self.max_batch_size],
                truncation=True,
                max_length=self.max_length,
                padding=True,
                return_tensors="pt",
            ).to(self.device)
            with torch.inference_mode():
                logits = self.model(**batch).logits
            chunks.append(torch.softmax(logits.float(), dim=-1).cpu().numpy())
        return np.concatenate(chunks)

    def _diary_probabilities(self, segmented: str) -> np.ndarray:
        """
        Label probabilities (num_labels,) of a whole word-segmented diary.

        A diary past the model's input length is cut into consecutive blocks that fit; their
        probabilities are averaged by length, so a short last block does not count as much as a
        full one.
        """
        limit = self.max_length - 2  # besides <s> and </s>
        tokens = self.tokenizer.tokenize(segmented)
        blocks = [tokens[i : i + limit] for i in range(0, len(tokens), limit)]
        probs = self._probabilities([self.tokenizer.convert_tokens_to_string(b) for b in blocks])
        return np.average(probs, axis=0, weights=[len(b) for b in blocks])

    @staticmethod
    def _result(text: str, segmented: str, probs: np.ndarray) -> dict[str, Any]:
        """Prediction of one text from its label probabilities."""
        pred = int(probs.argmax())
        return {
            "text": text,
            "emotion": LABEL_NAMES[pred],
            "confidence": float(probs[pred]),
            "sentiment_score": sentiment_score(probs),
            "intensity": intensity(probs, expression_level(text, segmented)),
            "probabilities": dict(zip(LABEL_NAMES, probs.tolist(), strict=True)),
        }

    def predict_batch(self, texts: list[str]) -> list[dict[str, Any]]:
        """
        Predict the emotion, scores and keywords of each text.

        Args:
            texts: Vietnamese texts, at least one

        Returns:
            One result per text, in order
        """
        segmented = [self._segment(text) for text in texts]
        return [
            self._result(text, seg, probs)
            | {"keywords": self.keyword_extractor.extract(seg, n=DEFAULT_KEYWORD_COUNT)}
            for text, seg, probs in zip(
                texts, segmented, self._probabilities(segmented), strict=True
            )
        ]

    def predict(self, text: str) -> dict[str, Any]:
        """predict_batch of a single text."""
        return self.predict_batch([text])[0]

    def predict_diary(self, text: str, keyword_count: int = 10) -> dict[str, Any]:
        """
        Analyse a whole diary, and each of its sentences.

        The overall emotion, confidence, sentiment and distribution are predicted from the whole
        text, the unit the model was trained on. The overall intensity is the mean of the
        sentence intensities weighted by confidence * (1 - p(Other)), so neutral sentences barely
        lower it.

        Args:
            text: Diary text, several sentences and line breaks allowed
            keyword_count: Keywords extracted from the whole diary (3-10)

        Returns:
            overall_emotion, overall_confidence, overall_sentiment, overall_intensity,
            emotion_distribution, keywords, sentence_count and the per-sentence results

        Raises:
            ValueError: If the text has no sentence (only whitespace)
        """
        sentences = split_sentences(text)
        if not sentences:
            raise ValueError("Không tìm thấy câu hợp lệ trong đoạn nhật ký")
        diary = self._segment(text)
        overall = self._diary_probabilities(diary)
        top = int(overall.argmax())
        segmented = [self._segment(s) for s in sentences]
        probs = self._probabilities(segmented)
        results = [
            {"index": i, **self._result(sentence, seg, p)}
            for i, (sentence, seg, p) in enumerate(zip(sentences, segmented, probs, strict=True))
        ]
        emotional = probs.max(axis=1) * (1 - probs[:, OTHER_ID])
        intensities = np.array([r["intensity"] for r in results])
        return {
            "overall_emotion": LABEL_NAMES[top],
            "overall_confidence": round(float(overall[top]), 4),
            "overall_sentiment": sentiment_score(overall),
            # Every weight is 0 only when every sentence is certainly Other, i.e. intensity 0.
            "overall_intensity": (
                round(float(emotional @ intensities / emotional.sum()), 2)
                if emotional.sum()
                else 0.0
            ),
            "emotion_distribution": {
                name: round(float(p), 2) for name, p in zip(LABEL_NAMES, overall, strict=True)
            },
            "keywords": self.keyword_extractor.extract(diary, n=keyword_count),
            "sentence_count": len(results),
            "sentences": results,
        }
