"""
Vietnamese keyword extraction using YAKE algorithm
"""

from __future__ import annotations

from pathlib import Path

# pyvi joins the syllables of a word with "_", which YAKE's tokenizer splits on and treats as
# punctuation. This one is a letter to both, so a compound of any length stays one candidate.
_WORD_JOINER = "\N{MODIFIER LETTER APOSTROPHE}"

STOPWORDS_FILE = Path(__file__).with_name("vietnamese_stopwords.txt")
# Emotion words the stopword list contains; a diary's keywords should keep them.
KEPT_WORDS = {"nhớ", "thích", "bất_ngờ"}
# Words the stopword list lacks: ones frequent in diaries, then degree words and slang
# intensifiers (they only grade how strong the emotion is).
EXTRA_STOPWORDS = {
    "đi", "hôm_nay", "lắm", "chẳng",
    "hơi", "chút", "chút_xíu", "một_chút", "một_tí", "tí", "đôi_chút", "hình_như",
    "cực", "cực_kỳ", "cực_kì", "siêu", "vô_cùng", "hết_sức", "vl", "vcl", "vãi",
}  # fmt: skip


def _yake_token(token: str) -> str:
    """
    A pyvi token the way YAKE should see it: lowercase, compound joined, at least 3 characters.

    YAKE treats every token shorter than 3 characters as a stopword, which would drop words like
    "mẹ" or "sợ"; padding them with the joiner (a letter to YAKE) keeps them as candidates.
    """
    token = token.lower().replace("_", _WORD_JOINER)
    if any(c.isalpha() for c in token):
        token = token.ljust(3, _WORD_JOINER)
    return token


def load_stopwords() -> set[str]:
    """The stopword file's words (pyvi form) with KEPT_WORDS removed and EXTRA_STOPWORDS added."""
    lines = STOPWORDS_FILE.read_text(encoding="utf-8").splitlines()
    words = {line.strip() for line in lines if line.strip() and not line.startswith("#")}
    return (words - KEPT_WORDS) | EXTRA_STOPWORDS


class VietnameseKeywordExtractor:
    """
    Keyword extractor for Vietnamese text using YAKE (Yet Another Keyword Extractor).

    YAKE is an unsupervised, language-independent keyword extractor that works
    well with Vietnamese text pre-segmented by pyvi (words joined by underscores).
    Lower YAKE score = more important keyword.
    """

    def __init__(self, max_keywords: int = 5) -> None:
        """
        Initialize YAKE keyword extractor.

        Args:
            max_keywords: Maximum number of keywords to extract (upper bound)
        """
        try:
            import yake
        except ImportError as exc:
            raise ImportError(
                "YAKE is required for keyword extraction. Install it with: pip install yake"
            ) from exc

        self.max_keywords = max_keywords
        self.extractor = yake.KeywordExtractor(
            lan="vi",
            n=1,
            dedup_lim=0.5,
            top=max_keywords,
            features=None,
            stopwords={_yake_token(word) for word in load_stopwords()},
        )

    def extract(self, text: str, n: int = 5) -> list[str]:
        """
        Extract keywords from Vietnamese text.

        Args:
            text: Vietnamese text segmented by pyvi
            n: Number of keywords to return (clamped to 3-10)

        Returns:
            List[str]: Lowercase keywords sorted by importance, stopwords excluded
        """
        n = max(3, min(n, self.max_keywords))

        if not text or not text.strip():
            return []

        tokens = " ".join(_yake_token(token) for token in text.split())
        keywords = self.extractor.extract_keywords(tokens)

        # YAKE returns (keyword, score) — lower score = more important
        return [kw[0].replace(_WORD_JOINER, " ").strip() for kw in keywords[:n]]
