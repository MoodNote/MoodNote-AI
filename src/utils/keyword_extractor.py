"""
Vietnamese keyword extraction using YAKE algorithm
"""

from __future__ import annotations

# pyvi joins the syllables of a word with "_", which YAKE's tokenizer splits on and treats as
# punctuation. This one is a letter to both, so a compound of any length stays one candidate.
_WORD_JOINER = "\N{MODIFIER LETTER APOSTROPHE}"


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
        )

    def extract(self, text: str, n: int = 5) -> list[str]:
        """
        Extract keywords from Vietnamese text.

        Args:
            text: Vietnamese text (pyvi-segmented text works best)
            n: Number of keywords to return (clamped to 3-10)

        Returns:
            List[str]: Extracted keywords sorted by importance
        """
        n = max(3, min(n, self.max_keywords))

        if not text or not text.strip():
            return []

        keywords = self.extractor.extract_keywords(text.replace("_", _WORD_JOINER))

        # YAKE returns (keyword, score) — lower score = more important
        return [kw[0].replace(_WORD_JOINER, " ") for kw in keywords[:n]]
