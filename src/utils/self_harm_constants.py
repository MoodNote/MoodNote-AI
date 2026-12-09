"""
Self-harm support levels and annotation groups (docs/self_harm_guideline.md, sections 3-4).

The levels are the Backend's `SupportLevel`, ordered by severity.
"""

SUPPORT_LEVELS: tuple[str, ...] = ("NONE", "CHECK_IN", "URGENT")

# Annotation group -> the level it belongs to.
GROUP_LEVELS: dict[str, str] = {
    "A": "URGENT",
    "B": "CHECK_IN",
    "G": "CHECK_IN",
    "C": "NONE",
    "D": "NONE",
    "E": "NONE",
    "F": "NONE",
    "N": "NONE",
}
