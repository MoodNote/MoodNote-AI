"""
Shared emotion label constants.
"""

DEFAULT_EMOTION_LABELS: dict[int, str] = {
    0: "Enjoyment",
    1: "Sadness",
    2: "Anger",
    3: "Fear",
    4: "Disgust",
    5: "Surprise",
    6: "Other",
}

LABEL2ID: dict[str, int] = {name: idx for idx, name in DEFAULT_EMOTION_LABELS.items()}

# Case-insensitive lookup of the canonical label name ("anger" -> "Anger").
LABEL_BY_LOWERCASE: dict[str, str] = {
    name.lower(): name for name in DEFAULT_EMOTION_LABELS.values()
}


DEFAULT_SENTIMENT_SCORES: dict[str, float] = {
    "Enjoyment": 1.0,
    "Surprise": 0.3,
    "Other": 0.0,
    "Fear": -0.5,
    "Disgust": -0.7,
    "Sadness": -0.8,
    "Anger": -0.9,
}
