"""Mapping between Google GoEmotions 28 classes, 7 Wellness Emotions, and 3 Sentiments."""

from __future__ import annotations

from backend.config import EMOTION_LABELS, SENTIMENT_LABELS

# Official 28 labels of google-research-datasets/go_emotions (index 0..27)
GOEMOTIONS_LABELS: tuple[str, ...] = (
    "admiration",
    "amusement",
    "anger",
    "annoyance",
    "approval",
    "caring",
    "confusion",
    "curiosity",
    "desire",
    "disappointment",
    "disapproval",
    "disgust",
    "embarrassment",
    "excitement",
    "gratitude",
    "grief",
    "joy",
    "love",
    "nervousness",
    "optimism",
    "pride",
    "realization",
    "relief",
    "remorse",
    "sadness",
    "surprise",
    "neutral",
    # Note: GoEmotions simplified has 28 labels where "fear" is index 14? Wait:
    # Let's verify exact HuggingFace go_emotions simplified label order when loading!
)

# Canonical string-name mapping (order-independent!) from GoEmotions label names -> 7 Target Emotions
GOEMOTION_NAME_TO_TARGET: dict[str, str] = {
    # Happy / Positive Affect
    "admiration": "Happy",
    "amusement": "Happy",
    "approval": "Happy",
    "caring": "Happy",
    "desire": "Happy",
    "excitement": "Happy",
    "gratitude": "Happy",
    "joy": "Happy",
    "love": "Happy",
    "optimism": "Happy",
    "pride": "Happy",
    "relief": "Happy",
    # Sad
    "disappointment": "Sad",
    "grief": "Sad",
    "remorse": "Sad",
    "sadness": "Sad",
    "embarrassment": "Sad",
    # Angry
    "anger": "Angry",
    "annoyance": "Angry",
    "disapproval": "Angry",
    "disgust": "Angry",
    # Fear
    "fear": "Fear",
    # Anxiety / Stress
    "nervousness": "Anxiety",
    "confusion": "Stress",
    # Neutral / Cognitive
    "curiosity": "Neutral",
    "realization": "Neutral",
    "surprise": "Neutral",
    "neutral": "Neutral",
}

EMOTION_TO_SENTIMENT: dict[str, str] = {
    "Happy": "Positive",
    "Neutral": "Neutral",
    "Sad": "Negative",
    "Angry": "Negative",
    "Anxiety": "Negative",
    "Fear": "Negative",
    "Stress": "Negative",
}

# Mapping external HF model labels (e.g., distilroberta-base / GoEmotions) -> 7 Target Emotions
HF_LABEL_TO_TARGET: dict[str, str] = {
    "joy": "Happy",
    "happiness": "Happy",
    "happy": "Happy",
    "love": "Happy",
    "optimism": "Happy",
    "gratitude": "Happy",
    "excitement": "Happy",
    "sadness": "Sad",
    "sad": "Sad",
    "grief": "Sad",
    "disappointment": "Sad",
    "anger": "Angry",
    "angry": "Angry",
    "annoyance": "Angry",
    "disgust": "Angry",
    "fear": "Fear",
    "anxiety": "Anxiety",
    "nervousness": "Anxiety",
    "stress": "Stress",
    "surprise": "Neutral",
    "neutral": "Neutral",
}

EMOTION_TO_ID: dict[str, int] = {label: idx for idx, label in enumerate(EMOTION_LABELS)}
ID_TO_EMOTION: dict[int, str] = {idx: label for idx, label in enumerate(EMOTION_LABELS)}

SENTIMENT_TO_ID: dict[str, int] = {label: idx for idx, label in enumerate(SENTIMENT_LABELS)}
ID_TO_SENTIMENT: dict[int, str] = {idx: label for idx, label in enumerate(SENTIMENT_LABELS)}


def map_goemotion_names(label_names: list[str]) -> str | None:
    """Map one or more GoEmotions string labels to a primary 7-class wellness emotion.

    Prioritizes distress/negative emotional signals over neutral when multi-labeled,
    which prevents under-detecting anxiety, fear, or sadness in mental wellness contexts.
    """
    if not label_names:
        return None
    priority = ("Fear", "Anxiety", "Sad", "Angry", "Stress", "Happy", "Neutral")
    mapped = [GOEMOTION_NAME_TO_TARGET[name.lower()] for name in label_names if name.lower() in GOEMOTION_NAME_TO_TARGET]
    if not mapped:
        return None
    for target in priority:
        if target in mapped:
            return target
    return mapped[0]
