"""Intent recognition for mental wellness conversational routing."""

from __future__ import annotations

import re

_GREETING_RE = re.compile(r"^(hi|hello|hey|good morning|good afternoon|good evening|namaste)\b")
_GOODBYE_RE = re.compile(r"\b(bye|goodbye|see you|talk later|good night|signing off)\b")
_BREATHING_RE = re.compile(r"\b(breath|breathe|breathing|grounding|ground me|calm down|meditate|meditation)\b")
_AFFIRMATION_RE = re.compile(r"\b(affirmation|affirmations|encourage|encouragement|motivate|confidence|self-doubt)\b")
_STRESS_TIP_RE = re.compile(r"\b(tip|tips|advice|cope|coping|manage stress|relax|sleep|unwind|what should i do|help me)\b")
_GRATITUDE_RE = re.compile(r"\b(thank|thanks|thank you|helpful|feeling better|helped me|appreciate)\b")


def detect_intent(cleaned_text: str, emotion: str, risk_level: str) -> str:
    """Classify the conversational intent of a user message.

    Args:
        cleaned_text: Normalized lowercase text.
        emotion: Predicted primary emotion.
        risk_level: Crisis risk screening level ("none", "moderate", "high").

    Returns:
        Canonical intent identifier string.
    """
    text = (cleaned_text or "").strip().lower()
    if risk_level == "high":
        return "crisis_support"
    if _BREATHING_RE.search(text):
        return "seek_breathing"
    if _AFFIRMATION_RE.search(text):
        return "seek_affirmation"
    if _STRESS_TIP_RE.search(text):
        return "seek_stress_relief"
    if _GREETING_RE.search(text) and len(text.split()) <= 5:
        return "greeting"
    if _GOODBYE_RE.search(text) and len(text.split()) <= 6:
        return "goodbye"
    if _GRATITUDE_RE.search(text) and emotion in ("Happy", "Neutral"):
        return "gratitude_or_progress"
    if emotion != "Neutral":
        return "emotional_sharing"
    return "general_inquiry"
