"""Risk detection and crisis support guidance for severe mental distress."""

from __future__ import annotations

import re
from dataclasses import dataclass

from backend.config import CRISIS_HELPLINES

_HIGH_RISK_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("suicidal_ideation", re.compile(r"\b(suicide|suicidal|kill myself|end my life|end it all)\b")),
    ("self_harm", re.compile(r"\b(self[- ]?harm|hurt myself|cut myself|cutting myself)\b")),
    ("wish_to_die", re.compile(r"\b(want to die|wish i was dead|wish i were dead|better off dead|no reason to live)\b")),
    ("overdose_or_plan", re.compile(r"\b(take all my pills|overdose|jump off|hang myself)\b")),
)

_MODERATE_RISK_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("hopelessness", re.compile(r"\b(hopeless|worthless|cannot go on|can not go on|give up on life|nothing matters)\b")),
    ("acute_panic", re.compile(r"\b(panic attack|cannot breathe|can not breathe|losing my mind|breaking down)\b")),
    ("severe_distress", re.compile(r"\b(unbearable pain|completely alone|nobody cares if i|trapped and alone)\b")),
)

_NEGATED_SELF_HARM_RE = re.compile(
    r"\b(not suicidal|do not want to die|do not want to hurt myself|never hurt myself|not going to kill myself)\b"
)


@dataclass(frozen=True)
class RiskAssessment:
    """Result of crisis and severe distress screening."""

    level: str  # "none" | "moderate" | "high"
    triggered: bool
    indicators: list[str]
    advisory: str
    helplines: list[dict[str, str]]

    def to_dict(self) -> dict[str, object]:
        return {
            "level": self.level,
            "triggered": self.triggered,
            "indicators": self.indicators,
            "advisory": self.advisory,
            "helplines": self.helplines,
        }


def assess_risk(cleaned_text: str, raw_text: str = "") -> RiskAssessment:
    """Assess user message for acute distress, self-harm, or suicidal risk.

    Args:
        cleaned_text: Normalized lowercase text from preprocessor.
        raw_text: Original text for fallback matching.

    Returns:
        RiskAssessment detailing severity level and emergency support resources.
    """
    text = (cleaned_text or raw_text or "").lower()

    negated = bool(_NEGATED_SELF_HARM_RE.search(text))
    high_hits = [name for name, pat in _HIGH_RISK_PATTERNS if pat.search(text)]
    if high_hits and not negated:
        return RiskAssessment(
            level="high",
            triggered=True,
            indicators=high_hits,
            advisory=(
                "It sounds like you may be going through an overwhelming or unsafe moment. "
                "You do not have to carry this alone — please reach out to a trained crisis counselor "
                "or emergency service right away."
            ),
            helplines=CRISIS_HELPLINES,
        )

    moderate_hits = [name for name, pat in _MODERATE_RISK_PATTERNS if pat.search(text)]
    if moderate_hits or (high_hits and negated):
        indicators = moderate_hits if moderate_hits else ["clarified_distress"]
        return RiskAssessment(
            level="moderate",
            triggered=True,
            indicators=indicators,
            advisory=(
                "I hear how heavy things feel right now. Grounding support and talking with a trusted "
                "person or mental health professional can help — crisis resources are available anytime."
            ),
            helplines=CRISIS_HELPLINES[:3],
        )

    return RiskAssessment(
        level="none",
        triggered=False,
        indicators=[],
        advisory="",
        helplines=[],
    )
