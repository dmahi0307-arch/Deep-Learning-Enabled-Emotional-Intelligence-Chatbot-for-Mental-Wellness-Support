"""Wellness Support Module: Breathing exercises, stress relief tips, affirmations, and crisis helplines."""

from __future__ import annotations

from dataclasses import dataclass

from backend.config import CRISIS_HELPLINES

BREATHING_EXERCISES: list[dict[str, object]] = [
    {
        "id": "box_breathing",
        "name": "Box Breathing (4-4-4-4)",
        "duration_minutes": 2,
        "best_for": ["Stress", "Anxiety", "Angry"],
        "description": "Navy-style paced breathing to steady your autonomic nervous system.",
        "phases": [
            {"label": "Inhale slowly", "seconds": 4},
            {"label": "Hold gently", "seconds": 4},
            {"label": "Exhale fully", "seconds": 4},
            {"label": "Rest & hold", "seconds": 4},
        ],
    },
    {
        "id": "calm_478",
        "name": "4-7-8 Relaxation Breath",
        "duration_minutes": 3,
        "best_for": ["Anxiety", "Fear", "Stress"],
        "description": "Extended exhalation technique to quiet racing thoughts and physical tension.",
        "phases": [
            {"label": "Inhale through nose", "seconds": 4},
            {"label": "Hold softly", "seconds": 7},
            {"label": "Exhale slowly through mouth", "seconds": 8},
        ],
    },
    {
        "id": "physiological_sigh",
        "name": "Double-Inhale Physiological Sigh",
        "duration_minutes": 1,
        "best_for": ["Fear", "Sad", "Stress"],
        "description": "Two quick nasal inhales followed by a long sigh to rapidly drop heart rate.",
        "phases": [
            {"label": "Deep inhale", "seconds": 3},
            {"label": "Top-up sip inhale", "seconds": 1},
            {"label": "Long slow exhale", "seconds": 6},
        ],
    },
]

STRESS_RELIEF_TIPS: dict[str, list[dict[str, str]]] = {
    "Anxiety": [
        {
            "title": "5-4-3-2-1 Sensory Grounding",
            "detail": "Name 5 things you see, 4 you can touch, 3 you hear, 2 you smell, and 1 you taste to pull your mind out of worry loops.",
        },
        {
            "title": "Worry Time-Boxing",
            "detail": "Write the worst-case worry down on paper and schedule 10 minutes tomorrow to review it — give your mind permission to pause tonight.",
        },
    ],
    "Stress": [
        {
            "title": "Rule of One Next Step",
            "detail": "When tasks pile up, pick only the single smallest 5-minute action and hide the rest of your list until it is done.",
        },
        {
            "title": "Shoulder & Jaw Unclench",
            "detail": "Drop your shoulders away from your ears, separate your teeth slightly, and take 3 slow breaths out.",
        },
    ],
    "Sad": [
        {
            "title": "Gentle Low-Energy Care",
            "detail": "Drink a glass of water, open a curtain for natural light, or wrap up somewhere warm — small physical comfort matters.",
        },
        {
            "title": "Compassionate Journaling",
            "detail": "Write three honest sentences about what hurts right now as if speaking kindly to a close friend.",
        },
    ],
    "Angry": [
        {
            "title": "90-Second Physiological Reset",
            "detail": "Step away from the screen or situation for 90 seconds and release muscle tension by shaking out your hands and wrists.",
        },
        {
            "title": "Unsent Draft Technique",
            "detail": "Write everything you want to say in a private note without sending it; wait until your pulse settles before replying.",
        },
    ],
    "Fear": [
        {
            "title": "Anchor to Present Safety",
            "detail": "Press both feet flat onto the floor and name three facts about where you physically are right now.",
        },
        {
            "title": "Separate Fact from Fear Forecast",
            "detail": "Ask: what is happening right now in this minute versus what my fear is predicting might happen?",
        },
    ],
    "Happy": [
        {
            "title": "Savor & Log This Moment",
            "detail": "Pause for 15 seconds to notice what contributed to this positive feeling so you can revisit it on tougher days.",
        },
    ],
    "Neutral": [
        {
            "title": "Mindful Check-In",
            "detail": "Rate your current energy and tension from 1 to 10 and take one deliberate stretch break away from screens.",
        },
    ],
}

POSITIVE_AFFIRMATIONS: dict[str, list[str]] = {
    "Happy": [
        "I allow myself to enjoy peaceful moments fully and recognize the effort that brought me here.",
        "My small daily steps add up to meaningful personal growth.",
    ],
    "Sad": [
        "It is okay to move slowly today; heavy feelings are temporary weather, not who I am.",
        "I deserve patience, warmth, and gentle care even on difficult days.",
    ],
    "Angry": [
        "My anger signals that a boundary matters to me, and I can choose a calm, constructive response.",
        "I release what I cannot control right now to protect my own peace.",
    ],
    "Anxiety": [
        "I do not have to solve next week in this single minute; I am safe to handle one step at a time.",
        "Thoughts are passing signals, not predictions — I can return to my breath.",
    ],
    "Fear": [
        "Courage does not mean feeling fearless; it means taking one steady breath in this moment.",
        "I have navigated uncertain situations before and I am capable of asking for support.",
    ],
    "Stress": [
        "My worth is not measured by how much I push myself past exhaustion.",
        "Pausing to rest helps me think clearly and recover sustainably.",
    ],
    "Neutral": [
        "Checking in with my emotions regularly is a meaningful act of self-care.",
        "Steadiness is valuable — I meet today with calm awareness.",
    ],
}


@dataclass(frozen=True)
class WellnessRecommendation:
    """Bundled personalized mental wellness support payload."""

    affirmation: str
    tips: list[dict[str, str]]
    breathing_exercise: dict[str, object]
    helplines: list[dict[str, str]]

    def to_dict(self) -> dict[str, object]:
        return {
            "affirmation": self.affirmation,
            "tips": self.tips,
            "breathing_exercise": self.breathing_exercise,
            "helplines": self.helplines,
        }


def recommend_wellness(
    emotion: str,
    intent: str,
    risk_level: str,
    turn_index: int = 0,
) -> WellnessRecommendation:
    """Select emotion-aligned wellness exercises, tips, affirmations, and crisis resources."""
    affirmations = POSITIVE_AFFIRMATIONS.get(emotion, POSITIVE_AFFIRMATIONS["Neutral"])
    affirmation = affirmations[turn_index % len(affirmations)]

    tips = STRESS_RELIEF_TIPS.get(emotion, STRESS_RELIEF_TIPS["Neutral"])

    matching_exercises = [
        ex for ex in BREATHING_EXERCISES if emotion in ex["best_for"]  # type: ignore[operator]
    ]
    pool = matching_exercises or BREATHING_EXERCISES
    breathing_exercise = pool[turn_index % len(pool)]

    helplines = CRISIS_HELPLINES if risk_level in ("moderate", "high") or intent == "crisis_support" else []

    return WellnessRecommendation(
        affirmation=affirmation,
        tips=tips,
        breathing_exercise=breathing_exercise,
        helplines=helplines,
    )
