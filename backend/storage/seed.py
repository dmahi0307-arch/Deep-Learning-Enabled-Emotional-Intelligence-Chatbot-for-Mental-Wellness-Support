"""Database seeder for demo account, mental wellness conversations, mood logs, journal, and feedback."""

from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
from typing import Any

from backend.auth.security import hash_password
from backend.chatbot.intent import detect_intent
from backend.chatbot.response_generator import ContextAwareResponseGenerator
from backend.chatbot.wellness import recommend_wellness
from backend.config import EMOTION_POLARITY, settings
from backend.ml.emotion_classifier import EmotionClassifier
from backend.ml.safety import assess_risk
from backend.ml.sentiment_analyzer import SentimentAnalyzer
from backend.nlp.preprocessor import preprocess_text
from backend.storage.database import WellnessDatabase

DEMO_USER_ID = "demo"
DEMO_USERNAME = "demo"
DEMO_EMAIL = "demo@solace.ai"
DEMO_PASSWORD_PLAINTEXT = "demo1234"

_SAMPLE_CONVERSATIONS: list[dict[str, object]] = [
    {
        "title": "Academic & Deadline Stress Check-In",
        "turns": [
            "I feel stressed and overwhelmed with all these tight deadlines.",
            "Can we do a guided breathing exercise to calm down?",
        ],
    },
    {
        "title": "Presentation Anxiety & Grounding",
        "turns": [
            "My heart is racing and I am anxious about tomorrow's presentation.",
            "I feel like I am having a panic attack and breaking down.",
        ],
    },
    {
        "title": "Evening Reflection & Gratitude",
        "turns": [
            "Taking a short walk and stepping away from screens made me feel happy and grateful today!",
        ],
    },
]

_SAMPLE_MANUAL_MOODS: list[tuple[int, str, str]] = [
    (6, "Angry", "Frustrated after a difficult group meeting."),
    (5, "Sad", "Feeling low energy and disconnected today."),
    (4, "Fear", "Worried about upcoming evaluation results."),
    (3, "Neutral", "Finished routine tasks and stayed steady."),
    (1, "Happy", "Slept well and felt optimistic in the morning."),
]

_SAMPLE_JOURNAL_ENTRIES: list[dict[str, object]] = [
    {
        "situation": "Multiple project milestones due in the same week.",
        "automatic_thought": "If I do not finish everything perfectly tonight, I will fail the entire term.",
        "reframed_thought": "Progress happens step by step. Completing the highest-priority task tonight is enough, and asking for clarity or pacing myself is healthy.",
        "emotion": "Stress",
        "sentiment": "Negative",
        "polarity_score": -0.55,
    },
    {
        "situation": "Took a 15-minute evening walk without checking notifications.",
        "automatic_thought": "Stepping away feels like wasting time, wait — my mind actually settled.",
        "reframed_thought": "Rest restores focus and emotional balance; brief breaks make my work better, not worse.",
        "emotion": "Happy",
        "sentiment": "Positive",
        "polarity_score": 0.85,
    },
]


def ensure_demo_user(db: WellnessDatabase) -> dict[str, Any]:
    """Ensure the pre-seeded Demo account exists and return its user record."""
    existing = db.get_user_by_id(DEMO_USER_ID)
    if existing is not None:
        return existing
    return db.create_user(
        user_id=DEMO_USER_ID,
        username=DEMO_USERNAME,
        email=DEMO_EMAIL,
        password_hash=hash_password(DEMO_PASSWORD_PLAINTEXT),
        display_name="Demo Explorer",
        avatar_color="#1A3C34",
    )


def seed_sample_data(
    db: WellnessDatabase,
    *,
    user_id: str = DEMO_USER_ID,
    emotion_classifier: EmotionClassifier | None = None,
    sentiment_analyzer: SentimentAnalyzer | None = None,
    response_generator: ContextAwareResponseGenerator | None = None,
    force: bool = False,
) -> dict[str, Any]:
    """Populate a user account with realistic sample conversations, mood logs, journal, habits, and feedback."""
    if user_id == DEMO_USER_ID:
        ensure_demo_user(db)

    existing_convs = db.list_conversations(user_id=user_id)
    existing_logs = db.get_mood_logs(user_id=user_id)
    if (existing_convs or existing_logs) and not force:
        return {
            "seeded": False,
            "reason": "Account already contains conversations or mood logs.",
            "conversations": len(existing_convs),
            "mood_logs": len(existing_logs),
        }

    if force:
        with db._connect() as conn:  # noqa: SLF001 - intentional reset inside seeder
            conn.execute("DELETE FROM feedback WHERE user_id = ?", (user_id,))
            conn.execute("DELETE FROM mood_logs WHERE user_id = ?", (user_id,))
            conn.execute("DELETE FROM journal_entries WHERE user_id = ?", (user_id,))
            conn.execute("DELETE FROM daily_habits WHERE user_id = ?", (user_id,))
            conn.execute("DELETE FROM conversations WHERE user_id = ?", (user_id,))

    clf = emotion_classifier or EmotionClassifier()
    sent = sentiment_analyzer or SentimentAnalyzer()
    gen = response_generator or ContextAwareResponseGenerator()

    existing_profile = db.get_profile(user_id=user_id)
    profile = db.update_profile(
        display_name=str(existing_profile.get("display_name") or "Demo Explorer"),
        preferred_tone=str(existing_profile.get("preferred_tone") or "empathetic"),
        wellness_goal="Track emotional patterns, manage stress, and practice mindful breathing daily.",
        user_id=user_id,
        bio=str(existing_profile.get("bio") or "Exploring emotional awareness and calm daily habits in Solace."),
        theme=str(existing_profile.get("theme") or "sanctuary"),
        show_nlp_telemetry=bool(existing_profile.get("show_nlp_telemetry", True)),
        avatar_color=str(existing_profile.get("avatar_color") or "#1A3C34"),
    )

    now = datetime.now(timezone.utc)
    for days_ago, emo, note in _SAMPLE_MANUAL_MOODS:
        pol = EMOTION_POLARITY.get(emo, 0.0)
        sen = "Positive" if pol > 0.1 else ("Negative" if pol < -0.1 else "Neutral")
        entry = db.log_mood(
            user_id=user_id,
            emotion=emo,
            emotion_confidence=1.0,
            sentiment=sen,
            polarity_score=pol,
            risk_level="none",
            source="manual_checkin",
            note=note,
        )
        ts = (now - timedelta(days=days_ago)).isoformat()
        with db._connect() as conn:  # noqa: SLF001
            conn.execute("UPDATE mood_logs SET created_at = ? WHERE id = ?", (ts, entry["id"]))

    assistant_msgs: list[tuple[str, str, str, str]] = []
    for conv_spec in _SAMPLE_CONVERSATIONS:
        conv = db.create_conversation(title=str(conv_spec["title"]), user_id=user_id)
        conv_id = conv["id"]
        history: list[dict[str, object]] = []
        for user_text in conv_spec["turns"]:  # type: ignore[attr-defined]
            prep = preprocess_text(str(user_text))
            emo_pred = clf.predict(str(user_text), preprocessed=prep)
            sen_pred = sent.analyze(str(user_text), emotion_pred=emo_pred, preprocessed=prep)
            risk = assess_risk(prep.cleaned_text, str(user_text))
            intent = detect_intent(prep.cleaned_text, emo_pred.emotion, risk.level)
            wellness = recommend_wellness(emo_pred.emotion, intent, risk.level, turn_index=len(history) // 2)
            reply = gen.generate(
                user_message=str(user_text),
                emotion_pred=emo_pred,
                sentiment_pred=sen_pred,
                intent=intent,
                risk=risk,
                wellness=wellness,
                history=history,
                profile=profile,
            )

            u_msg = db.add_message(
                conv_id,
                "user",
                str(user_text),
                cleaned_text=prep.cleaned_text,
                emotion=emo_pred.emotion,
                emotion_confidence=emo_pred.confidence,
                emotion_scores=emo_pred.scores,
                sentiment=sen_pred.sentiment,
                sentiment_score=sen_pred.confidence,
                polarity_score=sen_pred.polarity_score,
                intent=intent,
                risk_level=risk.level,
                model_used=emo_pred.model_used,
            )
            b_msg = db.add_message(
                conv_id,
                "assistant",
                reply.reply_text,
                emotion=emo_pred.emotion,
                emotion_confidence=emo_pred.confidence,
                emotion_scores=emo_pred.scores,
                sentiment=sen_pred.sentiment,
                sentiment_score=sen_pred.confidence,
                polarity_score=sen_pred.polarity_score,
                intent=intent,
                risk_level=risk.level,
                wellness=wellness.to_dict(),
                model_used=f"{emo_pred.model_used} + {reply.generator_mode}",
            )
            history.extend([u_msg, b_msg])
            db.log_mood(
                user_id=user_id,
                conversation_id=conv_id,
                emotion=emo_pred.emotion,
                emotion_confidence=emo_pred.confidence,
                sentiment=sen_pred.sentiment,
                polarity_score=sen_pred.polarity_score,
                risk_level=risk.level,
                source="chat_text",
                note=str(user_text)[:140],
            )
            assistant_msgs.append((b_msg["id"], conv_id, str(user_text), emo_pred.emotion))

    if len(assistant_msgs) >= 3:
        m0_id, c0_id, u0_txt, e0 = assistant_msgs[0]
        m2_id, c2_id, u2_txt, e2 = assistant_msgs[2]
        m4_id, c4_id, u4_txt, e4 = assistant_msgs[-1]
        db.add_feedback(
            user_id=user_id,
            message_id=m0_id,
            conversation_id=c0_id,
            rating=1,
            user_text=u0_txt,
            predicted_emotion=e0,
            comment="Helpful stress relief suggestion.",
        )
        db.add_feedback(
            user_id=user_id,
            message_id=m2_id,
            conversation_id=c2_id,
            rating=-1,
            user_text=u2_txt,
            predicted_emotion=e2,
            corrected_emotion="Anxiety",
            comment="Confirming Anxiety label for continuous learning.",
        )
        db.add_feedback(
            user_id=user_id,
            message_id=m4_id,
            conversation_id=c4_id,
            rating=1,
            user_text=u4_txt,
            predicted_emotion=e4,
            comment="Encouraging positive reflection.",
        )

    for j in _SAMPLE_JOURNAL_ENTRIES:
        db.add_journal_entry(
            user_id=user_id,
            situation=str(j["situation"]),
            automatic_thought=str(j["automatic_thought"]),
            reframed_thought=str(j["reframed_thought"]),
            emotion=str(j["emotion"]),
            sentiment=str(j["sentiment"]),
            polarity_score=float(j["polarity_score"]),
        )

    today_str = now.date().isoformat()
    db.set_habit(user_id, today_str, "mood_checkin", True)
    db.set_habit(user_id, today_str, "breathing_pause", True)

    return {
        "seeded": True,
        "user_id": user_id,
        "conversations": len(db.list_conversations(user_id=user_id)),
        "mood_logs": len(db.get_mood_logs(user_id=user_id)),
        "journal_entries": len(db.list_journal_entries(user_id=user_id)),
        "feedback_entries": len(db.list_feedback(user_id=user_id)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Seed SQLite database with sample wellness records.")
    parser.add_argument("--force", action="store_true", help="Reset and re-seed existing tables.")
    parser.add_argument("--user-id", default=DEMO_USER_ID, help="Target user ID to seed.")
    args = parser.parse_args()

    db = WellnessDatabase(db_path=settings.database_path)
    result = seed_sample_data(db, user_id=args.user_id, force=args.force)
    print(result)


if __name__ == "__main__":
    main()
