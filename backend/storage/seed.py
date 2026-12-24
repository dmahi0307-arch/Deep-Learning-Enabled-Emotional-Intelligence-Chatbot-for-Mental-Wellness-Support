"""Database seeder for realistic mental wellness conversations, mood logs, and feedback."""

from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
from typing import Any

from backend.chatbot.intent import detect_intent
from backend.chatbot.response_generator import ContextAwareResponseGenerator
from backend.chatbot.wellness import recommend_wellness
from backend.config import EMOTION_POLARITY, settings
from backend.ml.emotion_classifier import EmotionClassifier
from backend.ml.safety import assess_risk
from backend.ml.sentiment_analyzer import SentimentAnalyzer
from backend.nlp.preprocessor import preprocess_text
from backend.storage.database import WellnessDatabase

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
    # (days_ago, emotion, note)
    (6, "Angry", "Frustrated after a difficult group meeting."),
    (5, "Sad", "Feeling low energy and disconnected today."),
    (4, "Fear", "Worried about upcoming evaluation results."),
    (3, "Neutral", "Finished routine tasks and stayed steady."),
    (1, "Happy", "Slept well and felt optimistic in the morning."),
]


def seed_sample_data(
    db: WellnessDatabase,
    *,
    emotion_classifier: EmotionClassifier | None = None,
    sentiment_analyzer: SentimentAnalyzer | None = None,
    response_generator: ContextAwareResponseGenerator | None = None,
    force: bool = False,
) -> dict[str, Any]:
    """Populate the database with realistic sample wellness conversations, mood logs, and feedback."""
    existing_convs = db.list_conversations()
    existing_logs = db.get_mood_logs()
    if (existing_convs or existing_logs) and not force:
        return {
            "seeded": False,
            "reason": "Database already contains conversations or mood logs.",
            "conversations": len(existing_convs),
            "mood_logs": len(existing_logs),
        }

    if force:
        with db._connect() as conn:  # noqa: SLF001 - intentional reset inside seeder
            conn.executescript(
                """
                DELETE FROM feedback;
                DELETE FROM mood_logs;
                DELETE FROM messages;
                DELETE FROM conversations;
                DELETE FROM continuous_learning_runs;
                """
            )

    clf = emotion_classifier or EmotionClassifier()
    sent = sentiment_analyzer or SentimentAnalyzer()
    gen = response_generator or ContextAwareResponseGenerator()

    profile = db.update_profile(
        display_name="Friend",
        preferred_tone="empathetic",
        wellness_goal="Track emotional patterns, manage stress, and practice mindful breathing daily.",
    )

    now = datetime.now(timezone.utc)
    # 1. Historical manual mood logs across the past week for Mood Trend visualization
    for days_ago, emo, note in _SAMPLE_MANUAL_MOODS:
        pol = EMOTION_POLARITY.get(emo, 0.0)
        sen = "Positive" if pol > 0.1 else ("Negative" if pol < -0.1 else "Neutral")
        entry = db.log_mood(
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

    # 2. Sample multi-turn conversations processed through the full NLP/DL pipeline
    assistant_msgs: list[tuple[str, str, str, str]] = []
    for conv_spec in _SAMPLE_CONVERSATIONS:
        conv = db.create_conversation(title=str(conv_spec["title"]))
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

    # 3. Sample feedback entries powering the Continuous Learning loop
    if len(assistant_msgs) >= 3:
        m0_id, c0_id, u0_txt, e0 = assistant_msgs[0]
        m2_id, c2_id, u2_txt, e2 = assistant_msgs[2]
        m4_id, c4_id, u4_txt, e4 = assistant_msgs[-1]
        db.add_feedback(
            message_id=m0_id,
            conversation_id=c0_id,
            rating=1,
            user_text=u0_txt,
            predicted_emotion=e0,
            comment="Helpful stress relief suggestion.",
        )
        db.add_feedback(
            message_id=m2_id,
            conversation_id=c2_id,
            rating=-1,
            user_text=u2_txt,
            predicted_emotion=e2,
            corrected_emotion="Anxiety",
            comment="Confirming Anxiety label for continuous learning.",
        )
        db.add_feedback(
            message_id=m4_id,
            conversation_id=c4_id,
            rating=1,
            user_text=u4_txt,
            predicted_emotion=e4,
            comment="Encouraging positive reflection.",
        )

    return {
        "seeded": True,
        "conversations": len(db.list_conversations()),
        "mood_logs": len(db.get_mood_logs()),
        "feedback_entries": len(db.list_feedback()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Seed SQLite database with sample wellness records.")
    parser.add_argument("--force", action="store_true", help="Reset and re-seed existing tables.")
    args = parser.parse_args()

    db = WellnessDatabase(db_path=settings.database_path)
    result = seed_sample_data(db, force=args.force)
    print(result)


if __name__ == "__main__":
    main()
