"""FastAPI application for Solace — Emotional Intelligence & Mental Wellness Companion."""

from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from backend.analytics.insights import build_analytics_overview
from backend.auth.security import (
    create_access_token,
    hash_password,
    verify_access_token,
    verify_password,
)
from backend.chatbot.intent import detect_intent
from backend.chatbot.response_generator import ContextAwareResponseGenerator
from backend.chatbot.wellness import (
    BREATHING_EXERCISES,
    POSITIVE_AFFIRMATIONS,
    STRESS_RELIEF_TIPS,
    recommend_wellness,
)
from backend.config import (
    BASE_DIR,
    CRISIS_HELPLINES,
    EMOTION_COLORS,
    EMOTION_LABELS,
    EMOTION_POLARITY,
    settings,
)
from backend.ml.emotion_classifier import EmotionClassifier
from backend.ml.safety import assess_risk
from backend.ml.sentiment_analyzer import SentimentAnalyzer
from backend.nlp.embeddings import SentenceEmbedder
from backend.nlp.preprocessor import preprocess_text
from backend.nlp.voice import VoiceTranscriber
from backend.storage.database import WellnessDatabase
from backend.storage.firebase_sync import sync_mood_event_to_firebase
from backend.storage.seed import DEMO_USER_ID, ensure_demo_user, seed_sample_data
from ml.retrain_from_feedback import retrain_from_feedback_db

FRONTEND_DIR = BASE_DIR / "frontend"

DAILY_HABIT_CATALOG: list[dict[str, str]] = [
    {"key": "mood_checkin", "label": "Log today's emotional check-in"},
    {"key": "breathing_pause", "label": "Complete a 2-minute guided breathwork pause"},
    {"key": "cbt_journal", "label": "Write or reframe one thought in the CBT Journal"},
    {"key": "screen_break", "label": "Take a 10-minute mindful break away from screens"},
]


class RegisterRequest(BaseModel):
    username: str = Field(..., min_length=3, max_length=32, pattern=r"^[a-zA-Z0-9_.-]+$")
    email: str = Field(..., min_length=5, max_length=120)
    password: str = Field(..., min_length=6, max_length=128)
    display_name: str = Field(default="", max_length=60)
    avatar_color: str = Field(default="#1A3C34", max_length=20)


class LoginRequest(BaseModel):
    identifier: str = Field(..., min_length=2, max_length=120)
    password: str = Field(..., min_length=4, max_length=128)


class ChangePasswordRequest(BaseModel):
    current_password: str = Field(..., min_length=4, max_length=128)
    new_password: str = Field(..., min_length=6, max_length=128)


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=3000)
    conversation_id: str | None = None
    user_id: str = "default"
    input_mode: Literal["text", "voice"] = "text"


class ConversationCreateRequest(BaseModel):
    title: str = Field(default="New Wellness Check-in", max_length=100)
    user_id: str = "default"


class ProfileUpdateRequest(BaseModel):
    display_name: str = Field(..., min_length=1, max_length=60)
    preferred_tone: Literal["empathetic", "actionable", "mindful", "cbt_coach"] = "empathetic"
    wellness_goal: str = Field(default="", max_length=240)
    bio: str = Field(default="", max_length=320)
    theme: Literal["sanctuary", "midnight", "lavender"] = "sanctuary"
    show_nlp_telemetry: bool = True
    avatar_color: str = Field(default="#1A3C34", max_length=20)
    emergency_contact_name: str = Field(default="", max_length=80)
    emergency_contact_phone: str = Field(default="", max_length=40)
    user_id: str = "default"


class MoodCheckinRequest(BaseModel):
    emotion: Literal["Happy", "Sad", "Angry", "Anxiety", "Fear", "Stress", "Neutral"]
    note: str = Field(default="", max_length=500)
    user_id: str = "default"


class FeedbackRequest(BaseModel):
    message_id: str
    conversation_id: str
    rating: Literal[1, -1]
    corrected_emotion: Literal["Happy", "Sad", "Angry", "Anxiety", "Fear", "Stress", "Neutral"] | None = None
    comment: str = Field(default="", max_length=500)


class JournalCreateRequest(BaseModel):
    situation: str = Field(..., min_length=2, max_length=600)
    automatic_thought: str = Field(..., min_length=2, max_length=1000)
    reframed_thought: str = Field(..., min_length=2, max_length=1000)


class JournalSuggestRequest(BaseModel):
    situation: str = Field(default="", max_length=600)
    automatic_thought: str = Field(..., min_length=2, max_length=1000)


class HabitToggleRequest(BaseModel):
    habit_key: Literal["mood_checkin", "breathing_pause", "cbt_journal", "screen_break"]
    completed: bool


class VoiceTranscribeRequest(BaseModel):
    audio_base64: str = Field(..., min_length=16, max_length=16_000_000)


class ChatbotServiceContainer:
    """Dependency container allowing clean testing with isolated databases."""

    def __init__(
        self,
        db_path: Path | None = None,
        feedback_ckpt_path: Path | None = None,
    ) -> None:
        self.db = WellnessDatabase(db_path=db_path)
        self.feedback_ckpt_path = feedback_ckpt_path
        self.emotion_classifier = EmotionClassifier()
        self.sentiment_analyzer = SentimentAnalyzer()
        self.sentence_embedder = SentenceEmbedder()
        self.response_generator = ContextAwareResponseGenerator()
        self.voice_transcriber = VoiceTranscriber()
        _ = self.emotion_classifier.backend_name


def _extract_bearer_token(authorization: str | None) -> str | None:
    if not authorization:
        return None
    parts = authorization.strip().split(" ", 1)
    if len(parts) == 2 and parts[0].lower() == "bearer":
        return parts[1].strip()
    return None


def create_app(
    db_path: Path | None = None,
    feedback_ckpt_path: Path | None = None,
) -> FastAPI:
    """Create and configure the FastAPI application instance."""
    app = FastAPI(
        title="Solace — Deep Learning Emotional Intelligence & Mental Wellness API",
        description="Mental Wellness Support API featuring user authentication, profiles/settings, CBT thought journaling, NLP preprocessing, emotion detection, sentiment analysis, context-aware responses, analytics, and continuous learning.",
        version="2.0.0",
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.middleware("http")
    async def disable_static_cache(request: Request, call_next: Any) -> Response:
        response = await call_next(request)
        if request.url.path == "/" or request.url.path.startswith("/static/"):
            response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
            response.headers["Pragma"] = "no-cache"
        return response

    services = ChatbotServiceContainer(db_path=db_path, feedback_ckpt_path=feedback_ckpt_path)
    app.state.services = services

    def resolve_optional_user(
        authorization: str | None = Header(default=None),
    ) -> str | None:
        token = _extract_bearer_token(authorization)
        if not token:
            return None
        payload = verify_access_token(token)
        if payload is None or not payload.get("sub"):
            raise HTTPException(status_code=401, detail="Invalid or expired session token")
        user = services.db.get_user_by_id(str(payload["sub"]))
        if user is None:
            raise HTTPException(status_code=401, detail="Account no longer exists")
        return str(user["id"])

    def require_user(
        authorization: str | None = Header(default=None),
    ) -> dict[str, Any]:
        uid = resolve_optional_user(authorization)
        if not uid:
            raise HTTPException(status_code=401, detail="Authentication required")
        user = services.db.get_user_by_id(uid)
        if user is None:
            raise HTTPException(status_code=401, detail="User not found")
        return user

    def effective_user_id(auth_user_id: str | None, fallback: str = "default") -> str:
        return auth_user_id if auth_user_id else fallback

    @app.get("/api/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "app_name": "Solace",
            "emotion_backend": services.emotion_classifier.backend_name,
            "voice_transcriber_ready": services.voice_transcriber.is_available,
            "emotions_supported": list(EMOTION_LABELS),
            "firebase_configured": bool(settings.firebase_db_url),
            "gemini_configured": bool(settings.gemini_api_key),
        }

    # ---- Authentication Routes ----
    @app.post("/api/auth/register")
    def register(payload: RegisterRequest) -> dict[str, Any]:
        if "@" not in payload.email or "." not in payload.email.split("@")[-1]:
            raise HTTPException(status_code=422, detail="Please provide a valid email address.")
        pw_hash = hash_password(payload.password)
        try:
            user = services.db.create_user(
                username=payload.username,
                email=payload.email,
                password_hash=pw_hash,
                display_name=payload.display_name or payload.username,
                avatar_color=payload.avatar_color,
            )
        except sqlite3.IntegrityError:
            raise HTTPException(
                status_code=409,
                detail="An account with that username or email already exists.",
            )
        token = create_access_token(user["id"], user["username"])
        profile = services.db.get_profile(user["id"])
        return {"token": token, "user": user, "profile": profile}

    @app.post("/api/auth/login")
    def login(payload: LoginRequest) -> dict[str, Any]:
        record = services.db.get_user_with_hash_by_identifier(payload.identifier)
        if record is None or not verify_password(payload.password, record["password_hash"]):
            raise HTTPException(status_code=401, detail="Invalid username/email or password.")
        user = services.db.get_user_by_id(record["id"])
        token = create_access_token(record["id"], record["username"])
        profile = services.db.get_profile(record["id"])
        return {"token": token, "user": user, "profile": profile}

    @app.post("/api/auth/demo")
    def login_demo() -> dict[str, Any]:
        user = ensure_demo_user(services.db)
        if not services.db.list_conversations(user_id=DEMO_USER_ID):
            seed_sample_data(
                services.db,
                user_id=DEMO_USER_ID,
                emotion_classifier=services.emotion_classifier,
                sentiment_analyzer=services.sentiment_analyzer,
                response_generator=services.response_generator,
                force=False,
            )
        token = create_access_token(user["id"], user["username"])
        profile = services.db.get_profile(user["id"])
        return {"token": token, "user": user, "profile": profile}

    @app.get("/api/auth/me")
    def get_me(current_user: dict[str, Any] = Depends(require_user)) -> dict[str, Any]:
        profile = services.db.get_profile(current_user["id"])
        return {"user": current_user, "profile": profile}

    @app.post("/api/auth/change-password")
    def change_password(
        payload: ChangePasswordRequest,
        current_user: dict[str, Any] = Depends(require_user),
    ) -> dict[str, Any]:
        record = services.db.get_user_with_hash_by_id(current_user["id"])
        if record is None or not verify_password(
            payload.current_password, record["password_hash"]
        ):
            raise HTTPException(status_code=400, detail="Current password is incorrect.")
        services.db.update_user_password(current_user["id"], hash_password(payload.new_password))
        return {"updated": True}

    @app.delete("/api/auth/account")
    def delete_account(current_user: dict[str, Any] = Depends(require_user)) -> dict[str, Any]:
        if current_user["id"] == DEMO_USER_ID:
            raise HTTPException(
                status_code=400,
                detail="The shared Demo Explorer account cannot be deleted.",
            )
        deleted = services.db.delete_user_account(current_user["id"])
        return {"deleted": deleted}

    # ---- Model Info & Plots ----
    @app.get("/api/model/info")
    def model_info() -> dict[str, Any]:
        eval_file = BASE_DIR / "models" / "evaluation_report.json"
        benchmark_data: dict[str, Any] | None = None
        if eval_file.exists():
            import json

            benchmark_data = json.loads(eval_file.read_text(encoding="utf-8"))
        return {
            "active_emotion_backend": services.emotion_classifier.backend_name,
            "emotions": list(EMOTION_LABELS),
            "emotion_colors": EMOTION_COLORS,
            "bilstm_checkpoint_present": settings.local_bilstm_path.exists(),
            "transformer_checkpoint_present": settings.local_transformer_dir.exists(),
            "benchmark_report": benchmark_data,
        }

    @app.get("/api/model/plots/{plot_name}")
    def model_plot(plot_name: str) -> FileResponse:
        allowed = {"confusion_matrix.png", "model_comparison.png"}
        if plot_name not in allowed:
            raise HTTPException(status_code=404, detail="Plot not found")
        plot_path = BASE_DIR / "models" / plot_name
        if not plot_path.exists():
            raise HTTPException(status_code=404, detail="Plot has not been generated yet")
        return FileResponse(plot_path)

    # ---- Profile & Settings ----
    @app.get("/api/profile")
    def get_profile(
        user_id: str = Query(default="default"),
        auth_user_id: str | None = Depends(resolve_optional_user),
    ) -> dict[str, Any]:
        uid = effective_user_id(auth_user_id, user_id)
        return services.db.get_profile(user_id=uid)

    @app.put("/api/profile")
    def update_profile(
        payload: ProfileUpdateRequest,
        auth_user_id: str | None = Depends(resolve_optional_user),
    ) -> dict[str, Any]:
        uid = effective_user_id(auth_user_id, payload.user_id)
        return services.db.update_profile(
            display_name=payload.display_name,
            preferred_tone=payload.preferred_tone,
            wellness_goal=payload.wellness_goal,
            user_id=uid,
            bio=payload.bio,
            theme=payload.theme,
            show_nlp_telemetry=payload.show_nlp_telemetry,
            avatar_color=payload.avatar_color,
            emergency_contact_name=payload.emergency_contact_name,
            emergency_contact_phone=payload.emergency_contact_phone,
        )

    # ---- Conversations & Chat ----
    @app.get("/api/conversations")
    def list_conversations(
        user_id: str = Query(default="default"),
        auth_user_id: str | None = Depends(resolve_optional_user),
    ) -> dict[str, Any]:
        uid = effective_user_id(auth_user_id, user_id)
        return {"conversations": services.db.list_conversations(user_id=uid)}

    @app.post("/api/conversations")
    def create_conversation(
        payload: ConversationCreateRequest,
        auth_user_id: str | None = Depends(resolve_optional_user),
    ) -> dict[str, Any]:
        uid = effective_user_id(auth_user_id, payload.user_id)
        return services.db.create_conversation(title=payload.title, user_id=uid)

    @app.get("/api/conversations/{conversation_id}")
    def get_conversation_detail(
        conversation_id: str,
        auth_user_id: str | None = Depends(resolve_optional_user),
    ) -> dict[str, Any]:
        conv = services.db.get_conversation(conversation_id)
        if conv is None or (auth_user_id and conv["user_id"] != auth_user_id):
            raise HTTPException(status_code=404, detail="Conversation not found")
        messages = services.db.get_messages(conversation_id)
        return {"conversation": conv, "messages": messages}

    @app.delete("/api/conversations/{conversation_id}")
    def delete_conversation(
        conversation_id: str,
        auth_user_id: str | None = Depends(resolve_optional_user),
    ) -> dict[str, Any]:
        conv = services.db.get_conversation(conversation_id)
        if conv is None or (auth_user_id and conv["user_id"] != auth_user_id):
            raise HTTPException(status_code=404, detail="Conversation not found")
        services.db.delete_conversation(conversation_id)
        return {"deleted": True, "conversation_id": conversation_id}

    @app.post("/api/chat")
    def chat(
        payload: ChatRequest,
        auth_user_id: str | None = Depends(resolve_optional_user),
    ) -> dict[str, Any]:
        uid = effective_user_id(auth_user_id, payload.user_id)
        conv_id = payload.conversation_id
        if conv_id:
            conv = services.db.get_conversation(conv_id)
            if conv is None or (auth_user_id and conv["user_id"] != uid):
                raise HTTPException(status_code=404, detail="Conversation not found")
        else:
            conv = services.db.create_conversation(user_id=uid)
            conv_id = conv["id"]

        history = services.db.get_messages(conv_id)
        profile = services.db.get_profile(user_id=uid)

        prep = preprocess_text(payload.message)
        if not prep.cleaned_text:
            raise HTTPException(status_code=422, detail="Message must contain analyzable text.")

        prev_user_text = next(
            (str(m["text"]) for m in reversed(history) if m.get("role") == "user" and m.get("text")),
            None,
        )
        embedding_res = services.sentence_embedder.embed(
            payload.message,
            preprocessed=prep,
            neural_bundle=services.emotion_classifier.active_neural_bundle,
            backend_label=services.emotion_classifier.backend_name,
            previous_text=prev_user_text,
        )

        emotion_pred = services.emotion_classifier.predict(payload.message, preprocessed=prep)
        sentiment_pred = services.sentiment_analyzer.analyze(
            payload.message, emotion_pred=emotion_pred, preprocessed=prep
        )
        risk = assess_risk(prep.cleaned_text, payload.message)
        intent = detect_intent(prep.cleaned_text, emotion_pred.emotion, risk.level)
        wellness = recommend_wellness(
            emotion=emotion_pred.emotion,
            intent=intent,
            risk_level=risk.level,
            turn_index=len(history) // 2,
        )
        generated = services.response_generator.generate(
            user_message=payload.message,
            emotion_pred=emotion_pred,
            sentiment_pred=sentiment_pred,
            intent=intent,
            risk=risk,
            wellness=wellness,
            history=history,
            profile=profile,
        )

        user_msg = services.db.add_message(
            conv_id,
            "user",
            payload.message,
            cleaned_text=prep.cleaned_text,
            emotion=emotion_pred.emotion,
            emotion_confidence=emotion_pred.confidence,
            emotion_scores=emotion_pred.scores,
            sentiment=sentiment_pred.sentiment,
            sentiment_score=sentiment_pred.confidence,
            polarity_score=sentiment_pred.polarity_score,
            intent=intent,
            risk_level=risk.level,
            model_used=emotion_pred.model_used,
            update_title_if_first=True,
        )

        bot_msg = services.db.add_message(
            conv_id,
            "assistant",
            generated.reply_text,
            emotion=emotion_pred.emotion,
            emotion_confidence=emotion_pred.confidence,
            emotion_scores=emotion_pred.scores,
            sentiment=sentiment_pred.sentiment,
            sentiment_score=sentiment_pred.confidence,
            polarity_score=sentiment_pred.polarity_score,
            intent=intent,
            risk_level=risk.level,
            wellness=wellness.to_dict(),
            model_used=f"{emotion_pred.model_used} + {generated.generator_mode}",
        )

        mood_entry = services.db.log_mood(
            user_id=uid,
            conversation_id=conv_id,
            emotion=emotion_pred.emotion,
            emotion_confidence=emotion_pred.confidence,
            sentiment=sentiment_pred.sentiment,
            polarity_score=sentiment_pred.polarity_score,
            risk_level=risk.level,
            source=f"chat_{payload.input_mode}",
            note=payload.message[:140],
        )
        sync_mood_event_to_firebase(mood_entry)

        updated_conv = services.db.get_conversation(conv_id)
        return {
            "conversation": updated_conv,
            "user_message": user_msg,
            "assistant_message": bot_msg,
            "nlp": prep.to_dict(),
            "embedding": embedding_res.to_summary(),
            "emotion": emotion_pred.to_dict(),
            "sentiment": sentiment_pred.to_dict(),
            "intent": intent,
            "risk": risk.to_dict(),
            "wellness": wellness.to_dict(),
            "generator_mode": generated.generator_mode,
        }

    # ---- Mood Check-Ins ----
    @app.post("/api/mood")
    def manual_mood_checkin(
        payload: MoodCheckinRequest,
        auth_user_id: str | None = Depends(resolve_optional_user),
    ) -> dict[str, Any]:
        uid = effective_user_id(auth_user_id, payload.user_id)
        polarity = EMOTION_POLARITY.get(payload.emotion, 0.0)
        sentiment = "Positive" if polarity > 0.1 else ("Negative" if polarity < -0.1 else "Neutral")
        entry = services.db.log_mood(
            user_id=uid,
            emotion=payload.emotion,
            emotion_confidence=1.0,
            sentiment=sentiment,
            polarity_score=polarity,
            risk_level="none",
            source="manual_checkin",
            note=payload.note.strip() or f"Manual check-in: {payload.emotion}",
        )
        sync_mood_event_to_firebase(entry)
        return {"logged": True, "mood_log": entry}

    # ---- Guided CBT Journal ----
    @app.get("/api/journal")
    def list_journal(
        user_id: str = Query(default="default"),
        auth_user_id: str | None = Depends(resolve_optional_user),
    ) -> dict[str, Any]:
        uid = effective_user_id(auth_user_id, user_id)
        return {"entries": services.db.list_journal_entries(user_id=uid)}

    @app.post("/api/journal/suggest-reframe")
    def suggest_journal_reframe(payload: JournalSuggestRequest) -> dict[str, Any]:
        prep = preprocess_text(payload.automatic_thought)
        emo = services.emotion_classifier.predict(payload.automatic_thought, preprocessed=prep)
        sen = services.sentiment_analyzer.analyze(
            payload.automatic_thought, emotion_pred=emo, preprocessed=prep
        )
        suggestion = services.response_generator.suggest_cbt_reframe(
            situation=payload.situation,
            automatic_thought=payload.automatic_thought,
            emotion=emo.emotion,
        )
        return {
            "emotion": emo.emotion,
            "sentiment": sen.sentiment,
            "suggested_reframe": suggestion,
        }

    @app.post("/api/journal")
    def create_journal_entry(
        payload: JournalCreateRequest,
        auth_user_id: str | None = Depends(resolve_optional_user),
    ) -> dict[str, Any]:
        uid = effective_user_id(auth_user_id, "default")
        prep = preprocess_text(payload.automatic_thought)
        emo = services.emotion_classifier.predict(payload.automatic_thought, preprocessed=prep)
        sen = services.sentiment_analyzer.analyze(
            payload.automatic_thought, emotion_pred=emo, preprocessed=prep
        )
        entry = services.db.add_journal_entry(
            user_id=uid,
            situation=payload.situation,
            automatic_thought=payload.automatic_thought,
            reframed_thought=payload.reframed_thought,
            emotion=emo.emotion,
            sentiment=sen.sentiment,
            polarity_score=sen.polarity_score,
        )
        return {"saved": True, "entry": entry}

    @app.delete("/api/journal/{entry_id}")
    def delete_journal(
        entry_id: str,
        auth_user_id: str | None = Depends(resolve_optional_user),
    ) -> dict[str, Any]:
        uid = effective_user_id(auth_user_id, "default")
        deleted = services.db.delete_journal_entry(entry_id, user_id=uid)
        if not deleted:
            raise HTTPException(status_code=404, detail="Journal entry not found")
        return {"deleted": True}

    # ---- Daily Wellness Rituals / Habits ----
    @app.get("/api/habits")
    def get_today_habits(
        user_id: str = Query(default="default"),
        auth_user_id: str | None = Depends(resolve_optional_user),
    ) -> dict[str, Any]:
        uid = effective_user_id(auth_user_id, user_id)
        today_str = datetime.now(timezone.utc).date().isoformat()
        state_map = services.db.get_habits_for_date(uid, today_str)
        items = [
            {**item, "completed": bool(state_map.get(item["key"], False))}
            for item in DAILY_HABIT_CATALOG
        ]
        return {"date": today_str, "habits": items}

    @app.post("/api/habits")
    def toggle_habit(
        payload: HabitToggleRequest,
        auth_user_id: str | None = Depends(resolve_optional_user),
    ) -> dict[str, Any]:
        uid = effective_user_id(auth_user_id, "default")
        today_str = datetime.now(timezone.utc).date().isoformat()
        state_map = services.db.set_habit(uid, today_str, payload.habit_key, payload.completed)
        items = [
            {**item, "completed": bool(state_map.get(item["key"], False))}
            for item in DAILY_HABIT_CATALOG
        ]
        return {"date": today_str, "habits": items}

    # ---- Feedback & Continuous Learning ----
    @app.post("/api/feedback")
    def submit_feedback(
        payload: FeedbackRequest,
        auth_user_id: str | None = Depends(resolve_optional_user),
    ) -> dict[str, Any]:
        uid = effective_user_id(auth_user_id, "default")
        bot_msg = services.db.get_message(payload.message_id)
        if bot_msg is None:
            raise HTTPException(status_code=404, detail="Message not found")
        conv_msgs = services.db.get_messages(payload.conversation_id)
        preceding_user_text = ""
        for idx, msg in enumerate(conv_msgs):
            if msg["id"] == payload.message_id and idx > 0:
                for prev in reversed(conv_msgs[:idx]):
                    if prev["role"] == "user":
                        preceding_user_text = prev["text"]
                        break
                break
        record = services.db.add_feedback(
            user_id=uid,
            message_id=payload.message_id,
            conversation_id=payload.conversation_id,
            rating=payload.rating,
            user_text=preceding_user_text,
            predicted_emotion=bot_msg.get("emotion"),
            corrected_emotion=payload.corrected_emotion,
            comment=payload.comment.strip() or None,
        )
        return {"saved": True, "feedback": record}

    @app.get("/api/feedback/export")
    def export_feedback(
        auth_user_id: str | None = Depends(resolve_optional_user),
    ) -> JSONResponse:
        rows = services.db.list_feedback(limit=1000, user_id=auth_user_id)
        training_pairs = [
            {
                "text": row["user_text"],
                "predicted_emotion": row["predicted_emotion"],
                "target_emotion": row["corrected_emotion"] or row["predicted_emotion"],
                "rating": row["rating"],
                "created_at": row["created_at"],
            }
            for row in rows
            if row.get("user_text")
        ]
        return JSONResponse(content={"count": len(training_pairs), "samples": training_pairs})

    @app.post("/api/feedback/retrain")
    def trigger_continuous_learning() -> dict[str, Any]:
        result = retrain_from_feedback_db(
            db=services.db, ckpt_path=services.feedback_ckpt_path
        )
        if result.get("updated") and services.feedback_ckpt_path is None:
            result["active_backend"] = services.emotion_classifier.reload()
        return result

    # ---- Analytics, Data Export & Seeding ----
    @app.get("/api/analytics/overview")
    def analytics_overview(
        user_id: str = Query(default="default"),
        auth_user_id: str | None = Depends(resolve_optional_user),
    ) -> dict[str, Any]:
        uid = effective_user_id(auth_user_id, user_id)
        return build_analytics_overview(services.db, user_id=uid)

    @app.get("/api/export/my-data")
    def export_my_data(current_user: dict[str, Any] = Depends(require_user)) -> JSONResponse:
        return JSONResponse(content=services.db.export_user_data(current_user["id"]))

    @app.post("/api/seed")
    def seed_database(
        force: bool = Query(default=False),
        auth_user_id: str | None = Depends(resolve_optional_user),
    ) -> dict[str, Any]:
        uid = effective_user_id(auth_user_id, DEMO_USER_ID)
        return seed_sample_data(
            services.db,
            user_id=uid,
            emotion_classifier=services.emotion_classifier,
            sentiment_analyzer=services.sentiment_analyzer,
            response_generator=services.response_generator,
            force=force,
        )

    @app.get("/api/wellness/exercises")
    def wellness_catalog() -> dict[str, Any]:
        return {
            "breathing_exercises": BREATHING_EXERCISES,
            "stress_relief_tips": STRESS_RELIEF_TIPS,
            "affirmations": POSITIVE_AFFIRMATIONS,
            "helplines": CRISIS_HELPLINES,
        }

    @app.post("/api/voice/transcribe")
    def transcribe_voice(payload: VoiceTranscribeRequest) -> dict[str, Any]:
        try:
            result = services.voice_transcriber.transcribe_base64_wav(payload.audio_base64)
            return result.to_dict()
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc))
        except RuntimeError as exc:
            raise HTTPException(status_code=503, detail=str(exc))

    if FRONTEND_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")

        @app.get("/")
        def serve_index() -> FileResponse:
            return FileResponse(FRONTEND_DIR / "index.html")

    return app


app = create_app()

if __name__ == "__main__":
    import uvicorn

    uvicorn.run("backend.main:app", host=settings.app_host, port=settings.app_port, reload=True)
