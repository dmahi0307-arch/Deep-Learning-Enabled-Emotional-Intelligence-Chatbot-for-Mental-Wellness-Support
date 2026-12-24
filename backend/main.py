"""FastAPI application for the Deep Learning-Enabled Emotional Intelligence Chatbot."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from backend.analytics.insights import build_analytics_overview
from backend.chatbot.intent import detect_intent
from backend.chatbot.response_generator import ContextAwareResponseGenerator
from backend.chatbot.wellness import (
    BREATHING_EXERCISES,
    POSITIVE_AFFIRMATIONS,
    STRESS_RELIEF_TIPS,
    recommend_wellness,
)
from backend.config import BASE_DIR, CRISIS_HELPLINES, EMOTION_COLORS, EMOTION_LABELS, EMOTION_POLARITY, settings
from backend.ml.emotion_classifier import EmotionClassifier
from backend.ml.safety import assess_risk
from backend.ml.sentiment_analyzer import SentimentAnalyzer
from backend.nlp.embeddings import SentenceEmbedder
from backend.nlp.preprocessor import preprocess_text
from backend.storage.database import WellnessDatabase
from backend.storage.firebase_sync import sync_mood_event_to_firebase
from backend.storage.seed import seed_sample_data
from ml.retrain_from_feedback import retrain_from_feedback_db

FRONTEND_DIR = BASE_DIR / "frontend"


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
    preferred_tone: Literal["empathetic", "actionable", "mindful"] = "empathetic"
    wellness_goal: str = Field(default="", max_length=240)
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
        # Warm up active model checkpoint at startup so first API request is instant
        _ = self.emotion_classifier.backend_name


def create_app(
    db_path: Path | None = None,
    feedback_ckpt_path: Path | None = None,
) -> FastAPI:
    """Create and configure the FastAPI application instance."""
    app = FastAPI(
        title="Deep Learning-Enabled Emotional Intelligence Chatbot",
        description="Mental Wellness Support API featuring NLP preprocessing, emotion detection, sentiment analysis, context-aware responses, analytics, and feedback loop.",
        version="1.0.0",
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    services = ChatbotServiceContainer(db_path=db_path, feedback_ckpt_path=feedback_ckpt_path)
    app.state.services = services

    @app.get("/api/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "emotion_backend": services.emotion_classifier.backend_name,
            "emotions_supported": list(EMOTION_LABELS),
            "firebase_configured": bool(settings.firebase_db_url),
            "gemini_configured": bool(settings.gemini_api_key),
        }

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

    @app.get("/api/profile")
    def get_profile(user_id: str = Query(default="default")) -> dict[str, Any]:
        return services.db.get_profile(user_id=user_id)

    @app.put("/api/profile")
    def update_profile(payload: ProfileUpdateRequest) -> dict[str, Any]:
        return services.db.update_profile(
            display_name=payload.display_name,
            preferred_tone=payload.preferred_tone,
            wellness_goal=payload.wellness_goal,
            user_id=payload.user_id,
        )

    @app.get("/api/conversations")
    def list_conversations(user_id: str = Query(default="default")) -> dict[str, Any]:
        return {"conversations": services.db.list_conversations(user_id=user_id)}

    @app.post("/api/conversations")
    def create_conversation(payload: ConversationCreateRequest) -> dict[str, Any]:
        return services.db.create_conversation(title=payload.title, user_id=payload.user_id)

    @app.get("/api/conversations/{conversation_id}")
    def get_conversation_detail(conversation_id: str) -> dict[str, Any]:
        conv = services.db.get_conversation(conversation_id)
        if conv is None:
            raise HTTPException(status_code=404, detail="Conversation not found")
        messages = services.db.get_messages(conversation_id)
        return {"conversation": conv, "messages": messages}

    @app.delete("/api/conversations/{conversation_id}")
    def delete_conversation(conversation_id: str) -> dict[str, Any]:
        deleted = services.db.delete_conversation(conversation_id)
        if not deleted:
            raise HTTPException(status_code=404, detail="Conversation not found")
        return {"deleted": True, "conversation_id": conversation_id}

    @app.post("/api/chat")
    def chat(payload: ChatRequest) -> dict[str, Any]:
        conv_id = payload.conversation_id
        if conv_id:
            conv = services.db.get_conversation(conv_id)
            if conv is None:
                raise HTTPException(status_code=404, detail="Conversation not found")
        else:
            conv = services.db.create_conversation(user_id=payload.user_id)
            conv_id = conv["id"]

        history = services.db.get_messages(conv_id)
        profile = services.db.get_profile(user_id=payload.user_id)

        # Layer 2: NLP Processing & Sentence Embedding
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

        # Layer 3: Emotion Detection + Sentiment Analysis + Risk Screening
        emotion_pred = services.emotion_classifier.predict(payload.message, preprocessed=prep)
        sentiment_pred = services.sentiment_analyzer.analyze(
            payload.message, emotion_pred=emotion_pred, preprocessed=prep
        )
        risk = assess_risk(prep.cleaned_text, payload.message)

        # Layer 4: Intent Recognition, Wellness Support & Context-Aware Response Generation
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

        # Layer 5: Persist User Turn, Assistant Turn & Mood Log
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
            user_id=payload.user_id,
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

    @app.post("/api/mood")
    def manual_mood_checkin(payload: MoodCheckinRequest) -> dict[str, Any]:
        polarity = EMOTION_POLARITY.get(payload.emotion, 0.0)
        sentiment = "Positive" if polarity > 0.1 else ("Negative" if polarity < -0.1 else "Neutral")
        entry = services.db.log_mood(
            user_id=payload.user_id,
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

    @app.post("/api/feedback")
    def submit_feedback(payload: FeedbackRequest) -> dict[str, Any]:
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
    def export_feedback() -> JSONResponse:
        rows = services.db.list_feedback(limit=1000)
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

    @app.get("/api/analytics/overview")
    def analytics_overview(user_id: str = Query(default="default")) -> dict[str, Any]:
        return build_analytics_overview(services.db, user_id=user_id)

    @app.post("/api/seed")
    def seed_database(force: bool = Query(default=False)) -> dict[str, Any]:
        return seed_sample_data(
            services.db,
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
