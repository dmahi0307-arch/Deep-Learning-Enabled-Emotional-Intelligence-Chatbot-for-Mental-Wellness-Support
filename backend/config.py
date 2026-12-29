"""Central configuration for the Emotional Intelligence Mental Wellness Chatbot."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover - optional during bare bootstrap
    load_dotenv = None

BASE_DIR = Path(__file__).resolve().parent.parent
if load_dotenv is not None:
    load_dotenv(BASE_DIR / ".env")

EMOTION_LABELS: tuple[str, ...] = (
    "Happy",
    "Sad",
    "Angry",
    "Anxiety",
    "Fear",
    "Stress",
    "Neutral",
)

SENTIMENT_LABELS: tuple[str, ...] = ("Positive", "Neutral", "Negative")

EMOTION_POLARITY: dict[str, float] = {
    "Happy": 1.0,
    "Neutral": 0.0,
    "Stress": -0.55,
    "Anxiety": -0.65,
    "Sad": -0.75,
    "Fear": -0.80,
    "Angry": -0.85,
}

EMOTION_COLORS: dict[str, str] = {
    "Happy": "#16a34a",
    "Sad": "#2563eb",
    "Angry": "#dc2626",
    "Anxiety": "#d97706",
    "Fear": "#7c3aed",
    "Stress": "#ea580c",
    "Neutral": "#64748b",
}

CRISIS_HELPLINES: list[dict[str, str]] = [
    {
        "region": "India (Tele-MANAS 24/7)",
        "contact": "14416 or 1800-891-4416",
        "description": "Free 24/7 national mental health helpline (Ministry of Health & Family Welfare).",
    },
    {
        "region": "India (KIRAN Mental Health)",
        "contact": "1800-599-0019",
        "description": "24/7 toll-free crisis support and counselling.",
    },
    {
        "region": "United States & Canada",
        "contact": "Call or Text 988",
        "description": "Suicide & Crisis Lifeline (free, confidential, 24/7).",
    },
    {
        "region": "Crisis Text Line (US/UK/CA)",
        "contact": "Text HOME to 741741 (US/CA) or 85258 (UK)",
        "description": "24/7 confidential text support with trained crisis counselors.",
    },
    {
        "region": "International",
        "contact": "https://findahelpline.com",
        "description": "Verified free confidential crisis helplines worldwide.",
    },
]


@dataclass(frozen=True)
class Settings:
    """Application runtime settings."""

    app_host: str = os.getenv("APP_HOST", "127.0.0.1")
    app_port: int = int(os.getenv("APP_PORT", "8000"))
    database_path: Path = BASE_DIR / os.getenv("DATABASE_PATH", "data/wellness_chatbot.db")
    model_backend: str = os.getenv("MODEL_BACKEND", "auto").lower()
    enable_hf_download: bool = os.getenv("ENABLE_HF_DOWNLOAD", "false").lower() == "true"
    hf_emotion_model: str = os.getenv(
        "HF_EMOTION_MODEL", "j-hartmann/emotion-english-distilroberta-base"
    )
    hf_sentiment_model: str = os.getenv(
        "HF_SENTIMENT_MODEL", "cardiffnlp/twitter-roberta-base-sentiment-latest"
    )
    local_transformer_dir: Path = BASE_DIR / os.getenv(
        "LOCAL_TRANSFORMER_DIR", "models/emotion_transformer"
    )
    local_transformer_encoder_path: Path = BASE_DIR / os.getenv(
        "LOCAL_TRANSFORMER_ENCODER_PATH", "models/checkpoints/transformer_encoder_emotion.pt"
    )
    local_bilstm_path: Path = BASE_DIR / os.getenv(
        "LOCAL_BILSTM_PATH", "models/checkpoints/bilstm_emotion.pt"
    )
    local_whisper_dir: Path = BASE_DIR / os.getenv(
        "LOCAL_WHISPER_DIR", "models/whisper_tiny_en"
    )
    hf_whisper_model: str = os.getenv("HF_WHISPER_MODEL", "openai/whisper-tiny.en")
    enable_hf_decoder: bool = os.getenv("ENABLE_HF_DECODER", "false").lower() == "true"
    hf_decoder_model: str = os.getenv("HF_DECODER_MODEL", "google/flan-t5-small")
    firebase_db_url: str = os.getenv("FIREBASE_DB_URL", "").strip()
    firebase_auth_token: str = os.getenv("FIREBASE_AUTH_TOKEN", "").strip()
    gemini_api_key: str = os.getenv("GEMINI_API_KEY", "").strip()
    openai_api_key: str = os.getenv("OPENAI_API_KEY", "").strip()


settings = Settings()
