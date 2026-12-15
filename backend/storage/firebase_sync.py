"""Optional Firebase Realtime Database sync adapter (enabled when FIREBASE_DB_URL is set)."""

from __future__ import annotations

import logging
from typing import Any

import requests

from backend.config import settings

logger = logging.getLogger(__name__)


def sync_mood_event_to_firebase(payload: dict[str, Any]) -> bool:
    """Mirror a mood/emotion log entry to Firebase Realtime Database if configured."""
    base_url = settings.firebase_db_url.rstrip("/")
    if not base_url:
        return False

    endpoint = f"{base_url}/mood_logs.json"
    params = {"auth": settings.firebase_auth_token} if settings.firebase_auth_token else None
    try:
        resp = requests.post(endpoint, json=payload, params=params, timeout=4)
        return resp.ok
    except Exception as exc:  # pragma: no cover - network optional
        logger.debug("Firebase sync skipped: %s", exc)
        return False
