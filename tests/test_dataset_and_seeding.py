"""Tests verifying exported CSV datasets, split integrity, and SQLite database seeding."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pandas as pd
from fastapi.testclient import TestClient

from backend.config import BASE_DIR, EMOTION_LABELS, SENTIMENT_LABELS
from backend.main import create_app
from backend.storage.database import WellnessDatabase
from backend.storage.seed import seed_sample_data


def test_exported_csv_datasets_exist_and_have_no_leakage() -> None:
    ds_dir = BASE_DIR / "data" / "datasets"
    train_df = pd.read_csv(ds_dir / "goemotions_wellness_train.csv")
    val_df = pd.read_csv(ds_dir / "goemotions_wellness_val.csv")
    test_df = pd.read_csv(ds_dir / "goemotions_wellness_test.csv")
    curated_df = pd.read_csv(ds_dir / "curated_wellness_samples.csv")

    assert len(train_df) > 10000
    assert len(val_df) > 3000
    assert len(test_df) > 3000
    assert len(curated_df) == 70

    expected_cols = {"text", "emotion", "sentiment", "emotion_id", "sentiment_id"}
    for df in (train_df, val_df, test_df, curated_df):
        assert expected_cols.issubset(set(df.columns))
        assert df["text"].isna().sum() == 0
        assert (df["text"].astype(str).str.strip() == "").sum() == 0
        assert set(df["emotion"]).issubset(set(EMOTION_LABELS))
        assert set(df["sentiment"]).issubset(set(SENTIMENT_LABELS))

    train_texts = set(train_df["text"])
    val_texts = set(val_df["text"])
    test_texts = set(test_df["text"])
    assert len(train_texts & val_texts) == 0
    assert len(train_texts & test_texts) == 0
    assert len(val_texts & test_texts) == 0


def test_database_seeder_idempotency_and_api_endpoint(tmp_path: Path) -> None:
    db = WellnessDatabase(db_path=tmp_path / "seed_test.db")
    first = seed_sample_data(db)
    assert first["seeded"] is True
    assert first["conversations"] == 3
    assert first["mood_logs"] == 10
    assert first["feedback_entries"] == 3

    second = seed_sample_data(db, force=False)
    assert second["seeded"] is False
    assert len(db.get_mood_logs(user_id="demo")) == 10

    client = TestClient(create_app(db_path=tmp_path / "api_seed.db"))
    res = client.post("/api/seed")
    assert res.status_code == 200
    assert res.json()["seeded"] is True

    overview = client.get("/api/analytics/overview?user_id=demo").json()
    assert overview["summary"]["total_checkins"] == 10
    assert overview["summary"]["risk_alert_count"] >= 1
    assert overview["feedback_summary"]["total"] == 3


def test_populated_project_database_is_valid() -> None:
    db_path = BASE_DIR / "data" / "wellness_chatbot.db"
    assert db_path.exists()
    conn = sqlite3.connect(db_path)
    try:
        user_count = conn.execute("SELECT COUNT(*) FROM users WHERE id = 'demo'").fetchone()[0]
        conv_count = conn.execute("SELECT COUNT(*) FROM conversations").fetchone()[0]
        msg_count = conn.execute("SELECT COUNT(*) FROM messages").fetchone()[0]
        mood_count = conn.execute("SELECT COUNT(*) FROM mood_logs").fetchone()[0]
        journal_count = conn.execute("SELECT COUNT(*) FROM journal_entries").fetchone()[0]
        fb_count = conn.execute("SELECT COUNT(*) FROM feedback").fetchone()[0]
        assert user_count == 1
        assert conv_count >= 3
        assert msg_count >= 10
        assert mood_count >= 10
        assert journal_count >= 2
        assert fb_count >= 3
    finally:
        conn.close()
