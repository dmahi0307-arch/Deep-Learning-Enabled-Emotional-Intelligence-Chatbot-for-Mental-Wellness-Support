"""Layer 5: SQLite Persistence for User Profiles, Conversation History, Mood Logs, and Feedback."""

from __future__ import annotations

import json
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

from backend.config import settings


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class WellnessDatabase:
    """Thread-safe SQLite data access layer for conversations, profiles, mood logs, and feedback."""

    def __init__(self, db_path: Path | None = None) -> None:
        self.db_path = Path(db_path or settings.database_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.init_db()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.db_path, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    def init_db(self) -> None:
        """Create schema tables if they do not yet exist."""
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS users (
                    id TEXT PRIMARY KEY,
                    username TEXT NOT NULL UNIQUE,
                    email TEXT NOT NULL UNIQUE,
                    password_hash TEXT NOT NULL,
                    display_name TEXT NOT NULL,
                    avatar_color TEXT NOT NULL DEFAULT '#1A3C34',
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS user_profiles (
                    user_id TEXT PRIMARY KEY,
                    display_name TEXT NOT NULL DEFAULT 'Friend',
                    bio TEXT NOT NULL DEFAULT '',
                    preferred_tone TEXT NOT NULL DEFAULT 'empathetic',
                    wellness_goal TEXT NOT NULL DEFAULT 'Build daily emotional awareness and calm stress',
                    theme TEXT NOT NULL DEFAULT 'sanctuary',
                    show_nlp_telemetry INTEGER NOT NULL DEFAULT 1,
                    avatar_color TEXT NOT NULL DEFAULT '#1A3C34',
                    emergency_contact_name TEXT NOT NULL DEFAULT '',
                    emergency_contact_phone TEXT NOT NULL DEFAULT '',
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS conversations (
                    id TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL DEFAULT 'default',
                    title TEXT NOT NULL,
                    last_emotion TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS messages (
                    id TEXT PRIMARY KEY,
                    conversation_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    text TEXT NOT NULL,
                    cleaned_text TEXT,
                    emotion TEXT,
                    emotion_confidence REAL,
                    emotion_scores_json TEXT,
                    sentiment TEXT,
                    sentiment_score REAL,
                    polarity_score REAL,
                    intent TEXT,
                    risk_level TEXT,
                    wellness_json TEXT,
                    model_used TEXT,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (conversation_id) REFERENCES conversations(id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS mood_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id TEXT NOT NULL DEFAULT 'default',
                    conversation_id TEXT,
                    emotion TEXT NOT NULL,
                    emotion_confidence REAL NOT NULL,
                    sentiment TEXT NOT NULL,
                    polarity_score REAL NOT NULL,
                    risk_level TEXT NOT NULL DEFAULT 'none',
                    source TEXT NOT NULL DEFAULT 'chat',
                    note TEXT,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS feedback (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id TEXT NOT NULL DEFAULT 'default',
                    message_id TEXT NOT NULL,
                    conversation_id TEXT NOT NULL,
                    rating INTEGER NOT NULL,
                    user_text TEXT,
                    predicted_emotion TEXT,
                    corrected_emotion TEXT,
                    comment TEXT,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS journal_entries (
                    id TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL,
                    situation TEXT NOT NULL,
                    automatic_thought TEXT NOT NULL,
                    reframed_thought TEXT NOT NULL,
                    emotion TEXT NOT NULL,
                    sentiment TEXT NOT NULL,
                    polarity_score REAL NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS daily_habits (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id TEXT NOT NULL,
                    habit_date TEXT NOT NULL,
                    habit_key TEXT NOT NULL,
                    completed INTEGER NOT NULL DEFAULT 1,
                    updated_at TEXT NOT NULL,
                    UNIQUE(user_id, habit_date, habit_key)
                );

                CREATE TABLE IF NOT EXISTS continuous_learning_runs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    samples_used INTEGER NOT NULL,
                    initial_loss REAL NOT NULL,
                    final_loss REAL NOT NULL,
                    model_backend TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                """
            )
            self._ensure_migrations(conn)
            existing = conn.execute(
                "SELECT user_id FROM user_profiles WHERE user_id = ?", ("default",)
            ).fetchone()
            if existing is None:
                conn.execute(
                    """
                    INSERT INTO user_profiles (user_id, display_name, preferred_tone, wellness_goal, updated_at)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (
                        "default",
                        "Friend",
                        "empathetic",
                        "Build daily emotional awareness and calm stress",
                        _utc_now(),
                    ),
                )

    def _ensure_migrations(self, conn: sqlite3.Connection) -> None:
        """Safely add new columns to pre-existing SQLite databases."""
        profile_cols = {
            row["name"] for row in conn.execute("PRAGMA table_info(user_profiles)").fetchall()
        }
        migrations = [
            ("bio", "ALTER TABLE user_profiles ADD COLUMN bio TEXT NOT NULL DEFAULT ''"),
            ("theme", "ALTER TABLE user_profiles ADD COLUMN theme TEXT NOT NULL DEFAULT 'sanctuary'"),
            ("show_nlp_telemetry", "ALTER TABLE user_profiles ADD COLUMN show_nlp_telemetry INTEGER NOT NULL DEFAULT 1"),
            ("avatar_color", "ALTER TABLE user_profiles ADD COLUMN avatar_color TEXT NOT NULL DEFAULT '#1A3C34'"),
            ("emergency_contact_name", "ALTER TABLE user_profiles ADD COLUMN emergency_contact_name TEXT NOT NULL DEFAULT ''"),
            ("emergency_contact_phone", "ALTER TABLE user_profiles ADD COLUMN emergency_contact_phone TEXT NOT NULL DEFAULT ''"),
        ]
        for col, ddl in migrations:
            if col not in profile_cols:
                conn.execute(ddl)

        fb_cols = {row["name"] for row in conn.execute("PRAGMA table_info(feedback)").fetchall()}
        if "user_id" not in fb_cols:
            conn.execute("ALTER TABLE feedback ADD COLUMN user_id TEXT NOT NULL DEFAULT 'default'")

    # ---- User Accounts ----
    def create_user(
        self,
        *,
        username: str,
        email: str,
        password_hash: str,
        display_name: str,
        avatar_color: str = "#1A3C34",
        user_id: str | None = None,
    ) -> dict[str, Any]:
        uid = user_id or str(uuid.uuid4())
        now = _utc_now()
        clean_username = username.strip().lower()
        clean_email = email.strip().lower()
        clean_name = display_name.strip() or clean_username
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO users (id, username, email, password_hash, display_name, avatar_color, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (uid, clean_username, clean_email, password_hash, clean_name, avatar_color, now),
            )
            conn.execute(
                """
                INSERT OR IGNORE INTO user_profiles (
                    user_id, display_name, preferred_tone, wellness_goal, avatar_color, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    uid,
                    clean_name,
                    "empathetic",
                    "Build daily emotional awareness and calm stress",
                    avatar_color,
                    now,
                ),
            )
        return self.get_user_by_id(uid)  # type: ignore[return-value]

    def get_user_by_id(self, user_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT id, username, email, display_name, avatar_color, created_at FROM users WHERE id = ?",
                (user_id,),
            ).fetchone()
            return dict(row) if row else None

    def get_user_with_hash_by_identifier(self, identifier: str) -> dict[str, Any] | None:
        key = identifier.strip().lower()
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM users WHERE lower(email) = ? OR lower(username) = ?",
                (key, key),
            ).fetchone()
            return dict(row) if row else None

    def get_user_with_hash_by_id(self, user_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM users WHERE id = ?", (user_id,)).fetchone()
            return dict(row) if row else None

    def update_user_password(self, user_id: str, password_hash: str) -> bool:
        with self._connect() as conn:
            cur = conn.execute(
                "UPDATE users SET password_hash = ? WHERE id = ?", (password_hash, user_id)
            )
            return cur.rowcount > 0

    def delete_user_account(self, user_id: str) -> bool:
        with self._connect() as conn:
            conn.execute("DELETE FROM feedback WHERE user_id = ?", (user_id,))
            conn.execute("DELETE FROM daily_habits WHERE user_id = ?", (user_id,))
            conn.execute("DELETE FROM journal_entries WHERE user_id = ?", (user_id,))
            conn.execute("DELETE FROM mood_logs WHERE user_id = ?", (user_id,))
            conn.execute("DELETE FROM conversations WHERE user_id = ?", (user_id,))
            conn.execute("DELETE FROM user_profiles WHERE user_id = ?", (user_id,))
            cur = conn.execute("DELETE FROM users WHERE id = ?", (user_id,))
            return cur.rowcount > 0

    # ---- User Profile & Settings ----
    def get_profile(self, user_id: str = "default") -> dict[str, Any]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM user_profiles WHERE user_id = ?", (user_id,)
            ).fetchone()
            if row:
                data = dict(row)
                data["show_nlp_telemetry"] = bool(data.get("show_nlp_telemetry", 1))
                return data
            return {
                "user_id": user_id,
                "display_name": "Friend",
                "bio": "",
                "preferred_tone": "empathetic",
                "wellness_goal": "Build daily emotional awareness and calm stress",
                "theme": "sanctuary",
                "show_nlp_telemetry": True,
                "avatar_color": "#1A3C34",
                "emergency_contact_name": "",
                "emergency_contact_phone": "",
                "updated_at": _utc_now(),
            }

    def update_profile(
        self,
        display_name: str,
        preferred_tone: str,
        wellness_goal: str,
        user_id: str = "default",
        *,
        bio: str = "",
        theme: str = "sanctuary",
        show_nlp_telemetry: bool = True,
        avatar_color: str = "#1A3C34",
        emergency_contact_name: str = "",
        emergency_contact_phone: str = "",
    ) -> dict[str, Any]:
        now = _utc_now()
        clean_name = display_name.strip() or "Friend"
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO user_profiles (
                    user_id, display_name, bio, preferred_tone, wellness_goal,
                    theme, show_nlp_telemetry, avatar_color,
                    emergency_contact_name, emergency_contact_phone, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(user_id) DO UPDATE SET
                    display_name = excluded.display_name,
                    bio = excluded.bio,
                    preferred_tone = excluded.preferred_tone,
                    wellness_goal = excluded.wellness_goal,
                    theme = excluded.theme,
                    show_nlp_telemetry = excluded.show_nlp_telemetry,
                    avatar_color = excluded.avatar_color,
                    emergency_contact_name = excluded.emergency_contact_name,
                    emergency_contact_phone = excluded.emergency_contact_phone,
                    updated_at = excluded.updated_at
                """,
                (
                    user_id,
                    clean_name,
                    bio.strip(),
                    preferred_tone,
                    wellness_goal.strip(),
                    theme,
                    1 if show_nlp_telemetry else 0,
                    avatar_color,
                    emergency_contact_name.strip(),
                    emergency_contact_phone.strip(),
                    now,
                ),
            )
            conn.execute(
                "UPDATE users SET display_name = ?, avatar_color = ? WHERE id = ?",
                (clean_name, avatar_color, user_id),
            )
        return self.get_profile(user_id)

    # ---- Conversations & Messages ----
    def create_conversation(
        self, title: str = "New Wellness Check-in", user_id: str = "default"
    ) -> dict[str, Any]:
        conv_id = str(uuid.uuid4())
        now = _utc_now()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO conversations (id, user_id, title, last_emotion, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (conv_id, user_id, title[:80], "Neutral", now, now),
            )
        return self.get_conversation(conv_id)  # type: ignore[return-value]

    def list_conversations(self, user_id: str = "default", limit: int = 30) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT c.*, COUNT(m.id) AS message_count
                FROM conversations c
                LEFT JOIN messages m ON m.conversation_id = c.id
                WHERE c.user_id = ?
                GROUP BY c.id
                ORDER BY c.updated_at DESC
                LIMIT ?
                """,
                (user_id, limit),
            ).fetchall()
            return [dict(r) for r in rows]

    def get_conversation(self, conversation_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM conversations WHERE id = ?", (conversation_id,)
            ).fetchone()
            return dict(row) if row else None

    def delete_conversation(self, conversation_id: str) -> bool:
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM conversations WHERE id = ?", (conversation_id,))
            return cur.rowcount > 0

    def add_message(
        self,
        conversation_id: str,
        role: str,
        text: str,
        *,
        cleaned_text: str | None = None,
        emotion: str | None = None,
        emotion_confidence: float | None = None,
        emotion_scores: dict[str, float] | None = None,
        sentiment: str | None = None,
        sentiment_score: float | None = None,
        polarity_score: float | None = None,
        intent: str | None = None,
        risk_level: str | None = None,
        wellness: dict[str, Any] | None = None,
        model_used: str | None = None,
        update_title_if_first: bool = False,
    ) -> dict[str, Any]:
        msg_id = str(uuid.uuid4())
        now = _utc_now()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO messages (
                    id, conversation_id, role, text, cleaned_text, emotion,
                    emotion_confidence, emotion_scores_json, sentiment,
                    sentiment_score, polarity_score, intent, risk_level,
                    wellness_json, model_used, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    msg_id,
                    conversation_id,
                    role,
                    text,
                    cleaned_text,
                    emotion,
                    emotion_confidence,
                    json.dumps(emotion_scores) if emotion_scores is not None else None,
                    sentiment,
                    sentiment_score,
                    polarity_score,
                    intent,
                    risk_level,
                    json.dumps(wellness) if wellness is not None else None,
                    model_used,
                    now,
                ),
            )
            if update_title_if_first:
                cnt = conn.execute(
                    "SELECT COUNT(*) FROM messages WHERE conversation_id = ?",
                    (conversation_id,),
                ).fetchone()[0]
                if cnt <= 1:
                    short_title = text.strip().replace("\n", " ")[:48]
                    if len(text.strip()) > 48:
                        short_title += "..."
                    conn.execute(
                        "UPDATE conversations SET title = ?, last_emotion = COALESCE(?, last_emotion), updated_at = ? WHERE id = ?",
                        (short_title or "Wellness Check-in", emotion, now, conversation_id),
                    )
                    return self.get_message(msg_id)  # type: ignore[return-value]

            conn.execute(
                "UPDATE conversations SET last_emotion = COALESCE(?, last_emotion), updated_at = ? WHERE id = ?",
                (emotion, now, conversation_id),
            )
        return self.get_message(msg_id)  # type: ignore[return-value]

    def _hydrate_message(self, row: sqlite3.Row) -> dict[str, Any]:
        item = dict(row)
        scores_raw = item.pop("emotion_scores_json", None)
        wellness_raw = item.pop("wellness_json", None)
        item["emotion_scores"] = json.loads(scores_raw) if scores_raw else None
        item["wellness"] = json.loads(wellness_raw) if wellness_raw else None
        return item

    def get_message(self, message_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM messages WHERE id = ?", (message_id,)).fetchone()
            return self._hydrate_message(row) if row else None

    def get_messages(self, conversation_id: str) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM messages WHERE conversation_id = ? ORDER BY created_at ASC",
                (conversation_id,),
            ).fetchall()
            return [self._hydrate_message(r) for r in rows]

    # ---- Mood Logs ----
    def log_mood(
        self,
        *,
        emotion: str,
        emotion_confidence: float,
        sentiment: str,
        polarity_score: float,
        risk_level: str = "none",
        conversation_id: str | None = None,
        source: str = "chat",
        note: str | None = None,
        user_id: str = "default",
    ) -> dict[str, Any]:
        now = _utc_now()
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO mood_logs (
                    user_id, conversation_id, emotion, emotion_confidence,
                    sentiment, polarity_score, risk_level, source, note, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    user_id,
                    conversation_id,
                    emotion,
                    emotion_confidence,
                    sentiment,
                    polarity_score,
                    risk_level,
                    source,
                    note,
                    now,
                ),
            )
            row = conn.execute("SELECT * FROM mood_logs WHERE id = ?", (cur.lastrowid,)).fetchone()
            return dict(row)

    def get_mood_logs(self, user_id: str = "default", limit: int = 200) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM mood_logs WHERE user_id = ? ORDER BY created_at ASC LIMIT ?",
                (user_id, limit),
            ).fetchall()
            return [dict(r) for r in rows]

    # ---- Feedback Loop ----
    def add_feedback(
        self,
        *,
        message_id: str,
        conversation_id: str,
        rating: int,
        user_id: str = "default",
        user_text: str | None = None,
        predicted_emotion: str | None = None,
        corrected_emotion: str | None = None,
        comment: str | None = None,
    ) -> dict[str, Any]:
        now = _utc_now()
        normalized_rating = 1 if rating >= 1 else -1
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO feedback (
                    user_id, message_id, conversation_id, rating, user_text,
                    predicted_emotion, corrected_emotion, comment, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    user_id,
                    message_id,
                    conversation_id,
                    normalized_rating,
                    user_text,
                    predicted_emotion,
                    corrected_emotion,
                    comment,
                    now,
                ),
            )
            row = conn.execute("SELECT * FROM feedback WHERE id = ?", (cur.lastrowid,)).fetchone()
            return dict(row)

    def list_feedback(self, limit: int = 500, user_id: str | None = None) -> list[dict[str, Any]]:
        with self._connect() as conn:
            if user_id:
                rows = conn.execute(
                    "SELECT * FROM feedback WHERE user_id = ? ORDER BY created_at DESC LIMIT ?",
                    (user_id, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM feedback ORDER BY created_at DESC LIMIT ?", (limit,)
                ).fetchall()
            return [dict(r) for r in rows]

    # ---- Guided CBT Journal ----
    def add_journal_entry(
        self,
        *,
        user_id: str,
        situation: str,
        automatic_thought: str,
        reframed_thought: str,
        emotion: str,
        sentiment: str,
        polarity_score: float,
    ) -> dict[str, Any]:
        entry_id = str(uuid.uuid4())
        now = _utc_now()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO journal_entries (
                    id, user_id, situation, automatic_thought, reframed_thought,
                    emotion, sentiment, polarity_score, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    entry_id,
                    user_id,
                    situation.strip(),
                    automatic_thought.strip(),
                    reframed_thought.strip(),
                    emotion,
                    sentiment,
                    polarity_score,
                    now,
                ),
            )
            row = conn.execute("SELECT * FROM journal_entries WHERE id = ?", (entry_id,)).fetchone()
            return dict(row)

    def list_journal_entries(self, user_id: str, limit: int = 50) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM journal_entries WHERE user_id = ? ORDER BY created_at DESC LIMIT ?",
                (user_id, limit),
            ).fetchall()
            return [dict(r) for r in rows]

    def delete_journal_entry(self, entry_id: str, user_id: str) -> bool:
        with self._connect() as conn:
            cur = conn.execute(
                "DELETE FROM journal_entries WHERE id = ? AND user_id = ?", (entry_id, user_id)
            )
            return cur.rowcount > 0

    # ---- Daily Wellness Habits & Streak ----
    def get_habits_for_date(self, user_id: str, habit_date: str) -> dict[str, bool]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT habit_key, completed FROM daily_habits WHERE user_id = ? AND habit_date = ?",
                (user_id, habit_date),
            ).fetchall()
            return {r["habit_key"]: bool(r["completed"]) for r in rows}

    def set_habit(self, user_id: str, habit_date: str, habit_key: str, completed: bool) -> dict[str, bool]:
        now = _utc_now()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO daily_habits (user_id, habit_date, habit_key, completed, updated_at)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(user_id, habit_date, habit_key) DO UPDATE SET
                    completed = excluded.completed,
                    updated_at = excluded.updated_at
                """,
                (user_id, habit_date, habit_key, 1 if completed else 0, now),
            )
        return self.get_habits_for_date(user_id, habit_date)

    def export_user_data(self, user_id: str) -> dict[str, Any]:
        convs = self.list_conversations(user_id=user_id, limit=200)
        for conv in convs:
            conv["messages"] = self.get_messages(conv["id"])
        return {
            "exported_at": _utc_now(),
            "user": self.get_user_by_id(user_id),
            "profile": self.get_profile(user_id),
            "conversations": convs,
            "mood_logs": self.get_mood_logs(user_id=user_id, limit=1000),
            "journal_entries": self.list_journal_entries(user_id=user_id, limit=500),
            "feedback": self.list_feedback(user_id=user_id, limit=500),
        }

    # ---- Continuous Learning Logs ----
    def log_continuous_learning(
        self,
        *,
        samples_used: int,
        initial_loss: float,
        final_loss: float,
        model_backend: str,
    ) -> dict[str, Any]:
        now = _utc_now()
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO continuous_learning_runs (
                    samples_used, initial_loss, final_loss, model_backend, created_at
                ) VALUES (?, ?, ?, ?, ?)
                """,
                (samples_used, initial_loss, final_loss, model_backend, now),
            )
            row = conn.execute(
                "SELECT * FROM continuous_learning_runs WHERE id = ?", (cur.lastrowid,)
            ).fetchone()
            return dict(row)

    def list_continuous_learning_runs(self, limit: int = 20) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM continuous_learning_runs ORDER BY created_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
            return [dict(r) for r in rows]
