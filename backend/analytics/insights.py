"""Analytics & Insights Engine: Mood Trends, Emotion Distribution, Wellness Insights, and Risk Alerts."""

from __future__ import annotations

from collections import Counter
from datetime import datetime, timedelta, timezone
from typing import Any

from backend.config import EMOTION_LABELS, SENTIMENT_LABELS
from backend.storage.database import WellnessDatabase


def _compute_streak_days(logs: list[dict[str, Any]], journal_entries: list[dict[str, Any]]) -> int:
    active_dates: set[str] = set()
    for row in logs:
        ts = str(row.get("created_at") or "")[:10]
        if len(ts) == 10:
            active_dates.add(ts)
    for row in journal_entries:
        ts = str(row.get("created_at") or "")[:10]
        if len(ts) == 10:
            active_dates.add(ts)
    if not active_dates:
        return 0
    today = datetime.now(timezone.utc).date()
    cursor = today if today.isoformat() in active_dates else today - timedelta(days=1)
    streak = 0
    while cursor.isoformat() in active_dates:
        streak += 1
        cursor -= timedelta(days=1)
    return streak


def build_analytics_overview(db: WellnessDatabase, user_id: str = "default") -> dict[str, Any]:
    """Compute real-time analytics for the mental wellness dashboard."""
    logs = db.get_mood_logs(user_id=user_id, limit=300)
    feedback_rows = db.list_feedback(limit=500, user_id=user_id)
    conversations = db.list_conversations(user_id=user_id, limit=100)
    journal_entries = db.list_journal_entries(user_id=user_id, limit=100)

    emotion_counts = Counter(log["emotion"] for log in logs)
    sentiment_counts = Counter(log["sentiment"] for log in logs)

    emotion_distribution = [
        {"emotion": label, "count": int(emotion_counts.get(label, 0))}
        for label in EMOTION_LABELS
    ]
    sentiment_distribution = [
        {"sentiment": label, "count": int(sentiment_counts.get(label, 0))}
        for label in SENTIMENT_LABELS
    ]

    mood_trends = [
        {
            "id": log["id"],
            "timestamp": log["created_at"],
            "emotion": log["emotion"],
            "sentiment": log["sentiment"],
            "polarity_score": round(float(log["polarity_score"]), 3),
            "confidence": round(float(log["emotion_confidence"]), 3),
            "risk_level": log["risk_level"],
            "source": log.get("source", "chat"),
        }
        for log in logs[-50:]
    ]

    risk_alerts = [
        {
            "id": log["id"],
            "timestamp": log["created_at"],
            "risk_level": log["risk_level"],
            "emotion": log["emotion"],
            "note": log.get("note") or "",
        }
        for log in reversed(logs)
        if log.get("risk_level") in ("moderate", "high")
    ][:15]

    total_logs = len(logs)
    avg_polarity = (
        round(sum(float(log["polarity_score"]) for log in logs) / total_logs, 3)
        if total_logs > 0
        else 0.0
    )

    dominant_emotion = (
        max(emotion_counts.items(), key=lambda kv: kv[1])[0] if emotion_counts else "Neutral"
    )

    # Recent vs earlier polarity comparison to detect improving or worsening trend
    trend_direction = "steady"
    if total_logs >= 4:
        mid = total_logs // 2
        early_avg = sum(float(l["polarity_score"]) for l in logs[:mid]) / mid
        recent_avg = sum(float(l["polarity_score"]) for l in logs[mid:]) / (total_logs - mid)
        if recent_avg - early_avg > 0.12:
            trend_direction = "improving"
        elif early_avg - recent_avg > 0.12:
            trend_direction = "needs_care"

    insights: list[str] = []
    if total_logs == 0:
        insights.append(
            "Start a conversation or log a quick mood check-in to generate personalized emotional trends."
        )
    else:
        insights.append(
            f"Across {total_logs} recorded check-ins, your most frequent emotional state is {dominant_emotion}."
        )
        if trend_direction == "improving":
            insights.append(
                "Your emotional polarity is trending upward in recent check-ins — keep noting what helps."
            )
        elif trend_direction == "needs_care":
            insights.append(
                "Recent messages show heightened emotional strain. Consider a guided breathing break or talking with someone trusted."
            )
        else:
            insights.append(
                "Your emotional mood trend has remained steady across recent interactions."
            )
        if risk_alerts:
            insights.append(
                f"{len(risk_alerts)} elevated distress signal(s) were flagged recently. Crisis helplines remain accessible anytime."
            )

    positive_fb = sum(1 for f in feedback_rows if int(f["rating"]) > 0)
    negative_fb = sum(1 for f in feedback_rows if int(f["rating"]) < 0)
    cl_runs = db.list_continuous_learning_runs(limit=10)

    streak_days = _compute_streak_days(logs, journal_entries)

    return {
        "summary": {
            "total_checkins": total_logs,
            "total_conversations": len(conversations),
            "journal_count": len(journal_entries),
            "streak_days": streak_days,
            "dominant_emotion": dominant_emotion,
            "average_polarity": avg_polarity,
            "trend_direction": trend_direction,
            "risk_alert_count": len(risk_alerts),
        },
        "emotion_distribution": emotion_distribution,
        "sentiment_distribution": sentiment_distribution,
        "mood_trends": mood_trends,
        "risk_alerts": risk_alerts,
        "wellness_insights": insights,
        "feedback_summary": {
            "total": len(feedback_rows),
            "thumbs_up": positive_fb,
            "thumbs_down": negative_fb,
            "recent": feedback_rows[:10],
            "continuous_learning_runs": cl_runs,
        },
    }
