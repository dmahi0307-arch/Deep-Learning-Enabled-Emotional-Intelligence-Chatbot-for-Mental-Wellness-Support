"""Integration tests for FastAPI endpoints, SQLite persistence, Analytics, and Feedback Loop."""

import shutil
from pathlib import Path

from fastapi.testclient import TestClient

from backend.config import settings
from backend.main import create_app


def _build_client(tmp_path: Path, feedback_ckpt_path: Path | None = None) -> TestClient:
    app = create_app(
        db_path=tmp_path / "test_wellness.db",
        feedback_ckpt_path=feedback_ckpt_path,
    )
    return TestClient(app)


def test_health_and_profile_endpoints(tmp_path: Path) -> None:
    client = _build_client(tmp_path)
    health = client.get("/api/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"
    assert len(health.json()["emotions_supported"]) == 7

    put_resp = client.put(
        "/api/profile",
        json={
            "display_name": "Riya",
            "preferred_tone": "actionable",
            "wellness_goal": "Sleep calmly before exams",
        },
    )
    assert put_resp.status_code == 200
    assert put_resp.json()["display_name"] == "Riya"
    assert put_resp.json()["preferred_tone"] == "actionable"


def test_chat_analytics_feedback_and_crisis_flow(tmp_path: Path) -> None:
    client = _build_client(tmp_path)

    # 1. Chat turn 1
    chat1 = client.post(
        "/api/chat",
        json={"message": "I feel stressed and overwhelmed with exams."},
    )
    assert chat1.status_code == 200
    d1 = chat1.json()
    conv_id = d1["conversation"]["id"]
    bot_msg_id = d1["assistant_message"]["id"]
    assert d1["emotion"]["emotion"] in ("Stress", "Anxiety")
    assert d1["sentiment"]["sentiment"] == "Negative"
    assert d1["wellness"]["breathing_exercise"]["name"]
    assert d1["embedding"]["dimension"] > 0

    # 2. Feedback loop
    fb = client.post(
        "/api/feedback",
        json={
            "message_id": bot_msg_id,
            "conversation_id": conv_id,
            "rating": 1,
            "comment": "Very calming",
        },
    )
    assert fb.status_code == 200
    assert fb.json()["saved"] is True

    export_fb = client.get("/api/feedback/export")
    assert export_fb.status_code == 200
    assert export_fb.json()["count"] == 1

    # 3. Manual mood check-in + Crisis check
    mood = client.post("/api/mood", json={"emotion": "Happy", "note": "Walk helped"})
    assert mood.status_code == 200

    crisis = client.post(
        "/api/chat",
        json={"message": "I want to die and feel hopeless", "conversation_id": conv_id},
    )
    assert crisis.status_code == 200
    assert crisis.json()["embedding"]["context_similarity"] is not None
    assert crisis.json()["risk"]["triggered"] is True
    assert crisis.json()["risk"]["level"] == "high"
    assert len(crisis.json()["risk"]["helplines"]) >= 3

    # 4. Analytics verification
    analytics = client.get("/api/analytics/overview")
    assert analytics.status_code == 200
    overview = analytics.json()
    assert overview["summary"]["total_checkins"] == 3
    assert overview["summary"]["risk_alert_count"] == 1
    assert overview["feedback_summary"]["thumbs_up"] == 1

    # 5. Conversation history and deletion
    history = client.get(f"/api/conversations/{conv_id}")
    assert history.status_code == 200
    assert len(history.json()["messages"]) == 4

    deleted = client.delete(f"/api/conversations/{conv_id}")
    assert deleted.status_code == 200
    assert client.get(f"/api/conversations/{conv_id}").status_code == 404


def test_continuous_learning_retrain_endpoint(tmp_path: Path) -> None:
    ckpt_copy = tmp_path / "bilstm_test.pt"
    if settings.local_bilstm_path.exists():
        shutil.copy(settings.local_bilstm_path, ckpt_copy)
    else:
        return  # Skip checkpoint mutation test if base checkpoint has not been trained yet

    client = _build_client(tmp_path, feedback_ckpt_path=ckpt_copy)
    c1 = client.post("/api/chat", json={"message": "I feel overwhelmed by work pressure."}).json()
    c2 = client.post(
        "/api/chat",
        json={"message": "I am grateful today went smoothly.", "conversation_id": c1["conversation"]["id"]},
    ).json()

    client.post(
        "/api/feedback",
        json={
            "message_id": c1["assistant_message"]["id"],
            "conversation_id": c1["conversation"]["id"],
            "rating": -1,
            "corrected_emotion": "Stress",
        },
    )
    client.post(
        "/api/feedback",
        json={
            "message_id": c2["assistant_message"]["id"],
            "conversation_id": c2["conversation"]["id"],
            "rating": 1,
        },
    )

    retrain_res = client.post("/api/feedback/retrain")
    assert retrain_res.status_code == 200
    data = retrain_res.json()
    assert data["updated"] is True
    assert data["samples_used"] == 2

    overview = client.get("/api/analytics/overview").json()
    assert len(overview["feedback_summary"]["continuous_learning_runs"]) == 1
