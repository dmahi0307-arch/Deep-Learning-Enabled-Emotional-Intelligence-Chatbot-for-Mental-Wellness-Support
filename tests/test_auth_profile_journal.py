"""Integration tests for user authentication, per-user isolation, settings, CBT journal, and habits."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from backend.main import create_app


def _client(tmp_path: Path) -> TestClient:
    return TestClient(create_app(db_path=tmp_path / "auth_test.db"))


def test_register_login_profile_settings_and_password_flow(tmp_path: Path) -> None:
    client = _client(tmp_path)

    # Unauthenticated /api/auth/me rejected
    assert client.get("/api/auth/me").status_code == 401

    # Register new user
    reg = client.post(
        "/api/auth/register",
        json={
            "username": "shravya_test",
            "email": "shravya@example.com",
            "password": "password123",
            "display_name": "Shravya",
            "avatar_color": "#C86D51",
        },
    )
    assert reg.status_code == 200
    data = reg.json()
    token = data["token"]
    headers = {"Authorization": f"Bearer {token}"}
    assert data["user"]["username"] == "shravya_test"

    # Duplicate registration rejected
    dup = client.post(
        "/api/auth/register",
        json={
            "username": "shravya_test",
            "email": "shravya@example.com",
            "password": "password123",
        },
    )
    assert dup.status_code == 409

    # Wrong password rejected, valid login succeeds
    bad_login = client.post(
        "/api/auth/login",
        json={"identifier": "shravya@example.com", "password": "wrongpassword"},
    )
    assert bad_login.status_code == 401

    good_login = client.post(
        "/api/auth/login",
        json={"identifier": "shravya_test", "password": "password123"},
    )
    assert good_login.status_code == 200
    assert good_login.json()["user"]["email"] == "shravya@example.com"

    # Update profile & theme settings
    prof = client.put(
        "/api/profile",
        headers=headers,
        json={
            "display_name": "Shravya K",
            "bio": "Building mindful habits",
            "wellness_goal": "Sleep peacefully before deadlines",
            "preferred_tone": "cbt_coach",
            "theme": "midnight",
            "show_nlp_telemetry": False,
            "avatar_color": "#3B2E58",
            "emergency_contact_name": "Sister",
            "emergency_contact_phone": "+91-9000000000",
        },
    )
    assert prof.status_code == 200
    p = prof.json()
    assert p["theme"] == "midnight"
    assert p["show_nlp_telemetry"] is False
    assert p["preferred_tone"] == "cbt_coach"
    assert p["emergency_contact_name"] == "Sister"

    # Change password & re-login
    chg = client.post(
        "/api/auth/change-password",
        headers=headers,
        json={"current_password": "password123", "new_password": "newpassword456"},
    )
    assert chg.status_code == 200
    relogin = client.post(
        "/api/auth/login",
        json={"identifier": "shravya_test", "password": "newpassword456"},
    )
    assert relogin.status_code == 200

    # Delete account
    del_res = client.delete("/api/auth/account", headers=headers)
    assert del_res.status_code == 200
    assert del_res.json()["deleted"] is True
    assert client.get("/api/auth/me", headers=headers).status_code == 401


def test_per_user_isolation_journal_habits_and_demo_login(tmp_path: Path) -> None:
    client = _client(tmp_path)

    # Demo login seeds demo account cleanly
    demo = client.post("/api/auth/demo")
    assert demo.status_code == 200
    demo_headers = {"Authorization": f"Bearer {demo.json()['token']}"}
    demo_convs = client.get("/api/conversations", headers=demo_headers).json()["conversations"]
    assert len(demo_convs) >= 3

    # Register isolated user B
    user_b = client.post(
        "/api/auth/register",
        json={
            "username": "user_b",
            "email": "userb@example.com",
            "password": "secret123",
        },
    ).json()
    b_headers = {"Authorization": f"Bearer {user_b['token']}"}

    # User B has zero conversations and cannot access Demo's conversation
    assert client.get("/api/conversations", headers=b_headers).json()["conversations"] == []
    assert client.get(f"/api/conversations/{demo_convs[0]['id']}", headers=b_headers).status_code == 404

    # CBT Journal suggest + create + delete for User B
    suggest = client.post(
        "/api/journal/suggest-reframe",
        headers=b_headers,
        json={
            "situation": "Heavy workload",
            "automatic_thought": "I am stressed and cannot finish anything.",
        },
    )
    assert suggest.status_code == 200
    assert suggest.json()["suggested_reframe"]

    created = client.post(
        "/api/journal",
        headers=b_headers,
        json={
            "situation": "Heavy workload",
            "automatic_thought": "I am stressed and cannot finish anything.",
            "reframed_thought": suggest.json()["suggested_reframe"],
        },
    )
    assert created.status_code == 200
    entry_id = created.json()["entry"]["id"]

    entries = client.get("/api/journal", headers=b_headers).json()["entries"]
    assert len(entries) == 1

    # Habits toggle
    hab = client.post(
        "/api/habits",
        headers=b_headers,
        json={"habit_key": "cbt_journal", "completed": True},
    )
    assert hab.status_code == 200
    assert any(h["key"] == "cbt_journal" and h["completed"] for h in hab.json()["habits"])

    # Export my data
    exported = client.get("/api/export/my-data", headers=b_headers)
    assert exported.status_code == 200
    assert len(exported.json()["journal_entries"]) == 1

    assert client.delete(f"/api/journal/{entry_id}", headers=b_headers).status_code == 200
