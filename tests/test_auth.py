"""Website session auth — off by default; on for Docker / multi-user hosts."""

from __future__ import annotations

import importlib

from fastapi.testclient import TestClient


def _reload_app(monkeypatch, tmp_path, **env):
    monkeypatch.setenv("ROBOSCOUT_DATA", str(tmp_path))
    monkeypatch.setenv("RAMSCOUT_DATA", str(tmp_path))
    for key, value in env.items():
        if value is None:
            monkeypatch.delenv(key, raising=False)
        else:
            monkeypatch.setenv(key, value)
    import ramscout.auth as auth

    importlib.reload(auth)
    import app as app_mod

    importlib.reload(app_mod)
    return TestClient(app_mod.app), auth


def test_auth_disabled_keeps_studio_at_root(tmp_path, monkeypatch):
    client, _ = _reload_app(
        monkeypatch,
        tmp_path,
        ROBOSCOUT_AUTH_MODE="off",
        ROBOSCOUT_SESSION_SECRET="test-secret",
    )
    res = client.get("/")
    assert res.status_code == 200
    assert 'id="start-form"' in res.text
    status = client.get("/api/auth/status").json()
    assert status["enabled"] is False
    assert status["signed_in"] is False


def test_auth_enabled_serves_landing_and_gates_api(tmp_path, monkeypatch):
    client, auth = _reload_app(
        monkeypatch,
        tmp_path,
        ROBOSCOUT_AUTH_MODE="on",
        ROBOSCOUT_SESSION_SECRET="test-secret-website",
        ROBOSCOUT_ADMIN_EMAIL="admin@example.com",
        ROBOSCOUT_ADMIN_PASSWORD="admin-pass-123",
        ROBOSCOUT_ADMIN_NAME="Admin",
        ROBOSCOUT_ALLOW_REGISTER="0",
        ROBOSCOUT_INVITE_CODE="invite-me",
    )
    auth.bootstrap_admin()

    landing = client.get("/")
    assert landing.status_code == 200
    assert "Enter studio" in landing.text
    assert "site-logo-hero" in landing.text
    assert "RoboScoutAI" in landing.text

    blocked = client.get("/api/parallax/status")
    assert blocked.status_code == 401

    studio = client.get("/app", follow_redirects=False)
    assert studio.status_code == 303
    assert "/login" in studio.headers["location"]

    bad = client.post(
        "/api/auth/login",
        json={"email": "admin@example.com", "password": "wrong-password"},
    )
    assert bad.status_code == 401

    ok = client.post(
        "/api/auth/login",
        json={"email": "admin@example.com", "password": "admin-pass-123"},
    )
    assert ok.status_code == 200
    assert ok.json()["user"]["email"] == "admin@example.com"

    status = client.get("/api/auth/status").json()
    assert status["enabled"] is True
    assert status["signed_in"] is True
    assert status["registration_open"] is True
    assert status["invite_required"] is True

    free = client.get("/api/parallax/status")
    assert free.status_code == 200

    app_page = client.get("/app")
    assert app_page.status_code == 200
    assert 'id="auth-logout"' in app_page.text

    client.post("/api/auth/logout")
    assert client.get("/api/auth/status").json()["signed_in"] is False


def test_register_with_invite_code(tmp_path, monkeypatch):
    client, auth = _reload_app(
        monkeypatch,
        tmp_path,
        ROBOSCOUT_AUTH_MODE="website",
        ROBOSCOUT_SESSION_SECRET="test-secret-invite",
        ROBOSCOUT_ADMIN_EMAIL="admin@example.com",
        ROBOSCOUT_ADMIN_PASSWORD="admin-pass-123",
        ROBOSCOUT_ALLOW_REGISTER="0",
        ROBOSCOUT_INVITE_CODE="team-invite",
    )
    auth.bootstrap_admin()

    denied = client.post(
        "/api/auth/register",
        json={
            "email": "scout@team.org",
            "password": "scout-pass-99",
            "name": "Scout",
            "invite_code": "nope",
        },
    )
    assert denied.status_code == 403

    created = client.post(
        "/api/auth/register",
        json={
            "email": "scout@team.org",
            "password": "scout-pass-99",
            "name": "Scout",
            "invite_code": "team-invite",
        },
    )
    assert created.status_code == 200
    assert created.json()["user"]["email"] == "scout@team.org"
    assert client.get("/api/auth/status").json()["signed_in"] is True
