"""K6: admin endpoints fail closed, per-team writes need the owner token, headers, gzip."""
from __future__ import annotations

import pytest

from fpl_optimizer import db
from fpl_optimizer.web import app


@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("FPL_DATA_DIR", str(tmp_path))
    db.reset_schema_cache()
    app.config["TESTING"] = True
    yield app.test_client()
    app.config["TESTING"] = True


def test_admin_requires_token_when_configured(client, monkeypatch):
    monkeypatch.setenv("CRON_TOKEN", "s3cret")
    assert client.post("/api/cache/invalidate", json={}).status_code == 401
    assert client.post("/api/cache/invalidate", json={}, headers={"X-Cron-Token": "nope"}).status_code == 401
    ok = client.post("/api/cache/invalidate", json={}, headers={"Authorization": "Bearer s3cret"})
    assert ok.status_code < 400


def test_admin_fails_closed_without_token_in_production(client, monkeypatch):
    monkeypatch.delenv("CRON_TOKEN", raising=False)
    monkeypatch.setenv("FPL_MOCK", "0")
    monkeypatch.delenv("ALLOW_UNAUTHENTICATED_ADMIN", raising=False)
    app.config["TESTING"] = False
    try:
        r = client.post("/api/push/dispatch", json={"kind": "deadline", "team_id": 1})
        assert r.status_code == 503
    finally:
        app.config["TESTING"] = True


def test_team_owner_tofu_flow(client, monkeypatch):
    monkeypatch.delenv("CRON_TOKEN", raising=False)
    first = client.post("/api/user-prefs/4242", json={"prefs": {"risk_mode": "safe"}})
    assert first.status_code == 200
    token = first.headers.get("X-Owner-Token")
    assert token and len(token) > 20
    # A stranger without the token is rejected …
    stranger = client.post("/api/user-prefs/4242", json={"prefs": {"risk_mode": "aggressive"}})
    assert stranger.status_code == 403
    # … the owner device is accepted, and reads stay public
    again = client.post("/api/user-prefs/4242", json={"prefs": {"risk_mode": "aggressive"}}, headers={"X-Owner-Token": token})
    assert again.status_code == 200
    assert client.get("/api/user-prefs/4242").get_json()["prefs"]["risk_mode"] == "aggressive"
    assert client.post("/api/user-prefs/4242/watched/7").status_code == 403
    assert client.post("/api/user-prefs/4242/watched/7", headers={"X-Owner-Token": token}).status_code == 200


def test_security_headers_and_csp(client):
    r = client.get("/")
    assert r.headers["X-Content-Type-Options"] == "nosniff"
    assert "default-src 'self'" in r.headers["Content-Security-Policy"]
    assert "object-src 'none'" in r.headers["Content-Security-Policy"]


def test_gzip_for_large_text(client):
    r = client.get("/", headers={"Accept-Encoding": "gzip"})
    assert r.headers.get("Content-Encoding") == "gzip"
    assert "Accept-Encoding" in r.headers.get("Vary", "")
    plain = client.get("/")
    assert "Content-Encoding" not in plain.headers


def test_optimize_rejects_garbage(client):
    r = client.post("/api/optimize", json={"budget": "lots"})
    assert r.status_code == 400
