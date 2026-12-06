"""Security & transport middleware for the Flask app (K6 + minor fixes).

- ``require_admin``: cron/admin endpoints need ``X-Cron-Token`` (or
  ``Authorization: Bearer``) equal to ``CRON_TOKEN``. **Fails closed**: when
  CRON_TOKEN is unset the endpoint is disabled, except in local/dev/test mode
  (FPL_MOCK=1, app.testing, or ALLOW_UNAUTHENTICATED_ADMIN=1).
- ``require_team_owner``: per-team writes (prefs, watchlist, push) use
  trust-on-first-write device tokens. The first write for a team id issues a
  random owner token (returned in ``X-Owner-Token`` and JSON ``owner_token``);
  later writes must present it. Without real FPL auth this stops strangers
  from overwriting someone else's settings just by knowing the public team id.
- ``rate_limit``: in-process token bucket per client IP for expensive routes.
- ``install(app)``: security headers (CSP, nosniff, referrer, permissions,
  HSTS on https) and gzip compression of text responses.
"""
from __future__ import annotations

import gzip
import hashlib
import hmac
import os
import secrets
import threading
import time
from functools import wraps
from typing import Callable

from flask import Flask, Response, current_app, g, jsonify, request

from . import db


# ------------------------------------------------------------------ admin --
def _dev_mode() -> bool:
    return (
        os.environ.get("FPL_MOCK", "").lower() in ("1", "true", "yes")
        or os.environ.get("ALLOW_UNAUTHENTICATED_ADMIN", "") == "1"
        or bool(current_app and current_app.testing)
    )


def _presented_token() -> str:
    tok = request.headers.get("X-Cron-Token", "")
    if not tok:
        auth = request.headers.get("Authorization", "")
        if auth.lower().startswith("bearer "):
            tok = auth[7:].strip()
    return tok


def require_admin(fn: Callable) -> Callable:
    @wraps(fn)
    def wrapper(*args, **kwargs):
        expected = os.environ.get("CRON_TOKEN", "")
        if expected:
            if not hmac.compare_digest(_presented_token(), expected):
                return jsonify({"error": "unauthorized"}), 401
        elif not _dev_mode():
            return jsonify({"error": "admin endpoint disabled: CRON_TOKEN not configured"}), 503
        return fn(*args, **kwargs)

    return wrapper


# ------------------------------------------------------------ team owner --
_OWNER_SCHEMA = """
CREATE TABLE IF NOT EXISTS team_owners (
    team_id INTEGER PRIMARY KEY,
    token_hash TEXT NOT NULL,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
)
"""


def _hash(tok: str) -> str:
    return hashlib.sha256(tok.encode()).hexdigest()


def check_or_claim_owner(team_id: int, presented: str) -> tuple[bool, str | None]:
    """(allowed, new_token_if_claimed)."""
    with db.connect("user_prefs", _OWNER_SCHEMA) as c:
        rows = c.query("SELECT token_hash FROM team_owners WHERE team_id = ?", (team_id,))
        if not rows:
            tok = secrets.token_urlsafe(24)
            c.execute("INSERT OR IGNORE INTO team_owners (team_id, token_hash) VALUES (?, ?)", (team_id, _hash(tok)))
            return True, tok
        ok = bool(presented) and hmac.compare_digest(rows[0]["token_hash"], _hash(presented))
        return ok, None


def require_team_owner(param: str = "team_id") -> Callable:
    def deco(fn: Callable) -> Callable:
        @wraps(fn)
        def wrapper(*args, **kwargs):
            team_id = kwargs.get(param)
            if team_id is None:
                body = request.get_json(silent=True) or {}
                team_id = body.get(param)
            try:
                team_id = int(team_id)
            except (TypeError, ValueError):
                return jsonify({"error": f"{param} required"}), 400
            # Admin token also authorises (support / scripts)
            expected = os.environ.get("CRON_TOKEN", "")
            if expected and hmac.compare_digest(_presented_token(), expected):
                return fn(*args, **kwargs)
            ok, new_tok = check_or_claim_owner(team_id, request.headers.get("X-Owner-Token", ""))
            if not ok:
                return jsonify({
                    "error": "owner_token_required",
                    "message": "Dette lag-ID-et er knyttet til en annen enhet. Bruk samme enhet, "
                               "eller nullstill via support.",
                }), 403
            g.new_owner_token = new_tok
            resp = current_app.make_response(fn(*args, **kwargs))
            if new_tok:
                resp.headers["X-Owner-Token"] = new_tok
            return resp

        return wrapper

    return deco


# ------------------------------------------------------------- rate limit --
_BUCKETS: dict[tuple[str, str], tuple[float, float]] = {}
_BUCKET_LOCK = threading.Lock()


def _client_ip() -> str:
    fwd = request.headers.get("X-Forwarded-For", "")
    return (fwd.split(",")[0].strip() if fwd else request.remote_addr) or "?"


def rate_limit(per_minute: int = 30, burst: int | None = None) -> Callable:
    cap = float(burst or per_minute)
    rate = per_minute / 60.0

    def deco(fn: Callable) -> Callable:
        @wraps(fn)
        def wrapper(*args, **kwargs):
            if current_app.testing:
                return fn(*args, **kwargs)
            key = (fn.__name__, _client_ip())
            now = time.monotonic()
            with _BUCKET_LOCK:
                tokens, last = _BUCKETS.get(key, (cap, now))
                tokens = min(cap, tokens + (now - last) * rate)
                if tokens < 1.0:
                    retry = int((1.0 - tokens) / rate) + 1
                    _BUCKETS[key] = (tokens, now)
                    resp = jsonify({"error": "rate_limited", "retry_after": retry})
                    resp.status_code = 429
                    resp.headers["Retry-After"] = str(retry)
                    return resp
                _BUCKETS[key] = (tokens - 1.0, now)
                if len(_BUCKETS) > 20000:  # crude memory bound
                    _BUCKETS.clear()
            return fn(*args, **kwargs)

        return wrapper

    return deco


# ---------------------------------------------------------------- headers --
CSP = "; ".join([
    "default-src 'self'",
    # Inline handlers still exist in the SPA; everything else is locked to self.
    "script-src 'self' 'unsafe-inline'",
    "style-src 'self' 'unsafe-inline' https://fonts.googleapis.com",
    "font-src 'self' https://fonts.gstatic.com data:",
    "img-src 'self' data: blob: https://resources.premierleague.com https://fantasy.premierleague.com",
    "connect-src 'self'",
    "manifest-src 'self'",
    "worker-src 'self'",
    "base-uri 'self'",
    "form-action 'self'",
    "object-src 'none'",
])

_COMPRESSIBLE = ("text/", "application/json", "application/javascript", "image/svg+xml",
                 "application/manifest+json")


def install(app: Flask) -> None:
    @app.after_request
    def _headers(resp: Response) -> Response:
        h = resp.headers
        h.setdefault("X-Content-Type-Options", "nosniff")
        h.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
        h.setdefault("Permissions-Policy", "camera=(), microphone=(), geolocation=(), payment=()")
        h.setdefault("Cross-Origin-Opener-Policy", "same-origin")
        if (resp.mimetype or "").startswith("text/html"):
            h.setdefault("Content-Security-Policy", CSP)
        if request.is_secure or request.headers.get("X-Forwarded-Proto") == "https":
            h.setdefault("Strict-Transport-Security", "max-age=31536000; includeSubDomains")
        return _gzip(resp)

    def _gzip(resp: Response) -> Response:
        if (
            resp.direct_passthrough
            or resp.status_code < 200 or resp.status_code >= 300
            or "Content-Encoding" in resp.headers
            or "gzip" not in request.headers.get("Accept-Encoding", "").lower()
            or not (resp.mimetype or "").startswith(_COMPRESSIBLE)
        ):
            return resp
        data = resp.get_data()
        if len(data) < 1024:
            return resp
        resp.set_data(gzip.compress(data, compresslevel=6))
        resp.headers["Content-Encoding"] = "gzip"
        resp.headers["Content-Length"] = str(len(resp.get_data()))
        vary = resp.headers.get("Vary")
        resp.headers["Vary"] = f"{vary}, Accept-Encoding" if vary else "Accept-Encoding"
        return resp
