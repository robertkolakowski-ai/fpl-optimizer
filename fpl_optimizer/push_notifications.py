"""Web Push Notifications via VAPID.

Filosofi: minimum-friksjon, maks-verdi. Vi sender bare 3 typer varsler:
  1. Deadline-påminnelse fredag morgen (24t før kickoff)
  2. Skadevarsel når en spiller på laget får sin chance_of_playing < 75
  3. Prisendring nattetime hvis spiller du følger har endret pris

VAPID-nøklene genereres én gang og lagres som env-vars (VAPID_PRIVATE_KEY,
VAPID_PUBLIC_KEY, VAPID_SUBJECT). Hvis ingen er satt, fungerer alt ellers
som vanlig — push er bare disabled.

Subscriptions lagres via db.py (Postgres med DATABASE_URL, ellers SQLite data/push_subs.db) keyed by FPL team_id +
endpoint. Bruker `pywebpush` for selve sendingen.
"""
from __future__ import annotations

import json
import os
from typing import Any

from . import db


SCHEMA = """
CREATE TABLE IF NOT EXISTS subscriptions (
    team_id INTEGER NOT NULL,
    endpoint TEXT NOT NULL,
    keys_json TEXT NOT NULL,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (team_id, endpoint)
)
"""


def _conn():
    return db.connect("push_subs", SCHEMA)


def get_public_key() -> str | None:
    """VAPID public key for client-side subscribe. None = push disabled."""
    return os.environ.get("VAPID_PUBLIC_KEY") or None


def is_enabled() -> bool:
    return bool(os.environ.get("VAPID_PUBLIC_KEY")) and bool(os.environ.get("VAPID_PRIVATE_KEY"))


def add_subscription(team_id: int, subscription: dict[str, Any]) -> None:
    """Lagre push-subscription for en bruker. Idempotent på (team_id, endpoint)."""
    endpoint = subscription.get("endpoint")
    keys = subscription.get("keys", {})
    if not endpoint or not keys:
        raise ValueError("Invalid subscription: missing endpoint or keys")
    with _conn() as conn:
        conn.execute(
            "INSERT INTO subscriptions (team_id, endpoint, keys_json) VALUES (?, ?, ?) "
            "ON CONFLICT(team_id, endpoint) DO UPDATE SET keys_json = excluded.keys_json",
            (team_id, endpoint, json.dumps(keys)),
        )


def remove_subscription(team_id: int, endpoint: str) -> None:
    with _conn() as conn:
        conn.execute(
            "DELETE FROM subscriptions WHERE team_id = ? AND endpoint = ?",
            (team_id, endpoint),
        )


def list_subscriptions(team_id: int | None = None) -> list[dict[str, Any]]:
    with _conn() as conn:
        if team_id is not None:
            rows = conn.query(
                "SELECT team_id, endpoint, keys_json FROM subscriptions WHERE team_id = ?",
                (team_id,),
            )
        else:
            rows = conn.query("SELECT team_id, endpoint, keys_json FROM subscriptions")
    return [
        {"team_id": r["team_id"], "endpoint": r["endpoint"], "keys": json.loads(r["keys_json"])}
        for r in rows
    ]


def send_push(subscription: dict[str, Any], payload: dict[str, Any]) -> bool:
    """Send én push. Returnerer True ved success, False ved feil.

    Stille fallback hvis pywebpush ikke er installert eller VAPID-nøkler mangler.
    """
    if not is_enabled():
        return False
    try:
        from pywebpush import webpush  # type: ignore
    except ImportError:
        return False

    private_key = os.environ.get("VAPID_PRIVATE_KEY")
    subject = os.environ.get("VAPID_SUBJECT", "mailto:robert@kolakowski.no")
    try:
        webpush(
            subscription_info=subscription,
            data=json.dumps(payload),
            vapid_private_key=private_key,
            vapid_claims={"sub": subject},
            ttl=60 * 60 * 24,  # 24t — varsler bør leveres innen 1 dag
        )
        return True
    except Exception as e:
        # Push kan feile av mange grunner (gone-410, expired-401, etc).
        # Vi catch'er alt for å ikke crashe ved en enkelt død sub; 404/410 betyr
        # at abonnementet er borte for godt og skal ryddes (se broadcast_to_team).
        status = getattr(getattr(e, "response", None), "status_code", None)
        if status in (404, 410):
            raise SubscriptionGone(status) from e
        return False


class SubscriptionGone(Exception):
    """The push service says this endpoint no longer exists (404/410)."""


def broadcast_to_team(team_id: int, payload: dict[str, Any]) -> dict[str, int]:
    """Send samme payload til alle subs for en team_id. Returnerer counts."""
    subs = list_subscriptions(team_id)
    sent = failed = 0
    dead_endpoints = []
    for sub in subs:
        info = {"endpoint": sub["endpoint"], "keys": sub["keys"]}
        try:
            ok = send_push(info, payload)
        except SubscriptionGone:
            ok = False
            dead_endpoints.append(sub["endpoint"])
        if ok:
            sent += 1
        else:
            failed += 1
    for ep in dead_endpoints:  # 404/410 Gone: the browser unsubscribed — forget it
        remove_subscription(team_id, ep)
    return {"sent": sent, "failed": failed, "removed": len(dead_endpoints)}
