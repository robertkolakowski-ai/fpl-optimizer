"""Server-side push jobs, triggered by cron (`/api/cron/push/<kind>`).

Three kinds, each idempotent through a dedupe log so an hourly cron never
sends the same thing twice:

* ``deadline`` — once per GW, when the deadline is ≤ 26 h away. Personal: the
  best captain in the manager's squad by xPts.
* ``injury``   — a player in the squad is flagged (status d/i/s/u/n or
  chance of playing < 75). One notification per flag *change*.
* ``price``    — a squad or followed player's price moved since last seen.
  The first sighting is stored silently (no "everything changed" spam).

Multiple events per manager are folded into one notification. Managers can
switch kinds off in settings (prefs ``push_deadline|push_injury|push_price``,
default on).
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Callable, Iterable

from . import db
from .models import Gameweek, Player

SCHEMA = """
CREATE TABLE IF NOT EXISTS push_log (
    team_id INTEGER NOT NULL,
    kind TEXT NOT NULL,
    dedupe_key TEXT NOT NULL,
    sent_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (team_id, kind, dedupe_key)
);
CREATE TABLE IF NOT EXISTS price_seen (
    team_id INTEGER NOT NULL,
    player_id INTEGER NOT NULL,
    cost REAL NOT NULL,
    PRIMARY KEY (team_id, player_id)
)
"""

DEADLINE_WINDOW_H = 26
FLAGGED = {"d", "i", "s", "u", "n"}
KINDS = ("deadline", "injury", "price")


def _conn():
    return db.connect("push_jobs", SCHEMA)


def _already(conn, team_id: int, kind: str, key: str) -> bool:
    rows = conn.query("SELECT 1 FROM push_log WHERE team_id = ? AND kind = ? AND dedupe_key = ?", (team_id, kind, key))
    return bool(rows)


def _mark(conn, team_id: int, kind: str, key: str) -> None:
    conn.execute("INSERT INTO push_log (team_id, kind, dedupe_key) VALUES (?, ?, ?) "
                 "ON CONFLICT(team_id, kind, dedupe_key) DO NOTHING", (team_id, kind, key))


def _parse_dt(s: str | None) -> datetime | None:
    if not s:
        return None
    try:
        return datetime.fromisoformat(s.replace("Z", "+00:00"))
    except ValueError:
        return None


def next_deadline(gameweeks: Iterable[Gameweek]) -> tuple[Gameweek, datetime] | None:
    gw = next((g for g in gameweeks if g.is_next), None)
    if gw is None:
        return None
    dt = _parse_dt(gw.deadline_time)
    return (gw, dt) if dt else None


def _fmt_cost(c: float) -> str:
    return f"{c:.1f}M"


def build_deadline(team_id: int, squad: list[Player], gw: Gameweek, deadline: datetime, now: datetime) -> dict:
    hours = max(1, round((deadline - now).total_seconds() / 3600))
    cap = max(squad, key=lambda p: (p.xpts or 0), default=None)
    body = f"Deadline om {hours} t."
    if cap is not None and cap.xpts:
        body += f" Kaptein-forslag: {cap.name} ({cap.xpts:.1f} xPts)."
    flagged = [p for p in squad if (p.status or "a") in FLAGGED]
    if flagged:
        body += f" {len(flagged)} spiller(e) er flagget."
    return {"title": f"{gw.name or 'GW'} — deadline nærmer seg", "body": body, "url": "/#/hjem", "tag": f"deadline-{gw.id}"}


def _injury_key(p: Player) -> str:
    return f"{p.id}:{(p.status or 'a')}:{p.chance_of_playing if p.chance_of_playing is not None else ''}"


def _is_flagged(p: Player) -> bool:
    status = (p.status or "a").lower()
    return status in FLAGGED or (p.chance_of_playing is not None and p.chance_of_playing < 75)


def run(
    kind: str,
    team_ids: Iterable[int],
    *,
    players: list[Player],
    gameweeks: list[Gameweek],
    load_squad: Callable[[int], list[Player]],
    load_watched: Callable[[int], list[int]] = lambda _t: [],
    load_prefs: Callable[[int], dict] = lambda _t: {},
    send: Callable[[int, dict], dict],
    now: datetime | None = None,
    dry_run: bool = False,
) -> dict:
    """Evaluate one push kind for the given managers. Returns counts + previews."""
    if kind not in KINDS:
        raise ValueError(f"unknown kind {kind!r}")
    now = now or datetime.now(timezone.utc)
    by_id = {p.id: p for p in players}
    out = {"kind": kind, "checked": 0, "notified": 0, "sent": 0, "failed": 0, "skipped": 0, "previews": []}

    dl = next_deadline(gameweeks) if kind == "deadline" else None
    if kind == "deadline" and (dl is None or not (now < dl[1] <= now + timedelta(hours=DEADLINE_WINDOW_H))):
        out["reason"] = "outside deadline window"
        return out

    with _conn() as conn:
        for tid in team_ids:
            out["checked"] += 1
            prefs = load_prefs(tid) or {}
            if prefs.get(f"push_{kind}") is False:
                out["skipped"] += 1
                continue
            try:
                squad = load_squad(tid)
            except Exception:
                out["skipped"] += 1
                continue
            payload, keys = None, []

            if kind == "deadline":
                gw, deadline = dl
                key = f"gw{gw.id}"
                if not _already(conn, tid, kind, key):
                    payload, keys = build_deadline(tid, squad, gw, deadline, now), [key]

            elif kind == "injury":
                hits = [p for p in squad if _is_flagged(p) and not _already(conn, tid, kind, _injury_key(p))]
                if hits:
                    names = ", ".join(f"{p.name}{f' ({p.chance_of_playing} %)' if p.chance_of_playing is not None else ''}" for p in hits[:3])
                    more = f" +{len(hits) - 3}" if len(hits) > 3 else ""
                    news = hits[0].news.strip() if len(hits) == 1 and hits[0].news else ""
                    payload = {"title": "Skadenytt i laget ditt", "body": (f"{names}{more}. {news}").strip(),
                               "url": "/#/lag", "tag": "injury"}
                    keys = [_injury_key(p) for p in hits]

            elif kind == "price":
                ids = {p.id for p in squad} | set(load_watched(tid) or [])
                seen = {r["player_id"]: r["cost"] for r in conn.query(
                    "SELECT player_id, cost FROM price_seen WHERE team_id = ?", (tid,))}
                moves = []
                for pid in ids:
                    p = by_id.get(pid)
                    if p is None:
                        continue
                    old = seen.get(pid)
                    if old is not None and abs(old - p.cost) >= 0.05:
                        moves.append((p, old))
                    if not dry_run and (old is None or abs(old - p.cost) >= 0.05):
                        conn.execute("INSERT INTO price_seen (team_id, player_id, cost) VALUES (?, ?, ?) "
                                     "ON CONFLICT(team_id, player_id) DO UPDATE SET cost = excluded.cost",
                                     (tid, pid, p.cost))
                if moves:
                    moves.sort(key=lambda m: -abs(m[0].cost - m[1]))
                    parts = [f"{p.name} {'↑' if p.cost > old else '↓'} {_fmt_cost(p.cost)}" for p, old in moves[:4]]
                    more = f" +{len(moves) - 4}" if len(moves) > 4 else ""
                    payload = {"title": "Prisendring", "body": ", ".join(parts) + more, "url": "/#/lag", "tag": "price"}
                    keys = [f"{p.id}:{p.cost:.1f}" for p, _ in moves]

            if payload is None:
                continue
            out["notified"] += 1
            if len(out["previews"]) < 5:
                out["previews"].append({"team_id": tid, **payload})
            if dry_run:
                continue
            res = send(tid, payload) or {}
            out["sent"] += res.get("sent", 0)
            out["failed"] += res.get("failed", 0)
            # Mark even when delivery failed: dead subscriptions must not cause a retry storm.
            for k in keys:
                _mark(conn, tid, kind, k)
    return out
