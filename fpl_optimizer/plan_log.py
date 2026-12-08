"""«Godta plan»: store the plan a manager accepted for a GW and score it afterwards.

Stored per (team_id, gw) via db.py (Postgres with DATABASE_URL, else SQLite).
After the GW, ``evaluate`` compares the plan with what actually happened:

* followed_transfers / followed_captain — did the manager do it (from their picks)?
* transfer_delta — Σ actual points (in − out) of the planned moves, minus hits
  (the value of the *advice*, whether followed or not)
* captain_delta  — suggested captain's points − the actual captain's points
* expected vs actual — keeps the model honest (feeds «Ærlighet»)
"""
from __future__ import annotations

import json
from typing import Any

from . import db

SCHEMA = """
CREATE TABLE IF NOT EXISTS accepted_plans (
    team_id INTEGER NOT NULL,
    gw INTEGER NOT NULL,
    plan_json TEXT NOT NULL,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (team_id, gw)
)
"""


def _conn():
    return db.connect("plan_log", SCHEMA)


def _clean_plan(plan: dict[str, Any]) -> dict[str, Any]:
    """Whitelist + type-check what the client may store."""
    moves = []
    for m in (plan.get("moves") or [])[:6]:
        try:
            moves.append({"out": int(m["out"]), "in": int(m["in"]),
                          "out_name": str(m.get("out_name", ""))[:40], "in_name": str(m.get("in_name", ""))[:40]})
        except (KeyError, TypeError, ValueError):
            continue
    cap = plan.get("captain_id")
    return {
        "moves": moves,
        "captain_id": int(cap) if cap not in (None, "") else None,
        "captain_name": str(plan.get("captain_name", ""))[:40],
        "hit_cost": max(0, min(40, int(plan.get("hit_cost") or 0))),
        "expected_gain": float(plan.get("expected_gain") or 0.0),
        "expected_captain_xpts": float(plan.get("expected_captain_xpts") or 0.0),
        "n_transfers": len(moves),
        "source": str(plan.get("source", "plan"))[:20],
    }


def accept(team_id: int, gw: int, plan: dict[str, Any]) -> dict[str, Any]:
    clean = _clean_plan(plan)
    with _conn() as conn:
        conn.execute(
            "INSERT INTO accepted_plans (team_id, gw, plan_json) VALUES (?, ?, ?) "
            "ON CONFLICT(team_id, gw) DO UPDATE SET plan_json = excluded.plan_json, created_at = CURRENT_TIMESTAMP",
            (team_id, gw, json.dumps(clean)),
        )
    return clean


def get(team_id: int, gw: int) -> dict[str, Any] | None:
    with _conn() as conn:
        rows = conn.query("SELECT plan_json FROM accepted_plans WHERE team_id = ? AND gw = ?", (team_id, gw))
    return json.loads(rows[0]["plan_json"]) if rows else None


def history(team_id: int, limit: int = 38) -> list[dict[str, Any]]:
    with _conn() as conn:
        rows = conn.query("SELECT gw, plan_json, created_at FROM accepted_plans WHERE team_id = ? ORDER BY gw DESC",
                          (team_id,))
    return [{"gw": r["gw"], "accepted_at": str(r["created_at"]), **json.loads(r["plan_json"])} for r in rows[:limit]]


def evaluate(plan: dict[str, Any], picks: dict[str, Any] | None, live_pts: dict[int, int]) -> dict[str, Any]:
    """Score one accepted plan against the manager's actual picks and live points."""
    pts = lambda pid: int(live_pts.get(pid, 0))  # noqa: E731
    owned = {pk["element"] for pk in (picks or {}).get("picks", [])}
    actual_cap = next((pk["element"] for pk in (picks or {}).get("picks", []) if pk.get("is_captain")), None)
    moves = plan.get("moves") or []
    followed = sum(1 for m in moves if m["in"] in owned and m["out"] not in owned)
    delta = sum(pts(m["in"]) - pts(m["out"]) for m in moves) - int(plan.get("hit_cost") or 0)
    cap = plan.get("captain_id")
    out = {
        "followed_transfers": followed,
        "planned_transfers": len(moves),
        "followed_captain": bool(cap and actual_cap == cap),
        "transfer_delta": delta,
        "captain_points": pts(cap) if cap else None,
        "actual_captain_points": pts(actual_cap) if actual_cap else None,
        "captain_delta": (pts(cap) - pts(actual_cap)) if cap and actual_cap else None,
        "moves_detail": [{**m, "in_pts": pts(m["in"]), "out_pts": pts(m["out"])} for m in moves],
    }
    out["followed"] = ("full" if followed == len(moves) and (out["followed_captain"] or not cap)
                       else "partial" if followed or out["followed_captain"] else "none") if picks else "unknown"
    return out


def season_summary(evals: list[dict[str, Any]]) -> dict[str, Any]:
    done = [e for e in evals if e.get("evaluation")]
    if not done:
        return {"gws": 0}
    tr = sum(e["evaluation"]["transfer_delta"] for e in done)
    caps = [e["evaluation"]["captain_delta"] for e in done if e["evaluation"]["captain_delta"] is not None]
    followed = [e for e in done if e["evaluation"]["followed"] in ("full", "partial")]
    gain_followed = sum(e["evaluation"]["transfer_delta"] for e in followed)
    return {
        "gws": len(done),
        "advice_transfer_points": tr,
        "advice_captain_points": sum(caps),
        "followed_gws": len(followed),
        "points_from_followed_advice": gain_followed,
    }
