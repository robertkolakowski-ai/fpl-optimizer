"""Offline FPL API — an ``httpx.MockTransport`` backed by real season data.

Enabled with ``FPL_MOCK=1``. Used by tests, CI, local development and AI agents
working without network access. Player, team, fixture and per-gameweek data
are a real FPL snapshot (see ``scripts/build_mock_fpl.py``); managers, picks
and mini-leagues are generated deterministically from the requested ID, so any
team ID "works" and always returns the same squad.

Extra knobs:
    FPL_MOCK_LIVE=1        treat the last finished GW as in progress (live mode)
    FPL_MOCK_DATA_DIR=...  alternative fixture folder

All datetimes are shifted so the next deadline is ~2 days from "now", which
keeps countdowns and deadline-driven UI realistic.
"""
from __future__ import annotations

import gzip
import json
import os
import random
import re
import threading
from datetime import datetime, timedelta, timezone
from functools import lru_cache
from pathlib import Path
from typing import Any

import httpx

_DEFAULT_DIR = Path(__file__).resolve().parents[1] / "tests" / "fixtures" / "fpl"
_LOCK = threading.Lock()

MOCK_LEAGUE_ID = 9001
MOCK_LEAGUE_NAME = "Våler Vintercup"
MOCK_LEAGUE_MEMBERS = [100001 + i for i in range(12)]
MANAGER_FIRST = ["Nicholas", "Ingrid", "Ola", "Sofie", "Henrik", "Maja", "Jonas", "Emma",
                 "Lars", "Nora", "Erik", "Thea", "Magnus", "Sara", "Anders", "Ida"]
MANAGER_LAST = ["Kolakowski", "Hansen", "Johansen", "Olsen", "Larsen", "Berg", "Haugen",
                "Bakken", "Lie", "Moen", "Dahl", "Strand"]
TEAM_WORDS = ["Klopp Til Klopp", "Våler Vikings", "Expected Toulouse", "Saka Potatoes",
              "Haaland Hardcore", "Palmer Violet", "Glomma Galacticos", "Benk Boost FC",
              "Xhaka Laka", "Isak Newton", "Mo Money", "Rice Rice Baby", "Elverum Elite",
              "Trippier Advisor", "Cole Palmer Ltd", "Big Chip Energy"]


def enabled() -> bool:
    return os.environ.get("FPL_MOCK", "").lower() in ("1", "true", "yes")


def _data_dir() -> Path:
    return Path(os.environ.get("FPL_MOCK_DATA_DIR") or _DEFAULT_DIR)


def _load(name: str) -> Any:
    with gzip.open(_data_dir() / name, "rb") as fh:
        return json.loads(fh.read().decode("utf-8"))


@lru_cache(maxsize=1)
def _raw() -> dict[str, Any]:
    return {
        "bootstrap": _load("bootstrap.json.gz"),
        "fixtures": _load("fixtures.json.gz"),
        "gw_stats": _load("gw_stats.json.gz"),
    }


def _live_mode() -> bool:
    return os.environ.get("FPL_MOCK_LIVE", "").lower() in ("1", "true", "yes")


def _parse(ts: str | None) -> datetime | None:
    if not ts:
        return None
    return datetime.fromisoformat(ts.replace("Z", "+00:00"))


def _fmt(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


@lru_cache(maxsize=2)
def _world(live: bool, hour_bucket: int) -> dict[str, Any]:
    """Time-shifted, mode-adjusted copy of the raw snapshot (cached per hour)."""
    raw = _raw()
    boot = json.loads(json.dumps(raw["bootstrap"]))
    fixtures = json.loads(json.dumps(raw["fixtures"]))
    last = boot["_mock_meta"]["last_finished_gw"]
    now = datetime.now(timezone.utc)

    if live:
        # Last finished GW kicked off ~30h ago and is still in progress.
        anchor_gw = last
        ko = min(_parse(f["kickoff_time"]) for f in fixtures if f["event"] == anchor_gw and f["kickoff_time"])
        shift = (now - timedelta(hours=30)) - ko
    else:
        anchor_gw = last + 1
        dl = next(e for e in boot["events"] if e["id"] == anchor_gw)["deadline_time"]
        shift = (now + timedelta(days=2, hours=3)) - _parse(dl)

    for e in boot["events"]:
        if e.get("deadline_time"):
            e["deadline_time"] = _fmt(_parse(e["deadline_time"]) + shift)
    for f in fixtures:
        if f.get("kickoff_time"):
            f["kickoff_time"] = _fmt(_parse(f["kickoff_time"]) + shift)

    if live:
        cur = next(e for e in boot["events"] if e["id"] == last)
        cur.update(finished=False, data_checked=False)
        for f in fixtures:
            if f["event"] == last:
                started = _parse(f["kickoff_time"]) <= now
                done = started and _parse(f["kickoff_time"]) <= now - timedelta(hours=2)
                f.update(started=started, finished=done, finished_provisional=done,
                         minutes=90 if done else (60 if started else 0))
                if not started:
                    f.update(team_h_score=None, team_a_score=None, stats=[])

    gw_points: dict[int, dict[int, int]] = {}
    for gw, rows in raw["gw_stats"].items():
        pts: dict[int, int] = {}
        for r in rows:
            pts[r["element"]] = pts.get(r["element"], 0) + int(r["total_points"])
        gw_points[int(gw)] = pts

    return {"bootstrap": boot, "fixtures": fixtures, "last": last, "gw_points": gw_points,
            "players": {e["id"]: e for e in boot["elements"]}}


def world() -> dict[str, Any]:
    with _LOCK:
        return _world(_live_mode(), int(datetime.now(timezone.utc).timestamp() // 3600))


# ---------------------------------------------------------------- managers --


def _rng(entry_id: int, salt: str = "") -> random.Random:
    return random.Random(f"{entry_id}:{salt}")


def _squad_for(entry_id: int) -> list[int]:
    """Deterministic, valid 15-man squad (2/5/5/3, ≤3 per club, ≤ £100m)."""
    w = world()
    rng = _rng(entry_id, "squad")
    elements = [e for e in w["bootstrap"]["elements"] if e.get("status") != "u" and (e.get("minutes") or 0) > 0]
    need = {1: 2, 2: 5, 3: 5, 4: 3}
    for _attempt in range(200):
        squad: list[dict] = []
        clubs: dict[int, int] = {}
        budget = 1000
        ok = True
        for pos in (4, 3, 2, 1):
            pool = [e for e in elements if e["element_type"] == pos]
            pool.sort(key=lambda e: -(e.get("total_points") or 0))
            pool = pool[:40]
            picked = 0
            tries = 0
            while picked < need[pos] and tries < 400:
                tries += 1
                e = rng.choice(pool[: 10 + picked * 6])
                if e in squad or clubs.get(e["team"], 0) >= 3:
                    continue
                remaining_slots = 15 - len(squad) - 1
                if budget - e["now_cost"] < remaining_slots * 40:
                    continue
                squad.append(e)
                clubs[e["team"]] = clubs.get(e["team"], 0) + 1
                budget -= e["now_cost"]
                picked += 1
            if picked < need[pos]:
                ok = False
                break
        if ok and budget >= 0:
            order = sorted(squad, key=lambda e: e["element_type"])
            return [e["id"] for e in order]
    raise RuntimeError("could not build mock squad")


def _manager_name(entry_id: int) -> tuple[str, str, str]:
    rng = _rng(entry_id, "name")
    if entry_id == MOCK_LEAGUE_MEMBERS[0]:
        return "Nicholas", "Kolakowski", "Klopp Til Klopp"
    return rng.choice(MANAGER_FIRST), rng.choice(MANAGER_LAST), rng.choice(TEAM_WORDS)


def _lineup(squad: list[int], players: dict[int, dict]) -> list[dict]:
    """Starting XI (1-4-4-2 style by points), bench ordered; returns picks list."""
    by_pos: dict[int, list[int]] = {1: [], 2: [], 3: [], 4: []}
    for pid in squad:
        by_pos[players[pid]["element_type"]].append(pid)
    for pos in by_pos:
        by_pos[pos].sort(key=lambda pid: -(players[pid].get("total_points") or 0))
    xi = by_pos[1][:1] + by_pos[2][:4] + by_pos[3][:4] + by_pos[4][:2]
    bench = by_pos[1][1:] + by_pos[2][4:] + by_pos[3][4:] + by_pos[4][2:]
    captain = max(xi, key=lambda pid: float(players[pid].get("form") or 0) + (players[pid].get("total_points") or 0) / 20)
    vice = max((p for p in xi if p != captain), key=lambda pid: players[pid].get("total_points") or 0)
    picks = []
    for i, pid in enumerate(xi + bench, start=1):
        e = players[pid]
        picks.append({
            "element": pid, "position": i,
            "multiplier": 0 if i > 11 else (2 if pid == captain else 1),
            "is_captain": pid == captain, "is_vice_captain": pid == vice,
            "element_type": e["element_type"],
            "selling_price": e["now_cost"] - (1 if (e.get("cost_change_start") or 0) > 1 else 0),
            "purchase_price": e["now_cost"] - (e.get("cost_change_start") or 0),
        })
    return picks


def _history(entry_id: int) -> dict[str, Any]:
    w = world()
    squad = _squad_for(entry_id)
    players = w["players"]
    picks = _lineup(squad, players)
    rng = _rng(entry_id, "hist")
    current = []
    total = 0
    last_played = w["last"]
    for gw in range(1, last_played + 1):
        pts_map = w["gw_points"].get(gw, {})
        pts = sum(pts_map.get(p["element"], 0) * max(p["multiplier"], 0) for p in picks)
        bench = sum(pts_map.get(p["element"], 0) for p in picks if p["multiplier"] == 0)
        pts = int(pts * rng.uniform(0.85, 1.15))
        hit = 4 if rng.random() < 0.12 else 0
        total += pts - hit
        current.append({
            "event": gw, "points": pts, "total_points": total,
            "rank": int(4_000_000 * rng.uniform(0.05, 0.95)),
            "rank_sort": 0, "overall_rank": 0, "percentile_rank": 0,
            "bank": rng.choice([0, 3, 5, 12, 21]), "value": 1000 + gw * rng.randint(1, 4),
            "event_transfers": 1 if hit == 0 and rng.random() < 0.6 else (2 if hit else 0),
            "event_transfers_cost": hit, "points_on_bench": bench,
        })
    # Overall rank: monotone-ish random walk towards a manager-specific level.
    level = rng.uniform(0.03, 0.6) * 12_000_000
    for i, row in enumerate(current):
        row["overall_rank"] = max(1000, int(level * (1.6 - 0.6 * (i + 1) / len(current)) * rng.uniform(0.9, 1.1)))
    chips = []
    if rng.random() < 0.5:
        chips.append({"name": "wildcard", "time": "2026-09-20T10:00:00Z", "event": min(4, last_played)})
    return {
        "current": current,
        "past": [{"season_name": "2025/26", "total_points": rng.randint(1900, 2500),
                  "rank": rng.randint(20_000, 3_000_000)},
                 {"season_name": "2024/25", "total_points": rng.randint(1800, 2450),
                  "rank": rng.randint(20_000, 4_000_000)}],
        "chips": chips,
    }


def _league_entries() -> list[dict]:
    rows = []
    for eid in MOCK_LEAGUE_MEMBERS:
        h = _history(eid)
        first, last, team = _manager_name(eid)
        cur = h["current"][-1] if h["current"] else {"points": 0, "total_points": 0}
        rows.append({"id": eid, "event_total": cur["points"], "player_name": f"{first} {last}",
                     "rank": 0, "last_rank": 0, "rank_sort": 0, "total": cur["total_points"],
                     "entry": eid, "entry_name": team, "has_played": True})
    rows.sort(key=lambda r: -r["total"])
    for i, r in enumerate(rows, start=1):
        r["rank"] = r["rank_sort"] = i
        r["last_rank"] = max(1, i + random.Random(r["entry"]).choice([-1, 0, 0, 1]))
    return rows


def _entry(entry_id: int) -> dict[str, Any]:
    w = world()
    h = _history(entry_id)
    first, last, team = _manager_name(entry_id)
    cur = h["current"][-1] if h["current"] else {}
    standings = _league_entries()
    rank = next((r["rank"] for r in standings if r["entry"] == entry_id), len(standings) // 2)
    rng = _rng(entry_id, "entry")
    return {
        "id": entry_id, "joined_time": "2026-07-20T18:00:00Z", "started_event": 1,
        "favourite_team": rng.randint(1, 20), "player_first_name": first, "player_last_name": last,
        "player_region_id": 162, "player_region_name": "Norway", "player_region_iso_code_short": "NO",
        "player_region_iso_code_long": "NOR", "years_active": 7,
        "summary_overall_points": cur.get("total_points", 0),
        "summary_overall_rank": cur.get("overall_rank", 0),
        "summary_event_points": cur.get("points", 0),
        "summary_event_rank": cur.get("rank", 0),
        "current_event": w["last"], "name": team, "name_change_blocked": False,
        "entered_events": list(range(1, w["last"] + 1)),
        "kit": None, "last_deadline_bank": cur.get("bank", 5),
        "last_deadline_value": cur.get("value", 1000), "last_deadline_total_transfers": 9,
        "leagues": {
            "classic": [
                {"id": MOCK_LEAGUE_ID, "name": MOCK_LEAGUE_NAME, "short_name": None,
                 "created": "2026-07-01T10:00:00Z", "closed": False, "league_type": "x", "scoring": "c",
                 "admin_entry": MOCK_LEAGUE_MEMBERS[0], "start_event": 1, "entry_can_leave": True,
                 "entry_can_admin": False, "entry_can_invite": False, "has_cup": False,
                 "entry_rank": rank, "entry_last_rank": rank, "rank_count": len(standings)},
                {"id": 314, "name": "Overall", "short_name": "overall", "league_type": "s", "scoring": "c",
                 "entry_rank": cur.get("overall_rank", 0), "entry_last_rank": cur.get("overall_rank", 0),
                 "rank_count": 12_400_000},
                {"id": 162, "name": "Norway", "short_name": "region-162", "league_type": "s", "scoring": "c",
                 "entry_rank": max(1, cur.get("overall_rank", 0) // 90), "rank_count": 140_000},
            ],
            "h2h": [], "cup": {"matches": [], "status": {}}, "cup_matches": [],
        },
    }


def _picks(entry_id: int, gw: int) -> dict[str, Any]:
    w = world()
    squad = _squad_for(entry_id)
    picks = _lineup(squad, w["players"])
    h = _history(entry_id)
    row = next((r for r in h["current"] if r["event"] == gw), None) or (h["current"][-1] if h["current"] else {})
    return {"active_chip": None, "automatic_subs": [], "entry_history": row, "picks": picks}


def _live(gw: int) -> dict[str, Any]:
    raw = _raw()
    rows = raw["gw_stats"].get(str(gw), [])
    w = world()
    live_cut = _live_mode() and gw == w["last"]
    started_fixtures = {f["id"] for f in w["fixtures"] if f["event"] == gw and f["started"]}
    agg: dict[int, dict] = {}
    for r in rows:
        if live_cut and r["fixture"] not in started_fixtures:
            continue
        a = agg.setdefault(r["element"], {"stats": {}, "explain": []})
        for k, v in r.items():
            if k in ("element", "fixture", "opponent_team", "was_home", "kickoff_time",
                     "team_h_score", "team_a_score", "value", "selected", "transfers_in",
                     "transfers_out", "transfers_balance", "xP"):
                continue
            if isinstance(v, (int, float)):
                a["stats"][k] = round(a["stats"].get(k, 0) + v, 2)
        ex_stats = [
            {"identifier": "minutes", "points": 2 if r["minutes"] >= 60 else (1 if r["minutes"] else 0),
             "value": r["minutes"]},
            {"identifier": "bps", "points": 0, "value": int(r.get("bps") or 0)},
        ]
        if r.get("bonus") and not live_cut:
            ex_stats.append({"identifier": "bonus", "points": int(r["bonus"]), "value": int(r["bonus"])})
        a["explain"].append({"fixture": r["fixture"], "stats": ex_stats})
    elements = []
    for eid, a in agg.items():
        st = a["stats"]
        for k in ("influence", "creativity", "threat", "ict_index", "expected_goals",
                  "expected_assists", "expected_goal_involvements", "expected_goals_conceded"):
            st[k] = str(st.get(k, 0))
        st["in_dreamteam"] = False
        if live_cut:  # bonus not confirmed while live
            st["total_points"] = st.get("total_points", 0) - st.get("bonus", 0)
            st["bonus"] = 0
        elements.append({"id": eid, "stats": st, "explain": a["explain"], "modified": False})
    return {"elements": elements}


def _element_summary(element_id: int) -> dict[str, Any]:
    w = world()
    raw = _raw()
    e = w["players"].get(element_id)
    if not e:
        return {}
    history = []
    for gw, rows in sorted(raw["gw_stats"].items(), key=lambda kv: int(kv[0])):
        for r in rows:
            if r["element"] != element_id:
                continue
            rec = {k: v for k, v in r.items() if k != "xP"}
            rec["round"] = int(gw)
            for k in ("influence", "creativity", "threat", "ict_index", "expected_goals",
                      "expected_assists", "expected_goal_involvements", "expected_goals_conceded"):
                rec[k] = str(rec.get(k, 0))
            history.append(rec)
    teams = {t["id"]: t for t in w["bootstrap"]["teams"]}
    fixtures = []
    for f in w["fixtures"]:
        if f["finished"] or f["event"] is None:
            continue
        if e["team"] not in (f["team_h"], f["team_a"]):
            continue
        home = f["team_h"] == e["team"]
        fixtures.append({
            "id": f["id"], "code": f["code"], "team_h": f["team_h"], "team_a": f["team_a"],
            "event": f["event"], "finished": False, "minutes": 0, "provisional_start_time": False,
            "kickoff_time": f["kickoff_time"], "event_name": f"Gameweek {f['event']}",
            "is_home": home, "difficulty": f["team_h_difficulty"] if home else f["team_a_difficulty"],
            "team_h_score": None, "team_a_score": None,
            "opponent_short": teams.get(f["team_a"] if home else f["team_h"], {}).get("short_name"),
        })
    return {"fixtures": fixtures, "history": history, "history_past": []}


# ---------------------------------------------------------------- routing --

_ROUTES: list[tuple[re.Pattern, Any]] = []


def _route(pattern: str):
    def deco(fn):
        _ROUTES.append((re.compile(pattern), fn))
        return fn
    return deco


@_route(r"^/api/bootstrap-static/?$")
def _r_bootstrap(_m):
    return world()["bootstrap"]


@_route(r"^/api/fixtures/?$")
def _r_fixtures(_m, params=None):
    fx = world()["fixtures"]
    if params and params.get("event"):
        fx = [f for f in fx if str(f["event"]) == str(params["event"])]
    return fx


@_route(r"^/api/entry/(\d+)/?$")
def _r_entry(m):
    return _entry(int(m.group(1)))


@_route(r"^/api/entry/(\d+)/history/?$")
def _r_history(m):
    return _history(int(m.group(1)))


@_route(r"^/api/entry/(\d+)/event/(\d+)/picks/?$")
def _r_picks(m):
    return _picks(int(m.group(1)), int(m.group(2)))


@_route(r"^/api/entry/(\d+)/transfers/?$")
def _r_transfers(m):
    return []


@_route(r"^/api/leagues-classic/(\d+)/standings/?$")
def _r_league(m):
    lid = int(m.group(1))
    if lid != MOCK_LEAGUE_ID:
        return None
    return {"league": {"id": lid, "name": MOCK_LEAGUE_NAME, "created": "2026-07-01T10:00:00Z",
                       "closed": False, "admin_entry": MOCK_LEAGUE_MEMBERS[0], "scoring": "c"},
            "new_entries": {"has_next": False, "page": 1, "results": []},
            "standings": {"has_next": False, "page": 1, "results": _league_entries()}}


@_route(r"^/api/event/(\d+)/live/?$")
def _r_live(m):
    return _live(int(m.group(1)))


@_route(r"^/api/element-summary/(\d+)/?$")
def _r_summary(m):
    return _element_summary(int(m.group(1))) or None


@_route(r"^/api/event-status/?$")
def _r_status(_m):
    w = world()
    return {"status": [], "leagues": "Updated" if not _live_mode() else "Updating",
            "current_event": w["last"]}


def _handler(request: httpx.Request) -> httpx.Response:
    path = request.url.path
    params = dict(request.url.params)
    for pattern, fn in _ROUTES:
        m = pattern.match(path)
        if not m:
            continue
        try:
            body = fn(m, params) if fn is _r_fixtures else fn(m)
        except Exception as exc:  # surface as 500 like the real API would
            return httpx.Response(500, json={"detail": f"mock error: {exc}"})
        if body is None:
            return httpx.Response(404, json={"detail": "Not found."})
        return httpx.Response(200, json=body)
    return httpx.Response(404, json={"detail": "Not found."})


def transport() -> httpx.MockTransport:
    return httpx.MockTransport(_handler)
