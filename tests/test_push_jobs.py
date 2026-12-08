"""push_jobs: deadline window, injury/price dedupe, silent price seeding, prefs opt-out."""
from __future__ import annotations

import dataclasses
from datetime import datetime, timedelta, timezone

import pytest

from fpl_optimizer import db, push_jobs
from fpl_optimizer.models import Gameweek, Player

NOW = datetime(2026, 12, 11, 12, 0, tzinfo=timezone.utc)


@pytest.fixture(autouse=True)
def _isolated(tmp_path, monkeypatch):
    monkeypatch.setenv("FPL_DATA_DIR", str(tmp_path))
    monkeypatch.delenv("DATABASE_URL", raising=False)
    db.reset_schema_cache()


def _p(id, name, cost=6.0, xpts=4.0, status="a", cop=None, news=""):
    return Player(id=id, name=name, team=1, position=3, cost=cost, total_points=0, minutes=0, goals=0,
                  assists=0, clean_sheets=0, bonus=0, form=0, points_per_game=0, xG=0, xA=0, ict_index=0,
                  selected_by_percent=0, status=status, chance_of_playing=cop, news=news, xpts=xpts)


def _gws(hours_to_deadline: float):
    dl = (NOW + timedelta(hours=hours_to_deadline)).isoformat().replace("+00:00", "Z")
    return [Gameweek(id=15, name="Gameweek 15", finished=False, is_current=False, is_next=True, deadline_time=dl)]


class Sender:
    def __init__(self):
        self.calls = []

    def __call__(self, tid, payload):
        self.calls.append((tid, payload))
        return {"sent": 1, "failed": 0}


def _run(kind, squad, players=None, gws=None, prefs=None, watched=None, send=None, now=NOW):
    send = send or Sender()
    res = push_jobs.run(kind, [7], players=players or squad, gameweeks=gws or _gws(10),
                        load_squad=lambda _t: squad, load_watched=lambda _t: watched or [],
                        load_prefs=lambda _t: prefs or {}, send=send, now=now)
    return res, send


def test_deadline_only_inside_window_and_once():
    squad = [_p(1, "Haaland", xpts=6.1), _p(2, "Saka", xpts=4.0)]
    res, s = _run("deadline", squad, gws=_gws(40))
    assert res["notified"] == 0 and res["reason"]
    res, s = _run("deadline", squad, gws=_gws(20))
    assert res["notified"] == 1 and "Haaland" in s.calls[0][1]["body"]
    res, s = _run("deadline", squad, gws=_gws(19))
    assert res["notified"] == 0  # dedupe per GW


def test_injury_notifies_on_flag_change_only():
    squad = [_p(1, "Saka", status="d", cop=50, news="Hamstring")]
    res, s = _run("injury", squad)
    assert res["notified"] == 1 and "Saka" in s.calls[0][1]["body"] and "Hamstring" in s.calls[0][1]["body"]
    res, _ = _run("injury", squad)
    assert res["notified"] == 0
    squad = [dataclasses.replace(squad[0], status="i", chance_of_playing=0)]
    res, _ = _run("injury", squad)
    assert res["notified"] == 1


def test_price_first_sighting_is_silent_then_moves_notify():
    squad = [_p(1, "Saka", cost=10.0)]
    res, _ = _run("price", squad)
    assert res["notified"] == 0
    moved = [_p(1, "Saka", cost=10.1)]
    res, s = _run("price", moved)
    assert res["notified"] == 1 and "↑" in s.calls[0][1]["body"]
    res, _ = _run("price", moved)
    assert res["notified"] == 0


def test_price_includes_watchlist():
    squad = [_p(1, "Saka", cost=10.0)]
    pool = squad + [_p(9, "Palmer", cost=10.5)]
    _run("price", squad, players=pool, watched=[9])
    pool2 = squad + [_p(9, "Palmer", cost=10.4)]
    res, s = _run("price", squad, players=pool2, watched=[9])
    assert res["notified"] == 1 and "Palmer ↓" in s.calls[0][1]["body"]


def test_prefs_opt_out():
    squad = [_p(1, "Saka", status="i", cop=0)]
    res, s = _run("injury", squad, prefs={"push_injury": False})
    assert res["skipped"] == 1 and not s.calls


def test_cron_push_endpoint_dry_run(tmp_path, monkeypatch):
    from fpl_optimizer.web import app

    c = app.test_client()
    r = c.post("/api/cron/push/bogus", json={})
    assert r.status_code == 400
    r = c.post("/api/cron/push/injury", json={"dry_run": True, "team_ids": [100001]})
    assert r.status_code == 200 and r.json["ok"] and r.json["checked"] == 1


def test_shared_cache_and_precompute_warm_chip_mc_and_rank_sim(monkeypatch):
    from fpl_optimizer import web

    monkeypatch.setenv("CRON_TOKEN", "tok")
    c = web.app.test_client()
    r = c.post("/api/cron/precompute", json={"team_ids": [100001]}, headers={"X-Cron-Token": "tok"})
    assert r.status_code == 200 and r.json["warmed"] == 1, r.json
    r1 = c.get("/api/chips/monte-carlo?n=300&user_id=100001")
    assert r1.status_code == 200 and r1.headers.get("X-Cache") == "hit"
    r2 = c.get("/api/rank-simulation/100001?horizon=5&sims=2000&hits=0")
    assert r2.status_code == 200 and r2.headers.get("X-Cache") == "hit"
    # unknown params bypass the cache; fresh=1 recomputes
    assert c.get("/api/rank-simulation/100001?captain_id=4").headers.get("X-Cache") is None
    assert c.get("/api/chips/monte-carlo?user_id=100001&fresh=1").headers.get("X-Cache") is None
