"""Live-GW engine: bonus projection, autosubs, captain→vice, live league table."""
from __future__ import annotations

from types import SimpleNamespace as NS

from fpl_optimizer import live_gw


def _el(pid, fixture, mins, bps, pts, bonus=0):
    ex = [{"identifier": "minutes", "value": mins}, {"identifier": "bps", "value": bps}]
    if bonus:
        ex.append({"identifier": "bonus", "value": bonus})
    return {"id": pid, "stats": {"minutes": mins, "bps": bps, "total_points": pts, "bonus": bonus},
            "explain": [{"fixture": fixture, "stats": ex}]}


def test_projected_bonus_ties_and_confirmed_fixtures():
    live = {"elements": [
        _el(1, 10, 90, 40, 8), _el(2, 10, 90, 40, 6), _el(3, 10, 90, 30, 2), _el(4, 10, 0, 0, 0),
        _el(5, 11, 90, 50, 9, bonus=3), _el(6, 11, 90, 20, 2),  # fixture 11 already confirmed
    ]}
    b = live_gw.projected_bonus(live)
    assert b == {1: 3, 2: 3, 3: 1}  # tie for 1st → both 3, next is rank 3 → 1 (FPL rule)
    assert 5 not in b and 6 not in b


def _picks(captain=1, vice=2, chip=None, hits=0):
    # positions 1..15; ids == positions. pos: 1 GK, 2-5 DEF, 6-9 MID, 10-11 FWD, 12 GK, 13 DEF, 14 MID, 15 FWD
    return {"active_chip": chip, "entry_history": {"event_transfers_cost": hits},
            "picks": [{"element": i, "position": i, "is_captain": i == captain, "is_vice_captain": i == vice}
                      for i in range(1, 16)]}


POS = {1: 1, 2: 2, 3: 2, 4: 2, 5: 2, 6: 3, 7: 3, 8: 3, 9: 3, 10: 4, 11: 4, 12: 1, 13: 2, 14: 3, 15: 4}
TEAM = {i: i for i in range(1, 16)}


def _states(done=(), pending=()):
    return {t: ("pending" if t in pending else "done") for t in range(1, 16)} | {t: "done" for t in done}


def test_autosub_respects_formation_and_bench_order():
    # DEF 2 did not play; only 3 DEF would remain if… we drop DEF 2 and 3 → need a DEF from bench (13)
    live = {i: {"minutes": 90, "total_points": 2} for i in range(1, 16)}
    live[2] = live[3] = {"minutes": 0, "total_points": 0}
    live[13] = {"minutes": 90, "total_points": 6}
    live[14] = {"minutes": 90, "total_points": 5}
    res = live_gw.project_team(_picks(captain=6, vice=7), live, {}, TEAM, POS, _states())
    subs = [(s["out"], s["in"]) for s in res["autosubs"]]
    # first out (2) → first eligible bench (13 DEF keeps formation, 12 is GK so skipped)
    # second out (3) → 14 MID would leave 3 DEF? 4,5,13 = 3 DEF → valid
    assert subs == [(2, 13), (3, 14)]
    assert res["projected_points"] == 2 * 8 + 2 + 6 + 5 + 2  # 9 starters à 2 (captain 6 doubled) + subs


def test_captain_out_vice_gets_armband_and_bench_boost_counts_all():
    live = {i: {"minutes": 90, "total_points": 3} for i in range(1, 16)}
    live[10] = {"minutes": 0, "total_points": 0}
    res = live_gw.project_team(_picks(captain=10, vice=11), live, {11: 2}, TEAM, POS, _states())
    assert res["effective_captain_id"] == 11
    assert res["projected_bonus"] == 4  # vice doubled incl. bonus
    bb = live_gw.project_team(_picks(chip="bboost", hits=4), live, {}, TEAM, POS, _states())
    assert bb["autosubs"] == [] and bb["live_points"] == 14 * 3 + 3 - 4  # captain 1 doubled


def test_pending_player_is_not_subbed():
    live = {i: {"minutes": 90, "total_points": 2} for i in range(1, 16)}
    live[6] = {"minutes": 0, "total_points": 0}
    res = live_gw.project_team(_picks(), live, {}, TEAM, POS, _states(pending=(6,)))
    assert res["autosubs"] == [] and res["yet_to_play"] == 1


def test_team_states_and_league_table():
    fx = [NS(gameweek=5, home_team=1, away_team=2, started=True, finished=True),
          NS(gameweek=5, home_team=3, away_team=4, started=True, finished=False),
          NS(gameweek=5, home_team=5, away_team=6, started=False, finished=False)]
    st = live_gw.team_states(fx, 5)
    assert st[1] == "done" and st[3] == "live" and st[5] == "pending" and 7 not in st
    rows = [{"entry": 1, "rank": 1, "total": 500, "event_total": 40},
            {"entry": 2, "rank": 2, "total": 495, "event_total": 30}]
    proj = {1: {"projected_points": 41, "yet_to_play": 0, "effective_captain_id": 9},
            2: {"projected_points": 50, "yet_to_play": 2, "effective_captain_id": 9}}
    t = live_gw.league_live(rows, {1: 1, 2: 2}, lambda pk: proj[pk], you=2)
    assert [r["entry"] for r in t["rows"]] == [2, 1]
    assert t["your_live_rank"] == 1 and t["your_movement"] == 1


def test_live_summary_endpoint_in_live_mock(monkeypatch, tmp_path):
    monkeypatch.setenv("FPL_MOCK_LIVE", "1")
    from fpl_optimizer import mock_fpl
    mock_fpl._world.cache_clear()
    from fpl_optimizer import web
    web._cache.clear() if hasattr(web._cache, "clear") else None
    try:
        r = web.app.test_client().get("/api/live/100001/summary?league_id=9001")
        assert r.status_code == 200
        d = r.json
        assert d["is_live"] is True and d["poll_seconds"] == 60
        assert d["projected_points"] == d["live_points"] + d["projected_bonus"]
        assert d["league"]["rows"] and d["league"]["your_live_rank"]
    finally:
        mock_fpl._world.cache_clear()
        web._cache.clear() if hasattr(web._cache, "clear") else None


def test_bonus_tie_rules():
    f = live_gw._project_bonus_with_ties
    assert f([{"bps": 30}, {"bps": 30}, {"bps": 20}]) == [3, 3, 1]
    assert f([{"bps": 40}, {"bps": 30}, {"bps": 30}, {"bps": 10}]) == [3, 2, 2, 0]
    assert f([{"bps": 30}] * 3 + [{"bps": 5}]) == [3, 3, 3, 0]
    assert f([{"bps": 9}, {"bps": 8}, {"bps": 7}, {"bps": 7}]) == [3, 2, 1, 1]
