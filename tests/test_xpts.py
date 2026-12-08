"""xPts engine: scoring maths, DEFCON, DGW/BGW, availability, real-data sanity."""
from __future__ import annotations

import math
from dataclasses import replace

import pytest

from fpl_optimizer.models import Fixture, Gameweek, Player, Team
from fpl_optimizer.xpts import (
    ASSIST_PTS,
    CS_PTS,
    DEFCON_THRESHOLD,
    GOAL_PTS,
    availability,
    compute_xpts,
    expected_floor_div,
    explain_xpts,
    negbin_sf,
)


# ------------------------------------------------------------ FPL rules --
def test_scoring_tables_match_fpl_rules():
    assert GOAL_PTS == {1: 10, 2: 6, 3: 5, 4: 4}
    assert CS_PTS == {1: 4, 2: 4, 3: 1, 4: 0}
    assert ASSIST_PTS == 3
    assert DEFCON_THRESHOLD[2] == 10 and DEFCON_THRESHOLD[3] == 12 and DEFCON_THRESHOLD[4] == 12


def test_expected_floor_div_matches_bruteforce():
    lam = 2.7
    pmf = [math.exp(-lam) * lam ** k / math.factorial(k) for k in range(40)]
    brute = sum((k // 3) * pk for k, pk in enumerate(pmf))
    assert expected_floor_div(lam, 3, kmax=40) == pytest.approx(brute, rel=1e-9)
    assert expected_floor_div(0, 2) == 0.0


def test_negbin_sf_is_monotone_and_bounded():
    a = negbin_sf(10, 6.0, 4.0)
    b = negbin_sf(10, 9.0, 4.0)
    c = negbin_sf(12, 9.0, 4.0)
    assert 0 < a < b < 1
    assert c < b
    assert negbin_sf(10, 0, 4.0) == 0.0


@pytest.mark.parametrize("status,cop,expected", [
    ("a", None, 1.0), ("a", 100, 1.0), ("d", 75, 0.75), ("d", None, 0.5),
    ("i", None, 0.0), ("s", None, 0.0), ("u", None, 0.0), ("i", 25, 0.25),
])
def test_availability(status, cop, expected):
    p = Player(id=1, name="x", team=1, position=3, cost=5.0, status=status, chance_of_playing=cop)
    assert availability(p) == pytest.approx(expected)


# ------------------------------------------------------- synthetic world --
def _teams() -> dict[int, Team]:
    return {i: Team(id=i, name=f"T{i}", short_name=f"T{i}", code=i, strength=3) for i in range(1, 5)}


def _player(pid: int, team: int, pos: int, **kw) -> Player:
    base = dict(minutes=900, starts=10, goals=2, assists=2, xG=2.0, xA=2.0, clean_sheets=3,
                bonus=5, total_points=50, ep_next=0.0, status="a",
                recent_minutes=[90] * 6, recent_starts=[1] * 6, saves=30,
                defensive_contribution=90, yellow_cards=1)
    base.update(kw)
    return Player(id=pid, name=f"P{pid}", team=team, position=pos, cost=6.0, **base)


def _world(gw_fixtures: dict[int, list[tuple[int, int]]]):
    fixtures, fid = [], 1
    # Some finished history so the team model has data
    for (h, a, hs, as_) in [(1, 2, 2, 0), (3, 4, 1, 1), (2, 3, 0, 1), (4, 1, 1, 2)]:
        fixtures.append(Fixture(id=fid, gameweek=1, home_team=h, away_team=a, home_difficulty=3,
                                away_difficulty=3, finished=True, started=True, home_score=hs, away_score=as_))
        fid += 1
    for gw, pairs in gw_fixtures.items():
        for h, a in pairs:
            fixtures.append(Fixture(id=fid, gameweek=gw, home_team=h, away_team=a, home_difficulty=3,
                                    away_difficulty=3, finished=False, started=False))
            fid += 1
    gws = [Gameweek(id=1, name="GW1", finished=True, is_current=True, is_next=False)] + [
        Gameweek(id=g, name=f"GW{g}", finished=False, is_current=False, is_next=(g == 2)) for g in range(2, 6)]
    return fixtures, gws


def test_dgw_roughly_doubles_and_bgw_is_zero():
    fixtures, gws = _world({2: [(1, 2), (1, 3), (3, 4)], 3: [(2, 3)], 4: [(1, 4), (2, 3)]})
    p1 = _player(1, team=1, pos=3)          # DGW in GW2, blank in GW3
    p4 = _player(2, team=4, pos=3)          # single in GW2
    players = [p1, p4] + [_player(10 + t, team=t, pos=2) for t in (1, 2, 3, 4)]
    from fpl_optimizer.xpts import DEFAULT_PARAMS
    compute_xpts(players, fixtures, gws, _teams(), horizon=3, params=replace(DEFAULT_PARAMS, ep_blend=0.0))
    assert len(p1.xpts_fixtures) == 2
    assert p1.xpts_by_gw[3] == 0.0                         # blank GW
    assert p1.xpts_by_gw[2] > 1.6 * p1.xpts_by_gw[4]       # DGW ≈ 2 × single
    assert p1.xpts_horizon == pytest.approx(sum(p1.xpts_by_gw.values()), abs=0.02)


def test_injured_player_projects_zero_next_gw():
    fixtures, gws = _world({2: [(1, 2), (3, 4)], 3: [(2, 1), (4, 3)]})
    fit = _player(1, team=1, pos=4)
    injured = _player(2, team=1, pos=4, status="i", chance_of_playing=0)
    players = [fit, injured]
    compute_xpts(players, fixtures, gws, _teams(), horizon=2)
    assert injured.xpts == 0.0 and injured.p_avail == 0.0
    assert fit.xpts > 2.0
    # News mostly concerns next GW; later GWs regress partially toward fitness
    assert injured.xpts_by_gw[3] > 0.0


def test_defcon_rewards_high_volume_defenders():
    fixtures, gws = _world({2: [(1, 2), (3, 4)]})
    busy = _player(1, team=1, pos=2, defensive_contribution=130)   # ~13 per 90
    idle = _player(2, team=1, pos=2, defensive_contribution=30)
    compute_xpts([busy, idle], fixtures, gws, _teams(), horizon=1)
    assert busy.xpts_breakdown["defcon"] > 0.8
    assert idle.xpts_breakdown["defcon"] < busy.xpts_breakdown["defcon"] / 4
    assert busy.xpts > idle.xpts


def test_goalkeeper_has_no_goal_threat_dominance_and_gets_saves():
    fixtures, gws = _world({2: [(1, 2), (3, 4)]})
    gk = _player(1, team=1, pos=1, xG=0.0, xA=0.1, goals=0, assists=0, saves=40)
    compute_xpts([gk], fixtures, gws, _teams(), horizon=1)
    bd = gk.xpts_breakdown
    assert bd["saves"] > 0 and bd["goals"] < 0.05 and bd["defcon"] == 0.0


def test_ep_blend_only_affects_next_gw():
    fixtures, gws = _world({2: [(1, 2), (3, 4)], 3: [(2, 1), (4, 3)]})
    from fpl_optimizer.xpts import DEFAULT_PARAMS
    prm = replace(DEFAULT_PARAMS, ep_blend_cap=None)  # uncapped: ep_next may pull up
    a = _player(1, team=1, pos=3, ep_next=12.0)
    compute_xpts([a], fixtures, gws, _teams(), horizon=2, params=prm)
    b = _player(1, team=1, pos=3, ep_next=12.0)
    compute_xpts([b], fixtures, gws, _teams(), horizon=2, params=replace(DEFAULT_PARAMS, ep_blend=0.0))
    assert a.xpts > b.xpts
    assert a.xpts_by_gw[3] == pytest.approx(b.xpts_by_gw[3])


def test_ep_blend_default_only_pulls_down():
    """Default: a hot-streak ep_next can't inflate xPts, but a news-driven low ep_next lowers it."""
    fixtures, gws = _world({2: [(1, 2), (3, 4)]})
    from fpl_optimizer.xpts import DEFAULT_PARAMS
    base = _player(1, team=1, pos=3, ep_next=None)
    compute_xpts([base], fixtures, gws, _teams(), horizon=1, params=replace(DEFAULT_PARAMS, ep_blend=0.0))
    hot = _player(1, team=1, pos=3, ep_next=15.0)
    compute_xpts([hot], fixtures, gws, _teams(), horizon=1)
    cold = _player(1, team=1, pos=3, ep_next=0.5)
    compute_xpts([cold], fixtures, gws, _teams(), horizon=1)
    assert hot.xpts == pytest.approx(base.xpts, abs=0.01)
    assert cold.xpts < base.xpts - 0.3


def test_points_band_is_consistent_with_xpts():
    fixtures, gws = _world({2: [(1, 2), (3, 4)]})
    p = _player(1, team=1, pos=4, xG=6.0)
    compute_xpts([p], fixtures, gws, _teams(), horizon=1)
    from fpl_optimizer.xpts_dist import gw_pmf
    pmf = gw_pmf(p)
    assert sum(pmf.values()) == pytest.approx(1.0, abs=1e-3)
    mean = sum(x * v for x, v in pmf.items())
    assert mean == pytest.approx(p.xpts_model, rel=0.08)
    assert p.xpts_p10 <= p.xpts_p50 <= p.xpts_p90
    assert p.xpts_p90 >= p.xpts + 2  # attackers have a fat right tail
    assert 0 < p.p_haul < 0.5 and 0 < p.p_blank < 1


def test_double_gameweek_band_is_wider():
    single, gws1 = _world({2: [(1, 2), (3, 4)]})
    double, gws2 = _world({2: [(1, 2), (3, 4), (2, 1), (4, 3)]})
    a = _player(1, team=1, pos=3)
    b = _player(1, team=1, pos=3)
    compute_xpts([a], single, gws1, _teams(), horizon=1)
    compute_xpts([b], double, gws2, _teams(), horizon=1)
    assert b.xpts_p90 - b.xpts_p10 > a.xpts_p90 - a.xpts_p10


def test_explain_returns_labelled_components():
    fixtures, gws = _world({2: [(1, 2), (3, 4)]})
    p = _player(1, team=1, pos=4, xG=6.0)
    compute_xpts([p], fixtures, gws, _teams(), horizon=1)
    why = explain_xpts(p)
    assert why and {"key", "label", "points"} <= set(why[0])
    assert abs(why[0]["points"]) >= abs(why[-1]["points"])


# ------------------------------------------------------ real (mock) data --
@pytest.fixture(scope="module")
def real():
    from fpl_optimizer.api import load_data
    players, teams, gameweeks, fixtures, _ = load_data()
    return players, teams, gameweeks, fixtures


def test_real_data_sanity(real):
    players, *_ = real
    active = [p for p in players if p.xpts > 0]
    assert len(active) > 250
    top = max(players, key=lambda p: p.xpts)
    assert 4.0 < top.xpts < 12.0
    assert all(p.xpts == 0 for p in players if p.status in ("i", "s", "u") and not p.chance_of_playing)
    # mean xPts of regular starters should be in a plausible FPL range
    starters = [p for p in players if p.p_start > 0.8]
    mean = sum(p.xpts for p in starters) / len(starters)
    assert 2.5 < mean < 5.5
