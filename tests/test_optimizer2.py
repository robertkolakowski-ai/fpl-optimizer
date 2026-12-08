"""Optimizer 2.0: xPts objective, captain, transfers, multi-GW planner, chips, FT replay."""
from __future__ import annotations

import copy

import pytest

from fpl_optimizer import chip_mc
from fpl_optimizer.api import estimate_free_transfers
from fpl_optimizer.models import Squad
from fpl_optimizer.optimizer import (
    MAX_PER_TEAM,
    _select_starting,
    next_gw_xpts,
    optimize_transfers,
    select_squad,
)
from fpl_optimizer.planner import PlanInput, plan_to_rows


@pytest.fixture(scope="module")
def world():
    from fpl_optimizer.api import load_data
    players, teams, gameweeks, fixtures, _ = load_data()
    return players, teams, gameweeks, fixtures


def _valid(squad: Squad, budget: float):
    assert len(squad.players) == 15 and len(squad.starting) == 11 and len(squad.bench) == 4
    assert squad.total_cost <= budget + 1e-6
    counts = {}
    for p in squad.players:
        counts[p.team] = counts.get(p.team, 0) + 1
    assert max(counts.values()) <= MAX_PER_TEAM
    assert [sum(p.position == k for p in squad.players) for k in (1, 2, 3, 4)] == [2, 5, 5, 3]


def test_captain_is_best_next_gw_starter(world):
    players, *_ = world
    sq = select_squad(players, 100.0)
    _valid(sq, 100.0)
    cap = next(p for p in sq.starting if p.id == sq.captain_id)
    assert next_gw_xpts(cap) == pytest.approx(max(next_gw_xpts(p) for p in sq.starting))
    assert sq.vice_captain_id != sq.captain_id


def test_squad_beats_naive_template(world):
    players, *_ = world
    sq = select_squad(players, 100.0, horizon=1)
    naive = select_squad(sorted(players, key=lambda p: -p.selected_by_percent)[:120], 100.0, horizon=1)
    assert sum(p.xpts for p in sq.starting) >= sum(p.xpts for p in naive.starting) - 1e-6


def test_bench_is_weighted_low(world):
    players, *_ = world
    sq = select_squad(players, 100.0)
    assert sum(p.cost for p in sq.bench) < sum(p.cost for p in sq.starting) / 11 * 4


def test_lock_and_exclude(world):
    players, *_ = world
    best = max(players, key=lambda p: p.xpts_horizon)
    cheap = min((p for p in players if p.position == 3 and p.xpts > 1), key=lambda p: p.cost)
    sq = select_squad(players, 100.0, lock_ids={cheap.id}, exclude_ids={best.id})
    ids = {p.id for p in sq.players}
    assert cheap.id in ids and best.id not in ids


def test_select_starting_valid_formation(world):
    players, *_ = world
    sq = select_squad(players, 100.0)
    s2 = Squad(players=list(sq.players))
    _select_starting(s2)
    assert len(s2.starting) == 11 and s2.captain_id in {p.id for p in s2.starting}


def test_optimize_transfers_respects_budget_and_hits(world):
    players, *_ = world
    cur = [copy.copy(p) for p in select_squad(players, 88.0, horizon=1).players]
    res = optimize_transfers(cur, players, bank=0.5, free_transfers=1, max_transfers=2, horizon=4)
    assert res and res[0].net_gain == max(r.net_gain for r in res)
    by_n = {r.n_transfers: r for r in res}
    assert by_n[0].hit_cost == 0 and by_n[0].gross_gain == pytest.approx(0.0, abs=1e-6)
    if 2 in by_n:
        assert by_n[2].hit_cost == 4
    for r in res:
        assert r.bank_after >= -1e-6
        for m in r.moves:
            assert m.out.position == m.inn.position


def test_multi_gw_planner_banks_and_plans(world):
    players, _, gameweeks, _ = world
    cur = [copy.copy(p) for p in select_squad(players, 90.0, horizon=1).players]
    rows = plan_to_rows(PlanInput(squad=cur, players=players, gameweeks=gameweeks, bank=3.0,
                                  free_transfers=1, horizon=4, risk_profile="balanced"))
    assert len(rows) == 4
    for r in rows:
        assert 0 <= r["free_transfers"] <= 5 and r["captain"]
    safe = plan_to_rows(PlanInput(squad=cur, players=players, gameweeks=gameweeks, bank=3.0,
                                  free_transfers=1, horizon=4, risk_profile="safe"))
    assert all(r["hit_cost"] == 0 for r in safe)


@pytest.mark.parametrize("history,expected", [
    ({"current": []}, 1),
    ({"current": [{"event": 1, "event_transfers": 0}]}, 1),
    ({"current": [{"event": 1, "event_transfers": 0}, {"event": 2, "event_transfers": 0}]}, 2),
    ({"current": [{"event": e, "event_transfers": 0} for e in range(1, 10)]}, 5),
    ({"current": [{"event": 1, "event_transfers": 0}, {"event": 2, "event_transfers": 0},
                  {"event": 3, "event_transfers": 3}]}, 1),
    ({"current": [{"event": 1, "event_transfers": 0}, {"event": 2, "event_transfers": 0},
                  {"event": 3, "event_transfers": 9}], "chips": [{"name": "wildcard", "event": 3}]}, 3),
])
def test_estimate_free_transfers(history, expected):
    assert estimate_free_transfers(history) == expected


def test_all_chips_doubled_and_half_windows():
    assert set(chip_mc.CHIP_NAMES_DEFAULT) == {"WC1", "FH1", "BB1", "TC1", "WC2", "FH2", "BB2", "TC2"}
    assert chip_mc._chip_allowed_in_gw("TC1", 19) and not chip_mc._chip_allowed_in_gw("TC1", 20)
    assert chip_mc._chip_allowed_in_gw("BB2", 20) and not chip_mc._chip_allowed_in_gw("BB2", 19)
    avail = chip_mc.available_chip_codes([{"name": "3xc", "event": 5}, {"name": "wildcard", "event": 25}])
    assert "TC1" not in avail and "WC2" not in avail and "TC2" in avail and "WC1" in avail


def test_chip_mc_runs_on_real_data(world):
    players, _, gameweeks, fixtures = world
    rem = [g.id for g in gameweeks if not g.finished]
    r = chip_mc.simulate_chips(players, rem, fixtures, gameweeks, n_simulations=60)
    assert set(r["chips"]) == set(chip_mc.CHIP_NAMES_DEFAULT)
    for c, v in r["chips"].items():
        if v["best_gw"] is not None:
            assert chip_mc._chip_allowed_in_gw(c, v["best_gw"])


def test_chip_mc_is_ex_ante_not_hindsight(world):
    """Regression: gains must be expectations of the planned GW, not the
    average of hindsight-best GWs (which inflated BB to ~27)."""
    players, _, gameweeks, fixtures = world
    rem = [g.id for g in gameweeks if not g.finished]
    r = chip_mc.simulate_chips(players, rem, fixtures, gameweeks, n_simulations=200)
    for code, v in r["chips"].items():
        if v["best_gw"] is None:
            continue
        planned = next(x for x in v["by_gw"] if x["gw"] == v["best_gw"])
        # MC mean of the realised plan ≈ ex-ante expectation (BB/TC are linear)
        if code.startswith(("BB", "TC")):
            assert abs(v["expected_gain"] - planned["expected_gain"]) < 0.15 * planned["expected_gain"] + 0.5
        assert v["gain_p10"] <= v["expected_gain"] <= v["gain_p90"] + 1e-9
        assert v["advice"] in ("plan", "wait")
    bb = r["chips"]["BB1"]["expected_gain"]
    assert bb < 4 * 6.5, "a 4-man bench cannot be expected to outscore four premium starters"


def test_planner_hold_plan_feasible_for_weak_squad(world):
    """Regression: captain candidates were restricted to the top-10, which made
    the no-transfer baseline infeasible for squads without any of them — and
    every 'gain' then equalled the whole XI score."""
    from fpl_optimizer.planner import plan
    players, _, gameweeks, _ = world
    cheap = sorted([p for p in players if p.minutes > 0], key=lambda p: p.cost)
    squad, per_team, need = [], {}, {1: 2, 2: 5, 3: 5, 4: 3}
    for p in cheap:
        if need[p.position] and per_team.get(p.team, 0) < 3:
            squad.append(copy.copy(p))
            need[p.position] -= 1
            per_team[p.team] = per_team.get(p.team, 0) + 1
    assert len(squad) == 15
    inp = PlanInput(squad=squad, players=players, gameweeks=gameweeks, bank=0.0, free_transfers=1, horizon=3)
    hold = plan(inp, allow_transfers=False)
    assert hold["status"] == "optimal"
    for g in hold["gws"]:
        assert len(g["xi"]) == 11 and g["captain"] is not None
    rows = plan_to_rows(inp)
    for r in rows:
        assert r["expected_points_gain"] < 40, "gain must be relative to holding, not the whole XI"


def test_best_xi_is_legal_and_hold_incumbent_is_feasible(world):
    """The MIP start must satisfy every constraint, otherwise HiGHS silently drops it."""
    from fpl_optimizer.planner import _best_xi

    players, _, gameweeks, _ = world
    squad = select_squad(players, budget=100.0).players
    xi = _best_xi(squad, lambda p: p.xpts)
    pos = [p.position for p in xi]
    assert len(xi) == 11 and pos.count(1) == 1 and pos.count(2) >= 3 and pos.count(3) >= 2 and pos.count(4) >= 1
    import highspy

    seen = {}
    orig = highspy.Highs.setSolution

    def spy(self, sol):
        r = orig(self, sol)
        seen["status"] = r
        return r

    highspy.Highs.setSolution = spy
    try:
        from fpl_optimizer.planner import plan

        res = plan(PlanInput(squad=[copy.copy(p) for p in squad], players=players, gameweeks=gameweeks,
                             bank=1.0, free_transfers=1, horizon=3))
    finally:
        highspy.Highs.setSolution = orig
    assert res["status"] == "optimal"
    assert "status" in seen and seen["status"] == highspy.HighsStatus.kOk


def test_chip_windows_follow_bootstrap():
    """Windows come from bootstrap['chips'], not a hard-coded GW19 split."""
    boot = [{"name": "bboost", "number": 1, "start_event": 1, "stop_event": 16},
            {"name": "bboost", "number": 2, "start_event": 17, "stop_event": 38},
            {"name": "3xc", "number": 1, "start_event": 1, "stop_event": 38},
            {"name": "manager", "number": 1, "start_event": 23, "stop_event": 38}]
    w = chip_mc.windows_from_bootstrap(boot)
    assert w == {"BB1": (1, 16), "BB2": (17, 38), "TC1": (1, 38)}
    assert chip_mc.unsupported_chips(boot) == ["manager"]
    assert chip_mc._chip_allowed_in_gw("BB2", 17, w) and not chip_mc._chip_allowed_in_gw("BB1", 17, w)
    # a BB played in GW17 consumes the second copy under these rules
    assert chip_mc.available_chip_codes([{"name": "bboost", "event": 17}], w) == ["BB1", "TC1"]
    assert chip_mc.windows_from_bootstrap([]) == chip_mc.DEFAULT_WINDOWS


def test_chip_mc_respects_custom_windows(world):
    players, _, gameweeks, fixtures = world
    remaining = [g.id for g in gameweeks if not g.finished]
    lo = remaining[0]
    w = {"BB1": (lo, lo + 2), "TC1": (lo, 38)}
    r = chip_mc.simulate_chips(players, remaining, fixtures, gameweeks, n_simulations=60, windows=w)
    assert set(r["chips"]) == {"BB1", "TC1"}
    assert lo <= r["plan"]["BB1"] <= lo + 2
    assert r["plan"]["BB1"] != r["plan"]["TC1"]  # same set → one chip per GW
