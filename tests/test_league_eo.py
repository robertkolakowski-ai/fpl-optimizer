"""EO-aware captaincy: EO cancels in the mean but drives the spread."""
from __future__ import annotations

import pytest

from fpl_optimizer.league_intel import eo_captain_options, league_eo
from fpl_optimizer.models import Player


def _p(id, xpts, sd):
    p = Player(id=id, name=f"P{id}", team=1, position=3, cost=8.0, total_points=0, minutes=0, goals=0, assists=0,
               clean_sheets=0, bonus=0, form=0, points_per_game=0, xG=0, xA=0, ict_index=0, selected_by_percent=0)
    p.xpts, p.xpts_sd = xpts, sd
    return p


def test_league_eo_uses_multipliers():
    picks = {1: {"picks": [{"element": 10, "multiplier": 2}, {"element": 11, "multiplier": 1}]},
             2: {"picks": [{"element": 10, "multiplier": 3}, {"element": 12, "multiplier": 0}]}}
    eo = league_eo(picks)
    assert eo[10] == pytest.approx(2.5) and eo[11] == pytest.approx(0.5) and eo[12] == 0


def test_eo_cancels_in_mean_but_safe_pick_has_lower_spread():
    template, diff = _p(1, 6.0, 4.0), _p(2, 5.8, 4.0)
    filler = [_p(i, 3.0, 2.0) for i in range(3, 12)]
    xi = [template, diff] + filler
    eo = {1: 1.9, 2: 0.05}  # league captains the template player, nobody owns the differential
    res = eo_captain_options(xi, eo, {p.id: p for p in xi}, candidates=2)
    by = {o["player_id"]: o for o in res["options"]}
    assert by[1]["rel_mean"] - by[2]["rel_mean"] == pytest.approx(0.2, abs=0.01)  # = xPts difference
    assert by[1]["rel_sd"] < by[2]["rel_sd"]
    assert res["max_ev"] == 1 and res["safe"] == 1 and res["differential"] == 2
