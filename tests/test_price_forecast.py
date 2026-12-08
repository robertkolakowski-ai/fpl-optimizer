"""price_forecast: threshold grows with ownership, flagged fall faster, changes reset."""
from __future__ import annotations

from fpl_optimizer.models import Player
from fpl_optimizer.price_forecast import forecast, forecast_player

TOTAL = 10_000_000


def _p(own, tin, tout, status="a", cce=0, cost=7.0, pos=3):
    return Player(id=1, name="X", team=1, position=pos, cost=cost, total_points=0, minutes=0, goals=0, assists=0,
                  clean_sheets=0, bonus=0, form=0, points_per_game=0, xG=0, xA=0, ict_index=0,
                  selected_by_percent=own, transfers_in_event=tin, transfers_out_event=tout, status=status,
                  cost_change_event=cce)


def test_same_transfers_move_low_owned_player_more():
    lo = forecast_player(_p(2.0, 60_000, 0), TOTAL)
    hi = forecast_player(_p(40.0, 60_000, 0), TOTAL)
    assert lo["direction"] == hi["direction"] == "rise"
    assert lo["progress"] > hi["progress"]
    assert lo["label"] == "tonight"


def test_flagged_players_fall_faster_and_floor_price_cannot_fall():
    ok = forecast_player(_p(10.0, 0, 30_000), TOTAL)
    inj = forecast_player(_p(10.0, 0, 30_000, status="i"), TOTAL)
    assert inj["progress"] > ok["progress"]
    floor = forecast_player(_p(10.0, 0, 500_000, cost=4.5), TOTAL)
    assert floor["progress"] == 0 and floor["label"] == "unlikely"


def test_change_already_made_consumes_threshold():
    before = forecast_player(_p(5.0, 50_000, 0), TOTAL)
    after = forecast_player(_p(5.0, 50_000, 0, cce=1), TOTAL)
    assert abs(after["progress"] - max(0, before["progress"] - 1)) < 0.011


def test_forecast_sorted_and_filtered():
    a, b = _p(2.0, 80_000, 0), _p(30.0, 1000, 0)
    b.id = 2
    rows = forecast([a, b], TOTAL)
    assert [r["id"] for r in rows] == [1, 2]
    assert [r["id"] for r in forecast([a, b], TOTAL, ids={2})] == [2]
