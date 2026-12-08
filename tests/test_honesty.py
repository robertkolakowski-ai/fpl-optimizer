"""Ærlighet: model vs ep_next vs actual, captain catch and 3-GW transfer ROI."""
from __future__ import annotations

import pytest

from fpl_optimizer import predictions_log as pl


@pytest.fixture(autouse=True)
def _isolated(tmp_path, monkeypatch):
    monkeypatch.setenv("FPL_DATA_DIR", str(tmp_path))
    pl.reload()
    yield
    pl.reload()


def test_honesty_metrics_and_roi():
    pl.record_fpl_recommendation(
        5, captain_id=1, captain_name="A", captain_expected=7.0,
        top_transfer={"out_id": 3, "in_id": 4, "out_name": "C", "in_name": "D"},
        optimal_squad_ids=[1, 2, 4, 5], player_predictions={1: [6.0, 5.0], 2: [2.0, 4.0], 3: [3.0, 3.0]},
        ep_captain_id=2, ep_captain_name="B",
    )
    pl.update_fpl_actuals(5, {1: 10, 2: 2, 3: 1, 4: 6, 5: 3})
    pl.update_fpl_actuals(6, {3: 2, 4: 2})
    rep = pl.honesty_report()
    row = rep["rows"][0]
    assert row["settled"] and row["n"] == 3
    assert row["model_mae"] == pytest.approx((4 + 0 + 2) / 3, abs=1e-3)
    assert row["ep_mae"] == pytest.approx((5 + 2 + 2) / 3, abs=1e-3)
    assert row["captain_actual"] == 10 and row["ep_captain_actual"] == 2 and row["captain_top3"]
    assert row["transfer_roi_3gw"] is None and row["transfer_gws_scored"] == 2  # waits for 3 GWs
    pl.update_fpl_actuals(7, {3: 0, 4: 9})
    pl.update_fpl_actuals(7, {3: 0, 4: 9})  # idempotent
    rep = pl.honesty_report()
    assert rep["rows"][0]["transfer_roi_3gw"] == (6 - 1) + 0 + 9
    s = rep["summary"]
    assert s["gws"] == 1 and s["model_better_gws"] == 1 and s["captain_avg"] == 10 and s["ep_captain_avg"] == 2
    assert s["transfer_win_rate"] == 100.0
    assert {b["season"] for b in rep["backtest"]} >= {"2024-25", "2025-26"}


def test_honesty_endpoint_empty_log_still_has_backtests():
    from fpl_optimizer.web import app

    d = app.test_client().get("/api/predictions/honesty").json
    assert d["summary"]["gws"] == 0 and d["rows"] == []
    assert d["backtest"] and d["backtest"][0]["captain"]["model"] is not None
