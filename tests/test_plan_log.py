"""«Godta plan»: storage, whitelist, evaluation and endpoints."""
from __future__ import annotations

import pytest

from fpl_optimizer import db, plan_log


@pytest.fixture(autouse=True)
def _isolated(tmp_path, monkeypatch):
    monkeypatch.setenv("FPL_DATA_DIR", str(tmp_path))
    monkeypatch.delenv("DATABASE_URL", raising=False)
    db.reset_schema_cache()


PLAN = {"moves": [{"out": 1, "in": 2, "out_name": "A", "in_name": "B"}, {"out": 3, "in": "x"}],
        "captain_id": 9, "hit_cost": 4, "expected_gain": 5.5, "evil": "<script>"}


def test_accept_whitelists_and_upserts():
    clean = plan_log.accept(7, 11, PLAN)
    assert clean["moves"] == [{"out": 1, "in": 2, "out_name": "A", "in_name": "B"}]  # bad move dropped
    assert "evil" not in clean and clean["hit_cost"] == 4
    plan_log.accept(7, 11, {"moves": [], "captain_id": 5})
    h = plan_log.history(7)
    assert len(h) == 1 and h[0]["captain_id"] == 5


def test_evaluate_followed_and_deltas():
    plan = plan_log._clean_plan(PLAN)
    picks = {"picks": [{"element": 2}, {"element": 9, "is_captain": True}, {"element": 4}]}
    ev = plan_log.evaluate(plan, picks, {1: 2, 2: 8, 9: 12})
    assert ev["followed"] == "full" and ev["followed_transfers"] == 1 and ev["followed_captain"]
    assert ev["transfer_delta"] == 8 - 2 - 4
    assert ev["captain_delta"] == 0
    ev2 = plan_log.evaluate(plan, {"picks": [{"element": 1}, {"element": 4, "is_captain": True}]}, {1: 2, 2: 8, 9: 12, 4: 3})
    assert ev2["followed"] == "none" and ev2["captain_delta"] == 9
    summ = plan_log.season_summary([{"evaluation": ev}, {"evaluation": ev2}, {"evaluation": None}])
    assert summ["gws"] == 2 and summ["followed_gws"] == 1 and summ["points_from_followed_advice"] == 2


def test_accept_endpoint_only_for_next_gw():
    from fpl_optimizer.web import app

    c = app.test_client()
    r = c.post("/api/plan/accept", json={"team_id": 100001, "gw": 3, "plan": PLAN})
    assert r.status_code == 400
    tok = r.headers.get("X-Owner-Token")
    assert tok  # first write claims the team for this device
    r = c.post("/api/plan/accept", json={"team_id": 100001, "plan": PLAN}, headers={"X-Owner-Token": tok})
    assert r.status_code == 200 and r.json["gw"] == 11
    r = c.post("/api/plan/accept", json={"team_id": 100001, "plan": PLAN})
    assert r.status_code == 403  # another device without the token
    r = c.post("/api/plan/accept", json={"team_id": 100001, "plan": PLAN}, headers={"X-Owner-Token": tok})
    assert r.status_code == 200
    h = c.get("/api/plan/history/100001").json
    assert h["plans"][0]["gw"] == 11 and h["plans"][0]["evaluation"] is None


def test_history_evaluates_finished_gw_against_mock():
    from fpl_optimizer.web import app

    plan_log.accept(100001, 10, {"moves": [{"out": 1, "in": 2}], "captain_id": 4})
    h = app.test_client().get("/api/plan/history/100001").json
    ev = h["plans"][0]["evaluation"]
    assert ev is not None and ev["followed"] in ("full", "partial", "none")
    assert isinstance(ev["transfer_delta"], int)
    assert h["summary"]["gws"] == 1
