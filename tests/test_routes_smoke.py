"""Every GET route must answer without a 5xx against the offline mock API."""
from __future__ import annotations

import pytest

from fpl_optimizer import mock_fpl
from fpl_optimizer.web import app

USER = "100001"
LEAGUE = "9001"
VALUES = {
    "user_id": USER, "team_id": USER, "league_id": LEAGUE, "player_id": "427",
    "gw": "11", "team_name": "Arsenal", "rival_id": "100002",
}
SKIP = {"/api/compare"}


def _routes() -> list[str]:
    fx = [f for f in mock_fpl.world()["fixtures"] if f["event"] == 11]
    vals = {**VALUES, "match_id": str(fx[0]["id"]) if fx else "1"}
    urls = []
    for rule in sorted(app.url_map.iter_rules(), key=lambda r: r.rule):
        if "GET" not in rule.methods or rule.endpoint == "static" or rule.rule in SKIP:
            continue
        url = rule.rule
        for a in rule.arguments:
            url = url.replace(f"<int:{a}>", vals.get(a, "1")).replace(f"<{a}>", vals.get(a, "1"))
        if url.startswith("/api/users/history"):
            url += "?ids=100001,100002"
        urls.append(url)
    return urls


@pytest.fixture(scope="module")
def client():
    app.config["TESTING"] = True
    return app.test_client()


@pytest.mark.parametrize("url", _routes())
def test_get_route_no_server_error(client, url):
    r = client.get(url)
    assert r.status_code < 500, f"{url} -> {r.status_code}: {r.get_data(as_text=True)[:300]}"


def test_captain_picks_are_xpts_ranked(client):
    data = client.get(f"/api/captain-picks?user_id={USER}").get_json()
    assert data["metric"] == "xpts" and data["scope"] == "squad"
    xs = [p["xpts"] for p in data["picks"]]
    assert xs == sorted(xs, reverse=True)


def test_optimize_returns_valid_squad_and_plan(client):
    r = client.post("/api/optimize", json={"budget": 100, "lookahead": 4, "user_id": USER})
    assert r.status_code == 200, r.get_data(as_text=True)[:300]
    d = r.get_json()
    sq = d["squad"]
    assert len(sq["starting"]) == 11 and len(sq["bench"]) == 4
    assert sq["captain_id"] in {p["id"] for p in sq["starting"]}
    assert sq["total_cost"] <= 100.0 + 1e-6
    plans = d["user_team"]["plans"]
    assert plans and {p["n_transfers"] for p in plans} >= {0, 1}
    assert d["user_team"]["best_plan"]["net_gain"] >= max(p["net_gain"] for p in plans) - 1e-9


def test_multi_gw_plan_shape(client):
    d = client.get(f"/api/multi-gw/{USER}?horizon=4&profile=balanced").get_json()
    assert "plan" in d and len(d["plan"]) == 4
    for row in d["plan"]:
        assert {"gameweek", "free_transfers", "transfers", "captain", "hit_cost"} <= set(row)
        assert 0 <= row["free_transfers"] <= 5
