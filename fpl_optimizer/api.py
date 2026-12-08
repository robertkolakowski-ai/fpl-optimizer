from __future__ import annotations

import copy
import os

import httpx

from .models import Fixture, Gameweek, Player, Team

BASE_URL = os.environ.get("FPL_API_BASE", "https://fantasy.premierleague.com/api").rstrip("/")
USER_AGENT = "fpl-optimizer (+https://fpl.kolakowski.no)"


def make_client(timeout: float = 30.0) -> httpx.Client:
    """Single factory for every FPL HTTP call in the app.

    - FPL_MOCK=1 routes all requests to the offline fixture API (tests, CI, agents).
    - Retries transient connection errors; sets a polite User-Agent.
    Never construct ``httpx.Client`` for FPL elsewhere — use this.
    """
    from . import mock_fpl

    headers = {"User-Agent": USER_AGENT}
    if mock_fpl.enabled():
        return httpx.Client(transport=mock_fpl.transport(), timeout=timeout, headers=headers,
                            base_url="https://fantasy.premierleague.com")
    transport = httpx.HTTPTransport(retries=2)
    return httpx.Client(timeout=timeout, headers=headers, transport=transport, follow_redirects=True)


def fetch_element_summary(client: httpx.Client, player_id: int) -> dict:
    resp = client.get(f"{BASE_URL}/element-summary/{player_id}/")
    resp.raise_for_status()
    return resp.json()


def fetch_bootstrap(client: httpx.Client) -> dict:
    resp = client.get(f"{BASE_URL}/bootstrap-static/")
    resp.raise_for_status()
    return resp.json()


def fetch_fixtures(client: httpx.Client) -> list[dict]:
    resp = client.get(f"{BASE_URL}/fixtures/")
    resp.raise_for_status()
    return resp.json()


def parse_teams(data: dict) -> dict[int, Team]:
    teams = {}
    for t in data["teams"]:
        teams[t["id"]] = Team(
            id=t["id"],
            name=t["name"],
            short_name=t["short_name"],
            code=t.get("code", 0),
            strength=t.get("strength") or 3,
            strength_attack_home=t.get("strength_attack_home") or 0,
            strength_attack_away=t.get("strength_attack_away") or 0,
            strength_defence_home=t.get("strength_defence_home") or 0,
            strength_defence_away=t.get("strength_defence_away") or 0,
        )
    return teams


def parse_gameweeks(data: dict) -> list[Gameweek]:
    return [
        Gameweek(
            id=gw["id"],
            name=gw["name"],
            finished=gw["finished"],
            is_current=gw["is_current"],
            is_next=gw["is_next"],
            deadline_time=gw.get("deadline_time"),
        )
        for gw in data["events"]
    ]


def parse_players(data: dict) -> list[Player]:
    players = []
    for e in data["elements"]:
        # Skip truly unavailable players (status 'u' = unavailable/left league)
        # Keep injured ('i'), suspended ('s'), doubtful ('d') — they're still valid squad picks
        if e.get("status") == "u":
            continue

        p = Player(
            id=e["id"],
            name=e.get("web_name", "Unknown"),
            team=e["team"],
            position=e["element_type"],
            cost=e["now_cost"] / 10.0,
            total_points=e.get("total_points", 0),
            minutes=e.get("minutes", 0),
            goals=e.get("goals_scored", 0),
            assists=e.get("assists", 0),
            clean_sheets=e.get("clean_sheets", 0),
            goals_conceded=e.get("goals_conceded", 0),
            bonus=e.get("bonus", 0),
            form=float(e.get("form", 0)),
            points_per_game=float(e.get("points_per_game", 0)),
            xG=float(e.get("expected_goals", 0)),
            xA=float(e.get("expected_assists", 0)),
            ict_index=float(e.get("ict_index", 0)),
            photo=e.get("photo", "").replace(".jpg", ""),
            selected_by_percent=float(e.get("selected_by_percent", 0)),
            transfers_in_event=e.get("transfers_in_event", 0),
            transfers_out_event=e.get("transfers_out_event", 0),
            cost_change_event=e.get("cost_change_event", 0),
            news=e.get("news", ""),
            chance_of_playing=e.get("chance_of_playing_next_round"),
            # Expected points
            ep_next=float(e.get("ep_next") or 0),
            ep_this=float(e.get("ep_this") or 0),
            xG_per90=float(e.get("expected_goals_per_90", 0)),
            xA_per90=float(e.get("expected_assists_per_90", 0)),
            xGI_per90=float(e.get("expected_goal_involvements_per_90", 0)),
            xGC_per90=float(e.get("expected_goals_conceded_per_90", 0)),
            # Opta / BPS fields
            influence=float(e.get("influence", 0)),
            creativity=float(e.get("creativity", 0)),
            threat=float(e.get("threat", 0)),
            expected_goal_involvements=float(e.get("expected_goal_involvements", 0)),
            expected_goals_conceded=float(e.get("expected_goals_conceded", 0)),
            bps=e.get("bps", 0),
            saves=e.get("saves", 0),
            penalties_saved=e.get("penalties_saved", 0),
            penalties_missed=e.get("penalties_missed", 0),
            yellow_cards=e.get("yellow_cards", 0),
            red_cards=e.get("red_cards", 0),
            own_goals=e.get("own_goals", 0),
            starts=e.get("starts", 0),
            penalties_order=e.get("penalties_order", 0),
            direct_freekicks_order=e.get("direct_freekicks_order", 0),
            corners_order=e.get("corners_and_indirect_freekicks_order", 0),
            status=e.get("status") or "a",
            defensive_contribution=float(e.get("defensive_contribution") or 0),
            defensive_contribution_per_90=float(e.get("defensive_contribution_per_90") or 0),
            saves_per_90=float(e.get("saves_per_90") or 0),
            team_code=e.get("team_code") or 0,
        )
        players.append(p)
    return players


def parse_fixtures(raw: list[dict]) -> list[Fixture]:
    return [
        Fixture(
            id=f["id"],
            gameweek=f.get("event"),
            home_team=f["team_h"],
            away_team=f["team_a"],
            home_difficulty=f.get("team_h_difficulty", 3),
            away_difficulty=f.get("team_a_difficulty", 3),
            finished=f.get("finished", False),
            home_score=f.get("team_h_score"),
            away_score=f.get("team_a_score"),
            kickoff_time=f.get("kickoff_time"),
            started=f.get("started"),
        )
        for f in raw
    ]


def fetch_user_picks(client: httpx.Client, user_id: int, gameweek: int) -> list[dict]:
    resp = client.get(f"{BASE_URL}/entry/{user_id}/event/{gameweek}/picks/")
    resp.raise_for_status()
    return resp.json()["picks"]


def fetch_user_entry(client: httpx.Client, user_id: int) -> dict:
    resp = client.get(f"{BASE_URL}/entry/{user_id}/")
    resp.raise_for_status()
    return resp.json()


def fetch_league_standings(client: httpx.Client, league_id: int) -> dict:
    resp = client.get(f"{BASE_URL}/leagues-classic/{league_id}/standings/?page_standings=1")
    resp.raise_for_status()
    return resp.json()


def fetch_live_gameweek(client: httpx.Client, gameweek: int) -> dict:
    resp = client.get(f"{BASE_URL}/event/{gameweek}/live/")
    resp.raise_for_status()
    return resp.json()


def fetch_user_picks_full(client: httpx.Client, user_id: int, gameweek: int) -> dict:
    """Returns the full picks response including automatic_subs, entry_history, etc."""
    resp = client.get(f"{BASE_URL}/entry/{user_id}/event/{gameweek}/picks/")
    resp.raise_for_status()
    return resp.json()


def fetch_entry_history(client: httpx.Client, user_id: int) -> dict:
    resp = client.get(f"{BASE_URL}/entry/{user_id}/history/")
    resp.raise_for_status()
    return resp.json()


def load_user_team(
    user_id: int,
    all_players: list[Player],
    gameweeks: list[Gameweek],
) -> tuple[list[Player], float]:
    """Load a user's current FPL team. Returns (squad_players, bank).

    Sets selling_price on each player from the FPL picks endpoint,
    which accounts for the 50% profit rule correctly.
    """
    current_gw = next((gw for gw in gameweeks if gw.is_current), None)
    if current_gw is None:
        current_gw = next((gw for gw in gameweeks if gw.is_next), None)
    if current_gw is None:
        raise ValueError("Cannot determine current gameweek")

    player_map = {p.id: p for p in all_players}

    with make_client() as client:
        entry = fetch_user_entry(client, user_id)
        picks_data = fetch_user_picks_full(client, user_id, current_gw.id)

    bank = entry.get("last_deadline_bank", 0) / 10.0  # Convert to millions

    squad_players = []
    for pick in picks_data.get("picks", []):
        pid = pick["element"]
        if pid in player_map:
            # Copy: Player objects are shared across requests/users — never mutate them.
            p = copy.copy(player_map[pid])
            # FPL API returns selling_price in tenths of millions
            sp = pick.get("selling_price")
            if sp is not None:
                p.selling_price = sp / 10.0
            squad_players.append(p)

    return squad_players, bank


MAX_FREE_TRANSFERS = 5


def estimate_free_transfers(history: dict) -> int:
    """Free transfers available for the next deadline, replayed from entry history.

    Rules (2024/25+): +1 FT per GW, max 5 banked; transfers made in the GW the
    manager joined are free; Wildcard / Free Hit weeks neither consume nor
    reset banked FTs. FPL does not expose this number publicly.
    """
    rows = sorted(history.get("current", []) or [], key=lambda h: h.get("event", 0))
    if not rows:
        return 1
    chip_at = {c.get("event"): c.get("name") for c in history.get("chips", []) or []}
    ft = 0
    for i, h in enumerate(rows):
        made = int(h.get("event_transfers") or 0)
        if i == 0:
            ft = 1
            continue
        if chip_at.get(h.get("event")) in ("wildcard", "freehit"):
            ft = min(MAX_FREE_TRANSFERS, ft + 1)
            continue
        ft = min(MAX_FREE_TRANSFERS, max(ft - made, 0) + 1)
    return max(1, ft)


def fetch_recent_minutes(client: httpx.Client, gameweeks: list[int]) -> dict[int, tuple[list[int], list[int]]]:
    """Per-player (minutes, starts) for the given finished GWs, oldest → newest.

    One /event/{gw}/live call per GW (cheap). Used by the xPts minutes model.
    """
    from concurrent.futures import ThreadPoolExecutor

    def _get(gw: int) -> dict:
        try:
            return fetch_live_gameweek(client, gw)
        except httpx.HTTPError:
            return {}

    with ThreadPoolExecutor(max_workers=max(1, min(6, len(gameweeks)))) as pool:
        lives = list(pool.map(_get, gameweeks))
    out: dict[int, tuple[list[int], list[int]]] = {}
    for i, live in enumerate(lives):
        for el in live.get("elements", []):
            st = el.get("stats") or {}
            mins, starts = out.setdefault(el["id"], ([0] * len(gameweeks), [0] * len(gameweeks)))
            mins[i] = int(st.get("minutes") or 0)
            starts[i] = int(st.get("starts") if st.get("starts") is not None else (1 if mins[i] >= 60 else 0))
    return out


RECENT_GWS = 6
XPTS_HORIZON = 6


LAST_TOTAL_PLAYERS = 11_000_000  # bootstrap["total_players"], updated by load_data (price forecast)


def load_data(with_xpts: bool = True) -> tuple[list[Player], dict[int, Team], list[Gameweek], list[Fixture], list[dict]]:
    """Fetch and parse everything; by default also runs the xPts engine.

    xPts is computed once per data load (not per request) so concurrent
    requests never race on the shared Player objects.
    """
    with make_client() as client:
        bootstrap = fetch_bootstrap(client)
        raw_fixtures = fetch_fixtures(client)
        gameweeks = parse_gameweeks(bootstrap)
        recent: dict[int, tuple[list[int], list[int]]] = {}
        if with_xpts:
            finished = [g.id for g in gameweeks if g.finished][-RECENT_GWS:]
            try:
                recent = fetch_recent_minutes(client, finished)
            except httpx.HTTPError:  # pragma: no cover - network
                recent = {}

    teams = parse_teams(bootstrap)
    players = parse_players(bootstrap)
    fixtures = parse_fixtures(raw_fixtures)
    chip_windows = bootstrap.get("chips", [])
    global LAST_TOTAL_PLAYERS
    LAST_TOTAL_PLAYERS = int(bootstrap.get("total_players") or LAST_TOTAL_PLAYERS)

    if with_xpts:
        for p in players:
            mins, starts = recent.get(p.id, ([], []))
            p.recent_minutes, p.recent_starts = list(mins), list(starts)
        from .xpts import compute_xpts  # local import: xpts depends on models only

        compute_xpts(players, fixtures, gameweeks, teams, horizon=XPTS_HORIZON)

    return players, teams, gameweeks, fixtures, chip_windows
