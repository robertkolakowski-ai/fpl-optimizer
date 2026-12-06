"""Build the offline FPL fixture set used by FPL_MOCK=1, tests and CI.

Source: the public vaastav/Fantasy-Premier-League dataset (real FPL API
snapshots). We convert one season snapshot into the exact JSON shapes the
FPL API returns, so the whole app can run without network access.

Usage:
    python scripts/build_mock_fpl.py                 # downloads 2026-27 via GitHub API
    python scripts/build_mock_fpl.py --src /tmp/vaastav/2026-27

Output (committed, ~0.5 MB gzipped):
    tests/fixtures/fpl/bootstrap.json.gz
    tests/fixtures/fpl/fixtures.json.gz
    tests/fixtures/fpl/gw_stats.json.gz
"""
from __future__ import annotations

import argparse
import ast
import csv
import gzip
import io
import json
import math
import urllib.request
from datetime import datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "tests" / "fixtures" / "fpl"
GH = "https://api.github.com/repos/vaastav/Fantasy-Premier-League/contents/data/{season}/{path}"

# FPL returns these decimal fields as strings — mirror that exactly.
STRING_DECIMALS = {
    "form", "points_per_game", "selected_by_percent", "ep_next", "ep_this",
    "value_form", "value_season", "influence", "creativity", "threat",
    "ict_index", "expected_goals", "expected_assists",
    "expected_goal_involvements", "expected_goals_conceded",
}
GW_STAT_FIELDS = [
    "minutes", "starts", "goals_scored", "assists", "clean_sheets", "goals_conceded",
    "own_goals", "penalties_saved", "penalties_missed", "yellow_cards", "red_cards",
    "saves", "bonus", "bps", "influence", "creativity", "threat", "ict_index",
    "expected_goals", "expected_assists", "expected_goal_involvements",
    "expected_goals_conceded", "clearances_blocks_interceptions", "recoveries",
    "tackles", "defensive_contribution", "total_points", "value", "selected",
    "transfers_in", "transfers_out", "transfers_balance", "xP",
]


def _fetch(season: str, path: str) -> str:
    req = urllib.request.Request(
        GH.format(season=season, path=path),
        headers={"Accept": "application/vnd.github.raw", "User-Agent": "fpl-optimizer"},
    )
    with urllib.request.urlopen(req, timeout=60) as r:  # noqa: S310 - fixed https host
        return r.read().decode("utf-8")


def _read_csv(src: Path | None, season: str, name: str) -> list[dict]:
    text = (src / name).read_text(encoding="utf-8") if src else _fetch(season, name)
    return list(csv.DictReader(io.StringIO(text)))


def _num(v: str):
    if v is None or v == "" or v.lower() in ("nan", "none"):
        return None
    if v in ("True", "False"):
        return v == "True"
    try:
        if "." in v or "e" in v.lower():
            f = float(v)
            return int(f) if f.is_integer() and "." not in v else f
        return int(v)
    except ValueError:
        return v


def build_elements(rows: list[dict]) -> list[dict]:
    out = []
    for r in rows:
        e: dict = {}
        for k, v in r.items():
            if k in STRING_DECIMALS:
                e[k] = "0.0" if v in ("", "nan", None) else str(float(v))
            else:
                val = _num(v)
                e[k] = val
        e["news"] = e.get("news") or ""
        e["photo"] = str(e.get("photo") or f"{e.get('code')}.jpg")
        for k in ("web_name", "first_name", "second_name", "known_name"):
            e[k] = r.get(k) or ""
        out.append(e)
    return out


def build_fixtures(rows: list[dict]) -> list[dict]:
    out = []
    for r in rows:
        stats = []
        if r.get("stats"):
            try:
                stats = ast.literal_eval(r["stats"])
            except (ValueError, SyntaxError):
                stats = []
        f = {
            "code": _num(r["code"]),
            "event": _num(r["event"]),
            "finished": r["finished"] == "True",
            "finished_provisional": r["finished_provisional"] == "True",
            "id": _num(r["id"]),
            "kickoff_time": r["kickoff_time"] or None,
            "minutes": _num(r["minutes"]) or 0,
            "provisional_start_time": r["provisional_start_time"] == "True",
            "started": r["started"] == "True",
            "team_a": _num(r["team_a"]),
            "team_a_score": None if r["team_a_score"] in ("", "nan") else int(float(r["team_a_score"])),
            "team_h": _num(r["team_h"]),
            "team_h_score": None if r["team_h_score"] in ("", "nan") else int(float(r["team_h_score"])),
            "stats": stats,
            "team_h_difficulty": _num(r["team_h_difficulty"]),
            "team_a_difficulty": _num(r["team_a_difficulty"]),
            "pulse_id": _num(r.get("pulse_id") or "0"),
        }
        out.append(f)
    return out


def build_teams(rows: list[dict], fallback: dict[int, dict]) -> list[dict]:
    teams = []
    for r in rows:
        code = int(r["code"])
        fb = fallback.get(code, {})

        def pick(k: str, default: int) -> int:
            v = _num(r.get(k, ""))  # noqa: B023
            if not v:
                v = _num(fb.get(k, "")) or default  # noqa: B023
            return int(v)

        teams.append({
            "code": code, "draw": 0, "form": None, "id": int(r["id"]), "loss": 0,
            "name": r["name"], "played": 0, "points": 0, "position": int(r["position"] or 0),
            "short_name": r["short_name"], "strength": pick("strength", 3),
            "team_division": None, "unavailable": False, "win": 0,
            "strength_overall_home": pick("strength_overall_home", 1150),
            "strength_overall_away": pick("strength_overall_away", 1150),
            "strength_attack_home": pick("strength_attack_home", 1150),
            "strength_attack_away": pick("strength_attack_away", 1150),
            "strength_defence_home": pick("strength_defence_home", 1150),
            "strength_defence_away": pick("strength_defence_away", 1150),
            "pulse_id": int(r.get("pulse_id") or 0),
        })
    return teams


def build_events(fixtures: list[dict], last_finished: int) -> list[dict]:
    events = []
    for gw in range(1, 39):
        kos = sorted(f["kickoff_time"] for f in fixtures if f["event"] == gw and f["kickoff_time"])
        if kos:
            first = datetime.fromisoformat(kos[0].replace("Z", "+00:00"))
            deadline = (first - timedelta(minutes=90)).strftime("%Y-%m-%dT%H:%M:%SZ")
        else:
            deadline = None
        events.append({
            "id": gw, "name": f"Gameweek {gw}", "deadline_time": deadline,
            "finished": gw <= last_finished, "data_checked": gw <= last_finished,
            "is_previous": gw == last_finished, "is_current": gw == last_finished,
            "is_next": gw == last_finished + 1,
            "average_entry_score": 0, "highest_score": None, "chip_plays": [],
            "most_selected": None, "most_transferred_in": None, "top_element": None,
            "most_captained": None, "most_vice_captained": None,
        })
    return events


CHIPS = [
    {"id": 1, "name": "wildcard", "number": 1, "start_event": 2, "stop_event": 19, "chip_type": "transfer"},
    {"id": 2, "name": "freehit", "number": 1, "start_event": 2, "stop_event": 19, "chip_type": "transfer"},
    {"id": 3, "name": "bboost", "number": 1, "start_event": 1, "stop_event": 19, "chip_type": "team"},
    {"id": 4, "name": "3xc", "number": 1, "start_event": 1, "stop_event": 19, "chip_type": "team"},
    {"id": 5, "name": "wildcard", "number": 2, "start_event": 20, "stop_event": 38, "chip_type": "transfer"},
    {"id": 6, "name": "freehit", "number": 2, "start_event": 20, "stop_event": 38, "chip_type": "transfer"},
    {"id": 7, "name": "bboost", "number": 2, "start_event": 20, "stop_event": 38, "chip_type": "team"},
    {"id": 8, "name": "3xc", "number": 2, "start_event": 20, "stop_event": 38, "chip_type": "team"},
]

ELEMENT_TYPES = [
    {"id": 1, "plural_name": "Goalkeepers", "plural_name_short": "GKP", "singular_name": "Goalkeeper",
     "singular_name_short": "GKP", "squad_select": 2, "squad_min_play": 1, "squad_max_play": 1},
    {"id": 2, "plural_name": "Defenders", "plural_name_short": "DEF", "singular_name": "Defender",
     "singular_name_short": "DEF", "squad_select": 5, "squad_min_play": 3, "squad_max_play": 5},
    {"id": 3, "plural_name": "Midfielders", "plural_name_short": "MID", "singular_name": "Midfielder",
     "singular_name_short": "MID", "squad_select": 5, "squad_min_play": 2, "squad_max_play": 5},
    {"id": 4, "plural_name": "Forwards", "plural_name_short": "FWD", "singular_name": "Forward",
     "singular_name_short": "FWD", "squad_select": 3, "squad_min_play": 1, "squad_max_play": 3},
]


def build_gw_stats(rows: list[dict]) -> dict[str, list[dict]]:
    by_gw: dict[str, list[dict]] = {}
    for r in rows:
        gw = str(int(r["GW"]))
        rec = {"element": int(r["element"]), "fixture": int(r["fixture"]),
               "opponent_team": int(r["opponent_team"]), "was_home": r["was_home"] == "True",
               "kickoff_time": r["kickoff_time"],
               "team_h_score": _num(r["team_h_score"]), "team_a_score": _num(r["team_a_score"])}
        for k in GW_STAT_FIELDS:
            v = _num(r.get(k, ""))
            if isinstance(v, float) and math.isnan(v):
                v = 0
            rec[k] = v if v is not None else 0
        by_gw.setdefault(gw, []).append(rec)
    return by_gw


def _write(name: str, obj) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    data = json.dumps(obj, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    with open(OUT / name, "wb") as raw, gzip.GzipFile(fileobj=raw, mode="wb", compresslevel=9, mtime=0) as fh:
        fh.write(data)
    print(f"wrote {name}: {len(data)/1024:.0f} KB raw")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--season", default="2026-27")
    ap.add_argument("--src", type=Path, default=None, help="local folder with vaastav CSVs")
    ap.add_argument("--prev-src", type=Path, default=None, help="previous season folder (team strengths)")
    args = ap.parse_args()

    players = _read_csv(args.src, args.season, "players_raw.csv")
    teams_rows = _read_csv(args.src, args.season, "teams.csv")
    fixtures_rows = _read_csv(args.src, args.season, "fixtures.csv")
    merged = _read_csv(args.src, args.season, "gws/merged_gw.csv" if not args.src else "merged_gw.csv")
    prev_teams = {}
    try:
        prev_season = f"{int(args.season[:4]) - 1}-{args.season[2:4]}"
        prev_rows = _read_csv(args.prev_src, prev_season, "teams.csv") if args.prev_src or not args.src else []
        prev_teams = {int(r["code"]): r for r in prev_rows}
    except Exception as exc:  # pragma: no cover - optional enrichment
        print("prev-season teams unavailable:", exc)

    fixtures = build_fixtures(fixtures_rows)
    last_finished = max((f["event"] for f in fixtures if f["finished"] and f["event"]), default=0)
    bootstrap = {
        "events": build_events(fixtures, last_finished),
        "game_settings": {"squad_squadsize": 15, "squad_team_limit": 3, "squad_total_spend": 1000},
        "phases": [],
        "teams": build_teams(teams_rows, prev_teams),
        "total_players": 12_400_000,
        "elements": build_elements(players),
        "element_stats": [],
        "element_types": ELEMENT_TYPES,
        "chips": CHIPS,
        "_mock_meta": {"season": args.season, "last_finished_gw": last_finished},
    }
    _write("bootstrap.json.gz", bootstrap)
    _write("fixtures.json.gz", fixtures)
    _write("gw_stats.json.gz", build_gw_stats(merged))


if __name__ == "__main__":
    main()
