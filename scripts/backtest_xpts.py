"""Walk-forward backtest of the xPts engine on real FPL seasons.

For every target gameweek g we rebuild each player's season-to-date stats
using ONLY data from gameweeks < g, run ``compute_xpts`` for g, and compare
against what actually happened — and against FPL's own expected points (xP),
the benchmark every serious FPL model is measured against.

Data: vaastav/Fantasy-Premier-League (merged_gw.csv, fixtures.csv, teams.csv).
Downloads via the GitHub API into ``data/backtest_cache/`` (git-ignored) unless
``--src`` points at a local folder.

    python scripts/backtest_xpts.py --season 2025-26 --from-gw 5
    python scripts/backtest_xpts.py --season 2026-27 --from-gw 5 --json out.json
    python scripts/backtest_xpts.py --season 2025-26 --grid     # small hyper-param search
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import math
import statistics
import sys
import urllib.request
from collections import defaultdict
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fpl_optimizer.analyzer import score_players  # noqa: E402
from fpl_optimizer.models import Fixture, Gameweek, Player, Team  # noqa: E402
from fpl_optimizer.xpts import DEFAULT_PARAMS, XptsParams, compute_xpts  # noqa: E402

GH = "https://api.github.com/repos/vaastav/Fantasy-Premier-League/contents/data/{season}/{path}"
POS = {"GK": 1, "GKP": 1, "DEF": 2, "MID": 3, "FWD": 4}
CACHE = ROOT / "data" / "backtest_cache"


def _get(season: str, path: str, src: Path | None) -> list[dict]:
    if src:
        f = src / Path(path).name
    else:
        f = CACHE / season / Path(path).name
        if not f.exists():
            f.parent.mkdir(parents=True, exist_ok=True)
            req = urllib.request.Request(GH.format(season=season, path=path),
                                         headers={"Accept": "application/vnd.github.raw",
                                                  "User-Agent": "fpl-optimizer-backtest"})
            with urllib.request.urlopen(req, timeout=120) as r:  # noqa: S310
                f.write_bytes(r.read())
    return list(csv.DictReader(io.StringIO(f.read_text(encoding="utf-8"))))


def _f(v, default=0.0) -> float:
    try:
        x = float(v)
        return default if math.isnan(x) else x
    except (TypeError, ValueError):
        return default


class Season:
    def __init__(self, season: str, src: Path | None):
        self.rows = _get(season, "gws/merged_gw.csv", src)
        fx = _get(season, "fixtures.csv", src)
        tm = _get(season, "teams.csv", src)
        self.teams = {
            int(t["id"]): Team(
                id=int(t["id"]), name=t["name"], short_name=t["short_name"], code=int(t["code"]),
                strength_attack_home=int(_f(t.get("strength_attack_home"))),
                strength_attack_away=int(_f(t.get("strength_attack_away"))),
                strength_defence_home=int(_f(t.get("strength_defence_home"))),
                strength_defence_away=int(_f(t.get("strength_defence_away"))),
            ) for t in tm
        }
        self.team_by_name = {t.name: t.id for t in self.teams.values()}
        self.fixtures_raw = fx
        self.by_gw: dict[int, list[dict]] = defaultdict(list)
        for r in self.rows:
            self.by_gw[int(r["GW"])].append(r)
        self.max_gw = max(self.by_gw)

    def fixtures(self, before_gw: int) -> list[Fixture]:
        out = []
        for f in self.fixtures_raw:
            gw = int(_f(f["event"], 0)) or None
            done = gw is not None and gw < before_gw and f["finished"] == "True"
            out.append(Fixture(
                id=int(f["id"]), gameweek=gw, home_team=int(f["team_h"]), away_team=int(f["team_a"]),
                home_difficulty=int(_f(f["team_h_difficulty"], 3)), away_difficulty=int(_f(f["team_a_difficulty"], 3)),
                finished=done,
                home_score=int(_f(f["team_h_score"])) if done else None,
                away_score=int(_f(f["team_a_score"])) if done else None,
            ))
        return out

    def snapshot(self, g: int, recent_n: int = 6) -> tuple[list[Player], dict[int, dict]]:
        """Players as known before GW g + truth for GW g."""
        agg: dict[int, dict] = {}
        per_gw_min: dict[int, dict[int, list[int]]] = defaultdict(lambda: defaultdict(lambda: [0, 0, 0]))
        for gw in range(1, g):
            for r in self.by_gw.get(gw, []):
                e = int(r["element"])
                a = agg.setdefault(e, defaultdict(float))
                for k_src, k in (("minutes", "minutes"), ("starts", "starts"), ("goals_scored", "goals"),
                                 ("assists", "assists"), ("clean_sheets", "clean_sheets"),
                                 ("goals_conceded", "goals_conceded"), ("bonus", "bonus"), ("bps", "bps"),
                                 ("saves", "saves"), ("yellow_cards", "yellow_cards"), ("red_cards", "red_cards"),
                                 ("expected_goals", "xG"), ("expected_assists", "xA"),
                                 ("expected_goals_conceded", "xGC"), ("defensive_contribution", "dc"),
                                 ("total_points", "total_points"), ("ict_index", "ict")):
                    a[k] += _f(r.get(k_src))
                if _f(r["minutes"]) > 0:
                    a["apps"] += 1
                m = per_gw_min[e][gw]
                m[0] += int(_f(r["minutes"]))
                m[1] = max(m[1], int(_f(r.get("starts"))) or (1 if _f(r["minutes"]) >= 60 else 0))
                m[2] += int(_f(r["total_points"]))
        truth: dict[int, dict] = {}
        players: list[Player] = []
        for r in self.by_gw.get(g, []):
            e = int(r["element"])
            t = truth.setdefault(e, {"points": 0, "xP": _f(r.get("xP")), "selected": int(_f(r.get("selected"))),
                                     "minutes": 0, "row": r})
            t["points"] += int(_f(r["total_points"]))
            t["minutes"] += int(_f(r["minutes"]))
        for e, t in truth.items():
            r = t["row"]
            a = agg.get(e, defaultdict(float))
            recent_gws = list(range(max(1, g - recent_n), g))
            rm = [per_gw_min[e][gw][0] for gw in recent_gws]
            rs = [per_gw_min[e][gw][1] for gw in recent_gws]
            last4 = [per_gw_min[e][gw][2] for gw in range(max(1, g - 4), g)]
            apps = a["apps"] or 0
            pos = POS.get(r["position"])
            if not pos:
                continue
            p = Player(
                id=e, name=r["name"], team=self.team_by_name.get(r["team"], 0), position=pos,
                cost=_f(r["value"]) / 10.0, total_points=int(a["total_points"]), minutes=int(a["minutes"]),
                goals=int(a["goals"]), assists=int(a["assists"]), clean_sheets=int(a["clean_sheets"]),
                goals_conceded=int(a["goals_conceded"]), bonus=int(a["bonus"]), bps=int(a["bps"]),
                saves=int(a["saves"]), yellow_cards=int(a["yellow_cards"]), red_cards=int(a["red_cards"]),
                xG=a["xG"], xA=a["xA"], expected_goals_conceded=a["xGC"], ict_index=a["ict"],
                defensive_contribution=a["dc"], starts=int(a["starts"]),
                form=(sum(last4) / len(last4)) if last4 else 0.0,
                points_per_game=(a["total_points"] / apps) if apps else 0.0,
                ep_next=t["xP"], selected_by_percent=t["selected"] / 100_000.0,
                recent_minutes=rm, recent_starts=rs,
            )
            players.append(p)
        return players, truth


def _spearman(x: list[float], y: list[float]) -> float:
    def ranks(v):
        order = sorted(range(len(v)), key=lambda i: v[i])
        r = [0.0] * len(v)
        for rank, i in enumerate(order):
            r[i] = rank
        return r
    return _pearson(ranks(x), ranks(y))


def _pearson(x: list[float], y: list[float]) -> float:
    if len(x) < 3:
        return 0.0
    mx, my = statistics.fmean(x), statistics.fmean(y)
    sx = math.sqrt(sum((a - mx) ** 2 for a in x))
    sy = math.sqrt(sum((b - my) ** 2 for b in y))
    return sum((a - mx) * (b - my) for a, b in zip(x, y)) / (sx * sy) if sx and sy else 0.0


def fair_fpl_comparison(season: Season, xp_dir: Path, params: XptsParams) -> dict:
    """Same-information comparison vs FPL's expected points.

    vaastav's xP{g}.csv files correlate far better with GW g than with GW g+1,
    i.e. they carry information from GW g itself (scraped during/after the GW),
    so they are NOT a fair benchmark for GW g. For GW g+1, however, they contain
    at least as much information as our model (which only sees GWs < g).
    """
    rows = []
    for f in sorted(xp_dir.glob("xP*.csv")):
        g = int(f.stem[2:])
        if g + 1 > season.max_gw or g < 2:
            continue
        xp = {int(r["id"]): _f(r["xP"]) for r in csv.DictReader(io.StringIO(f.read_text(encoding="utf-8")))}
        players, _truth = season.snapshot(g)
        _p2, truth_next = season.snapshot(g + 1)
        gws = [Gameweek(id=i, name="", finished=i < g, is_current=i == g - 1, is_next=i == g) for i in range(1, 39)]
        compute_xpts(players, season.fixtures(g), gws, season.teams, horizon=2, start_gw=g,
                     params=replace(params, ep_blend=0.0))
        ev = [p for p in players if any(m > 0 for m in p.recent_minutes) and p.id in xp and p.id in truth_next]
        act = [truth_next[p.id]["points"] for p in ev]
        mod = [p.xpts_by_gw.get(g + 1, 0.0) for p in ev]
        fpl = [xp[p.id] for p in ev]
        rows.append({"target_gw": g + 1, "n": len(ev), "model_r": round(_pearson(mod, act), 3),
                     "fpl_xp_r": round(_pearson(fpl, act), 3),
                     "model_mae": round(statistics.fmean(abs(a - b) for a, b in zip(mod, act)), 3),
                     "fpl_xp_mae": round(statistics.fmean(abs(a - b) for a, b in zip(fpl, act)), 3)})
    if rows:
        rows.append({"target_gw": "avg", "n": sum(r["n"] for r in rows),
                     "model_r": round(statistics.fmean(r["model_r"] for r in rows), 3),
                     "fpl_xp_r": round(statistics.fmean(r["fpl_xp_r"] for r in rows), 3),
                     "model_mae": round(statistics.fmean(r["model_mae"] for r in rows), 3),
                     "fpl_xp_mae": round(statistics.fmean(r["fpl_xp_mae"] for r in rows), 3)})
    return {"rows": rows}


def run(season: Season, from_gw: int, to_gw: int, params: XptsParams, with_composite: bool = True) -> dict:
    # NB: merged_gw.csv's xP column is ~80 % zeros in 2025/26+ and is not used as a
    # benchmark; see fair_fpl_comparison() for the like-for-like FPL comparison.
    preds = {"model": []}
    rank_preds: dict[str, list[float]] = {"form": [], "points_per_game": []}  # scale-free baselines
    actual: list[float] = []
    cap = defaultdict(list)
    top11 = defaultdict(list)
    per_gw = []
    for g in range(from_gw, to_gw + 1):
        players, truth = season.snapshot(g)
        fixtures = season.fixtures(g)
        gws = [Gameweek(id=i, name=f"GW{i}", finished=i < g, is_current=i == g - 1, is_next=i == g)
               for i in range(1, 39)]
        compute_xpts(players, fixtures, gws, season.teams, horizon=1, start_gw=g,
                     params=replace(params, ep_blend=0.0))
        model = {p.id: p.xpts for p in players}
        eval_set = [p for p in players if any(m > 0 for m in p.recent_minutes)]
        for p in eval_set:
            t = truth[p.id]
            preds["model"].append(model[p.id])
            rank_preds["form"].append(p.form)
            rank_preds["points_per_game"].append(p.points_per_game)
            actual.append(t["points"])
        # Captain proxy: top-30 most-selected players
        pool = sorted(players, key=lambda p: -truth[p.id]["selected"])[:30]
        if with_composite:
            score_players(players, fixtures, gws, season.teams, lookahead=5)
        picks = {
            "model": max(pool, key=lambda p: model[p.id]),
            "form": max(pool, key=lambda p: p.form),
            "points_per_game": max(pool, key=lambda p: p.points_per_game),
            "most_selected": pool[0],
            "best_possible": max(pool, key=lambda p: truth[p.id]["points"]),
        }
        if with_composite:
            picks["old_composite"] = max(pool, key=lambda p: p.composite_score)
        row = {"gw": g}
        for k, p in picks.items():
            cap[k].append(truth[p.id]["points"])
            row[k] = f"{p.name} {truth[p.id]['points']}"
        per_gw.append(row)
        # Top-11 by prediction across eval set (pure ranking quality)
        for k, fn in (("model", lambda p: model[p.id]), ("form", lambda p: p.form),  # noqa: B023
                      ("points_per_game", lambda p: p.points_per_game)):
            best = sorted(eval_set, key=fn, reverse=True)[:11]
            top11[k].append(statistics.fmean(truth[p.id]["points"] for p in best))

    out = {"n": len(actual), "gws": f"{from_gw}-{to_gw}", "metrics": {}, "captain": {}, "per_gw": per_gw}
    for k, v in preds.items():
        mae = statistics.fmean(abs(a - b) for a, b in zip(v, actual))
        rmse = math.sqrt(statistics.fmean((a - b) ** 2 for a, b in zip(v, actual)))
        out["metrics"][k] = {"mae": round(mae, 3), "rmse": round(rmse, 3),
                             "pearson": round(_pearson(v, actual), 3),
                             "spearman": round(_spearman(v, actual), 3),
                             "bias": round(statistics.fmean(v) - statistics.fmean(actual), 3),
                             "top11_avg_pts": round(statistics.fmean(top11[k]), 2) if k in top11 else None}
    for k, v in rank_preds.items():
        out["metrics"][k] = {"pearson": round(_pearson(v, actual), 3), "spearman": round(_spearman(v, actual), 3),
                             "top11_avg_pts": round(statistics.fmean(top11[k]), 2)}
    for k, v in cap.items():
        out["captain"][k] = {"avg_pts": round(statistics.fmean(v), 2), "total": sum(v)}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--season", default="2025-26")
    ap.add_argument("--src", type=Path, default=None)
    ap.add_argument("--from-gw", type=int, default=5)
    ap.add_argument("--to-gw", type=int, default=None)
    ap.add_argument("--grid", action="store_true")
    ap.add_argument("--json", type=Path, default=None)
    ap.add_argument("--xp-dir", type=Path, default=None, help="folder with vaastav xP{gw}.csv files")
    args = ap.parse_args()

    s = Season(args.season, args.src)
    to_gw = args.to_gw or s.max_gw
    if args.grid:
        results = []
        for m0 in (270, 450, 720):
            for rvs in (0.55, 0.7, 0.85):
                for ha in (1.05, 1.12):
                    prm = replace(DEFAULT_PARAMS, shrink_minutes=m0, recent_vs_season=rvs, home_advantage=ha)
                    r = run(s, args.from_gw, to_gw, prm, with_composite=False)
                    m = r["metrics"]["model"]
                    results.append((m["mae"], m["spearman"], m0, rvs, ha, r["captain"]["model"]["avg_pts"]))
                    print(f"m0={m0} recent={rvs} ha={ha}: MAE {m['mae']} ρ {m['spearman']} cap {r['captain']['model']['avg_pts']}", flush=True)
        results.sort()
        print("best:", results[0])
        return
    r = run(s, args.from_gw, to_gw, DEFAULT_PARAMS)
    if args.xp_dir:
        r["fair_vs_fpl"] = fair_fpl_comparison(s, args.xp_dir, DEFAULT_PARAMS)
    print(json.dumps({k: v for k, v in r.items() if k != "per_gw"}, indent=2))
    if args.json:
        args.json.write_text(json.dumps(r, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
