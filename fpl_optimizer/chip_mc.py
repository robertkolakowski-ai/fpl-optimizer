"""Monte Carlo chip timing with exact DP allocation per simulated season path.

FPL 2025/26+ rules: **every** chip comes twice — one set for GW1-19 and one
for GW20-38 (Wildcard, Free Hit, Bench Boost, Triple Captain). First-half
chips expire at the GW19 deadline. At most one chip per GW.

Per-GW player means come from the xPts engine (``xpts_by_gw``), so doubles
and blanks are priced in. Beyond the xPts horizon we extrapolate each
player's per-fixture xPts × the number of fixtures his team has that GW.
Each path samples zero-inflated, right-skewed player scores; a DP then finds
the best allocation of the remaining chips for that path. Aggregating over
paths gives play probabilities and expected gains per (chip, GW).
"""
from __future__ import annotations

import random
from typing import Any

from .models import Fixture, Gameweek, Player

HALF_SPLIT = 19
CHIP_TYPES = ("WC", "FH", "BB", "TC")
CHIP_NAMES_DEFAULT = tuple(f"{c}{h}" for h in (1, 2) for c in CHIP_TYPES)  # WC1 FH1 BB1 TC1 WC2 ...
POS_CV = {1: 0.65, 2: 0.80, 3: 0.95, 4: 1.0}
TEAM_EFFICIENCY = 0.88   # a typical manager XI reaches ~88 % of the GW's optimal XI xPts
WC_FACTOR = 0.75         # WC gain is spread over later GWs; credit 75 % of the one-week gap at play time


def chip_half(chip: str) -> int:
    return 1 if chip.endswith("1") else 2


def _chip_allowed_in_gw(chip: str, gw: int) -> bool:
    return gw <= HALF_SPLIT if chip_half(chip) == 1 else gw > HALF_SPLIT


_FPL_CHIP = {"wildcard": "WC", "freehit": "FH", "bboost": "BB", "3xc": "TC"}


def available_chip_codes(chips_used: list[dict]) -> list[str]:
    """Chip codes still available given FPL entry-history ``chips`` [{name, event}]."""
    used = set()
    for c in chips_used or []:
        kind = _FPL_CHIP.get(c.get("name", ""))
        if kind:
            used.add(f"{kind}{1 if (c.get('event') or 0) <= HALF_SPLIT else 2}")
    return [c for c in CHIP_NAMES_DEFAULT if c not in used]


def _fixture_counts(fixtures: list[Fixture], gws: list[int]) -> dict[tuple[int, int], int]:
    out: dict[tuple[int, int], int] = {}
    gwset = set(gws)
    for f in fixtures:
        if f.gameweek in gwset:
            out[(f.home_team, f.gameweek)] = out.get((f.home_team, f.gameweek), 0) + 1
            out[(f.away_team, f.gameweek)] = out.get((f.away_team, f.gameweek), 0) + 1
    return out


def player_gw_means(players: list[Player], fixtures: list[Fixture], gws: list[int]) -> dict[int, dict[int, float]]:
    """{player_id: {gw: expected points}} for all remaining GWs."""
    counts = _fixture_counts(fixtures, gws)
    out: dict[int, dict[int, float]] = {}
    for p in players:
        by_gw = p.xpts_by_gw or {}
        known_fx = sum(counts.get((p.team, g), 0) for g in by_gw)
        per_fx = (sum(by_gw.values()) / known_fx) if known_fx else float(p.xpts or p.ep_next or 0.0)
        out[p.id] = {g: float(by_gw[g]) if g in by_gw else per_fx * counts.get((p.team, g), 0) for g in gws}
    return out


def _sample(mean: float, p_play: float, pos: int, rng: random.Random) -> float:
    if mean <= 0 or rng.random() > p_play:
        return 0.0
    m = mean / p_play
    cv = POS_CV.get(pos, 0.9)
    shape = 1.0 / (cv * cv)
    return rng.gammavariate(shape, m / shape)


def _per_gw_metrics(pool: list[Player], means: dict[int, dict[int, float]], gws: list[int],
                    rng: random.Random, squad_ids: set[int] | None = None) -> dict[int, dict[str, float]]:
    """One simulated path. Selections are made EX-ANTE (on means), then scored
    with the sampled realisations — picking on realised points would inflate
    every chip by the max-of-N order statistic."""
    metrics: dict[int, dict[str, float]] = {}
    for gw in gws:
        rows = []
        for p in pool:
            p_play = max(0.05, min(1.0, (p.p_avail or 0.0) * ((p.p_start or 0.0) + (1 - (p.p_start or 0.0)) * 0.4))) \
                if p.xpts_by_gw else 0.9
            mu = means[p.id][gw]
            rows.append((p, mu, _sample(mu, p_play, p.position, rng)))
        rows.sort(key=lambda t: -t[1])                     # ex-ante order
        top_xi = sum(r for _, _, r in rows[:11])           # FH/WC team ≈ best 11 by expectation
        if squad_ids:
            mine = [t for t in rows if t[0].id in squad_ids]
            my_xi = sum(r for _, _, r in mine[:11])
            my_bench = sum(r for _, _, r in mine[11:15])
            my_cap = mine[0][2] if mine else 0.0
        else:
            my_xi = TEAM_EFFICIENCY * top_xi
            my_bench = sum(r for _, _, r in rows[-4:])       # weakest of the pool ≈ bench quality
            my_cap = rows[0][2] if rows else 0.0
        metrics[gw] = {"top_xi": top_xi, "my_xi": my_xi, "bench": my_bench, "captain": my_cap}
    return metrics


def _chip_value(chip: str, gw: int, m: dict[str, float]) -> float:
    kind = chip[:2]
    if kind == "TC":
        return m["captain"]                      # third copy of the captain's score
    if kind == "BB":
        return m["bench"]
    if kind == "FH":
        return max(0.0, m["top_xi"] - m["my_xi"])
    if kind == "WC":
        return WC_FACTOR * max(0.0, m["top_xi"] - m["my_xi"])
    return 0.0


def _solve_dp(chips: list[str], gws: list[int], metrics: dict[int, dict[str, float]]
              ) -> tuple[float, dict[str, int | None]]:
    """Exact DP over (used-mask, gw index); one chip per GW."""
    bit = {c: 1 << i for i, c in enumerate(chips)}
    memo: dict[tuple[int, int], tuple[float, str | None]] = {}

    def solve(used: int, i: int) -> float:
        if i == len(gws):
            return 0.0
        key = (used, i)
        if key in memo:
            return memo[key][0]
        best, choice = solve(used, i + 1), None
        for c in chips:
            if used & bit[c] or not _chip_allowed_in_gw(c, gws[i]):
                continue
            val = _chip_value(c, gws[i], metrics[gws[i]]) + solve(used | bit[c], i + 1)
            if val > best:
                best, choice = val, c
        memo[key] = (best, choice)
        return best

    total = solve(0, 0)
    alloc: dict[str, int | None] = {c: None for c in chips}
    used = 0
    for i, gw in enumerate(gws):
        choice = memo.get((used, i), (0.0, None))[1]
        if choice:
            alloc[choice] = gw
            used |= bit[choice]
    return total, alloc


def simulate_chips(
    players: list[Player],
    remaining_gws: list[int],
    fixtures: list[Fixture],
    gameweeks: list[Gameweek],
    *,
    chips_available: list[str] | None = None,
    squad_ids: set[int] | None = None,
    n_simulations: int = 500,
    top_pool: int = 80,
    seed: int = 42,
) -> dict[str, Any]:
    """Run the MC. ``chips_available`` e.g. ["WC1","TC1","WC2","FH2",...]."""
    if not remaining_gws:
        return {"error": "No remaining gameweeks"}
    chips = [c for c in (chips_available or list(CHIP_NAMES_DEFAULT))
             if any(_chip_allowed_in_gw(c, g) for g in remaining_gws)]
    del gameweeks
    means = player_gw_means(players, fixtures, remaining_gws)
    pool = sorted(players, key=lambda p: -sum(means[p.id].values()))[:top_pool]
    if squad_ids:
        pool += [p for p in players if p.id in squad_ids and p not in pool]
    rng = random.Random(seed)
    wins = {c: {g: 0 for g in remaining_gws} for c in chips}
    gains: dict[str, dict[int, list[float]]] = {c: {g: [] for g in remaining_gws} for c in chips}
    unused = {c: 0 for c in chips}
    totals: list[float] = []
    halves = [[c for c in chips if chip_half(c) == h] for h in (1, 2)]

    for _ in range(n_simulations):
        metrics = _per_gw_metrics(pool, means, remaining_gws, rng, squad_ids)
        path_total = 0.0
        for h, hchips in enumerate(halves, start=1):
            if not hchips:
                continue
            hgws = [g for g in remaining_gws if (g <= HALF_SPLIT) == (h == 1)]
            t, alloc = _solve_dp(hchips, hgws, metrics)
            path_total += t
            for c, gw in alloc.items():
                if gw is None:
                    unused[c] += 1
                else:
                    wins[c][gw] += 1
                    gains[c][gw].append(_chip_value(c, gw, metrics[gw]))
        totals.append(path_total)

    result: dict[str, Any] = {
        "n_simulations": n_simulations,
        "remaining_gws": remaining_gws,
        "rules": "2 × each chip: set 1 valid GW1-19, set 2 valid GW20-38; one chip per GW",
        "expected_extra_points": round(sum(totals) / max(1, n_simulations), 1),
        "chips": {},
    }
    for c in chips:
        per_gw = [{
            "gw": g,
            "play_probability": round(100 * wins[c][g] / n_simulations, 1),
            "avg_gain_when_played": round(sum(gains[c][g]) / len(gains[c][g]), 2) if gains[c][g] else 0,
            "n_paths": wins[c][g],
        } for g in remaining_gws if _chip_allowed_in_gw(c, g)]
        per_gw.sort(key=lambda x: x["play_probability"], reverse=True)
        result["chips"][c] = {
            "best_gw": per_gw[0]["gw"] if per_gw and per_gw[0]["play_probability"] > 0 else None,
            "best_gw_probability": per_gw[0]["play_probability"] if per_gw else 0,
            "unused_probability": round(100 * unused[c] / n_simulations, 1),
            "ranked": per_gw[:5],
        }
    return result
