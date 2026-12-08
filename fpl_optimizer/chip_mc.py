"""Monte Carlo chip timing with exact DP allocation per simulated season path.

FPL 2025/26+ rules: **every** chip comes twice — one set for GW1-19 and one
for GW20-38 (Wildcard, Free Hit, Bench Boost, Triple Captain). First-half
chips expire at the GW19 deadline. At most one chip per GW.

Per-GW player means come from the xPts engine (``xpts_by_gw``), so doubles
and blanks are priced in. Beyond the xPts horizon we extrapolate each
player's per-fixture xPts × the number of fixtures his team has that GW.
The recommended timing is decided ex-ante (exact DP on expected values);
Monte Carlo paths with zero-inflated, right-skewed scores then evaluate that
plan (spread) and how robust each GW choice is in hindsight.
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


ChipWindows = dict  # code ("BB1") -> (start_event, stop_event), inclusive
DEFAULT_WINDOWS: ChipWindows = {f"{c}{h}": ((1, HALF_SPLIT) if h == 1 else (HALF_SPLIT + 1, 38))
                                for h in (1, 2) for c in CHIP_TYPES}

_FPL_CHIP = {"wildcard": "WC", "freehit": "FH", "bboost": "BB", "3xc": "TC"}


def windows_from_bootstrap(chips: list[dict] | None) -> ChipWindows:
    """Chip windows from ``bootstrap-static['chips']`` (name, number, start/stop_event).

    Lets the app follow FPL rule changes (e.g. different split GW, extra chip
    sets) without a code change. Chip kinds the model cannot value (anything not
    WC/FH/BB/TC) are ignored. Falls back to the 2025/26 two-halves rules.
    """
    out: ChipWindows = {}
    for c in chips or []:
        kind = _FPL_CHIP.get(str(c.get("name", "")).lower())
        if not kind:
            continue
        try:
            start, stop, num = int(c.get("start_event") or 1), int(c.get("stop_event") or 38), int(c.get("number") or 1)
        except (TypeError, ValueError):
            continue
        out[f"{kind}{num}"] = (start, stop)
    return out or dict(DEFAULT_WINDOWS)


def unsupported_chips(chips: list[dict] | None) -> list[str]:
    """Names of chips in bootstrap the model cannot value (shown as a note in the UI)."""
    return sorted({str(c.get("name")) for c in chips or [] if str(c.get("name", "")).lower() not in _FPL_CHIP})


def _chip_allowed_in_gw(chip: str, gw: int, windows: ChipWindows | None = None) -> bool:
    lo, hi = (windows or DEFAULT_WINDOWS).get(chip, (0, -1))
    return lo <= gw <= hi


def available_chip_codes(chips_used: list[dict], windows: ChipWindows | None = None) -> list[str]:
    """Chip codes still available given FPL entry-history ``chips`` [{name, event}].

    A used chip consumes the copy whose window contains the GW it was played in.
    """
    windows = windows or DEFAULT_WINDOWS
    used = set()
    for c in chips_used or []:
        kind = _FPL_CHIP.get(c.get("name", ""))
        ev = c.get("event") or 0
        if not kind:
            continue
        match = next((code for code, (lo, hi) in sorted(windows.items())
                      if code.startswith(kind) and lo <= ev <= hi and code not in used), None)
        used.add(match or f"{kind}{1 if ev <= HALF_SPLIT else 2}")
    return [c for c in sorted(windows, key=lambda k: (k[2:], CHIP_TYPES.index(k[:2]))) if c not in used]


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


def _chip_value(chip: str, gw: int, m: dict[str, float], realised: bool = False) -> float:
    """Chip gain for one GW. Ex-ante FH/WC gaps are clipped at 0 (you would not
    play it); *realised* gaps are not — a Free Hit team can underperform."""
    kind = chip[:2]
    if kind == "TC":
        return m["captain"]                      # third copy of the captain's score
    if kind == "BB":
        return m["bench"]
    gap = m["top_xi"] - m["my_xi"]
    if not realised:
        gap = max(0.0, gap)
    if kind == "FH":
        return gap
    if kind == "WC":
        return WC_FACTOR * gap
    return 0.0


def _solve_dp(chips: list[str], gws: list[int], metrics: dict[int, dict[str, float]],
              windows: ChipWindows | None = None) -> tuple[float, dict[str, int | None]]:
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
            if used & bit[c] or not _chip_allowed_in_gw(c, gws[i], windows):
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


def _expected_metrics(pool: list[Player], means: dict[int, dict[int, float]], gws: list[int],
                      squad_ids: set[int] | None) -> dict[int, dict[str, float]]:
    """Ex-ante (expected) metrics per GW — what a manager can actually plan on."""
    out: dict[int, dict[str, float]] = {}
    for gw in gws:
        mus = sorted(((p, means[p.id][gw]) for p in pool), key=lambda t: -t[1])
        top_xi = sum(m for _, m in mus[:11])
        mine = [m for p, m in mus if squad_ids and p.id in squad_ids]
        out[gw] = {
            "top_xi": top_xi,
            "my_xi": sum(mine[:11]),
            "bench": sum(mine[11:15]),
            "captain": mine[0] if mine else 0.0,
        }
    return out


def _template_squad_ids(players: list[Player]) -> set[int]:
    """Without a user team, value chips against a realistic optimal 15 (its
    bench is cheap enablers) instead of the 'weakest of the top-80' heuristic,
    which priced a bench like four premium starters."""
    try:
        from .optimizer import select_squad
        squad = select_squad(players, budget=100.0)
        return {p.id for p in squad.players}
    except Exception:  # pragma: no cover - solver unavailable
        ranked = sorted(players, key=lambda p: -(p.xpts or 0.0))
        return {p.id for p in ranked[:15]}


def _pct(vals: list[float], q: float) -> float:
    if not vals:
        return 0.0
    v = sorted(vals)
    return v[min(len(v) - 1, max(0, int(round(q * (len(v) - 1)))))]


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
    windows: ChipWindows | None = None,
) -> dict[str, Any]:
    """Chip timing: **plan ex-ante, evaluate with Monte Carlo**.

    1. Expected per-GW metrics (bench, captain, FH/WC gap) from the xPts means.
    2. Exact DP per half on those expectations → recommended GW per chip.
    3. Monte Carlo: sample season paths and score the *recommended* plan
       (mean / p10 / p90), plus how often each GW turned out to be the
       hindsight-best ("robustness"). Earlier versions reported the average
       gain *conditional on being hindsight-best*, which is a max-of-N order
       statistic and overstated every chip (BB ≈ 27 instead of ≈ 10).
    """
    if not remaining_gws:
        return {"error": "No remaining gameweeks"}
    windows = windows or DEFAULT_WINDOWS
    chips = [c for c in (chips_available or list(windows))
             if c in windows and any(_chip_allowed_in_gw(c, g, windows) for g in remaining_gws)]
    del gameweeks
    generic = not squad_ids
    if generic:
        squad_ids = _template_squad_ids(players)
    means = player_gw_means(players, fixtures, remaining_gws)
    pool = sorted(players, key=lambda p: -sum(means[p.id].values()))[:top_pool]
    pool += [p for p in players if p.id in squad_ids and p not in pool]
    # One DP per chip *set* (copy number). Sets whose windows overlap are merged
    # so the one-chip-per-GW rule still holds across them.
    groups: list[list[str]] = []
    for num in sorted({c[2:] for c in chips}):
        g = [c for c in chips if c[2:] == num]
        span = set().union(*(range(windows[c][0], windows[c][1] + 1) for c in g))
        for other in groups:
            if span & set().union(*(range(windows[c][0], windows[c][1] + 1) for c in other)):
                other.extend(g)
                break
        else:
            groups.append(g)

    # 1–2: ex-ante plan
    exp_m = _expected_metrics(pool, means, remaining_gws, squad_ids)
    plan: dict[str, int | None] = {c: None for c in chips}
    for gchips in groups:
        ggws = [g for g in remaining_gws if any(_chip_allowed_in_gw(c, g, windows) for c in gchips)]
        if ggws:
            _, alloc = _solve_dp(gchips, ggws, exp_m, windows)
            plan.update(alloc)

    # 3: Monte Carlo evaluation
    rng = random.Random(seed)
    realised: dict[str, list[float]] = {c: [] for c in chips}
    hindsight = {c: {g: 0 for g in remaining_gws} for c in chips}
    totals: list[float] = []
    for _ in range(n_simulations):
        metrics = _per_gw_metrics(pool, means, remaining_gws, rng, squad_ids)
        path = 0.0
        for c in chips:
            gw = plan.get(c)
            if gw is not None:
                v = _chip_value(c, gw, metrics[gw], realised=True)
                realised[c].append(v)
                path += v
            allowed = [g for g in remaining_gws if _chip_allowed_in_gw(c, g, windows)]
            if allowed:
                best_g = max(allowed, key=lambda g: _chip_value(c, g, metrics[g]))
                hindsight[c][best_g] += 1
        totals.append(path)

    result: dict[str, Any] = {
        "n_simulations": n_simulations,
        "remaining_gws": remaining_gws,
        "method": "ex-ante DP on expected xPts, Monte Carlo evaluation",
        "squad_basis": "template" if generic else "user",
        "rules": "; ".join(f"{c} GW{lo}–{hi}" for c, (lo, hi) in sorted(windows.items(), key=lambda kv: (kv[1], kv[0])))
                 + "; one chip per GW",
        "windows": {c: list(w) for c, w in windows.items()},
        "expected_extra_points": round(sum(totals) / max(1, n_simulations), 1),
        "expected_extra_points_p10": round(_pct(totals, 0.10), 1),
        "expected_extra_points_p90": round(_pct(totals, 0.90), 1),
        "plan": {c: g for c, g in plan.items()},
        "chips": {},
    }
    for c in chips:
        per_gw = [{
            "gw": g,
            "expected_gain": round(_chip_value(c, g, exp_m[g]), 2),
            "avg_gain_when_played": round(_chip_value(c, g, exp_m[g]), 2),   # back-compat alias
            "play_probability": round(100 * hindsight[c][g] / n_simulations, 1),  # hindsight-best share
            "n_paths": hindsight[c][g],
        } for g in remaining_gws if _chip_allowed_in_gw(c, g, windows)]
        per_gw.sort(key=lambda x: x["expected_gain"], reverse=True)
        gw = plan.get(c)
        rec = next((r for r in per_gw if r["gw"] == gw), None)
        vals = realised[c]
        # Flat profile (e.g. beyond the xPts horizon with no doubles/blanks):
        # the "best" GW is a tie-break, so tell the user to wait.
        top2 = [r["expected_gain"] for r in per_gw[:2]]
        flat = len(top2) == 2 and top2[0] > 0 and (top2[0] - top2[1]) / top2[0] < 0.03
        result["chips"][c] = {
            "best_gw": gw,
            "confidence": "low" if flat else ("high" if rec and rec["play_probability"] >= 25 else "medium"),
            "advice": "wait" if flat else "plan",
            "best_gw_probability": rec["play_probability"] if rec else 0,
            "expected_gain": round(sum(vals) / len(vals), 2) if vals else 0.0,
            "gain_p10": round(_pct(vals, 0.10), 1),
            "gain_p90": round(_pct(vals, 0.90), 1),
            "unused_probability": 0.0 if gw is not None else 100.0,
            "ranked": per_gw[:5],
            "by_gw": sorted(per_gw, key=lambda r: r["gw"]),
        }
    return result
