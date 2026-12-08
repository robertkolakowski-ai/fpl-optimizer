"""Points *distribution* for the next gameweek — p10 / p50 / p90 per player.

Built from exactly the same per-fixture inputs as ``xpts.fixture_xpts`` so the
band is consistent with the point estimate. Exact discrete convolution (no
Monte Carlo noise, no numpy):

    minutes state   none · sub (<60) · start <60 · start ≥60   (mixture)
    goals           Poisson(xG-rate × mins)        → k × goal_pts[pos]
    assists         Poisson(xA-rate × mins)        → k × 3
    clean sheet     Bernoulli(P(CS)) in ≥60 state  → cs_pts[pos]
    conceded        Poisson(λ_O × mins)            → −⌊k/2⌋        (GK/DEF)
    saves           Poisson(saves-rate × mins)     → ⌊k/3⌋         (GK)
    DEFCON          Bernoulli(P(DC ≥ thr))         → 2
    bonus           mean preserved as 1–3 pts      (coarse)
    cards           Bernoulli(yellow)              → −1

Components are treated as independent given the minutes state (goals ⟂ bonus
etc.), which slightly narrows the upper tail; good enough for a decision band.
Double gameweeks convolve the fixtures.

Computed lazily (``attach_quantiles``) — only for players a view actually shows.
"""
from __future__ import annotations

import math

from .models import Player

_LO = -10  # pmf index offset (most negative realistic score)


def _poisson(lam: float, kmax: int = 8) -> list[float]:
    if lam <= 1e-9:
        return [1.0]
    out = [math.exp(-lam)]
    for k in range(1, kmax + 1):
        out.append(out[-1] * lam / k)
    s = sum(out)
    out[-1] += max(0.0, 1.0 - s)  # lump the tail
    return out


def _conv(a: dict[int, float], b: dict[int, float]) -> dict[int, float]:
    out: dict[int, float] = {}
    for x, px in a.items():
        if px < 1e-7:
            continue
        for y, py in b.items():
            if py < 1e-7:
                continue
            out[x + y] = out.get(x + y, 0.0) + px * py
    return out


def _mapped(pmf: list[float], f) -> dict[int, float]:
    out: dict[int, float] = {}
    for k, p in enumerate(pmf):
        v = f(k)
        out[v] = out.get(v, 0.0) + p
    return out


def _bern(p: float, v: int) -> dict[int, float]:
    p = max(0.0, min(1.0, p))
    return {0: 1.0 - p, v: p} if v else {0: 1.0}


def fixture_pmf(p: Player, f: dict) -> dict[int, float]:
    """pmf over integer points for one fixture. ``f`` holds the inputs stored by
    ``compute_xpts`` in ``Player._xdist`` (see there)."""
    from .xpts import ASSIST_PTS, CS_PTS, DEFCON_PTS, DEFCON_THRESHOLD, GOAL_PTS, negbin_sf

    pos = p.position
    p_avail, p_start, p_sub = f["p_avail"], f["p_start"], f["p_sub"]
    m_start, m_sub = f["mins_start"], f["mins_sub"]
    q60 = min(1.0, max(0.0, (m_start - 45.0) / 40.0))
    p_play = p_avail * min(1.0, p_start + p_sub)
    w_start60 = p_avail * p_start * q60
    w_start_lt60 = p_avail * p_start * (1 - q60)
    w_sub = max(0.0, p_play - p_avail * p_start)
    w_none = max(0.0, 1.0 - w_start60 - w_start_lt60 - w_sub)

    total: dict[int, float] = {0: w_none} if w_none > 0 else {}
    states = ((w_start60, m_start, True), (w_start_lt60, 50.0, False), (w_sub, m_sub, False))
    for w, mins, sixty in states:
        if w <= 1e-6:
            continue
        frac = mins / 90.0
        d: dict[int, float] = {2 if sixty else 1: 1.0}
        d = _conv(d, _mapped(_poisson(f["g90"] * frac), lambda k: k * GOAL_PTS[pos]))
        d = _conv(d, _mapped(_poisson(f["a90"] * frac), lambda k: k * ASSIST_PTS))
        if sixty and CS_PTS[pos]:
            p_cs = math.exp(-f["lam_against"] * frac) * f["cs_mult"]
            d = _conv(d, _bern(p_cs, CS_PTS[pos]))
        if pos in (1, 2):
            d = _conv(d, _mapped(_poisson(f["lam_against"] * frac), lambda k: -(k // 2)))
        if pos == 1:
            d = _conv(d, _mapped(_poisson(f["saves90"] * frac, 12), lambda k: k // 3))
        if pos in (2, 3, 4) and f.get("dc90"):
            p_dc = negbin_sf(DEFCON_THRESHOLD[pos], f["dc90"] * frac, f["dc_r"])
            d = _conv(d, _bern(p_dc, DEFCON_PTS))
        b = f["bonus90"] * frac
        if b > 0:
            # mean-preserving: bonus arrives as 1/2/3 with typical 0.3/0.35/0.35 split (~2.05 avg)
            pb = min(0.95, b / 2.05)
            d = _conv(d, {0: 1 - pb, 1: pb * 0.3, 2: pb * 0.35, 3: pb * 0.35})
        d = _conv(d, _bern(f["yellow90"] * frac, -1))
        for x, px in d.items():
            total[x] = total.get(x, 0.0) + w * px
    return total


def gw_pmf(p: Player) -> dict[int, float]:
    fx = getattr(p, "_xdist", None) or []
    if not fx:
        return {0: 1.0}
    out: dict[int, float] = {0: 1.0}
    for f in fx:
        out = _conv(out, fixture_pmf(p, f))
    return out


def quantiles(pmf: dict[int, float], qs=(0.1, 0.5, 0.9)) -> list[float]:
    items = sorted(pmf.items())
    s = sum(v for _, v in items) or 1.0
    res = []
    for q in qs:
        acc = 0.0
        val = items[-1][0] if items else 0
        for x, px in items:
            acc += px / s
            if acc >= q - 1e-9:
                val = x
                break
        res.append(float(val))
    return res


def attach_quantiles(players, force: bool = False) -> None:
    """Set ``p.xpts_p10 / p50 / p90`` and ``p.p_haul`` (P(≥10 pts)) for the next GW.

    The pmf is built from model inputs (``xpts_model``); when FPL news pulled the
    point estimate down (ep blend), the band is shifted by the same amount.
    """
    for p in players:
        if not force and getattr(p, "xpts_p90", None) is not None:
            continue
        pmf = gw_pmf(p)
        q10, q50, q90 = quantiles(pmf)
        shift = (p.xpts or 0.0) - (p.xpts_model or 0.0)
        if shift < -0.05:
            q10, q50, q90 = (max(0.0, q + shift) if q > 0 else q for q in (q10, q50, q90))
        p.xpts_p10, p.xpts_p50, p.xpts_p90 = round(q10, 1), round(q50, 1), round(q90, 1)
        p.p_haul = round(sum(v for x, v in pmf.items() if x >= 10), 3)
        p.p_blank = round(sum(v for x, v in pmf.items() if x <= 2), 3)
        mean = sum(x * v for x, v in pmf.items())
        p.xpts_sd = round(max(0.0, sum(x * x * v for x, v in pmf.items()) - mean * mean) ** 0.5, 2)
