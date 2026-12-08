"""Multi-period transfer planner (Optimizer 2.0).

One mixed-integer program over the whole horizon decides, for every GW t:
which players to buy/sell, the 15-man squad, the starting XI and the captain,
with free-transfer banking (max 5), -4 hits, budget with real selling prices
and the usual squad rules. This replaces the old greedy one-transfer-per-week
heuristic, which could not plan "roll now, double next week" or see a DGW
coming.

    max Σ_t δ^t [ Σ_p v_pt·y_pt + β Σ_p v_pt·(x_pt − y_pt) + Σ_p v_pt·c_pt ]
        − 4 Σ_t h_t − ε Σ_t n_t
    x_pt = x_p,t−1 + b_pt − s_pt               (squad flow)
    bank_t = bank_t−1 + Σ sell_p s_pt − Σ cost_p b_pt ≥ 0
    n_t = Σ_p b_pt,  n_t − h_t ≤ f_t,  f_t+1 ≤ f_t − (n_t − h_t) + 1,  1 ≤ f_t ≤ 5

v_pt = xPts of player p in GW t (``Player.xpts_by_gw``). ε is a small
per-transfer friction that encodes the risk profile (safe users don't churn
for 0.3 points).
"""
from __future__ import annotations

from dataclasses import dataclass

from pulp import LpInteger, LpMaximize, LpProblem, LpStatusOptimal, lpSum, value

from .models import Gameweek, Player
from .optimizer import (
    BENCH_WEIGHT,
    HIT_COST,
    MAX_FREE_TRANSFERS,
    MAX_PER_TEAM,
    POSITION_LIMITS,
    SQUAD_SIZE,
    STARTING_MAX,
    STARTING_MIN,
    STARTING_SIZE,
    _bin,
    get_solver,
)

CAPTAIN_CANDIDATES = 10

RISK_PROFILES = {
    #             friction per transfer, hits allowed, discount
    "safe":       (1.5, False, 0.85),
    "balanced":   (0.5, True, 0.90),
    "aggressive": (0.2, True, 0.95),
}


@dataclass
class PlanInput:
    squad: list[Player]
    players: list[Player]
    gameweeks: list[Gameweek]
    bank: float
    free_transfers: int = 1
    horizon: int = 6
    risk_profile: str = "balanced"
    max_transfers_per_gw: int = 3
    lock_ids: frozenset[int] = frozenset()
    exclude_ids: frozenset[int] = frozenset()


def _gw_list(players: list[Player], gameweeks: list[Gameweek], horizon: int) -> list[int]:
    nxt = next((g.id for g in gameweeks if g.is_next), None)
    if nxt is None:
        nxt = next((g.id + 1 for g in gameweeks if g.is_current), None)
    known = sorted({gw for p in players for gw in (p.xpts_by_gw or {})})
    if nxt is not None:
        known = [g for g in known if g >= nxt]
    return known[:horizon]


def _xp(p: Player, gw: int) -> float:
    if p.xpts_by_gw:
        return float(p.xpts_by_gw.get(gw, 0.0))
    return float(p.ep_next or 0.0)


def _pool(inp: PlanInput, gws: list[int], per_pos: int = 16) -> list[Player]:
    owned = {p.id for p in inp.squad}
    tot = {p.id: sum(_xp(p, g) for g in gws) for p in inp.players}
    out: dict[int, Player] = {}
    for p in inp.players:
        if p.id in owned or p.id in inp.lock_ids:
            out[p.id] = p
    for pos in (1, 2, 3, 4):
        grp = [p for p in inp.players if p.position == pos and p.id not in inp.exclude_ids
               and p.status not in ("u", "n")]
        for key in (lambda p: tot[p.id], lambda p: tot[p.id] / max(p.cost, 3.8)):
            for p in sorted(grp, key=key, reverse=True)[:per_pos]:
                out[p.id] = p
    by_id = {p.id: p for p in inp.players}
    # Owned players missing from all_players (edge case) keep their own object
    for p in inp.squad:
        out.setdefault(p.id, by_id.get(p.id, p))
    return list(out.values())


def plan(inp: PlanInput, *, allow_transfers: bool = True) -> dict:
    """Solve the plan. Returns {'gws': [...], 'objective': float, 'status': str}."""
    friction, hits_ok, disc = RISK_PROFILES.get(inp.risk_profile, RISK_PROFILES["balanced"])
    gws = _gw_list(inp.players + inp.squad, inp.gameweeks, inp.horizon)
    if not gws or len(inp.squad) != SQUAD_SIZE:
        return {"gws": [], "objective": 0.0, "status": "no-data"}
    pool = _pool(inp, gws)
    owned = {p.id for p in inp.squad}
    sell_price = {p.id: p.sell_value for p in inp.squad}
    T = range(len(gws))
    v = {(p.id, t): _xp(p, gws[t]) for p in pool for t in T}

    prob = LpProblem("FPL_MultiGW", LpMaximize)
    def var(name, lo=0, hi=None, cat="Continuous"):
        add = getattr(prob, "add_variable", None)
        if add is not None:
            return add(name, lowBound=lo, upBound=hi, cat=cat)
        from pulp import LpVariable  # pragma: no cover
        return LpVariable(name, lowBound=lo, upBound=hi, cat=cat)

    x = {(p.id, t): _bin(prob, f"x_{p.id}_{t}") for p in pool for t in T}
    # XI and captain are continuous: for an integral squad x, the XI polytope
    # (cardinality + per-position bounds, a laminar system) and the captain
    # simplex have integral optima, so the solver only branches on squad moves.
    y = {(p.id, t): var(f"y_{p.id}_{t}", 0, 1) for p in pool for t in T}
    # Captaincy only among the top candidates of each GW (nobody captains the
    # 40th-best player) — removes ~90 % of the c-binaries.
    # Owned players are always candidates, and "≤ 1" keeps the model feasible
    # even for an exotic squad without any candidate.
    cap_cand = {t: {p.id for p in sorted(pool, key=lambda q: -v[q.id, t])[:CAPTAIN_CANDIDATES]} | owned for t in T}
    c = {(p.id, t): var(f"c_{p.id}_{t}", 0, 1) for p in pool for t in T if p.id in cap_cand[t]}
    # No churn inside the horizon: owned players can only be sold, others only
    # bought (re-planned weekly anyway). Halves b/s binaries and tightens the LP
    # (≈ 5–10× faster) without changing realistic plans.
    b = {(p.id, t): _bin(prob, f"b_{p.id}_{t}") for p in pool for t in T if p.id not in owned}
    s = {(p.id, t): _bin(prob, f"s_{p.id}_{t}") for p in pool for t in T if p.id in owned}
    ZERO = 0

    bank = {t: var(f"bank_{t}", 0) for t in T}
    ft = {t: var(f"ft_{t}", 1 if t else 0, MAX_FREE_TRANSFERS, LpInteger) for t in list(T) + [len(gws)]}
    hits = {t: var(f"h_{t}", 0, None if hits_ok else 0, LpInteger) for t in T}
    n = {t: lpSum(b.get((p.id, t), ZERO) for p in pool) for t in T}

    prob += (
        lpSum((disc ** t) * (
            lpSum(v[p.id, t] * y[p.id, t] for p in pool)
            + BENCH_WEIGHT * lpSum(v[p.id, t] * (x[p.id, t] - y[p.id, t]) for p in pool)
            + lpSum(v[p.id, t] * c[p.id, t] for p in pool if (p.id, t) in c)
        ) for t in T)
        - HIT_COST * lpSum(hits.values())
        - friction * lpSum(n.values())
        + 0.5 * ft[len(gws)]  # small terminal value of banked transfers
    )
    prob += ft[0] == max(0, min(inp.free_transfers, MAX_FREE_TRANSFERS))
    for t in T:
        for p in pool:
            prev = (1 if p.id in owned else 0) if t == 0 else x[p.id, t - 1]
            prob += x[p.id, t] == prev + b.get((p.id, t), ZERO) - s.get((p.id, t), ZERO)
            prob += y[p.id, t] <= x[p.id, t]
            if (p.id, t) in c:
                prob += c[p.id, t] <= y[p.id, t]
            if p.id in inp.lock_ids:
                prob += x[p.id, t] == 1
            if p.id in inp.exclude_ids and p.id not in owned:
                prob += x[p.id, t] == 0
            if p.id in inp.exclude_ids and p.id in owned and t == 0:
                prob += s[p.id, 0] == 1
        prob += lpSum(y[p.id, t] for p in pool) == STARTING_SIZE
        prob += lpSum(c[p.id, t] for p in pool if (p.id, t) in c) <= 1
        for pos, lim in POSITION_LIMITS.items():
            prob += lpSum(x[p.id, t] for p in pool if p.position == pos) == lim
            prob += lpSum(y[p.id, t] for p in pool if p.position == pos) >= STARTING_MIN[pos]
            prob += lpSum(y[p.id, t] for p in pool if p.position == pos) <= STARTING_MAX[pos]
        for tid in {p.team for p in pool}:
            prob += lpSum(x[p.id, t] for p in pool if p.team == tid) <= MAX_PER_TEAM
        prev_bank = inp.bank if t == 0 else bank[t - 1]
        prob += bank[t] == prev_bank + lpSum(sell_price.get(p.id, p.cost) * s[p.id, t] for p in pool if (p.id, t) in s) \
            - lpSum(p.cost * b[p.id, t] for p in pool if (p.id, t) in b)
        prob += n[t] <= (inp.max_transfers_per_gw if allow_transfers else 0)
        prob += n[t] - hits[t] <= ft[t]
        prob += ft[t + 1] <= ft[t] - (n[t] - hits[t]) + 1
    warm = _set_hold_incumbent(inp, pool, gws, v, owned, x, y, c, b, s, bank, ft, hits)
    # Gap 0.5 %: looser gaps (1–1.5 %) or shorter limits cost 2–14 xPts of objective
    # on the mock squad for ~1–2 s saved; precompute in cron instead (/api/cron/precompute).
    prob.solve(get_solver(time_limit=12, gap=0.005, warm_start=warm))
    status = "optimal" if prob.status == LpStatusOptimal else "not-optimal"
    if prob.status != LpStatusOptimal and value(prob.objective) is None:
        return {"gws": [], "objective": 0.0, "status": status}

    by_id = {p.id: p for p in pool}
    out = []
    for t in T:
        bought = [by_id[pid] for (pid, tt), var_ in b.items() if tt == t and (value(var_) or 0) > 0.5]
        sold = [by_id[pid] for (pid, tt), var_ in s.items() if tt == t and (value(var_) or 0) > 0.5]
        xi = [p for p in pool if (value(y[p.id, t]) or 0) > 0.5]
        squad = [p for p in pool if (value(x[p.id, t]) or 0) > 0.5]
        cap = next((p for p in xi if (p.id, t) in c and (value(c[p.id, t]) or 0) > 0.5), None)
        xi_pts = sum(v[p.id, t] for p in xi) + (v[cap.id, t] if cap else 0)
        out.append({
            "gw": gws[t],
            "ft_before": int(round(value(ft[t]) or 0)),
            "hits": int(round(value(hits[t]) or 0)),
            "bought": bought,
            "sold": sold,
            "xi": xi,
            "squad": squad,
            "captain": cap,
            "xi_xpts": xi_pts,
            "bank": float(value(bank[t]) or 0.0),
        })
    return {"gws": out, "objective": float(value(prob.objective) or 0.0), "status": status}


def _best_xi(players: list[Player], score) -> list[Player]:
    """Greedy legal XI (1 GK, ≥3 DEF, ≥2 MID, ≥1 FWD, ≤ max per position)."""
    by_pos = {pos: sorted([p for p in players if p.position == pos], key=lambda p: -score(p)) for pos in (1, 2, 3, 4)}
    xi = by_pos[1][:1]
    for pos in (2, 3, 4):
        xi += by_pos[pos][:STARTING_MIN[pos]]
    rest = sorted([p for pos in (2, 3, 4) for p in by_pos[pos][STARTING_MIN[pos]:]], key=lambda p: -score(p))
    count = {pos: sum(1 for p in xi if p.position == pos) for pos in (1, 2, 3, 4)}
    for p in rest:
        if len(xi) >= STARTING_SIZE:
            break
        if count[p.position] < STARTING_MAX[p.position]:
            xi.append(p)
            count[p.position] += 1
    return xi


def _set_hold_incumbent(inp, pool, gws, v, owned, x, y, c, b, s, bank, ft, hits) -> bool:
    """MIP start = keep the squad (always feasible unless an owned player must go).

    Gives HiGHS a good incumbent from node 0 so it prunes instead of searching
    for a first feasible point. Returns False when the hold plan is infeasible.
    """
    if inp.exclude_ids & owned:
        return False
    squad = [p for p in pool if p.id in owned]
    if len(squad) != SQUAD_SIZE:
        return False
    ft_val = max(0, min(inp.free_transfers, MAX_FREE_TRANSFERS))
    for t in range(len(gws)):
        xi = {p.id for p in _best_xi(squad, lambda p, t=t: v[p.id, t])}
        cands = [pid for pid in xi if (pid, t) in c]
        cap = max(cands, key=lambda pid: v[pid, t]) if cands else None
        for p in pool:
            x[p.id, t].setInitialValue(1 if p.id in owned else 0)
            y[p.id, t].setInitialValue(1 if p.id in xi else 0)
            if (p.id, t) in c:
                c[p.id, t].setInitialValue(1 if p.id == cap else 0)
            if (p.id, t) in b:
                b[p.id, t].setInitialValue(0)
            if (p.id, t) in s:
                s[p.id, t].setInitialValue(0)
        bank[t].setInitialValue(inp.bank)
        hits[t].setInitialValue(0)
    # ft[t+1] ≤ ft[t] + 1 when nothing is used (capped at MAX, floor 1 after GW 0)
    seq = [ft_val]
    for _ in range(len(gws)):
        seq.append(max(1, min(MAX_FREE_TRANSFERS, seq[-1] + 1)))
    for t, val in enumerate(seq):
        ft[t].setInitialValue(val)
    return True


def _pair(sold: list[Player], bought: list[Player]) -> list[tuple[Player, Player]]:
    pairs, rest = [], list(bought)
    for o in sorted(sold, key=lambda p: p.position):
        m = next((i for i in rest if i.position == o.position), None)
        if m:
            rest.remove(m)
            pairs.append((o, m))
    return pairs


def _pdict(p: Player) -> dict:
    return {"id": p.id, "name": p.name, "position_name": p.position_name, "cost": p.cost,
            "team": p.team, "photo": p.photo}


def plan_to_rows(inp: PlanInput) -> list[dict]:
    """Legacy-compatible per-GW rows (what /api/multi-gw returns)."""
    with_t = plan(inp)
    hold = plan(inp, allow_transfers=False)
    if not with_t["gws"]:
        return []
    hold_pts = {g["gw"]: g["xi_xpts"] for g in hold["gws"]}
    rows, cum = [], 0.0
    for g in with_t["gws"]:
        moves = _pair(g["sold"], g["bought"])
        hit_cost = HIT_COST * g["hits"]
        gain = g["xi_xpts"] - hold_pts.get(g["gw"], g["xi_xpts"]) - hit_cost
        cum += gain
        first = moves[0] if moves else None
        rows.append({
            "gameweek": g["gw"],
            "gameweek_name": f"GW{g['gw']}",
            "free_transfers": g["ft_before"],
            "squad_xpts": round(g["xi_xpts"], 2),
            "transfers": [{"out": _pdict(o), "in": _pdict(i)} for o, i in moves],
            "transfer_out": _pdict(first[0]) if first else None,
            "transfer_in": _pdict(first[1]) if first else None,
            "hit_cost": hit_cost,
            "expected_points_gain": round(gain, 2),
            "cumulative_gain": round(cum, 2),
            "captain": _pdict(g["captain"]) if g["captain"] else None,
            "bank": round(g["bank"], 1),
            "action": "transfer" if moves else "roll",
        })
    return rows
