"""Squad, line-up, captain and transfer optimisation (MILP).

Everything here optimises **expected FPL points** (``Player.xpts_by_gw`` from
``xpts.py``) — never ``composite_score``. One mixed-integer program chooses
squad, starting XI and captain jointly:

    max  Σ V_p·start_p + β·Σ V_p·bench_p + Σ xPts_next_p·captain_p
    s.t. 15-man squad 2/5/5/3, ≤3 per club, budget, valid formation,
         start ≤ squad, captain ≤ start, exactly one captain

where V_p is the (discounted) horizon value of player p. ``optimize_transfers``
solves the same model anchored on the user's current squad with exact
selling prices, free transfers, -4 hits and the value of rolling a transfer.

Solver: HiGHS (``highspy``) when available, otherwise CBC bundled with PuLP.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass, field

from pulp import LpBinary, LpMaximize, LpProblem, LpStatusOptimal, LpVariable, lpSum, value

from .models import Player, Squad

POSITION_LIMITS = {1: 2, 2: 5, 3: 5, 4: 3}  # GK, DEF, MID, FWD
MAX_PER_TEAM = 3
SQUAD_SIZE = 15
STARTING_MIN = {1: 1, 2: 3, 3: 2, 4: 1}
STARTING_MAX = {1: 1, 2: 5, 3: 5, 4: 3}
STARTING_SIZE = 11

BENCH_WEIGHT = 0.10        # bench points only matter via auto-subs / Bench Boost
HORIZON_DISCOUNT = 0.90    # future GWs are less certain
HIT_COST = 4
MAX_FREE_TRANSFERS = 5
ROLL_VALUE = 1.2           # xPts value of carrying one free transfer forward


def _warm_highs_class():
    """HiGHS (highspy) that feeds the variables' initial values as a MIP start.

    PuLP 3.3's in-process HiGHS interface ignores ``warmStart``; this subclass
    passes a complete incumbent via ``Highs.setSolution`` before ``run()``.
    """
    from pulp import HiGHS

    class HiGHSWarm(HiGHS):
        def callSolver(self, lp):  # noqa: N802 - PuLP API
            try:
                import highspy

                cols = sorted(lp.variables(), key=lambda v: v.index)
                vals = [v.varValue for v in cols]
                if vals and all(x is not None for x in vals):
                    sol = highspy.HighsSolution()
                    sol.col_value = [float(x) for x in vals]
                    sol.value_valid = True
                    lp.solverModel.setSolution(sol)
            except Exception:  # pragma: no cover - warm start is an optimisation only
                pass
            lp.solverModel.run()

    return HiGHSWarm


def get_solver(msg: bool = False, time_limit: float = 20, gap: float | None = None, warm_start: bool = False):
    """Fastest available MILP solver (HiGHS → CBC).

    ``warm_start``: use the variables' ``setInitialValue`` values as a MIP start
    (all variables must have one).
    """
    try:
        from pulp import HiGHS

        kw = {"gapRel": gap} if gap else {}
        cls = _warm_highs_class() if warm_start else HiGHS
        s = cls(msg=msg, timeLimit=time_limit, **kw)
        if s.available():
            return s
    except Exception:  # pragma: no cover - optional dependency
        pass
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        from pulp import PULP_CBC_CMD

        return PULP_CBC_CMD(msg=msg, timeLimit=time_limit, warmStart=warm_start,
                            **({"gapRel": gap} if gap else {}))


def _bin(prob: LpProblem, name: str):
    """Binary variable — PuLP 4 style when available, PuLP 3 fallback."""
    add = getattr(prob, "add_variable", None)
    if add is not None:
        return add(name, cat=LpBinary)
    return LpVariable(name, cat=LpBinary)  # pragma: no cover - PuLP < 3.3


# ----------------------------------------------------------------- values --
def horizon_value(p: Player, horizon: int | None = None, discount: float = HORIZON_DISCOUNT) -> float:
    """Discounted sum of xPts over the first ``horizon`` GWs available."""
    gws = sorted(p.xpts_by_gw or {})
    if horizon:
        gws = gws[:horizon]
    if not gws:
        return float(p.xpts or p.ep_next or 0.0)
    return sum((discount ** i) * float(p.xpts_by_gw[g]) for i, g in enumerate(gws))


def next_gw_xpts(p: Player) -> float:
    gws = sorted(p.xpts_by_gw or {})
    return float(p.xpts_by_gw[gws[0]]) if gws else float(p.xpts or p.ep_next or 0.0)


def risk_adjusted_value(p: Player, risk_mode: str = "balanced", horizon: int | None = None) -> float:
    """Player objective value in xPts, adjusted for the chosen risk profile.

    - safe: penalise minutes risk and reward template (high-ownership) players
      — protects rank against big swings.
    - aggressive: reward low ownership (upside relative to the field).
    - balanced: pure expected points.
    """
    v = horizon_value(p, horizon)
    own = min(max(p.selected_by_percent or 0.0, 0.0), 100.0) / 100.0
    if risk_mode == "safe":
        minutes_risk = 1.0 - min(1.0, p.p_start or 0.0)
        return v * (1.0 - 0.15 * minutes_risk) + v * 0.06 * own
    if risk_mode == "aggressive":
        diff = max(0.0, 0.25 - own) / 0.25
        return v * (1.0 + 0.08 * diff) - v * 0.03 * own
    return v


def pick_captain(starters: list[Player]) -> tuple[Player | None, Player | None]:
    """Captain = highest next-GW xPts; vice = second (tie-break: horizon)."""
    ranked = sorted(starters, key=lambda p: (next_gw_xpts(p), horizon_value(p)), reverse=True)
    if not ranked:
        return None, None
    return ranked[0], (ranked[1] if len(ranked) > 1 else None)


def _prune_pool(players: list[Player], values: dict[int, float], keep_ids: set[int],
                per_pos: int = 45) -> list[Player]:
    """Shrink the LP: best players per position by value and by value-per-£, plus cheap fodder."""
    out: dict[int, Player] = {p.id: p for p in players if p.id in keep_ids}
    for pos in (1, 2, 3, 4):
        group = [p for p in players if p.position == pos and p.status != "u"]
        for key in (lambda p: values[p.id], lambda p: values[p.id] / max(p.cost, 3.5)):
            for p in sorted(group, key=key, reverse=True)[:per_pos]:
                out[p.id] = p
        for p in sorted(group, key=lambda p: (p.cost, -values[p.id]))[:8]:
            out[p.id] = p
    return list(out.values())


# ------------------------------------------------------------------ squad --
@dataclass
class _Model:
    prob: LpProblem
    x: dict
    y: dict
    c: dict


def _build_model(pool: list[Player], values: dict[int, float], nxt: dict[int, float],
                 name: str, bench_weight: float = BENCH_WEIGHT) -> _Model:
    prob = LpProblem(name, LpMaximize)
    x = {p.id: _bin(prob, f"x_{p.id}") for p in pool}
    y = {p.id: _bin(prob, f"y_{p.id}") for p in pool}
    c = {p.id: _bin(prob, f"c_{p.id}") for p in pool}
    prob += (
        lpSum(values[p.id] * y[p.id] for p in pool)
        + bench_weight * lpSum(values[p.id] * (x[p.id] - y[p.id]) for p in pool)
        + lpSum(nxt[p.id] * c[p.id] for p in pool)
    )
    prob += lpSum(x.values()) == SQUAD_SIZE
    prob += lpSum(y.values()) == STARTING_SIZE
    prob += lpSum(c.values()) == 1
    for p in pool:
        prob += y[p.id] <= x[p.id]
        prob += c[p.id] <= y[p.id]
    for pos, limit in POSITION_LIMITS.items():
        prob += lpSum(x[p.id] for p in pool if p.position == pos) == limit
        prob += lpSum(y[p.id] for p in pool if p.position == pos) >= STARTING_MIN[pos]
        prob += lpSum(y[p.id] for p in pool if p.position == pos) <= STARTING_MAX[pos]
    for tid in {p.team for p in pool}:
        prob += lpSum(x[p.id] for p in pool if p.team == tid) <= MAX_PER_TEAM
    return _Model(prob, x, y, c)


def _squad_from_solution(pool: list[Player], m: _Model) -> Squad:
    chosen = [p for p in pool if (value(m.x[p.id]) or 0) > 0.5]
    starting = [p for p in chosen if (value(m.y[p.id]) or 0) > 0.5]
    bench = [p for p in chosen if p not in starting]
    cap = next((p for p in starting if (value(m.c[p.id]) or 0) > 0.5), None)
    vice, _ = pick_captain([p for p in starting if p is not cap])
    starting.sort(key=lambda p: (p.position, -next_gw_xpts(p)))
    # Bench order: GK last-in-slot convention → outfield by next-GW xPts, then GK
    bench_out = sorted([p for p in bench if p.position != 1], key=lambda p: -next_gw_xpts(p))
    bench = bench_out + [p for p in bench if p.position == 1]
    squad = Squad(players=sorted(chosen, key=lambda p: (p.position, -next_gw_xpts(p))),
                  starting=starting, bench=bench)
    squad.captain_id = cap.id if cap else None
    squad.vice_captain_id = vice.id if vice else None
    return squad


def select_squad(
    players: list[Player],
    budget: float = 100.0,
    risk_mode: str = "balanced",
    score_overrides: dict[int, float] | None = None,
    *,
    horizon: int | None = None,
    lock_ids: set[int] | None = None,
    exclude_ids: set[int] | None = None,
) -> Squad:
    """Optimal 15-man squad from scratch (wildcard / free hit / new team).

    Args:
        score_overrides: {player_id: multiplier} — e.g. 1.2 = "I think he'll
            outperform by 20 %", 0.8 = "fading him".
        lock_ids / exclude_ids: force players in / out.
    """
    overrides = score_overrides or {}
    lock_ids = lock_ids or set()
    exclude_ids = exclude_ids or set()
    values = {p.id: risk_adjusted_value(p, risk_mode, horizon) * overrides.get(p.id, 1.0) for p in players}
    nxt = {p.id: next_gw_xpts(p) * overrides.get(p.id, 1.0) for p in players}
    pool = [p for p in _prune_pool(players, values, lock_ids) if p.id not in exclude_ids]
    m = _build_model(pool, values, nxt, "FPL_Squad")
    m.prob += lpSum(p.cost * m.x[p.id] for p in pool) <= budget + 1e-6
    for pid in lock_ids:
        if pid in m.x:
            m.prob += m.x[pid] == 1
    m.prob.solve(get_solver())
    if m.prob.status != LpStatusOptimal:
        raise ValueError("No feasible squad for these constraints (budget / locks).")
    squad = _squad_from_solution(pool, m)
    squad.budget_remaining = round(budget - squad.total_cost, 1)
    return squad


def _select_starting(squad: Squad, horizon: int | None = 1) -> None:
    """Best XI + captain for an existing 15 (default: next GW only)."""
    players = squad.players
    if len(players) < STARTING_SIZE:
        squad.starting, squad.bench = list(players), []
        return
    values = {p.id: horizon_value(p, horizon) for p in players}
    nxt = {p.id: next_gw_xpts(p) for p in players}
    prob = LpProblem("FPL_Starting", LpMaximize)
    y = {p.id: _bin(prob, f"y_{p.id}") for p in players}
    c = {p.id: _bin(prob, f"c_{p.id}") for p in players}
    prob += lpSum(values[p.id] * y[p.id] for p in players) + lpSum(nxt[p.id] * c[p.id] for p in players)
    prob += lpSum(y.values()) == STARTING_SIZE
    prob += lpSum(c.values()) == 1
    for p in players:
        prob += c[p.id] <= y[p.id]
    for pos in (1, 2, 3, 4):
        grp = [p for p in players if p.position == pos]
        if grp:
            prob += lpSum(y[p.id] for p in grp) >= min(STARTING_MIN[pos], len(grp))
            prob += lpSum(y[p.id] for p in grp) <= STARTING_MAX[pos]
    prob.solve(get_solver())
    starting = [p for p in players if (value(y[p.id]) or 0) > 0.5]
    bench = [p for p in players if p not in starting]
    squad.starting = sorted(starting, key=lambda p: (p.position, -next_gw_xpts(p)))
    out = sorted([p for p in bench if p.position != 1], key=lambda p: -next_gw_xpts(p))
    squad.bench = out + [p for p in bench if p.position == 1]
    cap, vice = pick_captain(squad.starting)
    squad.captain_id = cap.id if cap else None
    squad.vice_captain_id = vice.id if vice else None


# -------------------------------------------------------------- transfers --
@dataclass
class TransferMove:
    out: Player
    inn: Player

    def to_dict(self) -> dict:
        return {
            "out": {"id": self.out.id, "name": self.out.name, "team": self.out.team,
                    "position": self.out.position, "sell_price": round(self.out.sell_value, 1),
                    "xpts": self.out.xpts, "xpts_horizon": round(horizon_value(self.out), 2),
                    "photo": self.out.photo, "news": self.out.news, "status": self.out.status},
            "in": {"id": self.inn.id, "name": self.inn.name, "team": self.inn.team,
                   "position": self.inn.position, "price": round(self.inn.cost, 1),
                   "xpts": self.inn.xpts, "xpts_horizon": round(horizon_value(self.inn), 2),
                   "photo": self.inn.photo, "selected_by_percent": self.inn.selected_by_percent},
            "xpts_gain_horizon": round(horizon_value(self.inn) - horizon_value(self.out), 2),
        }


@dataclass
class TransferPlanResult:
    n_transfers: int
    moves: list[TransferMove] = field(default_factory=list)
    hit_cost: int = 0
    gross_gain: float = 0.0        # xPts over horizon vs. holding (lineup + captain re-optimised)
    roll_value: float = 0.0
    net_gain: float = 0.0
    bank_after: float = 0.0
    squad: Squad | None = None

    def to_dict(self) -> dict:
        return {
            "n_transfers": self.n_transfers,
            "moves": [m.to_dict() for m in self.moves],
            "hit_cost": self.hit_cost,
            "gross_gain": round(self.gross_gain, 2),
            "roll_value": round(self.roll_value, 2),
            "net_gain": round(self.net_gain, 2),
            "bank_after": round(self.bank_after, 1),
            "captain_id": self.squad.captain_id if self.squad else None,
            "vice_captain_id": self.squad.vice_captain_id if self.squad else None,
            "starting_ids": [p.id for p in self.squad.starting] if self.squad else [],
            "bench_ids": [p.id for p in self.squad.bench] if self.squad else [],
        }


def optimize_transfers(
    current: list[Player],
    all_players: list[Player],
    bank: float,
    free_transfers: int = 1,
    *,
    max_transfers: int = 3,
    horizon: int | None = 5,
    risk_mode: str = "balanced",
    lock_ids: set[int] | None = None,
    exclude_ids: set[int] | None = None,
) -> list[TransferPlanResult]:
    """Best plan for each number of transfers 0..max_transfers, ranked by net gain.

    Budget uses real selling prices (``Player.sell_value``) for owned players.
    Net gain = horizon xPts gain − 4·hits + value of rolled free transfers.
    """
    free_transfers = max(0, min(free_transfers, MAX_FREE_TRANSFERS))
    lock_ids = lock_ids or set()
    exclude_ids = exclude_ids or set()
    owned = {p.id for p in current}
    by_id = {p.id: p for p in all_players}
    cur_players = [by_id.get(p.id, p) for p in current]
    sell = {p.id: p.sell_value for p in current}
    values = {p.id: risk_adjusted_value(p, risk_mode, horizon) for p in all_players}
    for p in cur_players:
        values.setdefault(p.id, risk_adjusted_value(p, risk_mode, horizon))
    nxt = {p.id: next_gw_xpts(p) for p in list(all_players) + cur_players}
    pool = _prune_pool(all_players, values, owned | lock_ids)
    pool_ids = {p.id for p in pool}
    pool += [p for p in cur_players if p.id not in pool_ids]
    pool = [p for p in pool if p.id not in exclude_ids or p.id in owned]
    budget_total = bank + sum(sell.values())

    results: list[TransferPlanResult] = []
    base_obj = None
    for k in range(0, max_transfers + 1):
        m = _build_model(pool, values, nxt, f"FPL_Transfers_{k}")
        m.prob += (lpSum(p.cost * m.x[p.id] for p in pool if p.id not in owned)
                   + lpSum(sell[p.id] * m.x[p.id] for p in pool if p.id in owned)) <= budget_total + 1e-6
        m.prob += lpSum(m.x[p.id] for p in pool if p.id not in owned) == k
        for pid in lock_ids & pool_ids:
            m.prob += m.x[pid] == 1
        for pid in exclude_ids & owned:
            if pid in m.x and k > 0:
                m.prob += m.x[pid] == 0
        m.prob.solve(get_solver())
        if m.prob.status != LpStatusOptimal:
            continue
        obj = value(m.prob.objective) or 0.0
        if base_obj is None:
            base_obj = obj
        squad = _squad_from_solution(pool, m)
        outs = sorted([by_id.get(pid) or next(p for p in cur_players if p.id == pid)
                       for pid in owned if pid not in {p.id for p in squad.players}],
                      key=lambda p: p.position)
        ins = sorted([p for p in squad.players if p.id not in owned], key=lambda p: p.position)
        moves = _pair_moves(outs, ins)
        hits = max(0, k - free_transfers)
        carried = max(0, free_transfers - k)
        # Carrying FTs is worth ROLL_VALUE each, but a 5th banked FT is wasted.
        roll = ROLL_VALUE * min(carried, MAX_FREE_TRANSFERS - 1)
        spent = sum(p.cost for p in ins) - sum(sell[p.id] for p in outs)
        res = TransferPlanResult(
            n_transfers=k, moves=moves, hit_cost=HIT_COST * hits,
            gross_gain=obj - base_obj, roll_value=roll,
            net_gain=obj - base_obj - HIT_COST * hits + roll,
            bank_after=bank - spent, squad=squad,
        )
        results.append(res)
    results.sort(key=lambda r: -r.net_gain)
    return results


def _pair_moves(outs: list[Player], ins: list[Player]) -> list[TransferMove]:
    """Pair sold and bought players by position (FPL transfers are like-for-like)."""
    moves: list[TransferMove] = []
    remaining = list(ins)
    for o in outs:
        match = next((i for i in remaining if i.position == o.position), None)
        if match:
            remaining.remove(match)
            moves.append(TransferMove(o, match))
    return moves
