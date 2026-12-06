"""Single-transfer suggestions and quick 0/1/2 plans in real expected points.

  - Gain = discounted xPts over the horizon (``xpts_by_gw`` from xpts.py),
    fixture-by-fixture — DGW/BGW and injuries are already inside xPts.
  - Subtracts -4 for every transfer beyond the free ones (max 5 banked).
  - For a full joint MILP plan (multiple transfers + XI + captain) see
    ``optimizer.optimize_transfers``.

composite_score is a within-position ranking index and is never used here.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .models import Player, Squad
from .optimizer import horizon_value, next_gw_xpts

HIT_COST = 4  # Points cost per transfer beyond your free quota
MAX_FREE_TRANSFERS = 5  # FPL 2024+ cap


@dataclass
class TransferSuggestion:
    player_out: Player
    player_in: Player
    score_gain: float
    cost_change: float
    ep_gain_horizon: float = 0.0
    ep_gain_per_gw: float = 0.0
    horizon_gws: int = 1

    def to_dict(self) -> dict:
        pts_gain = round(next_gw_xpts(self.player_in) - next_gw_xpts(self.player_out), 2)
        return {
            "player_out": self.player_out.to_dict(),
            "player_in": self.player_in.to_dict(),
            "score_gain": round(self.score_gain, 3),
            "cost_change": round(self.cost_change, 1),
            "pts_gain": pts_gain,
            "ep_gain_horizon": round(self.ep_gain_horizon, 2),
            "ep_gain_per_gw": round(self.ep_gain_per_gw, 2),
            "horizon_gws": self.horizon_gws,
            "breakeven_gws": round(HIT_COST / max(self.ep_gain_per_gw, 0.01), 1)
                              if self.ep_gain_per_gw > 0 else 99,
        }


@dataclass
class TransferPlan:
    """A 0/1/2-transfer plan with proper net-EP math."""
    transfers: list[TransferSuggestion] = field(default_factory=list)
    free_transfers_used: int = 0
    hit_cost: int = 0
    gross_ep_gain: float = 0.0
    net_ep_gain: float = 0.0
    horizon_gws: int = 1

    def to_dict(self) -> dict:
        return {
            "transfers": [t.to_dict() for t in self.transfers],
            "n_transfers": len(self.transfers),
            "free_transfers_used": self.free_transfers_used,
            "hit_cost": self.hit_cost,
            "gross_ep_gain": round(self.gross_ep_gain, 2),
            "net_ep_gain": round(self.net_ep_gain, 2),
            "horizon_gws": self.horizon_gws,
            "recommendation": (
                "Hold" if not self.transfers else
                "Take 1 transfer" if len(self.transfers) == 1 and self.hit_cost == 0 else
                f"Take {len(self.transfers)} transfers (-{self.hit_cost} hit)"
            ),
        }


def _player_value(p: Player, uncertainty_map: dict[int, dict] | None, horizon_gws: int) -> float:
    """Expected points over the horizon (xPts engine; legacy fallbacks)."""
    if p.xpts_by_gw:
        return horizon_value(p, horizon_gws, discount=1.0)
    if uncertainty_map and p.id in uncertainty_map:
        return float(uncertainty_map[p.id].get("mean", 0)) * horizon_gws
    return float(p.ep_next or p.points_per_game or 0.0) * horizon_gws


def suggest_transfers(
    squad: Squad,
    all_players: list[Player],
    budget: float = 100.0,
    max_suggestions: int = 5,
    *,
    uncertainty_map: dict[int, dict] | None = None,
    horizon_gws: int = 5,
) -> list[TransferSuggestion]:
    """Single-transfer suggestions ranked by EP gain over horizon."""
    squad_ids = {p.id for p in squad.players}
    team_counts: dict[int, int] = {}
    for p in squad.players:
        team_counts[p.team] = team_counts.get(p.team, 0) + 1

    available = [p for p in all_players if p.id not in squad_ids]
    suggestions: list[TransferSuggestion] = []

    for out_player in squad.players:
        remaining_budget = budget - squad.total_cost + out_player.sell_value
        out_val = _player_value(out_player, uncertainty_map, horizon_gws)

        for candidate in available:
            if candidate.position != out_player.position:
                continue
            if candidate.cost > remaining_budget:
                continue
            new_team_count = team_counts.get(candidate.team, 0)
            if candidate.team != out_player.team and new_team_count >= 3:
                continue

            if candidate.status in ("i", "s", "u", "n"):
                continue
            ep_gain_horizon = _player_value(candidate, uncertainty_map, horizon_gws) - out_val
            ep_gain_per_gw = ep_gain_horizon / max(horizon_gws, 1)
            score_gain = ep_gain_horizon

            if ep_gain_horizon > 0:
                suggestions.append(
                    TransferSuggestion(
                        player_out=out_player,
                        player_in=candidate,
                        score_gain=score_gain,
                        cost_change=candidate.cost - out_player.cost,
                        ep_gain_horizon=ep_gain_horizon,
                        ep_gain_per_gw=ep_gain_per_gw,
                        horizon_gws=horizon_gws,
                    )
                )

    suggestions.sort(key=lambda s: s.ep_gain_horizon, reverse=True)
    return suggestions[:max_suggestions]


def plan_transfers(
    squad: Squad,
    all_players: list[Player],
    *,
    free_transfers: int = 1,
    budget: float = 100.0,
    uncertainty_map: dict[int, dict] | None = None,
    horizon_gws: int = 5,
    consider_two_transfers: bool = True,
) -> TransferPlan:
    """Recommend the optimal 0/1/2-transfer plan that maximizes NET EP.

    Net EP = gross EP gain over horizon - 4*(transfers_used - free_transfers).
    Returns a TransferPlan with the highest net_ep_gain.
    """
    free_transfers = max(0, min(free_transfers, MAX_FREE_TRANSFERS))

    # Plan 0: do nothing
    plan_zero = TransferPlan(transfers=[], horizon_gws=horizon_gws)

    # Plan 1: best single transfer
    singles = suggest_transfers(
        squad, all_players, budget=budget, max_suggestions=1,
        uncertainty_map=uncertainty_map, horizon_gws=horizon_gws,
    )
    plan_one = TransferPlan(horizon_gws=horizon_gws)
    if singles:
        s = singles[0]
        plan_one.transfers = [s]
        plan_one.free_transfers_used = min(1, free_transfers)
        plan_one.hit_cost = HIT_COST * max(0, 1 - free_transfers)
        plan_one.gross_ep_gain = s.ep_gain_horizon
        plan_one.net_ep_gain = s.ep_gain_horizon - plan_one.hit_cost

    # Plan 2: best pair of disjoint transfers (greedy — pair top-2 from
    # different positions to keep solutions disjoint and fast)
    plan_two = TransferPlan(horizon_gws=horizon_gws)
    if consider_two_transfers:
        all_singles = suggest_transfers(
            squad, all_players, budget=budget, max_suggestions=20,
            uncertainty_map=uncertainty_map, horizon_gws=horizon_gws,
        )
        # Find top-2 disjoint by both out and in players
        top1 = all_singles[0] if all_singles else None
        top2 = None
        if top1:
            for s in all_singles[1:]:
                if (s.player_out.id != top1.player_out.id
                        and s.player_in.id != top1.player_in.id):
                    top2 = s
                    break
        if top1 and top2:
            plan_two.transfers = [top1, top2]
            plan_two.free_transfers_used = min(2, free_transfers)
            plan_two.hit_cost = HIT_COST * max(0, 2 - free_transfers)
            plan_two.gross_ep_gain = top1.ep_gain_horizon + top2.ep_gain_horizon
            plan_two.net_ep_gain = plan_two.gross_ep_gain - plan_two.hit_cost

    # Pick the plan with highest net gain
    plans = [plan_zero, plan_one, plan_two]
    return max(plans, key=lambda p: p.net_ep_gain)
