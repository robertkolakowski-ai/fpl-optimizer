from __future__ import annotations

from dataclasses import asdict, dataclass, field


@dataclass
class Team:
    id: int
    name: str
    short_name: str
    code: int = 0
    strength: int = 3
    strength_attack_home: int = 0
    strength_attack_away: int = 0
    strength_defence_home: int = 0
    strength_defence_away: int = 0

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Fixture:
    id: int
    gameweek: int | None
    home_team: int
    away_team: int
    home_difficulty: int
    away_difficulty: int
    finished: bool
    home_score: int | None = None
    away_score: int | None = None
    kickoff_time: str | None = None
    started: bool | None = None

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Gameweek:
    id: int
    name: str
    finished: bool
    is_current: bool
    is_next: bool
    deadline_time: str | None = None


@dataclass
class Player:
    id: int
    name: str
    team: int
    position: int  # 1=GK, 2=DEF, 3=MID, 4=FWD
    cost: float  # in millions (e.g. 6.5)
    total_points: int = 0
    minutes: int = 0
    goals: int = 0
    assists: int = 0
    clean_sheets: int = 0
    goals_conceded: int = 0
    bonus: int = 0
    form: float = 0.0
    points_per_game: float = 0.0
    xG: float = 0.0
    xA: float = 0.0
    ict_index: float = 0.0
    composite_score: float = 0.0
    fixture_difficulty: float = 0.0
    photo: str = ""
    selected_by_percent: float = 0.0
    transfers_in_event: int = 0
    transfers_out_event: int = 0
    cost_change_event: int = 0
    news: str = ""
    chance_of_playing: int | None = None
    # Expected points (FPL official)
    ep_next: float = 0.0
    ep_this: float = 0.0
    # Per-90 expected stats
    xG_per90: float = 0.0
    xA_per90: float = 0.0
    xGI_per90: float = 0.0
    xGC_per90: float = 0.0
    # Opta / BPS fields
    influence: float = 0.0
    creativity: float = 0.0
    threat: float = 0.0
    expected_goal_involvements: float = 0.0
    expected_goals_conceded: float = 0.0
    bps: int = 0
    saves: int = 0
    penalties_saved: int = 0
    penalties_missed: int = 0
    yellow_cards: int = 0
    red_cards: int = 0
    own_goals: int = 0
    starts: int = 0
    penalties_order: int = 0
    direct_freekicks_order: int = 0
    corners_order: int = 0
    rotation_risk: float = 0.0
    projected_minutes: float = 0.0
    selling_price: float = 0.0  # FPL selling price (0 = not set, use cost)
    status: str = "a"  # a=available d=doubtful i=injured s=suspended n=not in squad u=unavailable
    defensive_contribution: float = 0.0
    defensive_contribution_per_90: float = 0.0
    saves_per_90: float = 0.0
    team_code: int = 0
    # Recent per-GW minutes/starts (oldest → newest), from /event/{gw}/live
    recent_minutes: list = field(default_factory=list)
    recent_starts: list = field(default_factory=list)
    # ---- xPts engine output (xpts.py) — the ONLY numbers to compare across positions
    xpts: float = 0.0               # next GW expected points (blended with ep_next)
    xpts_model: float = 0.0         # next GW, pure model
    xpts_horizon: float = 0.0       # sum over the horizon
    xpts_by_gw: dict = field(default_factory=dict)
    xpts_breakdown: dict = field(default_factory=dict)
    xpts_fixtures: list = field(default_factory=list)
    xmins: float = 0.0
    # Next-GW points band (xpts_dist.attach_quantiles, lazy — None until a view asks)
    xpts_p10: float | None = None
    xpts_p50: float | None = None
    xpts_p90: float | None = None
    p_haul: float | None = None     # P(≥10 pts)
    p_blank: float | None = None    # P(≤2 pts)
    xpts_sd: float | None = None    # standard deviation of next-GW points
    p_start: float = 0.0
    p_avail: float = 1.0
    # Per-component score breakdown (form, ppg, xG, xA, clean_sheets, bonus, ict, fixture_ease)
    # Each entry: {"label": str, "raw": float, "normalized": float, "weight": float, "contribution": float}
    score_breakdown: list = field(default_factory=list)

    @property
    def sell_value(self) -> float:
        """Selling price if set, otherwise current cost."""
        return self.selling_price if self.selling_price > 0 else self.cost

    @property
    def position_name(self) -> str:
        return {1: "GK", 2: "DEF", 3: "MID", 4: "FWD"}.get(self.position, "??")

    def to_dict(self) -> dict:
        d = asdict(self)
        d["position_name"] = self.position_name
        return d


@dataclass
class Squad:
    players: list[Player] = field(default_factory=list)
    starting: list[Player] = field(default_factory=list)
    bench: list[Player] = field(default_factory=list)
    budget_remaining: float = 0.0
    captain_id: int | None = None
    vice_captain_id: int | None = None

    @property
    def total_cost(self) -> float:
        return sum(p.cost for p in self.players)

    def to_dict(self) -> dict:
        return {
            "starting": [p.to_dict() for p in self.starting],
            "bench": [p.to_dict() for p in self.bench],
            "total_cost": round(self.total_cost, 1),
            "budget_remaining": round(self.budget_remaining, 1),
            "total_score": round(sum(p.composite_score for p in self.players), 3),
            "xpts_starting": round(sum(p.xpts for p in self.starting), 2),
            "xpts_horizon_starting": round(sum(p.xpts_horizon for p in self.starting), 2),
            "captain_id": self.captain_id,
            "vice_captain_id": self.vice_captain_id,
        }
