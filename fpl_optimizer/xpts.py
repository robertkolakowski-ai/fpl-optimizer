"""Expected FPL points (xPts) per player per gameweek.

This is the decision engine of the app. Every recommendation that is expressed
in points — optimizer, captain, transfers, chips, rank simulation — must use
``Player.xpts`` / ``Player.xpts_by_gw`` from here. ``composite_score`` (analyzer)
is a 0–1 *explanation* index normalised within position and must never be
compared across positions or against a -4 hit.

Model (per fixture, then summed over a gameweek so DGW/BGW are exact):

    team goals     λ_T = μ · att_T · def_O · HA^(±1)          (Poisson)
    minutes        P(avail) × {P(start)·m_start + P(sub)·m_sub}
    goals          xG/90 (shrunk) × mins/90 × λ_T / λ̄_T × goal_pts[pos]
    assists        xA/90 (shrunk) × mins/90 × λ_T / λ̄_T × 3
    clean sheet    P(start≥60) × exp(-λ_O·m/90) × cs_pts[pos]
    conceded       −E[⌊G/2⌋], G ~ Poisson(λ_O·m/90)            (GK/DEF)
    saves          E[⌊S/3⌋], S ~ Poisson(saves/90 · opp factor)  (GK)
    DEFCON         2 × P(DC ≥ 10|12), DC ~ NegBin(mean, r)       (2025/26+)
    bonus          bonus/90 (shrunk) × mins/90 × fixture factor
    cards          −yellow/90 − 3·red/90  (× mins/90)

Scoring rules were verified against every 2025/26 + 2026/27 player-gameweek
(residual = 0 for 100 % of rows once DEFCON is included).

Hyper-parameters are calibrated by ``scripts/backtest_xpts.py`` on real data;
see ``docs/model.md`` for the latest numbers.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Iterable

from .models import Fixture, Gameweek, Player, Team

# ----------------------------------------------------------------- rules --
GOAL_PTS = {1: 10, 2: 6, 3: 5, 4: 4}
CS_PTS = {1: 4, 2: 4, 3: 1, 4: 0}
ASSIST_PTS = 3
DEFCON_THRESHOLD = {1: 99, 2: 10, 3: 12, 4: 12}
DEFCON_PTS = 2

# ------------------------------------------------------- hyper-parameters --
# Calibrated with scripts/backtest_xpts.py (2025/26 GW5-38, 2026/27 GW5-10).
@dataclass(frozen=True)
class XptsParams:
    shrink_minutes: float = 450.0        # pseudo-minutes of positional prior in per-90 rates
    team_shrink_games: float = 6.0       # pseudo-games of prior in team strength
    xg_weight_team: float = 0.7          # xG vs real goals in team strength
    home_advantage: float = 1.10
    recency_weights: tuple[float, ...] = (1.0, 0.85, 0.7, 0.55, 0.4, 0.3)  # newest first
    recent_vs_season: float = 0.75       # weight of recent start-rate vs season
    sub_minutes: float = 22.0
    defcon_dispersion: float = 6.0       # NegBin r (smaller = more variance)
    bonus_fixture_elasticity: float = 0.5
    ep_blend: float = 0.25               # weight of FPL's ep_next in the next-GW figure
    ep_blend_cap: float | None = 0.0     # max UPWARD pull from ep_next (0 = only news-driven downgrades)
    cs_multiplier: float = 0.85          # Poisson CS slightly optimistic for top defences (calibration)
    finishing_weight: float = 0.0        # weight of real goals/assists vs xG/xA (finishing skill)
    # Per-position calibration of attacking returns (GK, DEF, MID, FWD). xG/xA systematically
    # under-shoot realised FPL returns for attackers (penalties, deflections, FPL's generous
    # assist rules); fitted on 2024-25..2026-27 so mean predicted == mean actual per position.
    attack_scale: tuple[float, float, float, float] = (1.0, 1.0, 1.1, 1.05)


DEFAULT_PARAMS = XptsParams()

# Positional per-90 priors (league-typical regulars). Overwritten at runtime by
# minute-weighted means from the current data when enough minutes exist.
_PRIOR_PER90 = {
    "xg": {1: 0.0, 2: 0.04, 3: 0.12, 4: 0.30},
    "xa": {1: 0.01, 2: 0.05, 3: 0.12, 4: 0.12},
    "bonus": {1: 0.20, 2: 0.22, 3: 0.25, 4: 0.30},
    "dc": {1: 0.0, 2: 9.0, 3: 9.0, 4: 4.0},
    "saves": {1: 2.6, 2: 0.0, 3: 0.0, 4: 0.0},
    "yellow": {1: 0.03, 2: 0.17, 3: 0.17, 4: 0.12},
    "red": {1: 0.002, 2: 0.006, 3: 0.004, 4: 0.004},
}


# -------------------------------------------------------------- helpers --
def _poisson_pmf(k: int, lam: float) -> float:
    if lam <= 0:
        return 1.0 if k == 0 else 0.0
    return math.exp(-lam + k * math.log(lam) - math.lgamma(k + 1))


def expected_floor_div(lam: float, div: int, kmax: int = 20) -> float:
    """E[floor(X/div)] for X ~ Poisson(lam)."""
    if lam <= 0:
        return 0.0
    return sum((k // div) * _poisson_pmf(k, lam) for k in range(div, kmax))


def negbin_sf(threshold: int, mean: float, r: float) -> float:
    """P(X ≥ threshold) for a negative binomial with given mean and dispersion r."""
    if mean <= 0:
        return 0.0
    p = r / (r + mean)
    # pmf(k) = C(k+r-1, k) p^r (1-p)^k
    log_p, log_q = math.log(p), math.log(1 - p)
    cdf = 0.0
    for k in range(threshold):
        cdf += math.exp(math.lgamma(k + r) - math.lgamma(r) - math.lgamma(k + 1) + r * log_p + k * log_q)
    return max(0.0, min(1.0, 1.0 - cdf))


def _shrunk_rate(total: float, minutes: float, prior_per90: float, m0: float) -> float:
    return (total + prior_per90 * m0 / 90.0) / ((minutes + m0) / 90.0)


# ---------------------------------------------------------- team model --
@dataclass
class TeamStrength:
    games: int = 0
    attack: float = 1.0      # multiplicative vs league average
    defence: float = 1.0     # >1 = concedes more than average
    goals_for_rate: float = 1.35


@dataclass
class TeamModel:
    league_goals: float = 1.35          # average goals per team per match
    teams: dict[int, TeamStrength] = field(default_factory=dict)
    home_advantage: float = 1.10

    def lam(self, team: int, opp: int, home: bool) -> float:
        t = self.teams.get(team, TeamStrength())
        o = self.teams.get(opp, TeamStrength())
        ha = self.home_advantage if home else 1.0 / self.home_advantage
        return max(0.15, self.league_goals * t.attack * o.defence * ha)


def build_team_model(
    players: list[Player],
    fixtures: list[Fixture],
    teams: dict[int, Team] | None,
    params: XptsParams = DEFAULT_PARAMS,
    before_gw: int | None = None,
) -> TeamModel:
    finished = [
        f for f in fixtures
        if f.finished and f.home_score is not None and f.away_score is not None
        and (before_gw is None or (f.gameweek or 0) < before_gw)
    ]
    games: dict[int, int] = {}
    gf: dict[int, float] = {}
    ga: dict[int, float] = {}
    for f in finished:
        for t, scored, conceded in ((f.home_team, f.home_score, f.away_score),
                                    (f.away_team, f.away_score, f.home_score)):
            games[t] = games.get(t, 0) + 1
            gf[t] = gf.get(t, 0.0) + scored
            ga[t] = ga.get(t, 0.0) + conceded

    team_ids = set(teams.keys()) if teams else {p.team for p in players}
    xg_for: dict[int, float] = {t: 0.0 for t in team_ids}
    xga: dict[int, float] = {t: 0.0 for t in team_ids}
    for p in players:
        if p.team not in xg_for:
            continue
        xg_for[p.team] += p.xG
        if p.position == 1:
            xga[p.team] += p.expected_goals_conceded

    total_games = sum(games.values())
    league_goals = (sum(gf.values()) / total_games) if total_games else 1.35
    league_goals = min(max(league_goals, 1.0), 1.8)

    # Prior from FPL's own team strength ratings (helps early season).
    prior_att: dict[int, float] = {}
    prior_def: dict[int, float] = {}
    if teams:
        atts = {tid: (getattr(t, "strength_attack_home", 0) + getattr(t, "strength_attack_away", 0)) / 2
                for tid, t in teams.items()}
        defs = {tid: (getattr(t, "strength_defence_home", 0) + getattr(t, "strength_defence_away", 0)) / 2
                for tid, t in teams.items()}
        ma = sum(atts.values()) / len(atts) if atts else 0
        md = sum(defs.values()) / len(defs) if defs else 0
        for tid in teams:
            prior_att[tid] = (atts[tid] / ma) ** 1.5 if ma and atts[tid] else 1.0
            # higher defence rating = concedes less
            prior_def[tid] = (md / defs[tid]) ** 1.5 if md and defs[tid] else 1.0

    model = TeamModel(league_goals=league_goals, home_advantage=params.home_advantage)
    k = params.team_shrink_games
    wx = params.xg_weight_team
    for tid in team_ids:
        n = games.get(tid, 0)
        pa, pd = prior_att.get(tid, 1.0), prior_def.get(tid, 1.0)
        if n:
            att_obs = (wx * xg_for[tid] / n + (1 - wx) * gf.get(tid, 0) / n) / league_goals
            def_obs = (wx * xga[tid] / n + (1 - wx) * ga.get(tid, 0) / n) / league_goals
        else:
            att_obs, def_obs = pa, pd
        att = (n * att_obs + k * pa) / (n + k)
        dfn = (n * def_obs + k * pd) / (n + k)
        model.teams[tid] = TeamStrength(games=n, attack=max(0.35, att), defence=max(0.35, dfn),
                                        goals_for_rate=league_goals * max(0.35, att))
    return model


# --------------------------------------------------------- minutes model --
@dataclass
class MinutesModel:
    p_avail: float
    p_start: float
    p_sub: float
    mins_start: float
    mins_sub: float

    @property
    def expected(self) -> float:
        return self.p_avail * (self.p_start * self.mins_start + self.p_sub * self.mins_sub)

    @property
    def p_play(self) -> float:
        return self.p_avail * min(1.0, self.p_start + self.p_sub)

    @property
    def p60(self) -> float:
        q60 = min(1.0, max(0.0, (self.mins_start - 45.0) / 40.0))
        return self.p_avail * self.p_start * q60


def availability(p: Player) -> float:
    status = (p.status or "a").lower()
    cop = p.chance_of_playing
    if status == "a":
        return 1.0 if cop is None else cop / 100.0
    if status == "d":
        return (cop if cop is not None else 50) / 100.0
    # injured / suspended / not in squad / unavailable
    return (cop or 0) / 100.0


def minutes_model(p: Player, team_games: int, params: XptsParams = DEFAULT_PARAMS) -> MinutesModel:
    p_avail = availability(p)
    season_start = (p.starts / team_games) if team_games else 0.0
    season_start = min(1.0, season_start)
    if p.starts > 0:
        # minutes/starts includes sub cameos, so it is an upper bound — cap to [60, 90].
        mins_start = min(90.0, max(60.0, p.minutes / p.starts))
    else:
        mins_start = 75.0
    if p.recent_minutes and p.recent_starts:
        started = [m for m, s in zip(p.recent_minutes, p.recent_starts) if s]
        if started:
            mins_start = 0.5 * mins_start + 0.5 * min(90.0, sum(started) / len(started))
    appearances_est = p.starts + max(0.0, (p.minutes - p.starts * mins_start) / params.sub_minutes)
    season_sub = max(0.0, min(1.0 - season_start, (appearances_est - p.starts) / team_games)) if team_games else 0.0

    recent = list(p.recent_minutes or [])
    recent_st = list(p.recent_starts or [])
    if recent:
        w = params.recency_weights[: len(recent)]
        # newest first
        rec = list(reversed(recent))[: len(w)]
        rst = list(reversed(recent_st))[: len(w)] if recent_st else [1 if m >= 60 else 0 for m in rec]
        sw = sum(w)
        r_start = sum(wi * (1 if s else 0) for wi, s in zip(w, rst)) / sw
        r_sub = sum(wi * (1 if (m > 0 and not s) else 0) for wi, m, s in zip(w, rec, rst)) / sw
        a = params.recent_vs_season
        # If he was unavailable recently but is fully fit now, recent zeros are
        # less informative: fall back towards season rate.
        if p_avail >= 0.99 and r_start == 0 and season_start > 0.6 and (p.news or "") == "":
            a = 0.35
        p_start = a * r_start + (1 - a) * season_start
        p_sub = a * r_sub + (1 - a) * season_sub
    else:
        p_start, p_sub = season_start, season_sub
    p_sub = min(p_sub, 1.0 - p_start)
    return MinutesModel(p_avail=p_avail, p_start=p_start, p_sub=p_sub,
                        mins_start=mins_start, mins_sub=params.sub_minutes)


# ------------------------------------------------------------ rates --
@dataclass
class PlayerRates:
    xg90: float
    xa90: float
    bonus90: float
    dc90: float
    saves90: float
    yellow90: float
    red90: float


def positional_priors(players: Iterable[Player]) -> dict[str, dict[int, float]]:
    """Minute-weighted per-90 means for regular players, falling back to defaults."""
    sums: dict[str, dict[int, float]] = {k: {1: 0.0, 2: 0.0, 3: 0.0, 4: 0.0} for k in _PRIOR_PER90}
    mins = {1: 0.0, 2: 0.0, 3: 0.0, 4: 0.0}
    for p in players:
        if p.minutes < 450:
            continue
        mins[p.position] += p.minutes
        sums["xg"][p.position] += p.xG
        sums["xa"][p.position] += p.xA
        sums["bonus"][p.position] += p.bonus
        sums["dc"][p.position] += p.defensive_contribution
        sums["saves"][p.position] += p.saves
        sums["yellow"][p.position] += p.yellow_cards
        sums["red"][p.position] += p.red_cards
    out: dict[str, dict[int, float]] = {}
    for k, default in _PRIOR_PER90.items():
        out[k] = {}
        for pos in (1, 2, 3, 4):
            if mins[pos] > 5000:
                # regulars are better than the average replacement: shade 15 % down
                out[k][pos] = 0.85 * sums[k][pos] / mins[pos] * 90.0
            else:
                out[k][pos] = default[pos]
    return out


def player_rates(p: Player, priors: dict[str, dict[int, float]], params: XptsParams = DEFAULT_PARAMS) -> PlayerRates:
    m0 = params.shrink_minutes
    fw = params.finishing_weight
    pos = p.position
    return PlayerRates(
        xg90=_shrunk_rate((1 - fw) * p.xG + fw * p.goals, p.minutes, priors["xg"][pos], m0),
        xa90=_shrunk_rate((1 - fw) * p.xA + fw * p.assists, p.minutes, priors["xa"][pos], m0),
        bonus90=_shrunk_rate(p.bonus, p.minutes, priors["bonus"][pos], m0),
        dc90=_shrunk_rate(p.defensive_contribution, p.minutes, priors["dc"][pos], m0),
        saves90=_shrunk_rate(p.saves, p.minutes, priors["saves"][pos], m0),
        yellow90=_shrunk_rate(p.yellow_cards, p.minutes, priors["yellow"][pos], m0 * 2),
        red90=_shrunk_rate(p.red_cards, p.minutes, priors["red"][pos], m0 * 4),
    )


# ------------------------------------------------------- per fixture --
def fixture_xpts(
    p: Player,
    mm: MinutesModel,
    rates: PlayerRates,
    lam_for: float,
    lam_against: float,
    team_rate: float,
    league_goals: float,
    params: XptsParams = DEFAULT_PARAMS,
) -> dict[str, float]:
    """Expected points for one fixture, returned as an explainable breakdown."""
    pos = p.position
    xmins = mm.expected
    att_factor = lam_for / max(team_rate, 0.2)
    m_frac = mm.mins_start / 90.0
    p_start = mm.p_avail * mm.p_start

    appearance = mm.p_play + mm.p60
    att_scale = params.attack_scale[pos - 1]
    goals = rates.xg90 * xmins / 90.0 * att_factor * GOAL_PTS[pos] * att_scale
    assists = rates.xa90 * xmins / 90.0 * att_factor * ASSIST_PTS * att_scale
    p_cs = math.exp(-lam_against * m_frac)
    clean_sheet = mm.p60 * p_cs * CS_PTS[pos] * params.cs_multiplier
    conceded = 0.0
    saves = 0.0
    if pos in (1, 2):
        conceded = -p_start * expected_floor_div(lam_against * m_frac, 2)
    if pos == 1:
        opp_factor = (lam_against / league_goals) ** 0.6
        saves = p_start * expected_floor_div(rates.saves90 * m_frac * opp_factor, 3)
    defcon = 0.0
    if pos in (2, 3, 4):
        defcon = DEFCON_PTS * p_start * negbin_sf(
            DEFCON_THRESHOLD[pos], rates.dc90 * m_frac, params.defcon_dispersion
        )
    if pos in (1, 2):
        quality = p_cs / max(math.exp(-league_goals), 1e-6)
    else:
        quality = att_factor
    bonus = rates.bonus90 * xmins / 90.0 * (1 + params.bonus_fixture_elasticity * (quality - 1))
    bonus = max(0.0, bonus)
    cards = -(rates.yellow90 + 3 * rates.red90) * xmins / 90.0
    total = appearance + goals + assists + clean_sheet + conceded + saves + defcon + bonus + cards
    return {
        "appearance": appearance, "goals": goals, "assists": assists,
        "clean_sheet": clean_sheet, "conceded": conceded, "saves": saves,
        "defcon": defcon, "bonus": bonus, "cards": cards, "total": total,
        "xmins": xmins, "p_cs": p_cs, "lam_for": lam_for, "lam_against": lam_against,
    }


# ------------------------------------------------------------- driver --
BREAKDOWN_LABELS = {
    "appearance": "Spilletid", "goals": "Mål", "assists": "Assists",
    "clean_sheet": "Clean sheet", "conceded": "Baklengsmål", "saves": "Redninger",
    "defcon": "Defensive bidrag (DEFCON)", "bonus": "Bonus", "cards": "Kort",
}


def target_gameweek(gameweeks: list[Gameweek]) -> int | None:
    nxt = next((g for g in gameweeks if g.is_next), None)
    if nxt:
        return nxt.id
    cur = next((g for g in gameweeks if g.is_current), None)
    return cur.id if cur else None


def compute_xpts(
    players: list[Player],
    fixtures: list[Fixture],
    gameweeks: list[Gameweek],
    teams: dict[int, Team] | None = None,
    horizon: int = 5,
    start_gw: int | None = None,
    params: XptsParams = DEFAULT_PARAMS,
    team_model: TeamModel | None = None,
) -> TeamModel:
    """Populate ``xpts``, ``xpts_by_gw``, ``xpts_horizon``, ``xmins``, ``p_start``
    and ``xpts_breakdown`` on every player. Returns the team model used."""
    gw0 = start_gw or target_gameweek(gameweeks)
    if gw0 is None:
        return team_model or TeamModel()
    tm = team_model or build_team_model(players, fixtures, teams, params, before_gw=gw0)
    priors = positional_priors(players)
    gws = list(range(gw0, min(gw0 + max(1, horizon), 39)))

    by_team_gw: dict[tuple[int, int], list[tuple[int, bool]]] = {}
    for f in fixtures:
        if f.gameweek in gws:
            by_team_gw.setdefault((f.home_team, f.gameweek), []).append((f.away_team, True))
            by_team_gw.setdefault((f.away_team, f.gameweek), []).append((f.home_team, False))

    for p in players:
        ts = tm.teams.get(p.team, TeamStrength())
        team_games = ts.games or 1
        mm = minutes_model(p, ts.games, params)
        rates = player_rates(p, priors, params)
        by_gw: dict[int, float] = {}
        breakdown: dict[str, float] = {k: 0.0 for k in BREAKDOWN_LABELS}
        fixtures_next: list[dict] = []
        xdist: list[dict] = []
        for i, gw in enumerate(gws):
            total = 0.0
            # Availability news mainly concerns the next GW; later GWs regress to fit.
            mm_gw = mm if i == 0 else MinutesModel(
                p_avail=mm.p_avail + (1 - mm.p_avail) * min(1.0, 0.45 * i) if (p.status or "a") in ("d", "i") else mm.p_avail,
                p_start=mm.p_start, p_sub=mm.p_sub, mins_start=mm.mins_start, mins_sub=mm.mins_sub)
            for opp, home in by_team_gw.get((p.team, gw), []):
                lam_for = tm.lam(p.team, opp, home)
                lam_against = tm.lam(opp, p.team, not home)
                fx = fixture_xpts(p, mm_gw, rates, lam_for, lam_against, ts.goals_for_rate, tm.league_goals, params)
                total += fx["total"]
                if i == 0:
                    for k in breakdown:
                        breakdown[k] += fx[k]
                    att = lam_for / max(ts.goals_for_rate, 0.2)
                    xdist.append({
                        "p_avail": mm_gw.p_avail, "p_start": mm_gw.p_start, "p_sub": mm_gw.p_sub,
                        "mins_start": mm_gw.mins_start, "mins_sub": mm_gw.mins_sub,
                        "g90": rates.xg90 * att * params.attack_scale[p.position - 1],
                        "a90": rates.xa90 * att * params.attack_scale[p.position - 1],
                        "lam_against": lam_against, "cs_mult": params.cs_multiplier,
                        "saves90": rates.saves90 * (lam_against / tm.league_goals) ** 0.6,
                        "dc90": rates.dc90, "dc_r": params.defcon_dispersion,
                        "bonus90": rates.bonus90, "yellow90": rates.yellow90,
                    })
                    fixtures_next.append({"opponent": opp, "home": home, "xpts": round(fx["total"], 2),
                                          "p_cs": round(fx["p_cs"], 3), "lam_for": round(lam_for, 2),
                                          "lam_against": round(lam_against, 2)})
            by_gw[gw] = total
        model_next = by_gw.get(gw0, 0.0)
        # Blend with FPL's own ep_next for the immediate GW (it knows press-conference news).
        if params.ep_blend and p.ep_next is not None and gw0 in by_gw and by_team_gw.get((p.team, gw0)):
            adj = params.ep_blend * (float(p.ep_next or 0) - model_next)
            cap = params.ep_blend_cap
            # Cap upward pulls only: FPL's ep_next is form-driven and inflates hot streaks,
            # but its downward moves carry press-conference news we must not dampen.
            blended = model_next + (min(cap, adj) if cap is not None else adj)
            if mm.p_avail == 0:
                blended = 0.0
            by_gw[gw0] = blended
        p.xpts_by_gw = {gw: round(v, 3) for gw, v in by_gw.items()}
        p.xpts = round(by_gw.get(gw0, 0.0), 2)
        p.xpts_model = round(model_next, 2)
        p.xpts_horizon = round(sum(by_gw.values()), 2)
        p.xmins = round(mm.expected, 1)
        p.p_start = round(mm.p_avail * mm.p_start, 3)
        p.p_avail = round(mm.p_avail, 3)
        p.xpts_breakdown = {k: round(v, 2) for k, v in breakdown.items()}
        p.xpts_fixtures = fixtures_next
        p._xdist = xdist  # inputs for xpts_dist (not serialised)
        p.xpts_p10 = p.xpts_p50 = p.xpts_p90 = p.p_haul = p.p_blank = p.xpts_sd = None
        _ = team_games
    from .xpts_dist import attach_quantiles  # local: xpts_dist imports rules from here
    attach_quantiles(players, force=True)  # exact convolution, ~0.1 ms/player
    return tm


def explain_xpts(p: Player, top: int = 3) -> list[dict]:
    """Top contributing components of next-GW xPts, for the 'hvorfor' UI."""
    items = [
        {"key": k, "label": BREAKDOWN_LABELS[k], "points": v}
        for k, v in (p.xpts_breakdown or {}).items() if abs(v) >= 0.05
    ]
    items.sort(key=lambda d: -abs(d["points"]))
    return items[:top]
