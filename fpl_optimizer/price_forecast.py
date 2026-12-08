"""Price-change forecast («stiger trolig i natt») from transfer activity.

FPL's exact algorithm is secret. Community trackers agree on the shape: a price
moves when *net* transfers since the last change exceed a threshold that grows
with ownership, flagged players fall faster, and each change resets the count.
This is an honest heuristic of that shape:

    owners    = selected_by_percent × total_players
    threshold = RISE_BASE + RISE_FRAC × owners            (fall: FALL_*, ×0.6 if flagged)
    progress  = net_transfers_event / threshold − changes already made this GW

``progress ≥ 1`` → likely tonight, 0.7–1 → close, otherwise not yet. Because the
GW transfer counter (``transfers_*_event``) is not reset by intra-GW changes, a
rise that already happened this GW consumes one threshold. Labelled as an
estimate in the UI; constants are tunable once nightly snapshots exist.
"""
from __future__ import annotations

from .models import Player

RISE_BASE = 15_000
RISE_FRAC = 0.035
FALL_BASE = 10_000
FALL_FRAC = 0.025
FLAGGED_FALL_FACTOR = 0.6
MIN_COST = {1: 4.0, 2: 4.0, 3: 4.5, 4: 4.5}


def forecast_player(p: Player, total_players: int) -> dict:
    owners = max(0.0, p.selected_by_percent) / 100.0 * total_players
    net = (p.transfers_in_event or 0) - (p.transfers_out_event or 0)
    flagged = (p.status or "a") != "a"
    changes = (p.cost_change_event or 0)  # in 0.1M steps this GW (+ rise, − fall)
    if net >= 0:
        thr = RISE_BASE + RISE_FRAC * owners
        progress = net / thr - max(0, changes)
        direction = "rise"
    else:
        thr = (FALL_BASE + FALL_FRAC * owners) * (FLAGGED_FALL_FACTOR if flagged else 1.0)
        progress = -net / thr - max(0, -changes)
        direction = "fall"
        if p.cost <= MIN_COST.get(p.position, 4.0) + 1e-9:
            progress = 0.0
    progress = max(0.0, progress)
    if progress >= 1.0:
        label = "tonight"
    elif progress >= 0.7:
        label = "close"
    else:
        label = "unlikely"
    return {"direction": direction, "progress": round(min(progress, 3.0), 2), "label": label,
            "net_transfers": net, "threshold": int(thr)}


def forecast(players: list[Player], total_players: int, ids: set[int] | None = None) -> list[dict]:
    """Forecast for ``ids`` (or everyone), most likely movers first."""
    out = []
    for p in players:
        if ids is not None and p.id not in ids:
            continue
        f = forecast_player(p, total_players)
        out.append({"id": p.id, "name": p.name, "team": p.team, "position_name": p.position_name,
                    "cost": p.cost, "selected_by_percent": p.selected_by_percent, **f})
    out.sort(key=lambda r: -r["progress"])
    return out
