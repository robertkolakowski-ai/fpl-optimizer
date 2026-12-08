"""Live-GW engine: projected bonus, projected autosubs, captain→vice and live mini-league rank.

Pure functions over FPL payloads (``/event/<gw>/live/``, ``/entry/<id>/event/<gw>/picks/``)
so they are cheap to test. FPL only applies autosubs and bonus after the games, so the
"live" number managers see on the official site is too low. This module projects what the
score will be once FPL processes it, following the official rules:

* Bonus 3/2/1 by BPS per fixture, ties share the higher value (``live_bonus``). Only added
  while the fixture's bonus is unconfirmed (no player in it has ``stats.bonus`` > 0).
* Autosubs: a starter is *out* when he has 0 minutes and every fixture of his team in the GW
  is finished (or his team blanks). Bench order 12 (GK only) → 13 → 14 → 15, keeping a valid
  formation (1 GK, ≥3 DEF, ≥2 MID, ≥1 FWD). Bench players who have not played yet are
  *pending*: they still count as candidates but contribute 0 points so far.
* Captain out → vice gets the multiplier (2, or 3 with Triple Captain). Bench Boost: all 15 count.
"""
from __future__ import annotations

from collections import defaultdict
from typing import Any

from .live_bonus import _project_bonus_with_ties

MIN_FORMATION = {1: 1, 2: 3, 3: 2, 4: 1}


def _explain_stat(ex: dict, ident: str) -> int:
    for s in ex.get("stats") or []:
        if s.get("identifier") == ident:
            return int(s.get("value") or 0)
    return 0


def projected_bonus(live: dict[str, Any]) -> dict[int, int]:
    """{player_id: projected bonus} for fixtures whose bonus FPL has not confirmed yet."""
    by_fixture: dict[int, list[dict]] = defaultdict(list)
    confirmed: set[int] = set()
    for el in (live or {}).get("elements", []):
        stats = el.get("stats") or {}
        explain = el.get("explain") or []
        for ex in explain:
            fid = ex.get("fixture")
            if not fid:
                continue
            mins = _explain_stat(ex, "minutes")
            bps = _explain_stat(ex, "bps")
            if not bps and len(explain) == 1:  # single fixture: running total == fixture BPS
                bps = int(stats.get("bps") or 0)
            if _explain_stat(ex, "bonus") or (len(explain) == 1 and int(stats.get("bonus") or 0) > 0):
                confirmed.add(fid)
            if mins > 0:
                by_fixture[fid].append({"player_id": el["id"], "bps": bps})
    out: dict[int, int] = defaultdict(int)
    for fid, rows in by_fixture.items():
        if fid in confirmed:
            continue
        rows.sort(key=lambda r: r["bps"], reverse=True)
        for row, b in zip(rows, _project_bonus_with_ties(rows)):
            if b:
                out[row["player_id"]] += b
    return dict(out)


def team_states(fixtures: list, gw: int) -> dict[int, str]:
    """{team_id: 'done'|'live'|'pending'} for the GW (teams without a fixture are absent → blank)."""
    per: dict[int, list] = defaultdict(list)
    for f in fixtures:
        if f.gameweek == gw:
            per[f.home_team].append(f)
            per[f.away_team].append(f)
    out = {}
    for tid, fs in per.items():
        if all(f.finished for f in fs):
            out[tid] = "done"
        elif any(f.started and not f.finished for f in fs):
            out[tid] = "live"
        else:
            out[tid] = "pending" if not any(f.started for f in fs) else "live"
    return out


def _status(pid: int, live_map: dict, team_of: dict, states: dict) -> str:
    mins = int((live_map.get(pid) or {}).get("minutes") or 0)
    st = states.get(team_of.get(pid), "blank")
    if mins > 0:
        return "played" if st == "done" else "playing"
    if st in ("done", "blank"):
        return "out"
    return "pending" if st == "pending" else "playing"


def project_team(
    picks: dict[str, Any],
    live_map: dict[int, dict],
    bonus: dict[int, int],
    team_of: dict[int, int],
    pos_of: dict[int, int],
    states: dict[int, str],
) -> dict[str, Any]:
    """Projected GW score for one entry (picks payload incl. active_chip/entry_history)."""
    plist = sorted(picks.get("picks") or [], key=lambda p: p.get("position", 0))
    chip = picks.get("active_chip")
    hits = int((picks.get("entry_history") or {}).get("event_transfers_cost") or 0)
    status = {p["element"]: _status(p["element"], live_map, team_of, states) for p in plist}
    starters = [p["element"] for p in plist if p.get("position", 0) <= 11]
    bench = [p["element"] for p in plist if p.get("position", 0) > 11]
    subs: list[dict[str, int]] = []

    if chip != "bboost":
        xi = list(starters)
        used: set[int] = set()
        for out_id in [s for s in starters if status[s] == "out"]:
            for cand in bench:
                if cand in used or status[cand] == "out":
                    continue
                new_xi = [cand if x == out_id else x for x in xi]
                counts = defaultdict(int)
                for x in new_xi:
                    counts[pos_of.get(x, 0)] += 1
                gk_ok = counts[1] == 1
                if gk_ok and all(counts[pos] >= n for pos, n in MIN_FORMATION.items()):
                    xi = new_xi
                    used.add(cand)
                    subs.append({"out": out_id, "in": cand, "pending": status[cand] == "pending"})
                    break
        counted = set(xi)
    else:
        counted = set(starters) | set(bench)

    cap = next((p["element"] for p in plist if p.get("is_captain")), None)
    vice = next((p["element"] for p in plist if p.get("is_vice_captain")), None)
    cap_mult = 3 if chip == "3xc" else 2
    eff_cap = cap
    if cap is not None and status.get(cap) == "out" and vice in counted and status.get(vice) != "out":
        eff_cap = vice

    rows, total, bonus_total, bench_pts = [], 0, 0, 0
    for p in plist:
        pid = p["element"]
        pts = int((live_map.get(pid) or {}).get("total_points") or 0)
        b = int(bonus.get(pid, 0))
        mult = (cap_mult if pid == eff_cap else 1) if pid in counted else 0
        if mult:
            total += pts * mult
            bonus_total += b * mult
        else:
            bench_pts += pts + b
        rows.append({"id": pid, "position": p.get("position"), "status": status[pid], "points": pts,
                     "projected_bonus": b, "multiplier": mult,
                     "sub_in": any(s["in"] == pid for s in subs), "sub_out": any(s["out"] == pid for s in subs)})
    return {
        "live_points": total - hits,
        "projected_bonus": bonus_total,
        "projected_points": total + bonus_total - hits,
        "hits": hits,
        "bench_points": bench_pts,
        "chip": chip,
        "captain_id": cap,
        "effective_captain_id": eff_cap,
        "autosubs": subs,
        "picks": rows,
        "yet_to_play": sum(1 for r in rows if r["multiplier"] and r["status"] in ("pending", "playing")),
    }


def league_live(
    standings_rows: list[dict],
    member_picks: dict[int, dict],
    project: Any,
    you: int | None = None,
) -> dict[str, Any]:
    """Live table: total − event_total (FPL's own live figure) + our projected GW score."""
    rows = []
    for m in standings_rows:
        entry = m["entry"]
        pk = member_picks.get(entry)
        proj = project(pk) if pk else None
        gw_pts = proj["projected_points"] if proj else int(m.get("event_total") or 0)
        base = int(m.get("total") or 0) - int(m.get("event_total") or 0)
        rows.append({"entry": entry, "entry_name": m.get("entry_name", ""), "player_name": m.get("player_name", ""),
                     "rank": m.get("rank"), "gw_points": gw_pts, "live_total": base + gw_pts,
                     "yet_to_play": proj["yet_to_play"] if proj else None,
                     "captain_id": proj["effective_captain_id"] if proj else None})
    rows.sort(key=lambda r: (-r["live_total"], r["rank"] or 0))
    for i, r in enumerate(rows, 1):
        r["live_rank"] = i
        r["movement"] = (r["rank"] - i) if r["rank"] else 0
    me = next((r for r in rows if r["entry"] == you), None)
    return {"rows": rows, "your_live_rank": me["live_rank"] if me else None,
            "your_movement": me["movement"] if me else None, "members": len(rows)}
