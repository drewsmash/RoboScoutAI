"""Defense by type and its impact (2026): crossing / zone / neutral-zone defense.

The labels come from ``defense_core.analyze_match`` (see its docstring for the
rules). Per team this metric reports, over counted matches, the defense it
PLAYED (seconds per match by type, hidden bump/trench holds, how many of the
opponents' crossings home it blocked at the start and what that cost them) and
the defense it RECEIVED (seconds by type, and how long its own crossings home
took when blocked vs clean). Ranked on labelled defense seconds per match.

Per match row, every episode carries the row team's (``x, y``) and the other
robot's (``ox, oy``) mean position in the ROW team's alliance perspective, and
``crossings`` lists the row team's teleop crossings home. The event summary adds
``where`` (event-wide sparse heat grids of labelled seconds per type, for the
defender's and the target's position, both in the TARGET's perspective, counted
defender matches only), ``zones`` (the barrier x bounds) and ``clock``.
Episode and crossing times are ``t_match``: game seconds since auto start with
the auto -> teleop pause removed (``web/scouting/clock.py``).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import numpy as np

from web.scouting import defense_core, field_rules, ranking
from web.scouting.defense_core import CROSSING, NEUTRAL, TYPES, ZONE
from web.scouting.geometry import field_dims
from web.scouting.ranking import r
from web.scouting.registry import Metric, register

MAIN_TYPE_MIN_S = 3.0       # below this many s/match a team has no main type
MAIN_TYPE_SHARE = 0.6       # a type with this share of the labelled seconds is the main type
# Robot-matches a person has checked and ruled out as defense, by match key and
# team: {"2026cur_qm98": {"11304": "why"}}. The position rules cannot tell a
# robot that died beside the opponent's hub from one playing zone defense there.
EXCLUSIONS_PATH = Path(__file__).resolve().parents[1] / "defense_exclusions.json"
_EXCLUSIONS: dict = {}


def exclusions(path: Optional[Path] = None) -> dict:
    """{match_key: {team: reason}} from defense_exclusions.json (re-read when the
    file changes); {} when it is missing or not valid. Keys starting with "_" are notes."""
    p = Path(path or EXCLUSIONS_PATH)
    try:
        mt = p.stat().st_mtime
    except OSError:
        return {}
    hit = _EXCLUSIONS.get(str(p))
    if hit is None or hit[0] != mt:
        out: dict = {}
        try:
            raw = json.loads(p.read_text())
        except (OSError, ValueError):
            raw = {}
        for mk, teams in (raw.items() if isinstance(raw, dict) else ()):
            if str(mk).startswith("_") or not isinstance(teams, dict):
                continue
            for t, why in teams.items():
                try:
                    out.setdefault(str(mk), {})[int(t)] = str(why)
                except (TypeError, ValueError):
                    continue
        hit = _EXCLUSIONS[str(p)] = (mt, out)
    return hit[1]


STUCK_S = 1.0               # an attempt with >= this many slow seconds in the barrier band stalled
MIN_BLOCKED, MIN_CLEAN = 3, 5


def _med(v):
    return float(np.median(v)) if len(v) else None


def _share(rows, pred):
    return sum(1 for a in rows if pred(a)) / len(rows) if rows else None


def _is_clean(a) -> bool:
    return a["contested_s"] <= 0 and not a["defender_present"]


def _pos(xy, alliance, year) -> tuple:
    """Absolute [x, y] (or None) -> rounded (x, y) in ``alliance``'s perspective."""
    if xy is None:
        return None, None
    x, y = defense_core.to_frame(xy[0], xy[1], alliance, year)
    return r(x, 2), r(y, 2)


def _ep(role, e, other, mine, theirs, alliance, year) -> dict:
    x, y = _pos(mine, alliance, year)
    ox, oy = _pos(theirs, alliance, year)
    return {"role": role, "type": e["type"], "team": other, "t0": r(e["t0"], 1),
            "t1": r(e["t1"], 1), "s": r(e["s"], 1), "hidden": e["hidden"],
            "x": x, "y": y, "ox": ox, "oy": oy}


def _crossing(a) -> dict:
    return {"t0": r(a["t0"], 1), "dur": r(a["dur"], 1), "outcome": a["outcome"],
            "lane": a["lane"], "blocked": bool(a["blocked"]), "clean": _is_clean(a),
            "stuck": r(a["stuck"], 1), "blockers": [int(d) for d in a["blockers"]]}


@register
class DefenseTypes(Metric):
    key = "defense_types"
    title = "Defense: type and impact"
    version = 3
    years = (2026,)
    description = ("Labelled defense seconds by type (crossing / zone / neutral) played and "
                   "received per match, blocked crossings home and the time they cost.")
    default_params = {**ranking.COMMON_DEFAULTS, **defense_core.DEFAULTS,
                      "defending_match_s": 10.0}
    param_bounds = {**ranking.COMMON_BOUNDS, **defense_core.BOUNDS,
                    "defending_match_s": (0.0, 140.0)}
    honors_exclude_dead = True

    def compute(self, matches: list, params: dict) -> dict:
        p = {**self.default_params, **params}
        year = matches[0].year if matches else 2026
        rules = field_rules.auto_rules(year)
        min_tr, dm_s = float(p["min_tracked_s"]), float(p["defending_match_s"])
        exp = ranking.expected_seconds(year)
        res_of: dict = {}
        rows: dict = {}
        acc: dict = {}
        counted_of: dict = {}          # (match_key, team) -> counted
        where = {w: {k: {} for k in TYPES} for w in ("defender", "target")}
        excl = exclusions()
        left_out: list = []
        for md, team, alliance, station, tr in ranking.team_tracks(matches, p):
            res = res_of.get(md.match_key)
            if res is None:
                res = res_of[md.match_key] = defense_core.analyze_match(
                    md, p, rules, exclude=set(excl.get(md.match_key, ())))
            row = ranking.match_head(md, alliance, station)
            tele_s = ranking.valid_seconds(tr, tr.teleop) if tr is not None else 0.0
            why = excl.get(md.match_key, {}).get(team)
            # a hand-excluded robot-match counts for nothing: neither the defense
            # it seemed to play nor what it received or its own crossings
            counted = tr is not None and tele_s >= min_tr and why is None
            if why is not None:
                left_out.append({"match_key": md.match_key, "team": team, "reason": why})
            counted_of[(md.match_key, team)] = counted
            gave = res.episodes.get(team, [])
            got = [(d, e) for d, eps in res.episodes.items() for e in eps if e["target"] == team]
            by = {k: sum(e["s"] for e in gave if e["type"] == k) for k in TYPES}
            rby = {k: sum(e["s"] for _, e in got if e["type"] == k) for k in TYPES}
            targets, defended_by = {}, {}
            for e in gave:
                targets[str(e["target"])] = targets.get(str(e["target"]), 0.0) + e["s"]
            for d, e in got:
                defended_by[str(d)] = defended_by.get(str(d), 0.0) + e["s"]
            ra = res.alliance.get(team) or alliance
            eps = ([_ep("gave", e, e["target"], e["dxy"], e["txy"], ra, md.year) for e in gave]
                   + [_ep("got", e, d, e["txy"], e["dxy"], ra, md.year) for d, e in got])
            eps.sort(key=lambda e: (e["t0"], e["role"], e["team"]))
            def_s, recv_s = sum(by.values()), sum(rby.values())
            hold, held = res.hold_given.get(team, 0.0), res.hold_received.get(team, 0.0)
            row.update({"teleop_tracked_s": r(tele_s, 1), "coverage": r(tele_s / exp["teleop"], 3),
                        "counted": counted, "def_s": r(def_s, 1),
                        "crossing_s": r(by[CROSSING], 1), "zone_s": r(by[ZONE], 1),
                        "neutral_s": r(by[NEUTRAL], 1), "hold_s": r(hold, 1),
                        "defended_s": r(recv_s, 1), "held_s": r(held, 1),
                        "targets": {k: r(v, 1) for k, v in sorted(targets.items())},
                        "defended_by": {k: r(v, 1) for k, v in sorted(defended_by.items())},
                        "episodes": eps,
                        "crossings": [_crossing(a) for a in
                                      sorted(res.attempts.get(team, []), key=lambda a: a["t0"])]})
            if why is not None:
                row["excluded"] = why
            rows.setdefault(team, []).append(row)
            a = acc.setdefault(team, {"tele": 0.0, "by": dict.fromkeys(TYPES, 0.0), "hold": 0.0,
                                      "rby": dict.fromkeys(TYPES, 0.0), "held": 0.0,
                                      "defending": 0, "att": []})
            if counted:
                a["tele"] += tele_s
                for k in TYPES:
                    a["by"][k] += by[k]
                    a["rby"][k] += rby[k]
                a["hold"] += hold
                a["held"] += held
                a["defending"] += def_s + 1e-9 >= dm_s
                a["att"] += res.attempts.get(team, [])
                for w, by_type in res.where.get(team, {}).items():
                    for k, cells in by_type.items():
                        defense_core.add_cells(where[w][k], cells)

        # blocks credited to each defender (its counted matches), and the targets' clean baselines
        blocks: dict = {}
        for md in matches:
            res = res_of.get(md.match_key)
            if res is None:
                continue
            for t, ats in res.attempts.items():
                for at in ats:
                    if at["blocked"]:
                        for d in at["blockers"]:
                            if counted_of.get((md.match_key, d)):
                                blocks.setdefault(d, []).append((t, at))
        base = {}
        for team, a in acc.items():
            cs = [x["dur"] for x in a["att"] if _is_clean(x) and x["outcome"] == "success"]
            base[team] = _med(cs) if len(cs) >= MIN_CLEAN else None

        teams = {}
        for team, rs in rows.items():
            a = acc[team]
            n = sum(1 for x in rs if x["counted"])
            pm = (lambda v: r(v / n, 1) if n else None)
            def_tot = sum(a["by"].values())
            def_pm = def_tot / n if n else None
            main = None
            if def_pm is not None and def_pm >= MAIN_TYPE_MIN_S:
                top = max(TYPES, key=lambda k: a["by"][k])
                main = top if a["by"][top] >= MAIN_TYPE_SHARE * def_tot else "mixed"
            bl = blocks.get(team, [])
            deltas = [at["dur"] - base[t] for t, at in bl
                      if at["outcome"] == "success" and base.get(t) is not None]
            clean = [x for x in a["att"] if _is_clean(x)]
            blkd = [x for x in a["att"] if x["blocked"]]
            cs = [x["dur"] for x in clean if x["outcome"] == "success"]
            bs = [x["dur"] for x in blkd if x["outcome"] == "success"]
            delay = (_med(bs) - _med(cs) if len(blkd) >= MIN_BLOCKED and bs
                     and len(cs) >= MIN_CLEAN else None)
            teams[str(team)] = {
                "team_number": team, "n_matches": len(rs), "n_counted": n,
                "low_data": n < int(p["min_matches"]),
                "teleop_tracked_s_per_match": pm(a["tele"]),
                "coverage": r(sum(x["teleop_tracked_s"] or 0 for x in rs)
                              / (exp["teleop"] * len(rs)), 3) if rs else None,
                "def_s_per_match": pm(def_tot),
                "crossing_s_per_match": pm(a["by"][CROSSING]),
                "zone_s_per_match": pm(a["by"][ZONE]),
                "neutral_s_per_match": pm(a["by"][NEUTRAL]),
                "hold_s_per_match": pm(a["hold"]),
                "def_share": r(def_tot / a["tele"], 3) if a["tele"] > 0 else None,
                "matches_defending": a["defending"],
                "main_type": main,
                "blocks": len(bl),
                "block_delay_s": r(_med(deltas), 1) if len(deltas) >= MIN_BLOCKED else None,
                "block_stall_rate": r(_share([at for _, at in bl], lambda x: x["stuck"] >= STUCK_S), 3)
                if len(bl) >= MIN_BLOCKED else None,
                "defended_s_per_match": pm(sum(a["rby"].values())),
                "defended_crossing_s_per_match": pm(a["rby"][CROSSING]),
                "defended_zone_s_per_match": pm(a["rby"][ZONE]),
                "defended_neutral_s_per_match": pm(a["rby"][NEUTRAL]),
                "held_s_per_match": pm(a["held"]),
                "cross_clean_n": len(clean), "cross_blocked_n": len(blkd),
                "cross_clean_s": r(_med(cs), 1), "cross_blocked_s": r(_med(bs), 1),
                "cross_delay_s": r(delay, 1),
                "matches": sorted(rs, key=ranking.match_sort_key)}
        order = ranking.assign_ranks(
            teams, lambda t: (t["def_s_per_match"], t["def_share"] or 0)
            if t["def_s_per_match"] is not None else None)
        return {"teams": teams, "ranking": order, "score_key": "def_s_per_match",
                "event_summary": {**self._summary(acc, rows, dm_s),
                                  **self._where(where, rules, year, exp),
                                  "excluded": sorted(left_out, key=lambda x: (x["match_key"], x["team"]))},
                "legend": self._legend(p, len(left_out))}

    @staticmethod
    def _summary(acc, rows, dm_s) -> dict:
        n_rm = sum(1 for rs in rows.values() for x in rs if x["counted"])
        n_def = sum(a["defending"] for a in acc.values())
        secs = {k: r(sum(a["by"][k] for a in acc.values()), 1) for k in TYPES}
        secs["hold"] = r(sum(a["hold"] for a in acc.values()), 1)
        allatt = [x for a in acc.values() for x in a["att"]]
        clean = [x for x in allatt if _is_clean(x)]
        blkd = [x for x in allatt if x["blocked"]]
        paired = []
        for a in acc.values():
            c = [x["dur"] for x in a["att"] if _is_clean(x) and x["outcome"] == "success"]
            bl = [x for x in a["att"] if x["blocked"]]
            b = [x["dur"] for x in bl if x["outcome"] == "success"]
            if len(bl) >= MIN_BLOCKED and b and len(c) >= MIN_CLEAN:
                paired.append(_med(b) - _med(c))
        return {"robot_matches": n_rm, "defending_robot_matches": n_def,
                "seconds_by_type": secs,
                "crossing": {
                    "clean_n": len(clean), "blocked_n": len(blkd),
                    "clean_median_s": r(_med([x["dur"] for x in clean if x["outcome"] == "success"]), 2),
                    "blocked_median_s": r(_med([x["dur"] for x in blkd if x["outcome"] == "success"]), 2),
                    "stuck_clean": r(_share(clean, lambda x: x["stuck"] >= STUCK_S), 3),
                    "stuck_blocked": r(_share(blkd, lambda x: x["stuck"] >= STUCK_S), 3),
                    "paired_delay_s": r(_med(paired), 2), "paired_teams": len(paired)}}

    @staticmethod
    def _where(where, rules, year, exp) -> dict:
        def cells(d):
            out = [[ix, iy, r(v, 1)] for (ix, iy), v in sorted(d.items())]
            return [c for c in out if c[2]]
        L, W = field_dims(year)
        return {"where": {"cell_m": defense_core.WHERE_CELL_M, "field_m": [float(L), float(W)],
                          **{w: {k: cells(where[w][k]) for k in TYPES} for w in where}},
                "zones": {"alliance_zone_x": float(rules.alliance_zone_x),
                          "barrier_far_x": float(rules.barrier_far_x)} if rules else None,
                "clock": {"auto_s": exp["auto"], "teleop_s": exp["teleop"]}}

    @staticmethod
    def _legend(p, n_excluded: int = 0) -> str:
        return (
            "Defense is read from where both robots are, every teleop moment both are tracked. "
            "CROSSING: blocking a robot on its way home across its own barrier (bump or trench), "
            f"by pressing it (within {p['press_m']:g} m) or standing in its lane ahead of it; "
            "this includes a robot that vanishes from tracking at its barrier for "
            f"{p['hold_min_gap_s']:g} s or more while an opponent guards the exit (a robot held on "
            "the bump is often hidden behind the hub), shown as a hold. ZONE: contact (within "
            f"{p['contact_m']:g} m) with a robot settled in its own alliance zone. NEUTRAL: contact "
            "on the home side of a robot in its own half of the neutral zone. Moments closer than "
            f"{p['merge_gap_s']:g} s join into one episode; episodes under {p['min_episode_s']:g} s "
            "are dropped. Seconds are a lower bound: both robots must be tracked at that moment. "
            "The split between types is provisional (it only loosely matches what human "
            "scouts wrote down). Resource defense (standing between a robot and the fuel on the floor) is "
            "not detected. A crossing home counts as BLOCKED when a defender was on it for "
            f"{defense_core.BLOCK_MIN_S:g} s of its first {defense_core.BLOCK_WINDOW_S:g} s, "
            "CLEAN when no opponent was on that side of the field at all; delay = median time "
            "home blocked minus clean (needs 3 blocked and 5 clean crossings). "
            f"A defending match has >= {p['defending_match_s']:g} s of labelled defense. "
            + (f"{n_excluded} robot-match{'es are' if n_excluded != 1 else ' is'} left out by hand "
               "(the robot was not playing, for example it died on the field) and shown dimmed. "
               if n_excluded else "")
            + ranking.motion_legend(p))
