"""Defense by type (2026 REBUILT): who defends whom, how, and what it costs the target.

Pure functions over one ``MatchData`` (no I/O), ported from the exploratory
study in ``scripts/defense_study/proto.py`` (its v2 settings ``P2``). Every
robot's cleaned track (``ranking.cached_track``: held / unknown samples are
excluded) is put on a common time grid (the match's frame period rounded to
0.05 s, else 0.2 s). Then, for every DEFENDER and every OPPONENT (target), each
teleop grid step where both are tracked is tested against the rules below, and
the best-scoring (type priority, then distance) target wins the step:

* CROSSING: the target is on an inbound crossing attempt (from its half of the
  neutral zone back home across its own barrier, plus ``post_s`` after it gets
  home) and the defender is within ``press_m`` of it, or stands in its lane
  ahead of it (on its home side, within ``guard_reach_m`` along x and
  ``guard_dy_m`` across). Also a HIDDEN HOLD: the target drops out of tracking
  for ``hold_min_gap_s``..``hold_max_gap_s`` at its own barrier (a robot pinned
  on the bump is often hidden behind the hub) while the defender guards the
  exit at the same lateral position for most of the gap.
* ZONE: the target is settled in its own alliance zone (not on an attempt) and
  the defender is within ``contact_m``.
* NEUTRAL: the target is in its own half of the neutral zone (not on an
  attempt) and the defender is in contact (``nz_contact_m``) on its home side.

The study also had a RESOURCE type (standing between a robot and the floor
fuel in its zone); it is not ported: that contact simply follows the rules
above. Labelled steps merge into EPISODES per (type, target): steps closer than
``merge_gap_s`` join, episodes shorter than ``min_episode_s`` of labelled steps
are dropped. Seconds are labelled steps only (merged gaps never count). Each
episode also carries the mean ABSOLUTE position of the defender (``dxy``) and of
the target (``txy``) over its labelled steps (None when that robot was never
tracked in it: the target of a hidden hold), and every labelled step of a kept
episode lands in ``MatchDefense.where``: per defender, seconds per
``WHERE_CELL_M`` cell of the defender's and of the target's position, both in
the TARGET's alliance perspective (its own wall at x = 0).

Positions are always compared in one alliance's perspective
(``geometry.to_alliance``-consistent, so a mirror-symmetric season would still
be right). Inbound crossing attempts are recorded per target with whether a
defender BLOCKED it at the start (>= 0.4 s of crossing episode against it in
the attempt's first second) and whether any opponent was on its side at all.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from web.scouting import ranking
from web.scouting.barrier_crossings import lane_of
from web.scouting.geometry import MIRROR, field_dims, field_symmetry

DEFAULTS = {"contact_m": 1.6, "press_m": 2.0, "guard_dy_m": 1.25, "guard_reach_m": 3.5,
            "approach_m": 1.5, "abort_m": 2.5, "settle_m": 0.5, "post_s": 1.5,
            "shoot_pad_s": 1.5, "side_margin_m": 1.0, "nz_contact_m": 1.6,
            "hold_min_gap_s": 3.0, "hold_max_gap_s": 45.0, "hold_dy_m": 1.5,
            "hold_min_s": 2.0, "min_episode_s": 1.0, "merge_gap_s": 1.6, "gap_reset_s": 3.0}
BOUNDS = {"contact_m": (0.3, 5.0), "press_m": (0.3, 6.0), "guard_dy_m": (0.1, 4.0),
          "guard_reach_m": (0.5, 10.0), "approach_m": (0.0, 5.0), "abort_m": (0.0, 8.0),
          "settle_m": (0.0, 3.0), "post_s": (0.0, 10.0), "shoot_pad_s": (0.0, 10.0),
          "side_margin_m": (-3.0, 5.0), "nz_contact_m": (0.3, 5.0),
          "hold_min_gap_s": (0.5, 30.0), "hold_max_gap_s": (1.0, 140.0),
          "hold_dy_m": (0.1, 5.0), "hold_min_s": (0.0, 30.0), "min_episode_s": (0.0, 30.0),
          "merge_gap_s": (0.0, 30.0), "gap_reset_s": (0.5, 30.0)}

CROSSING, ZONE, NEUTRAL = "crossing", "zone", "neutral"
TYPES = (CROSSING, ZONE, NEUTRAL)
_CODE = {CROSSING: 1, ZONE: 2, NEUTRAL: 3}
_NAME = {v: k for k, v in _CODE.items()}
_EPS = 1e-9
BLOCK_WINDOW_S = 1.0      # an attempt is judged blocked on its first second ...
BLOCK_MIN_S = 0.4         # ... with at least this much crossing defense against it
WHERE_CELL_M = 0.5        # heat-grid cell size of MatchDefense.where


@dataclass
class MatchDefense:
    """One match's defense labels. Teams are ints; times are match seconds."""
    grid_s: float
    alliance: dict = field(default_factory=dict)       # team -> "red" | "blue"
    # defender -> [{type, target, t0, t1, s, hidden, dxy, txy}] (teleop, sorted by t0);
    # dxy / txy = mean absolute [x, y] of defender / target over the labelled steps, or None
    episodes: dict = field(default_factory=dict)
    side_s: dict = field(default_factory=dict)         # defender -> teleop s on the opponent's side
    # target -> [{t0, t1, dur, outcome, lane, stuck, blocked, blockers, contested_s,
    #             defender_present}] teleop inbound crossing attempts
    attempts: dict = field(default_factory=dict)
    hold_given: dict = field(default_factory=dict)     # defender -> hidden-hold s (inside crossing)
    hold_received: dict = field(default_factory=dict)  # target -> hidden-hold s
    # defender -> {"defender" | "target": {type: {(ix, iy): s}}}: labelled seconds per
    # WHERE_CELL_M cell, positions in the target's alliance perspective (NaN steps skipped)
    where: dict = field(default_factory=dict)


def grid_step(md) -> float:
    fp = float(md.frame_period_s or 0.0)
    g = round(round(fp / 0.05) * 0.05, 2) if fp > 0 else 0.0
    return g if g >= 0.05 else 0.2


def to_frame(x: np.ndarray, y: np.ndarray, alliance: str, year: int) -> tuple:
    """Absolute metres -> ``alliance``'s perspective (``geometry.to_alliance``, vectorised)."""
    if alliance != "red":
        return x, y
    L, W = field_dims(year)
    if field_symmetry(year) == MIRROR:
        return L - x, y
    return L - x, W - y


def _tracks(md, params) -> dict:
    """{team: (alliance, Track)} for every lineup team with samples and a known alliance."""
    out = {}
    for team in ranking.lineup_teams(md):
        tm = md.teams.get(team)
        if tm is None or not tm.samples:
            continue
        alliance = tm.alliance or md.station_of(team)[0]
        if alliance not in ("red", "blue"):
            continue
        out[team] = (alliance, ranking.cached_track(tm, alliance, md.year, params))
    return out


def build_grid(md, params) -> tuple:
    """(tg, G, {team: dict(alliance, x, y, ax, ay, speed, ok, teleop)}): every
    track resampled to the common grid (nan where not validly tracked)."""
    G = grid_step(md)
    tracks = _tracks(md, params)
    tmax = max((float(tr.t[-1]) for _, tr in tracks.values() if len(tr.t)), default=0.0)
    n = int(round(tmax / G)) + 1 if tracks else 0
    tg = np.arange(n) * G
    out = {}
    for team, (alliance, tr) in tracks.items():
        g = {k: np.full(n, np.nan) for k in ("x", "y", "ax", "ay", "speed")}
        tele = np.zeros(n, bool)
        idx = np.round(tr.t / G).astype(int)
        v = tr.valid & ~np.isnan(tr.x) & (idx >= 0) & (idx < n)
        for k in ("x", "y", "ax", "ay", "speed"):
            g[k][idx[v]] = getattr(tr, k)[v]
        tele[idx[v]] = tr.teleop[v]
        g["teleop"] = tele
        g["ok"] = ~np.isnan(g["x"])
        g["alliance"] = alliance
        out[team] = g
    return tg, G, out


def attempts(tg, gt, az, bf, G, rules, p) -> list:
    """Inbound (neutral -> own zone) crossing attempts of one gridded robot
    (all periods; ``i0``/``i1`` are grid indices)."""
    tax, tay, speed = gt["ax"], gt["ay"], gt["speed"]
    out, side, att, last = [], None, None, None
    for i in np.flatnonzero(gt["ok"]):
        if last is not None and tg[i] - tg[last] > p["gap_reset_s"] + _EPS:
            side, att = None, None
        last = i
        x = tax[i]
        if att is None:
            if x > bf + p["approach_m"]:
                side = "N"
            elif x <= az - p["settle_m"]:
                side = "H"
            elif side == "N":
                att = {"i0": int(i), "iband": None, "stuck": 0.0}
                side = None
        if att is not None:
            if az - 0.15 <= x <= bf + 0.15:
                if att["iband"] is None:
                    att["iband"] = int(i)
                if speed[i] < 0.3:
                    att["stuck"] += G
            done = ("success" if x <= az - p["settle_m"]
                    else ("abort" if x > bf + p["abort_m"] else None))
            if done:
                ib = att["iband"]
                att.update(i1=int(i), outcome=done, t0=float(tg[att["i0"]]), t1=float(tg[i]),
                           dur=float(tg[i] - tg[att["i0"]]),
                           lane=lane_of(float(gt["y"][ib]), rules) if ib is not None else None)
                out.append(att)
                side, att = ("H" if done == "success" else "N"), None
    return out


def hidden_gaps(gt, az, bf, G, p) -> list:
    """[(i0, i1, own-frame y)] teleop tracking gaps of a target that start and end at its own barrier."""
    out = []
    idx = np.flatnonzero(gt["ok"] & gt["teleop"])
    for a, b in zip(idx[:-1], idx[1:]):
        gap = (b - a) * G
        if (p["hold_min_gap_s"] - _EPS <= gap <= p["hold_max_gap_s"] + _EPS
                and az - 0.5 <= gt["ax"][a] <= bf + 2.5 and gt["ax"][b] <= bf + 2.5):
            out.append((int(a), int(b), float(gt["ay"][a])))
    return out


def shoot_mask(md, team, tg, pad, action="shooting") -> np.ndarray:
    k = np.zeros(len(tg), bool)
    for v in (md.fuel_attribution or {}).get("volleys") or []:
        if str(v.get("robot")) == str(team) and v.get("action") == action:
            try:
                t0, t1 = float(v["t_start"]), float(v["t_end"])
            except (KeyError, TypeError, ValueError):
                continue
            k |= (tg >= t0 - pad) & (tg <= t1 + pad)
    return k


def episodes(tg, lab, tgt, hid, G, p) -> list:
    """Merge per-step labels into [{type, target, t0, t1, s, hidden, hold_s, i0, i1, idx}]
    episodes (``idx`` = the grid indices of the episode's labelled steps)."""
    out = []
    keys = lab.astype(np.int64) * 100000 + tgt
    for key in np.unique(keys[lab > 0]):
        idx = np.flatnonzero(keys == key)
        groups, start = [], 0
        for j in range(1, len(idx) + 1):
            if j == len(idx) or (idx[j] - idx[j - 1]) * G > p["merge_gap_s"] + _EPS:
                groups.append(idx[start:j])
                start = j
        for gi in groups:
            s = len(gi) * G
            if s + _EPS < p["min_episode_s"]:
                continue
            nh = int(hid[gi].sum())
            out.append({"type": _NAME[int(key // 100000)], "target": int(key % 100000),
                        "t0": float(tg[gi[0]]), "t1": float(tg[gi[-1]]), "s": float(s),
                        "hidden": nh * 2 > len(gi), "hold_s": float(nh * G),
                        "i0": int(gi[0]), "i1": int(gi[-1]), "idx": gi})
    out.sort(key=lambda e: (e["t0"], e["target"]))
    return out


def _mean_xy(x: np.ndarray, y: np.ndarray):
    """Mean [x, y] over the steps where both are known, or None."""
    ok = ~(np.isnan(x) | np.isnan(y))
    return [float(x[ok].mean()), float(y[ok].mean())] if ok.any() else None


def _cells(x: np.ndarray, y: np.ndarray, G: float, L: float, W: float) -> dict:
    """{(ix, iy): seconds} of the steps at (x, y) (NaN skipped, clipped to the field)."""
    ok = ~(np.isnan(x) | np.isnan(y))
    if not ok.any():
        return {}
    nx, ny = int(np.ceil(L / WHERE_CELL_M - _EPS)), int(np.ceil(W / WHERE_CELL_M - _EPS))
    ix = np.clip(np.floor(x[ok] / WHERE_CELL_M), 0, nx - 1).astype(int)
    iy = np.clip(np.floor(y[ok] / WHERE_CELL_M), 0, ny - 1).astype(int)
    keys, counts = np.unique(ix * 1000 + iy, return_counts=True)
    return {(int(k // 1000), int(k % 1000)): float(c * G) for k, c in zip(keys, counts)}


def add_cells(into: dict, cells: dict) -> None:
    for c, v in cells.items():
        into[c] = into.get(c, 0.0) + v


def analyze_match(md, params: Optional[dict] = None, rules=None, exclude=None) -> MatchDefense:
    """Label one match (see the module docstring). ``exclude``: teams that are
    never a defender in this match (a robot that died on the field looks like a
    zone defender to the position rules); they still count as an opponent
    standing on that side, so a crossing next to one is not "clean"."""
    p = {**ranking.COMMON_DEFAULTS, **DEFAULTS, **(params or {})}
    if rules is None:
        from web.scouting import field_rules
        rules = field_rules.auto_rules(md.year)
    tg, G, g = build_grid(md, p)
    res = MatchDefense(grid_s=G, alliance={t: gd["alliance"] for t, gd in g.items()})
    if rules is None or not g:
        return res
    L, W = field_dims(md.year)
    az, bf = float(rules.alliance_zone_x), float(rules.barrier_far_x)
    n = len(tg)
    teams = sorted(g)
    att = {t: attempts(tg, g[t], az, bf, G, rules, p) for t in teams}
    shoot = {t: shoot_mask(md, t, tg, p["shoot_pad_s"]) for t in teams}
    gaps = {t: hidden_gaps(g[t], az, bf, G, p) for t in teams}
    post = int(p["post_s"] / G + _EPS)
    inatt = {}
    for t in teams:
        k = np.zeros(n, bool)
        for a in att[t]:
            i1 = a["i1"] + (post if a["outcome"] == "success" else 0)
            k[a["i0"]:i1 + 1] = True
        inatt[t] = k
    present = {"red": np.zeros(n, bool), "blue": np.zeros(n, bool)}
    eps_by_def = {}
    excluded = {int(t) for t in (exclude or ())}
    for d in teams:
        gd = g[d]
        opp = "blue" if gd["alliance"] == "red" else "red"
        hx, hy = to_frame(gd["x"], gd["y"], opp, md.year)
        live = gd["ok"] & gd["teleop"]
        side = live & (hx <= bf + p["side_margin_m"])
        reach = live & (hx <= L / 2 + 0.5)
        present[opp] |= side
        res.side_s[d] = float(side.sum() * G)
        if d in excluded:
            eps_by_def[d] = []
            res.where[d] = {"defender": {}, "target": {}}
            res.episodes[d] = []
            res.hold_given[d] = 0.0
            continue
        lab = np.zeros(n, np.int8)
        tgt = np.zeros(n, np.int64)
        hidm = np.zeros(n, bool)
        score = np.full(n, 9e9)
        for t in teams:
            gt = g[t]
            if gt["alliance"] == gd["alliance"]:
                continue
            tax, tay = gt["ax"], gt["ay"]
            both = reach & gt["ok"]
            dist = np.hypot(gd["x"] - gt["x"], gd["y"] - gt["y"])
            block = ((hx <= tax + 0.3) & (tax - hx <= p["guard_reach_m"])
                     & (np.abs(hy - tay) <= p["guard_dy_m"]))
            cross = both & inatt[t] & ((dist <= p["press_m"]) | block)
            inhome = both & (tax <= az - 0.3) & ~inatt[t]
            zone = inhome & (dist <= p["contact_m"])
            nzm = (both & ~inatt[t] & (tax > bf + p["approach_m"]) & (tax <= L / 2 + 0.5)
                   & (hx > bf) & (hx <= tax + 0.3) & (dist <= p["nz_contact_m"]))
            hid = np.zeros(n, bool)
            for a, b, ya in gaps[t]:
                k = np.arange(a + 1, b)
                gk = (gd["ok"][k] & gd["teleop"][k] & (hx[k] >= az - 2.0) & (hx[k] <= bf + 1.5)
                      & (np.abs(hy[k] - ya) <= p["hold_dy_m"]))
                if gk.sum() * G + _EPS >= max(p["hold_min_s"], 0.4 * (b - a) * G):
                    hid[k[gk]] = True
            zone_shoot = zone & shoot[t]
            dsc = np.where(np.isnan(dist), 1.9, dist)
            for mask, code, pri, is_hid in ((cross, 1, 0, False), (hid, 1, 0, True),
                                            (zone_shoot, 2, 1, False), (zone, 2, 3, False),
                                            (nzm, 3, 4, False)):
                sc = pri * 100 + dsc
                better = mask & (sc < score)
                lab[better] = code
                tgt[better] = t
                score[better] = sc[better]
                hidm[better] = is_hid
        eps = episodes(tg, lab, tgt, hidm, G, p)
        eps_by_def[d] = eps
        wd = {"defender": {}, "target": {}}
        for e in eps:
            gi, gt = e["idx"], g[e["target"]]
            e["dxy"] = _mean_xy(gd["x"][gi], gd["y"][gi])
            e["txy"] = _mean_xy(gt["x"][gi], gt["y"][gi])
            add_cells(wd["defender"].setdefault(e["type"], {}), _cells(hx[gi], hy[gi], G, L, W))
            add_cells(wd["target"].setdefault(e["type"], {}),
                       _cells(gt["ax"][gi], gt["ay"][gi], G, L, W))
        res.where[d] = wd
        res.episodes[d] = [{k: e[k] for k in ("type", "target", "t0", "t1", "s", "hidden",
                                              "dxy", "txy")} for e in eps]
        res.hold_given[d] = float(sum(e["hold_s"] for e in eps if e["type"] == CROSSING))
        for e in eps:
            if e["type"] == CROSSING and e["hold_s"] > 0:
                res.hold_received[e["target"]] = res.hold_received.get(e["target"], 0.0) + e["hold_s"]

    # crossing-episode spans (merged gaps included, as the study's contest mask) per (defender, target)
    span = {}
    for d, eps in eps_by_def.items():
        for e in eps:
            if e["type"] == CROSSING:
                k = span.setdefault((d, e["target"]), np.zeros(n, bool))
                k[e["i0"]:e["i1"] + 1] = True
    w = int(round(BLOCK_WINDOW_S / G))
    for t in teams:
        gt = g[t]
        mine = {d: k for (d, tt), k in span.items() if tt == t}
        anyc = np.zeros(n, bool)
        for k in mine.values():
            anyc |= k
        rows = []
        for a in att[t]:
            if not gt["teleop"][a["i0"]]:
                continue
            i0, i1 = a["i0"], a["i1"]
            c0 = float(anyc[i0:i0 + w + 1].sum() * G)
            blocked = c0 + _EPS >= BLOCK_MIN_S
            rows.append({"t0": a["t0"], "t1": a["t1"], "dur": a["dur"], "outcome": a["outcome"],
                         "lane": a["lane"], "stuck": float(a["stuck"]), "blocked": bool(blocked),
                         "blockers": sorted(d for d, k in mine.items() if k[i0:i0 + w + 1].any())
                         if blocked else [],
                         "contested_s": float(anyc[i0:i1 + 1].sum() * G),
                         "defender_present": bool(present[gt["alliance"]][i0:i1 + 1].any())})
        res.attempts[t] = rows
    return res
