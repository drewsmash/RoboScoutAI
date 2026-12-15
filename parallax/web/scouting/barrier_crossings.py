"""Barrier crossings (2026 REBUILT): where a robot passes each alliance barrier.

Each alliance's barrier is one x-band across the field (hub + its two bumps +
the two support blocks + the two TRENCH openings against the side walls). A
robot getting from one side of the band to the other has to go over a BUMP or
under a TRENCH arm (clearance ``TRENCH_CLEARANCE_M`` ~ 22.25 in), so the lane
it crosses in says something about its height: a robot that never uses the
trench in a whole event is (almost always) too tall for it.

A crossing is read from a team's time-sorted samples: the robot was last seen
on one side of the band (outside it by ``margin_m``) and reappears on the other
side within ``max_gap_s``, in the same match period, at a plausible straight-line
speed (``v_max``; faster = an identity jump, not a drive). Its lateral position
``y`` is the median y of the samples seen inside the band in between, else the
straight line between the two outside samples at the band centre. ``lane_of``
then names the lane: "trench", "bump" or "other" (a y inside the hub or a support
block: tracking noise, a robot cannot drive through those).

Pure functions over ``Sample``-like objects (``x, y, t_match, period``).
"""
from __future__ import annotations

import math
from typing import Iterable, Optional

MARGIN_M = 0.15
MAX_GAP_S = 4.0
V_MAX_MPS = 6.0


def barrier_bands(rules) -> list:
    """Sorted unique (x0, x1) of the barrier x-bands (``rules.obstacles``)."""
    if rules is None:
        return []
    return sorted({(float(o[0]), float(o[2])) for o in rules.obstacles})


def lane_of(y: float, rules) -> str:
    """'trench' | 'bump' | 'other' for a crossing at lateral position ``y``."""
    from web.field.overlay_geometry import TRENCH_SPAN_M
    W = float(rules.field_m[1])
    if y < TRENCH_SPAN_M or y > W - TRENCH_SPAN_M:
        return "trench"
    for b in rules.bumps or ():
        if float(b[1]) <= y <= float(b[3]):
            return "bump"
    return "other"


def crossings(samples: Iterable, rules, margin_m: float = MARGIN_M,
              max_gap_s: float = MAX_GAP_S, v_max: float = V_MAX_MPS) -> list:
    """Every barrier crossing in one team's samples of one match.

    Returns dicts {t, gap_s, y, lane, band_x0, direction, n_in_band, period}:
    ``t`` = time of the last sample before the crossing, ``direction`` +1 =
    toward +x (red wall), -1 = toward -x, ``n_in_band`` = samples seen inside
    the band during it (0 = interpolated y)."""
    s = sorted(samples, key=lambda q: q.t_match)
    out: list = []
    for bx0, bx1 in barrier_bands(rules):
        lo, hi = bx0 - margin_m, bx1 + margin_m
        side: Optional[int] = None
        last_out = None
        inside: list = []
        for q in s:
            cur = -1 if q.x < lo else (1 if q.x > hi else 0)
            if cur == 0:
                inside.append(q)
                continue
            if side is not None and cur != side and last_out is not None:
                gap = q.t_match - last_out.t_match
                dist = math.hypot(q.x - last_out.x, q.y - last_out.y)
                if 0 < gap <= max_gap_s and dist / gap <= v_max and q.period == last_out.period:
                    ins = [i for i in inside if last_out.t_match < i.t_match < q.t_match]
                    if ins:
                        ys = sorted(i.y for i in ins)
                        y = ys[len(ys) // 2]
                    else:
                        f = ((bx0 + bx1) / 2 - last_out.x) / (q.x - last_out.x)
                        y = last_out.y + f * (q.y - last_out.y)
                    out.append({"t": float(last_out.t_match), "gap_s": float(gap),
                                "y": float(y), "lane": lane_of(y, rules),
                                "band_x0": bx0, "direction": int(cur),
                                "n_in_band": len(ins), "period": q.period})
            side, last_out, inside = cur, q, []
    out.sort(key=lambda c: c["t"])
    return out
