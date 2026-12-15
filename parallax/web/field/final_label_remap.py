"""Swap the live robot keys on shot/pass records for the replay's final labels.

The 60 Hz ball tracker and the launch detector key every record by the robot's
*live* display label at that instant: its team when the live tracker had one,
else its slot ("B3"). Finalize then re-resolves identities (segment resolve,
window labels), so a live key can be a slot that the scouting metrics drop, or
a team that the final labels put on another robot. Every record also stores
where its robot stood, so its final label is the one on the final replay row of
the same alliance nearest that point at that time.
"""
from __future__ import annotations

import bisect
import math
from typing import Iterable, Mapping, Optional, Sequence

from web import hud_labels

MAX_DIST_M = 0.6    # live and final rows come from the same tracker: they coincide
MAX_DT_S = 0.25     # final rows are 10 Hz; balls are stamped at 60 Hz


class FinalLabels:
    """Final team label per replay row, looked up by (time, field position)."""

    def __init__(self, frames: Iterable[Mapping], fps: float,
                 roster: Optional[Mapping[str, str]] = None):
        """``frames``: replay frames (``rec.frames`` / meta.json) after finalize
        relabelling; ``roster``: team -> alliance. A label off the roster
        counts as no label."""
        fps = float(fps or 30.0)
        roster = {hud_labels.norm_team(k): v for k, v in (roster or {}).items()
                  if hud_labels.norm_team(k)}
        self.t: list[float] = []
        self.rows: list[list[tuple]] = []
        for f in frames:
            fn = f.get("frame_num")
            if fn is None:
                continue
            out = []
            for r in f.get("robots") or ():
                pos = r.get("field_pos")
                if not pos or len(pos) < 2:
                    continue
                team = hud_labels.norm_team(r.get("team_number"))
                if roster and team not in roster:
                    team = None
                al = r.get("alliance") or (roster.get(team) if team else None)
                out.append((float(pos[0]), float(pos[1]), team, al))
            self.t.append(float(fn) / fps)
            self.rows.append(out)

    def team_at(self, t: float, x: float, y: float,
                alliance: Optional[str] = None) -> Optional[tuple[Optional[str], float]]:
        """(team or None, distance) of the nearest final row of ``alliance``
        within MAX_DIST_M of (x, y), over the rows just before and after ``t``;
        None when no row is that close."""
        k = bisect.bisect_left(self.t, t)
        best = None
        for j in (k - 1, k):
            if not (0 <= j < len(self.t)) or abs(self.t[j] - t) > MAX_DT_S:
                continue
            for rx, ry, team, ral in self.rows[j]:
                if alliance and ral and ral != alliance:
                    continue
                d = math.hypot(rx - x, ry - y)
                if d <= MAX_DIST_M and (best is None or d < best[1]):
                    best = (team, d)
        return best

    def resolve(self, key: Optional[str], t: float, x: float, y: float,
                alliance: Optional[str] = None) -> Optional[str]:
        """The final team for a record keyed ``key`` with its robot at (x, y)
        at time ``t``; ``key`` itself when the final rows have no label there."""
        hit = self.team_at(t, x, y, alliance)
        return hit[0] if hit and hit[0] else key


def remap_launch_timeline(timeline: Sequence[tuple[float, dict]], video_t: Sequence[float],
                          labels: FinalLabels) -> tuple[list[tuple[float, dict]], int]:
    """Re-key a launch-state timeline [(t, {robot_key: state})] (``t`` in any
    clock; ``video_t`` = the same entries' video seconds). Two live keys that
    resolve to one team: the nearer keeps the team, the other its live key.
    Returns (timeline, states re-keyed)."""
    out: list[tuple[float, dict]] = []
    moved = 0
    for (t, states), tv in zip(timeline, video_t):
        hits = []
        for rk, st in states.items():
            try:
                h = labels.team_at(tv, float(st["x"]), float(st["y"]), st.get("alliance"))
            except (KeyError, TypeError, ValueError):
                h = None
            hits.append((rk, st, h))
        hits.sort(key=lambda e: (e[2] is None or e[2][0] is None,
                                 e[2][1] if e[2] else 0.0))
        new: dict = {}
        for rk, st, h in hits:
            key = h[0] if h and h[0] and h[0] not in new else rk
            if key in new:          # live key already taken by a re-keyed robot
                continue
            new[key] = st
            moved += key != rk
        out.append((t, new))
    return out, moved
