"""Peak fire rate: the most balls a robot launches inside a short window.

The attribution's ``estimated_fire_rate_bps`` is credited points per shooting
second over whole volleys (aim pauses, misses and shared credit included), so
it reads far below what a shooter can do. The peak rate counts the 60 Hz ball
tracker's launches (``ball_tracking.events[*].t_launch``) in a sliding window:

* per match, ``top_windows`` picks the best non-overlapping windows of one
  robot, best first (a ball is in at most one window);
* per team, ``sustained_peak`` over every match's windows is the rate the team
  reached at least ``PEAK_MIN_HITS`` times in the event (Nick, Dec 6 2026: "the
  max firerate they've hit within a 1 second window, at least 5 times in all
  event matches"), so one fluke window (two robots' streams credited to one)
  cannot set it.

Counted: shots and gate-verified passes credited to one robot (not ambiguous),
one per ball: ``continuations`` drops a track that carries on an earlier track
of the same robot. In a dense stream the tracker loses a ball (balls merge,
it passes behind the broadcast overlay) and picks it up again mid-air as a new
track, so one ball counted as two or three launches. Each piece's launch time
is the first time the tracker saw it, so two pieces of one ball look like two
launches. On 2026cur 254 read 37/s (best 41) this way. In qm74 auto it was
credited with 171 launches while the whole alliance put 115 fuel in the hub
(TBA). Events without raw detections (``obs``) are counted as they are.

The same greedy windows at ``BURST_WINDOW_S`` (0.25 s) measure a robot's
BURST: how many balls it puts in the air at once (a drum shooter dumps a
handful together, a turret feeds them single file). The loader stores them as
``ball_tracking.burst_windows_by_robot`` beside the 1 s windows.
"""
from __future__ import annotations

from collections import defaultdict
from typing import Iterable, Optional

import numpy as np

PEAK_WINDOW_S = 1.0
BURST_WINDOW_S = 0.25
PEAK_MIN_HITS = 5
PEAK_KEEP = 8            # windows kept per robot per match (>= any sensible min-hits)
_KINDS = ("shooting", "passing")

# A track continues an earlier one (same robot, same view) when it starts at
# most CONT_GAP_S after that one ended, within CONT_TOL_PX (+ CONT_TOL_FRAC of
# the distance it travels over the gap) of where that one was heading. Each
# track takes at most one continuation, so a stream of distinct balls cannot
# all fold into one. Set on 2026cur against the scoreboard: qm19 auto 86
# launches for 84 official hub balls, an f1m2 teleop burst 94 for +83 points.
CONT_GAP_S = 0.35
CONT_TOL_PX = 50.0
CONT_TOL_FRAC = 0.35
CONT_G_PX_S2 = 600.0     # image gravity (px/s^2, +v is down) when no track is long enough to fit it
_CONT_VEL_PTS = 4        # end velocity from a track's last few detections
_G_FIT_MIN_PTS = 20


def top_windows(times: Iterable[float], weights: Optional[Iterable[float]] = None,
                window_s: float = PEAK_WINDOW_S, keep: int = PEAK_KEEP) -> list[int]:
    """Ball counts of the best non-overlapping ``window_s`` windows, best first.

    Greedy: the fullest window [t, t + window_s) starting at a launch is taken,
    its balls are removed, and the search repeats on what is left. A later
    window never reaches into a taken one."""
    ts = np.asarray(list(times), dtype=np.float64)
    if ts.size == 0 or keep <= 0:
        return []
    w = np.ones(ts.size) if weights is None else np.asarray(list(weights), dtype=np.float64)
    order = np.argsort(ts, kind="stable")
    ts, w = ts[order], w[order]
    csum = np.concatenate([[0.0], np.cumsum(w)])
    ends = np.searchsorted(ts, ts + float(window_s), side="left")     # first launch outside each window
    used = np.zeros(ts.size, dtype=bool)
    out: list[int] = []
    while len(out) < keep:
        best, span = 0.0, None
        for i in range(ts.size):
            if used[i]:
                continue
            j = int(ends[i])
            taken = np.flatnonzero(used[i:j])
            if taken.size:
                j = i + int(taken[0])
            c = csum[j] - csum[i]
            if c > best:
                best, span = c, (i, j)
        if span is None:
            break
        used[span[0]:span[1]] = True
        out.append(int(round(best)))
    return out


def _track(e: dict) -> Optional[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """(t s, u px, v px) of an event's raw detections (``obs`` rows are
    [ms from t_launch, u, v]), or None without at least two."""
    obs, t0 = e.get("obs"), e.get("t_launch")
    if not obs or t0 is None:
        return None
    try:
        a = np.asarray(obs, dtype=np.float64).reshape(-1, 3)
    except (TypeError, ValueError):
        return None
    if a.shape[0] < 2:
        return None
    return float(t0) + a[:, 0] / 1000.0, a[:, 1], a[:, 2]


def image_gravity(tracks: Iterable[tuple]) -> float:
    """Median image-space gravity (px/s^2) fitted on the long tracks."""
    gs = []
    for t, _u, v in tracks:
        if t.size >= _G_FIT_MIN_PTS and t[-1] > t[0]:
            gs.append(2.0 * float(np.polyfit(t - t[0], v, 2)[0]))
    gs = [g for g in gs if 50.0 < g < 5000.0]
    return float(np.median(gs)) if gs else CONT_G_PX_S2


def continuations(events: list, gap_s: float = CONT_GAP_S, tol_px: float = CONT_TOL_PX,
                  tol_frac: float = CONT_TOL_FRAC, g_px: Optional[float] = None) -> set[int]:
    """Indices into ``events`` of tracks that continue an earlier track of the
    same robot in the same view: the same ball picked up again, not a launch.

    The earlier track's end (position, velocity over its last detections, image
    gravity) is carried over the gap; a track starting near there is its
    continuation and in turn may be continued. Each track is continued at most
    once, the nearest candidate first."""
    tracks: dict[int, tuple] = {}
    for i, e in enumerate(events):
        tr = _track(e)
        if tr is not None:
            tracks[i] = tr
    if not tracks:
        return set()
    g = image_gravity(tracks.values()) if g_px is None else float(g_px)
    items = []
    for i, (t, u, v) in tracks.items():
        n = min(_CONT_VEL_PTS, t.size)
        dt = max(1e-3, float(t[-1] - t[-n]))
        items.append({"i": i, "key": (str(events[i].get("robot")), events[i].get("view")),
                      "t0": float(t[0]), "u0": float(u[0]), "v0": float(v[0]),
                      "t1": float(t[-1]), "u1": float(u[-1]), "v1": float(v[-1]),
                      "vu": float(u[-1] - u[-n]) / dt, "vv": float(v[-1] - v[-n]) / dt})
    items.sort(key=lambda z: (z["t0"], z["i"]))
    open_ends: dict[tuple, list[dict]] = defaultdict(list)
    out: set[int] = set()
    min_gap = -1.0 / 60.0                       # one 60 Hz step of overlap
    for z in items:
        ends = [p for p in open_ends[z["key"]] if z["t0"] - p["t1"] <= gap_s]
        best, best_d = None, None
        for p in ends:
            gap = z["t0"] - p["t1"]
            if gap < min_gap:
                continue                        # both in the air at once: two balls
            gap = max(gap, 0.0)
            pu = p["u1"] + p["vu"] * gap
            pv = p["v1"] + p["vv"] * gap + 0.5 * g * gap * gap
            tol = tol_px + tol_frac * float(np.hypot(p["vu"], p["vv"])) * gap
            d = float(np.hypot(z["u0"] - pu, z["v0"] - pv)) / tol
            if d <= 1.0 and (best_d is None or d < best_d):
                best, best_d = p, d
        if best is not None:
            out.add(z["i"])
            ends.remove(best)
        ends.append(z)
        open_ends[z["key"]] = ends
    return out


def peak_windows_by_robot(events: Iterable[dict], window_s: float = PEAK_WINDOW_S,
                          keep: int = PEAK_KEEP, dedup: bool = True) -> dict[str, list[int]]:
    """{robot key: top window ball counts} from a match's airborne ball events,
    one count per ball (``continuations`` dropped unless ``dedup`` is off)."""
    counted = [e for e in events or ()
               if e.get("kind") in _KINDS and not e.get("ambiguous")
               and e.get("robot") is not None and e.get("t_launch") is not None]
    drop = continuations(counted) if dedup else set()
    per: dict[str, list[tuple[float, float]]] = defaultdict(list)
    for i, e in enumerate(counted):
        if i not in drop:
            per[str(e["robot"])].append((float(e["t_launch"]), float(e.get("mult") or 1)))
    return {rk: top_windows([t for t, _ in l], [m for _, m in l], window_s, keep)
            for rk, l in per.items()}


def sustained_peak(counts: Iterable[int], min_hits: int = PEAK_MIN_HITS) -> Optional[int]:
    """The ``min_hits``-th largest window count (None with fewer windows)."""
    c = sorted((int(x) for x in counts if x), reverse=True)
    return c[min_hits - 1] if len(c) >= max(1, int(min_hits)) else None
