"""Launch-stream width: how wide a robot's ball stream is, in ball diameters.

A drum / wide-roller shooter throws several balls side by side (a wide stream);
a turret feeds them single file. The 60 Hz ball tracker keeps each launched
ball's raw image track (``ball_tracking.events[*].obs`` = [[t_ms, u, v], ...]
since launch), so a burst of one robot's launches from one spot traces a band
in the image whose width says how many balls fly abreast.

Per robot, launches (shots and gate-verified passes credited to one robot, not
ambiguous) are cut into CHUNKS: consecutive gap <= ``gap_s``, chunk span <=
``span_s``, >= ``min_balls`` balls carrying ``obs`` and ``robot_pos``, the robot
standing still (robot_pos spread <= ``max_spread_m`` in x and y). A chunk's
early-flight observations (``t_lo`` <= t_ms <= ``t_hi``: off the launcher, before
the arcs fan out) go through PCA into along / across coordinates; across is fit
as a quadratic of along (the arc bends) and the width is the robust spread of
the residuals (1.4826 * MAD), divided by one ball's diameter in pixels at the
robot (``ball_px_at(x, y)``, from the calibration: ``ball_px_from_calibration``).

Not calibrated against known robots: the archetype metric treats the resulting
shooter type as provisional.
"""
from __future__ import annotations

import math
from collections import defaultdict
from typing import Callable, Iterable, Optional

import numpy as np

BALL_M = 0.15
GAP_S = 0.25
SPAN_S = 0.4
MIN_BALLS = 4
MAX_SPREAD_M = 0.2
T_LO_MS, T_HI_MS = 33, 300
MIN_POINTS = 12
MIN_EXTENT_PX = 20.0
MIN_BALL_PX = 4.0
MEMO_GRID_M = 0.05
_KINDS = ("shooting", "passing")


def ball_px_from_calibration(cal, ball_m: float = BALL_M) -> Optional[Callable]:
    """``ball_px_at(x, y)`` -> one ball's diameter in pixels at field (x, y):
    ``ball_m`` x the pixel length of a vertical metre there (z 0.5 -> 1.5).
    None for a calibration without a camera pose."""
    if cal is None or getattr(cal, "rvec", None) is None or getattr(cal, "tvec", None) is None:
        return None

    # memoised on a 5 cm grid: two projections per ball cost more than the
    # side-by-side geometry itself, and the size changes <1% over 5 cm
    memo: dict = {}

    def ball_px_at(x: float, y: float) -> float:
        key = (round(float(x) / MEMO_GRID_M), round(float(y) / MEMO_GRID_M))
        v = memo.get(key)
        if v is None:
            gx, gy = key[0] * MEMO_GRID_M, key[1] * MEMO_GRID_M
            a = cal.field_to_image((gx, gy, 0.5))
            b = cal.field_to_image((gx, gy, 1.5))
            v = memo[key] = float(ball_m) * math.hypot(a[0] - b[0], a[1] - b[1])
        return v

    return ball_px_at


def robot_launches(events: Iterable[dict]) -> dict:
    """{robot key: [event, ...] sorted by t_launch} of countable launches."""
    per: dict = defaultdict(list)
    for e in events or ():
        if e.get("kind") not in _KINDS or e.get("ambiguous"):
            continue
        rk, t = e.get("robot"), e.get("t_launch")
        if rk is None or t is None:
            continue
        per[str(rk)].append(e)
    for l in per.values():
        l.sort(key=lambda e: float(e["t_launch"]))
    return dict(per)


def chunks(launches: list, gap_s: float = GAP_S, span_s: float = SPAN_S,
           min_balls: int = MIN_BALLS, max_spread_m: float = MAX_SPREAD_M) -> list:
    """One robot's time-sorted launches -> stationary bursts (lists of events
    with ``obs`` and ``robot_pos``)."""
    out: list = []
    i, n = 0, len(launches)
    while i < n:
        j = i + 1
        t0 = float(launches[i]["t_launch"])
        while (j < n and float(launches[j]["t_launch"]) - float(launches[j - 1]["t_launch"]) <= gap_s
               and float(launches[j]["t_launch"]) - t0 <= span_s):
            j += 1
        ch = [e for e in launches[i:j] if e.get("obs") and e.get("robot_pos")]
        i = j
        if len(ch) < min_balls:
            continue
        P = np.asarray([e["robot_pos"][:2] for e in ch], float)
        if np.ptp(P[:, 0]) > max_spread_m or np.ptp(P[:, 1]) > max_spread_m:
            continue
        out.append(ch)
    return out


def stream_width_px(chunk: list, t_lo: float = T_LO_MS, t_hi: float = T_HI_MS,
                    min_points: int = MIN_POINTS, min_extent_px: float = MIN_EXTENT_PX
                    ) -> Optional[float]:
    """Robust across-stream spread (px) of one chunk's early-flight points, or None."""
    pts = np.asarray([o[1:3] for e in chunk for o in e["obs"] if t_lo <= o[0] <= t_hi], float)
    if len(pts) < min_points:
        return None
    X = pts - pts.mean(0)
    _, V = np.linalg.eigh(X.T @ X)
    s, r = X @ V[:, 1], X @ V[:, 0]          # along (major axis), across
    if s.max() - s.min() < min_extent_px:
        return None
    A = np.stack([np.ones_like(s), s, s * s], 1)
    coef, *_ = np.linalg.lstsq(A, r, rcond=None)
    res = r - A @ coef
    return 1.4826 * float(np.median(np.abs(res - np.median(res))))


def stream_widths_by_robot(events: Iterable[dict], ball_px_at: Callable,
                           min_ball_px: float = MIN_BALL_PX) -> dict:
    """{robot key: [[width in ball diameters, n balls], ...]} for one match."""
    out: dict = {}
    for rk, launches in robot_launches(events).items():
        rows = []
        for ch in chunks(launches):
            P = np.asarray([e["robot_pos"][:2] for e in ch], float)
            x, y = P.mean(0)
            try:
                bd = float(ball_px_at(float(x), float(y)))
            except Exception:
                continue
            if not math.isfinite(bd) or bd < min_ball_px:
                continue
            w = stream_width_px(ch)
            if w is None:
                continue
            rows.append([round(w / bd, 3), len(ch)])
        if rows:
            out[rk] = rows
    return out


def has_obs(events: Optional[Iterable[dict]]) -> bool:
    return any(e.get("obs") for e in events or ())


# ----------------------------------------------------------- side-by-side share
# A drum launches several balls at the same moment, side by side (they overlap
# in the image); a turret feeds them strictly single file. So in any one video
# frame, a drum's in-flight balls often sit BESIDE each other (offset across
# their direction of travel), a turret's sit one BEHIND another (offset along
# it). Per robot and frame, each young ball (t_ms <= SIDE_YOUNG_MS) looks at its
# nearest other ball of the same robot in that frame: "beside" when it is
# within SIDE_MAX_BD ball diameters and the across-travel offset is more than
# SIDE_PERP_RATIO x the along-travel offset. share = beside / balls considered,
# pooled over an event by the metric (the per-match counts are small).
SIDE_T_LO_MS, SIDE_T_HI_MS = 50, 350
SIDE_YOUNG_MS = 200
SIDE_MAX_BD = 2.5
SIDE_PERP_RATIO = 2.0
SIDE_FPS = 60.0
SIDE_MIN_DIR_PX = 2.0


def side_by_side_by_robot(events: Iterable[dict], ball_px_at: Callable,
                          min_ball_px: float = MIN_BALL_PX) -> dict:
    """{robot key: {"beside": int, "n": int, "share": float}} for one match
    (shooting balls on the main view with ``obs`` and ``robot_pos``).
    Vectorised: the loader runs this on every match of an event."""
    rows: list = []                           # all kept balls' obs, flattened
    meta: list = []                           # per ball: (robot, t_launch, ball px, n obs)
    for e in events or ():
        if (e.get("kind") != "shooting" or e.get("ambiguous") or e.get("robot") is None
                or (e.get("view") or "main") != "main" or not e.get("obs") or not e.get("robot_pos")
                or len(e["obs"]) < 4):
            continue
        try:
            bd = float(ball_px_at(float(e["robot_pos"][0]), float(e["robot_pos"][1])))
            t0 = float(e["t_launch"])
        except Exception:
            continue
        if not math.isfinite(bd) or bd < min_ball_px:
            continue
        rows.extend(e["obs"])
        meta.append((str(e["robot"]), t0, bd, len(e["obs"])))
    if not meta:
        return {}
    try:
        o = np.asarray(rows, dtype=float)[:, :3]
    except (ValueError, IndexError):
        return {}
    n_obs = np.array([m[3] for m in meta])
    ball = np.repeat(np.arange(len(meta)), n_obs)
    first = np.repeat(np.cumsum(n_obs) - n_obs, n_obs)
    last = first + np.repeat(n_obs, n_obs) - 1
    q = np.arange(len(o))
    d = o[np.minimum(q + 2, last), 1:3] - o[np.maximum(q - 2, first), 1:3]
    nrm = np.hypot(d[:, 0], d[:, 1])
    tau = o[:, 0]
    keep = (tau >= SIDE_T_LO_MS) & (tau <= SIDE_T_HI_MS) & (nrm >= SIDE_MIN_DIR_PX)
    t_launch = np.array([m[1] for m in meta])
    bds = np.array([m[2] for m in meta])
    robots = [m[0] for m in meta]
    robot_ix = {r: k for k, r in enumerate(dict.fromkeys(robots))}
    rob = np.array([robot_ix[r] for r in robots])[ball]
    nk = np.where(keep, nrm, 1.0)
    allb = np.column_stack((o[:, 1], o[:, 2], d[:, 0] / nk, d[:, 1] / nk, bds[ball], tau,
                            np.rint((t_launch[ball] + tau / 1000.0) * SIDE_FPS)))[keep]
    rob = rob[keep]
    cols = {r: allb[rob == k] for r, k in robot_ix.items()}
    out: dict = {}
    for rk, b in cols.items():
        if len(b) < 2:
            continue
        b = b[np.argsort(b[:, 6], kind="stable")]
        _, start, size = np.unique(b[:, 6], return_index=True, return_counts=True)
        multi = size >= 2
        start, size = start[multi], size[multi]
        if not len(size):
            continue
        # every ordered pair (i, j) of balls sharing a frame
        sq = size * size
        blk = np.repeat(np.cumsum(sq) - sq, sq)
        g = np.repeat(size, sq)
        r = np.arange(int(sq.sum())) - blk
        i = np.repeat(start, sq) + r // g
        j = np.repeat(start, sq) + r % g
        m = (i != j) & (b[i, 5] <= SIDE_YOUNG_MS)
        i, j = i[m], j[m]
        if not len(i):
            continue
        dx, dy = b[j, 0] - b[i, 0], b[j, 1] - b[i, 1]
        dist = np.hypot(dx, dy)
        order = np.lexsort((dist, i))                       # by ball, nearest first
        first = order[np.r_[True, i[order][1:] != i[order][:-1]]]
        i, dx, dy, dist = i[first], dx[first], dy[first], dist[first]
        cu, cv, bdi = b[i, 2], b[i, 3], b[i, 4]
        along = np.abs(dx * cu + dy * cv)
        across = np.abs(-dx * cv + dy * cu)
        beside = int(np.count_nonzero((dist < SIDE_MAX_BD * bdi) & (across > SIDE_PERP_RATIO * along)))
        n = int(len(i))
        out[rk] = {"beside": beside, "n": n, "share": round(beside / n, 4)}
    return out
