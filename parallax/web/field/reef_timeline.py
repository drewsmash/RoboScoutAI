"""2025 REEFSCAPE: WHEN each CORAL was placed and WHICH robot placed it.

TBA (reef_gt.py) gives each branch slot's state at the end of AUTO and at the
end of the match, but not when anything happened: scorekeepers enter it by
hand. This module recovers the timing from the per-frame slot reads
(reef_reader.py), constrained by TBA:

* ``in_auto``                -> one empty->full change in [AUTO start, AUTO end + 3 s]
* ``in_final`` only          -> one empty->full change in [AUTO end, match end]
* ``in_auto`` not ``in_final`` -> filled in AUTO, knocked off in TELEOP (two changes)
* neither                    -> stays empty; confident "full" reads are reported
                                as a diagnostic, never as an event

Each slot is solved alone by maximising the summed log-likelihood of its fused
scores over the allowed change points, skipping occluded / unread samples
(weight 0). The confidence is the margin over the best change point more than
``guard_s`` away, damped when few valid samples sit on either side. A slot no
camera reads well gets "none": no time, rather than a confident fake one.

Attribution: the scorer is a robot of the REEF's alliance in front of the
slot's face around the fill time. ``attribute`` scores each robot track in
[fill - 1.5 s, fill + 0.5 s] by distance to the face centre (<= 1.6 m, outer
side only) and, more strongly, by how squarely it sits in front of the face.

Pure NumPy; no video. scripts/reef_events.py runs the whole match.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Iterable, Mapping, Optional, Sequence

import numpy as np

# Likelihood: fused score -> log p(full) / p(empty), piecewise linear.
LLR_CENTER = 0.20
LLR_SCALE = 0.08
LLR_CAP = 2.5
WEIGHT_CAP = 2.5            # fused weight cap (three cameras don't triple the evidence)
VALID_W = 0.1               # a sample "counts" for the side tallies above this weight
AUTO_HOLD_S = 3.0           # AUTO snapshot taken this long after the AUTO buzzer
MATCH_HOLD_S = 1.0          # likewise at the end of the match
GUARD_S = 2.0               # margin is against change points further than this
SIDE_S = 8.0                # window for the before/after valid-sample tallies
SIDE_MIN = 5                # samples per side for full confidence
MARGIN_SCALE = 4.0          # confidence = 1 - exp(-margin / MARGIN_SCALE) ...
HIGH_CONF = 0.6
LOW_CONF = 0.15
SEEN_MIN_WEIGHT = 3.0       # total weight around the window below this = unseen ("none")
OBLIQUE_VALID = 0.3         # best static validity below this caps confidence at "low"
PIN_S = 0.2                 # a fill this close to a window edge is "pinned" (capped at low)


def llr(score) -> np.ndarray:
    s = np.asarray(score, float)
    return np.clip((np.nan_to_num(s, nan=LLR_CENTER) - LLR_CENTER) / LLR_SCALE, -LLR_CAP, LLR_CAP)


# ---------------------------------------------------------------- change points


def change_point(t: np.ndarray, x: np.ndarray, lo: float, hi: float,
                 guard_s: float = GUARD_S) -> Optional[dict]:
    """Best single empty->full change in [lo, hi].

    ``x`` = per-sample evidence for "full" (weight x LLR; 0 = no read). The
    gain of a change at sample i is the suffix sum of x from i: samples
    before ``lo`` are empty and after ``hi`` full whatever i is, so only the
    window matters for the argmax. Returns {"i", "t", "gain", "margin"} or
    None when no sample falls in the window."""
    t = np.asarray(t, float)
    x = np.asarray(x, float)
    cand = np.nonzero((t >= lo) & (t <= hi))[0]
    if not len(cand):
        return None
    suffix = np.concatenate([np.cumsum(x[::-1])[::-1], [0.0]])
    gains = suffix[cand]
    k = int(np.argmax(gains))
    i = int(cand[k])
    far = np.abs(t[cand] - t[i]) > guard_s
    # "No change inside the window" alternatives: filled at hi's next sample.
    after = int(np.searchsorted(t, hi, side="right"))
    alts = list(gains[far]) + [suffix[after]]
    margin = float(gains[k] - max(alts)) if alts else float(gains[k])
    return {"i": i, "t": float(t[i]), "gain": float(gains[k]), "margin": max(0.0, margin)}


def fill_and_remove(t: np.ndarray, x: np.ndarray, fill_win: tuple, remove_win: tuple,
                    guard_s: float = GUARD_S) -> Optional[dict]:
    """Best empty->full->empty: fill in ``fill_win``, removal in
    ``remove_win``, removal after fill. Gain = sum of x while full."""
    t = np.asarray(t, float)
    x = np.asarray(x, float)
    c1 = np.nonzero((t >= fill_win[0]) & (t <= fill_win[1]))[0]
    c2 = np.nonzero((t >= remove_win[0]) & (t <= remove_win[1]))[0]
    if not len(c1) or not len(c2):
        return None
    pre = np.concatenate([[0.0], np.cumsum(x)])           # pre[i] = sum x[:i]
    g = pre[c2][None, :] - pre[c1][:, None]               # full on [i1, i2)
    g = np.where(c2[None, :] > c1[:, None], g, -np.inf)
    a, b = np.unravel_index(int(np.argmax(g)), g.shape)
    best = float(g[a, b])
    i1, i2 = int(c1[a]), int(c2[b])
    far1 = np.abs(t[c1] - t[i1]) > guard_s
    far2 = np.abs(t[c2] - t[i2]) > guard_s
    m1 = best - float(np.max(g[far1, b])) if far1.any() else best
    m2 = best - float(np.max(g[a, far2])) if far2.any() else best
    return {"i_fill": i1, "t_fill": float(t[i1]), "i_remove": i2, "t_remove": float(t[i2]),
            "gain": best, "margin_fill": max(0.0, m1), "margin_remove": max(0.0, m2)}


def side_counts(t: np.ndarray, w: np.ndarray, tc: float, side_s: float = SIDE_S) -> tuple:
    ok = np.asarray(w) > VALID_W
    n_before = int((ok & (t >= tc - side_s) & (t < tc)).sum())
    n_after = int((ok & (t >= tc) & (t <= tc + side_s)).sum())
    return n_before, n_after


def confidence(margin: float, n_before: int, n_after: int) -> float:
    c = 1.0 - np.exp(-max(margin, 0.0) / MARGIN_SCALE)
    c *= min(1.0, n_before / SIDE_MIN) * min(1.0, n_after / SIDE_MIN)
    return float(np.clip(c, 0.0, 1.0))


def conf_level(c: Optional[float]) -> str:
    if c is None:
        return "none"
    return "high" if c >= HIGH_CONF else ("low" if c >= LOW_CONF else "none")


# ---------------------------------------------------------------- per slot


class ClockMap:
    """The broadcast clock as a function of video time, from scoreboard OCR.

    ``samples``: [(frame, seconds shown or None)], e.g. every 15 frames.
    Each period (AUTO 0:15 -> 0:00, TELEOP 2:15 -> 0:00) keeps the longest
    non-increasing run of its readings (drops OCR misreads); every 1-second
    tick seen between two samples at most ``max_tick_gap_s`` apart becomes a
    knot (time = midpoint, seconds left = the new value, which is exactly
    where a ceil() display ticks). Seconds left are interpolated linearly
    between knots, so holds and a broadcast clock running off-rate are
    followed, and run at 1 s/s past the first / last knot (capped at the
    period's start value and 0). ``remaining`` returns None for a period
    with no knots (the caller falls back to its period model)."""

    PERIODS = (("A", 15), ("T", 135))

    def __init__(self, samples, fps: float, max_tick_gap_s: float = 1.1):
        self.fps = fps
        pts = [(f / fps, int(v)) for f, v in samples if v is not None]
        pts.sort()
        # Split: AUTO readings (<= 15) up to the first TELEOP-sized reading after them.
        t_switch = next((t for t, v in pts if v >= 120 and any(v2 <= 15 for t2, v2 in pts if t2 < t)), None)
        phases = {"A": [(t, v) for t, v in pts if v <= 15 and (t_switch is None or t < t_switch)],
                  "T": [(t, v) for t, v in pts if t_switch is not None and t >= t_switch and v <= 135]}
        self.t_switch = t_switch
        self.knots = {}
        self.last_seen = {}
        for name, ph in phases.items():
            keep = _longest_nonincreasing(ph)
            knots = []
            for (t1, v1), (t2, v2) in zip(keep, keep[1:]):
                if v1 - v2 == 1 and t2 - t1 <= max_tick_gap_s:
                    knots.append(((t1 + t2) / 2, float(v2)))
            self.knots[name] = (np.array([k[0] for k in knots]), np.array([k[1] for k in knots]))
            self.last_seen[name] = keep[-1] if keep else None

    def period(self, t: float) -> str:
        return "A" if self.t_switch is None or t < self.t_switch else "T"

    def remaining(self, t: float, period: Optional[str] = None) -> Optional[float]:
        p = period or self.period(t)
        kt, kv = self.knots[p]
        if len(kt) == 0:
            return None
        top = dict(self.PERIODS)[p]
        if t <= kt[0]:
            r = kv[0] + (kt[0] - t)
        elif t >= kt[-1]:
            r = kv[-1] - (t - kt[-1])
            # Up to the last reading of the period, show at least what it showed
            # (the AUTO clock goes 0:01 -> 2:15 without ever showing 0:00).
            t_last, v_last = self.last_seen[p]
            if t <= t_last + 0.25:
                r = max(r, v_last - 1 + 1e-3)
        else:
            r = float(np.interp(t, kt, kv))
        return float(min(top, max(0.0, r)))

    def seconds(self, t: float) -> Optional[int]:
        r = self.remaining(t)
        return None if r is None else int(np.ceil(r - 1e-6))


def _longest_nonincreasing(pts: Sequence[tuple]) -> list:
    """Longest subsequence of (t, v) with non-increasing v (O(n log n))."""
    import bisect
    if not pts:
        return []
    tails, tails_i, prev = [], [], [-1] * len(pts)
    for i, (_, v) in enumerate(pts):
        k = bisect.bisect_right(tails, -v)          # non-increasing v == non-decreasing -v
        if k > 0:
            prev[i] = tails_i[k - 1]
        if k == len(tails):
            tails.append(-v)
            tails_i.append(i)
        else:
            tails[k] = -v
            tails_i[k] = i
    out, i = [], tails_i[-1]
    while i >= 0:
        out.append(pts[i])
        i = prev[i]
    return out[::-1]


@dataclass
class Periods:
    """Match periods in VIDEO seconds. With ``clock_map`` the displayed
    clock follows the broadcast clock read off the video; else it runs from
    the period starts at 1 s/s."""
    auto_start: float
    auto_end: float
    teleop_start: float
    match_end: float
    fps: float = 30000 / 1001
    auto_clock_start: int = 15
    teleop_clock_start: int = 135
    clock_map: Optional[ClockMap] = None

    def period_of(self, t: float) -> str:
        if t < self.auto_start:
            return "pre"
        if t <= self.auto_end + AUTO_HOLD_S and t < self.teleop_start:
            return "auto"
        return "teleop" if t <= self.match_end + MATCH_HOLD_S else "post"

    def clock(self, t: float) -> str:
        """Broadcast-style clock (time left in the period) at video time t."""
        if self.clock_map is not None:
            p = self.clock_map.period(t)
            s = self.clock_map.seconds(t)
            if s is not None:
                return f"{p} {s // 60}:{s % 60:02d}"
        return self.model_clock(t)

    def model_clock(self, t: float) -> str:
        """The period-model clock (no OCR): 1 s/s from the period starts."""
        if t < self.teleop_start:
            left = self.auto_clock_start - (t - self.auto_start)
            left = min(self.auto_clock_start, max(0.0, left))
            p = "A"
        else:
            left = self.teleop_clock_start - (t - self.teleop_start)
            left = min(self.teleop_clock_start, max(0.0, left))
            p = "T"
        s = int(np.ceil(left - 1e-6))
        return f"{p} {s // 60}:{s % 60:02d}"


@dataclass
class SlotSolution:
    key: str
    alliance: str
    branch: str
    level: str
    in_auto: bool
    in_final: bool
    case: str                       # auto / teleop / knocked_off / empty
    window: Optional[tuple]
    fill_t: Optional[float] = None
    remove_t: Optional[float] = None
    conf: Optional[float] = None
    conf_level: str = "none"
    margin: float = 0.0
    n_before: int = 0
    n_after: int = 0
    remove_conf: Optional[float] = None
    seen_weight: float = 0.0
    best_valid: float = 0.0
    cams: list = field(default_factory=list)
    false_full_frac: Optional[float] = None
    false_full_run_s: Optional[float] = None
    note: str = ""

    def to_json(self) -> dict:
        d = asdict(self)
        for k in ("fill_t", "remove_t", "conf", "remove_conf", "margin", "seen_weight",
                  "best_valid", "false_full_frac", "false_full_run_s"):
            if d[k] is not None:
                d[k] = round(float(d[k]), 3)
        if d["window"] is not None:
            d["window"] = [round(float(v), 3) for v in d["window"]]
        return d


def _longest_run(t: np.ndarray, flag: np.ndarray, max_gap: float) -> float:
    best, start, last = 0.0, None, None
    for ti, f in zip(t, flag):
        if f:
            if start is None or (last is not None and ti - last > max_gap):
                start = ti
            last = ti
            best = max(best, ti - start)
    return best


def solve_slot(key: str, t: np.ndarray, score: np.ndarray, weight: np.ndarray,
               in_auto: bool, in_final: bool, periods: Periods,
               best_valid: float = 1.0, cams: Sequence[str] = ()) -> SlotSolution:
    """One slot: fused ``score`` and ``weight`` per sample at video times ``t``."""
    alliance, rest = key.split("_")
    branch, level = rest[0], rest[1:]
    t = np.asarray(t, float)
    w = np.minimum(np.nan_to_num(np.asarray(weight, float)), WEIGHT_CAP)
    w = np.where(np.isfinite(np.asarray(score, float)), w, 0.0)
    x = w * llr(score)
    p = periods
    auto_win = (p.auto_start, p.auto_end + AUTO_HOLD_S)
    tele_win = (p.auto_end, p.match_end + MATCH_HOLD_S)
    if in_auto and in_final:
        case, win = "auto", auto_win
    elif in_final:
        case, win = "teleop", tele_win
    elif in_auto:
        case, win = "knocked_off", auto_win
    else:
        case, win = "empty", None
    sol = SlotSolution(key, alliance, branch, level, in_auto, in_final, case, win,
                       best_valid=float(best_valid), cams=list(cams))

    if case == "empty":
        ok = w > VALID_W
        sol.seen_weight = float(w.sum())
        if ok.any():
            full = ok & (np.asarray(score, float) >= LLR_CENTER + LLR_CAP * LLR_SCALE)
            sol.false_full_frac = float(full.sum() / ok.sum())
            sol.false_full_run_s = _longest_run(t[ok], full[ok], max_gap=1.0)
        return sol

    lo, hi = win
    around = (t >= lo - SIDE_S) & (t <= hi + SIDE_S)
    sol.seen_weight = float(w[around].sum())
    if case == "knocked_off":
        r = fill_and_remove(t, x, auto_win, tele_win)
        if r is None:
            sol.note = "no samples in window"
            return sol
        sol.fill_t, sol.remove_t = r["t_fill"], r["t_remove"]
        sol.margin = r["margin_fill"]
        sol.n_before, sol.n_after = side_counts(t, w, r["t_fill"])
        sol.conf = confidence(r["margin_fill"], sol.n_before, sol.n_after)
        nb2, na2 = side_counts(t, w, r["t_remove"])
        sol.remove_conf = confidence(r["margin_remove"], nb2, na2)
    else:
        r = change_point(t, x, lo, hi)
        if r is None:
            sol.note = "no samples in window"
            return sol
        sol.fill_t = r["t"]
        sol.margin = r["margin"]
        sol.n_before, sol.n_after = side_counts(t, w, r["t"])
        sol.conf = confidence(r["margin"], sol.n_before, sol.n_after)

    if sol.fill_t is not None and (sol.fill_t - lo < PIN_S or hi - sol.fill_t < PIN_S):
        # The reads disagree with TBA's timing (already full when the window
        # opens, or never full before it closes): keep the time, flag it.
        sol.note = "pinned to window " + ("start" if sol.fill_t - lo < PIN_S else "end")
        if sol.conf is not None:
            sol.conf = min(sol.conf, HIGH_CONF - 0.01)
    if sol.seen_weight < SEEN_MIN_WEIGHT or best_valid <= 0:
        # Nobody really saw this slot: no time, not a confident fake one.
        sol.note = "unseen"
        sol.fill_t = None
        sol.remove_t = None
        sol.conf = None
    elif best_valid < OBLIQUE_VALID and sol.conf is not None:
        sol.conf = min(sol.conf, HIGH_CONF - 0.01)
        sol.note = (sol.note + "; " if sol.note else "") + "oblique view only"
    sol.conf_level = conf_level(sol.conf)
    return sol


def solve_match(t: np.ndarray, fused: np.ndarray, weight: np.ndarray, slot_keys: Sequence[str],
                gt: Mapping, periods: Periods, best_valid: Optional[Sequence[float]] = None,
                cams: Optional[Sequence[Sequence[str]]] = None) -> list:
    """Every slot. ``gt`` = reef_gt.match_gt(...) ({"red"/"blue": AllianceReefGT})
    or the JSON form ({"red": {"auto": {"branches": {lv: "ABC"}}, "final": ...}})."""
    out = []
    for n, key in enumerate(slot_keys):
        alliance, rest = key.split("_")
        branch, level = rest[0], rest[1:]
        in_auto = _in(gt, alliance, "auto", level, branch)
        in_final = _in(gt, alliance, "final", level, branch)
        out.append(solve_slot(key, t, fused[:, n], weight[:, n], in_auto, in_final, periods,
                              best_valid=(best_valid[n] if best_valid is not None else 1.0),
                              cams=(cams[n] if cams is not None else ())))
    return out


def _in(gt, alliance, snap, level, branch) -> bool:
    a = gt[alliance]
    if isinstance(a, Mapping):
        return branch in a[snap]["branches"].get(level, "")
    return branch in getattr(a, snap).branches.get(level, ())


# ---------------------------------------------------------------- robots


class RobotTracks:
    """Robot field positions over time, from a stored replay or hand GT.

    rows: (frame, track_id, alliance, team or None, x, y[, state[, confirmed]]);
    state is the tracker's "visible" / "coasting" (None when the source has
    none); confirmed is the tracker's own "this team label is confirmed"."""

    def __init__(self, rows: Iterable, fps: float = 30000 / 1001, max_gap_s: float = 0.7):
        self.fps = fps
        self.max_gap = max_gap_s * fps
        by = {}
        for row in rows:
            f, tid, al, team, x, y = row[:6]
            st = row[6] if len(row) > 6 else None
            cf = row[7] if len(row) > 7 else None
            by.setdefault(tid, []).append((float(f), al, team, float(x), float(y), st, cf))
        self.tracks = {}
        for tid, r in by.items():
            r.sort(key=lambda v: v[0])
            self.tracks[tid] = {
                "f": np.array([v[0] for v in r]),
                "alliance": r[0][1],
                "team": [v[2] for v in r],
                "xy": np.array([[v[3], v[4]] for v in r]),
                "state": [v[5] for v in r],
                "confirmed": [v[6] for v in r],
            }

    @classmethod
    def from_replay(cls, meta: Mapping, **kw) -> "RobotTracks":
        rows = []
        for fr in meta.get("frames") or ():
            for r in fr.get("robots") or ():
                p = r.get("field_pos")
                if not p or p[0] is None:
                    continue
                rows.append((fr["frame_num"], r.get("slot"), r.get("alliance"),
                             (str(r["team_number"]) if r.get("team_number") else None),
                             p[0], p[1], r.get("state"), r.get("confirmed")))
        return cls(rows, **kw)

    @classmethod
    def from_gt(cls, docs: Iterable[Mapping], **kw) -> "RobotTracks":
        """data/eval/ground_truth/<match>/<team>.json documents."""
        rows = []
        for d in docs:
            team = str(d["team"])
            for k in d.get("keyframes") or ():
                xy = k.get("field_xy")
                if xy is None or k.get("state") not in ("visible", "estimated"):
                    continue
                rows.append((k["frame"], team, d.get("alliance"), team, xy[0], xy[1], k.get("state")))
        return cls(rows, **kw)

    def at(self, frame: float) -> list:
        """[(track_id, alliance, team, (x, y))] interpolated at ``frame``."""
        out = []
        for tid, tr in self.tracks.items():
            f = tr["f"]
            j = int(np.searchsorted(f, frame))
            if j < len(f) and f[j] == frame:
                out.append((tid, tr["alliance"], tr["team"][j], tuple(tr["xy"][j])))
                continue
            if 0 < j < len(f) and f[j] - f[j - 1] <= self.max_gap:
                a = (frame - f[j - 1]) / (f[j] - f[j - 1])
                xy = tr["xy"][j - 1] * (1 - a) + tr["xy"][j] * a
                team = tr["team"][j - 1] if a < 0.5 else tr["team"][j]
                out.append((tid, tr["alliance"], team, (float(xy[0]), float(xy[1]))))
            elif len(f):
                k = min(max(j, 0), len(f) - 1)
                if j > 0 and abs(f[j - 1] - frame) < abs(f[k] - frame):
                    k = j - 1
                if abs(f[k] - frame) <= self.max_gap / 2:
                    out.append((tid, tr["alliance"], tr["team"][k], tuple(tr["xy"][k])))
        return out

    def window(self, f0: float, f1: float) -> dict:
        """track_id -> (frames, xy, teams) with f0 <= frame <= f1."""
        out = {}
        for tid, tr in self.tracks.items():
            sel = (tr["f"] >= f0) & (tr["f"] <= f1)
            if sel.any():
                idx = np.nonzero(sel)[0]
                out[tid] = (tr["f"][idx], tr["xy"][idx], [tr["team"][i] for i in idx],
                            tr["alliance"])
        return out


# ---------------------------------------------------------------- attribution


ATTR_BEFORE_S = 1.5
ATTR_AFTER_S = 0.5
ATTR_MAX_DIST_M = 1.6
ATTR_MIN_FRONT_M = 0.15


def face_affinity(xy, face_center, face_normal) -> float:
    """How well a robot at ``xy`` fits "scoring on this face": 0 beyond
    ATTR_MAX_DIST_M of the face centre or behind the face; otherwise mostly
    how squarely it sits in front of the face, then how close it is."""
    rel = np.asarray(xy, float)[:2] - np.asarray(face_center, float)[:2]
    n = np.asarray(face_normal, float)[:2]
    dist = float(np.linalg.norm(rel))
    d_n = float(rel @ n)
    if dist > ATTR_MAX_DIST_M or d_n < ATTR_MIN_FRONT_M:
        return 0.0
    cos_a = d_n / max(dist, 1e-6)
    square = float(np.clip((cos_a - 0.5) / 0.5, 0.0, 1.0))   # 1 head-on, 0 at 60 deg
    near = float(np.exp(-((dist - 0.6) / 0.7) ** 2))          # bumpers-to-face ~0.6 m
    return (0.25 + 0.75 * square) * (0.4 + 0.6 * near)


def attribute(fill_t: float, alliance: str, face_center, face_normal, tracks: RobotTracks,
              before_s: float = ATTR_BEFORE_S, after_s: float = ATTR_AFTER_S,
              lineup: Optional[Iterable[str]] = None) -> dict:
    """Scorer of a CORAL placed at video time ``fill_t`` on a face of
    ``alliance``'s REEF. Returns {"team", "track", "conf", "score",
    "runner_up", "runner_up_score", "candidates"}; team None when nobody
    of that alliance was near the face. With ``lineup`` (the alliance's TBA
    teams), track labels outside it are ignored when naming the track."""
    lineup = None if lineup is None else {str(t) for t in lineup}
    fps = tracks.fps
    win = tracks.window((fill_t - before_s) * fps, (fill_t + after_s) * fps)
    cands = []
    for tid, (f, xy, teams, al) in win.items():
        if al != alliance:
            continue
        s = np.array([face_affinity(p, face_center, face_normal) for p in xy])
        if not len(s):
            continue
        # Robust peak: mean of the best third of the window.
        k = max(1, len(s) // 3)
        score = float(np.sort(s)[-k:].mean())
        named = [tm for tm in teams if tm and (lineup is None or tm in lineup)]
        team = max(set(named), key=named.count) if named else None
        cands.append({"track": tid, "team": team, "score": round(score, 3),
                      "min_dist_m": round(float(np.min(np.linalg.norm(
                          xy - np.asarray(face_center)[:2], axis=1))), 2)})
    cands.sort(key=lambda c: -c["score"])
    best = cands[0] if cands and cands[0]["score"] > 0 else None
    second = cands[1] if len(cands) > 1 and cands[1]["score"] > 0 else None
    if best is None:
        return {"team": None, "track": None, "conf": 0.0, "score": 0.0,
                "runner_up": None, "runner_up_score": 0.0, "candidates": cands}
    s1, s2 = best["score"], (second["score"] if second else 0.0)
    conf = (s1 - s2) / max(s1, 1e-6) * min(1.0, s1 / 0.5)
    return {"team": best["team"], "track": best["track"], "conf": round(float(conf), 3),
            "score": s1, "runner_up": (second["team"] or second["track"]) if second else None,
            "runner_up_score": s2, "candidates": cands}


# ---------------------------------------------------------------- events


SLOT_POINTS_AUTO = {"L2": 4, "L3": 6, "L4": 7}
SLOT_POINTS_TELEOP = {"L2": 3, "L3": 4, "L4": 5}


def points_for(sol: SlotSolution) -> int:
    if sol.case == "auto":
        return SLOT_POINTS_AUTO[sol.level]
    if sol.case == "teleop":
        return SLOT_POINTS_TELEOP[sol.level]
    return 0


def fast_pairs(events: Sequence[Mapping], min_gap_s: float = 3.0) -> list:
    """Consecutive placements by the same team closer than ``min_gap_s``."""
    by = {}
    for e in events:
        if e.get("team") and e.get("t") is not None:
            by.setdefault(e["team"], []).append(e)
    out = []
    for team, es in by.items():
        es = sorted(es, key=lambda e: e["t"])
        for a, b in zip(es, es[1:]):
            if b["t"] - a["t"] < min_gap_s:
                out.append({"team": team, "a": a["slot"], "b": b["slot"],
                            "t_a": a["t"], "t_b": b["t"], "gap_s": round(b["t"] - a["t"], 2)})
    return out


# ---------------------------------------------------------------- independent check

PRESENCE_HALF_S = 1.5
PRESENCE_MAX_DIST_M = 1.5
PRESENCE_MIN_FRONT_M = 0.1


def robot_present(t: float, alliance: str, face_center, face_normal, tracks: RobotTracks,
                  half_s: float = PRESENCE_HALF_S, max_dist: float = PRESENCE_MAX_DIST_M,
                  min_front: float = PRESENCE_MIN_FRONT_M) -> bool:
    """Was a robot of ``alliance`` in front of the face (outer side, within
    ``max_dist`` of its centre) at some moment in [t - half_s, t + half_s]?
    Uses only robot tracks, never the REEF reads: an independent check that a
    fill time is real (a CORAL needs a robot at the face)."""
    c = np.asarray(face_center, float)[:2]
    n = np.asarray(face_normal, float)[:2]
    n = n / max(np.linalg.norm(n), 1e-9)
    win = tracks.window((t - half_s) * tracks.fps, (t + half_s) * tracks.fps)
    for _tid, (_f, xy, _teams, al) in win.items():
        if al != alliance:
            continue
        d = np.asarray(xy, float) - c
        if np.any((np.hypot(d[:, 0], d[:, 1]) <= max_dist) & (d @ n >= min_front)):
            return True
    return False


def presence_rates(events: Sequence[dict], face_of: Mapping[str, object], tracks: RobotTracks,
                   windows: Mapping[str, tuple], n_null: int = 50, seed: int = 0) -> dict:
    """Share of events with an alliance robot in front of the face at the
    fill time, and the same for a null of each event moved to ``n_null``
    uniformly random times inside its own window (``windows[slot]``)."""
    rng = np.random.default_rng(seed)
    hit, null = [], []
    for e in events:
        f = face_of[e["slot"]]
        hit.append(robot_present(e["t"], e["alliance"], f.center, f.normal, tracks))
        lo, hi = windows[e["slot"]]
        null.append(np.mean([robot_present(float(tt), e["alliance"], f.center, f.normal, tracks)
                             for tt in rng.uniform(lo, hi, n_null)]))
    return {"n": len(events), "present": int(np.sum(hit)),
            "rate": None if not hit else round(float(np.mean(hit)), 3),
            "null_rate": None if not null else round(float(np.mean(null)), 3)}
