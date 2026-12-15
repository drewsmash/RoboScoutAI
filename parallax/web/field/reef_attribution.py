"""2025 REEF: WHICH robot placed each CORAL, by following the robots.

The fill time of a slot (reef_timeline.py) is uncertain, the scorer may be
hidden behind the REEF when it scores (its track coasts or drops out) and
track labels swap. Rather than asking "who stands at the face at the fill
time?", this model asks, for every robot of the alliance, how well its whole
path explains a placement on that face some time in a window around the fill
time, and then assigns all of an alliance's fills jointly so that one robot's
placements form a plausible sequence of cycles.

Per event e and team k (``event_evidence``):

* **pose** – best (prior-weighted, trust-weighted) fit of a track sample to
  the face's scoring pose: centre about ``D_POSE`` m out from the face,
  in front of it; times the dwell factor (slow there, scoring takes 0.5-2 s).
* **approach** – the robot came in toward the pose before and left after.
* **bridge** – the robot was not seen (track gap, or coasting only) across
  the window: could it have driven to the face, scored and got back in the
  gap (shortest drivable path around the REEF at ``V_MAX``), and was it
  heading that way when it vanished / leaving when it reappeared? Weighted up
  for faces the main camera cannot see.

``E = max(pose, bridge) + 0.15 * approach``; log-evidence ``BETA * log(E + EPS)``
against an "unknown" option at ``E_UNKNOWN``.

Joint solve per alliance (``solve_alliance``): beam search over time-sorted
events, each to one of the three robots or unknown, adding a pair term for a
robot's consecutive placements: impossible if closer than the drive between
the two faces (or < ``MIN_CYCLE_S``); a soft penalty when the robot was seen
over the interval and never reloaded (no CORAL-station visit, no stop away
from the REEF that could be a floor pickup). The first placement in AUTO is
the preload. Posteriors are the beam's normalised weights marginalised per
event; the best robot's posterior is ``attr_conf``.

Per-team positions come from the identity step (``team_tracks`` ->
reef_identity.resolve): tracklets resolved to teams with posteriors, every
sample's trust multiplied by its tracklet's posterior for the team, so an
unlabelled stretch the identity step places (a robot whose bumpers are
hidden while it scores at the back) still counts, a doubtful one counts
less.

A robot that was never seen near the window still gets a small ``unseen``
evidence (``Params.e_unseen``) when its last / next sightings leave time
to drive to the face and back; an attribution resting on it is at most a
GUESS ("not tracked near the placement"). A fill whose read creeps up
instead of stepping (``read_step`` < ``Params.soft_step``) is not well
timed and gets the wide window. An unknown fill on the pipe next to one a
robot placed inside its window, with that robot near and no rival, becomes
that robot's GUESS noted as a double (a real double or a double read).

Positions are field metres; times are video seconds. Pure NumPy.
"""
from __future__ import annotations

import heapq
import math
from dataclasses import dataclass, field
from typing import Iterable, Mapping, Optional, Sequence

import numpy as np

V_MAX = 4.5                  # m/s, fastest drive
D_POSE = 0.65                # robot centre to face, scoring
SIG_N, SIG_T = 0.40, 0.50    # pose fit along / across the face normal
ROBOT_R = 0.45               # REEF obstacle grown by this for paths
STATION_R = 1.6              # robot centre this close to a CORAL station = reload
AWAY_R = 1.6                 # "away from the REEF": this far beyond its edge
MIN_CYCLE_S = 1.2
V_CYCLE = 3.0                # m/s, typical speed on a reload trip
RELOAD_S = 0.5               # time at a CORAL station
TRUST = {"visible": 1.0, "coasting": 0.35, "estimated": 0.6, "missing": 0.0}
TRUST_UNKNOWN_STATE = 0.8    # replays without a visible/coasting state
FILLED_LABEL_TRUST = 0.8     # team label borrowed from a neighbouring sample
LABEL_VOTE_S = 5.0          # a sample is claimed by the teams labelled on its track within this
LABEL_VOTE_TAU = 2.0        # ... votes decaying with this time constant
TRUSTED = 0.5                # samples at least this trusted count as "seen"

CORAL_STATIONS = {"blue": [(0.851, 0.655), (0.851, 7.396)],
                  "red": [(16.697, 0.655), (16.697, 7.396)]}


@dataclass
class Params:
    beta: float = 2.0
    eps: float = 0.03
    e_unknown: float = 0.08
    guess_min: float = 0.25          # best robot's posterior needed for a GUESS
    attr_min_conf: float = 0.6       # ... and for a confident attribution
    beam: int = 400
    # Placement window, offsets from the fill time (s): (lo, core_lo, core_hi, hi).
    # Fitted on 2025hop qm2-4 (scorer's closest approach to its scoring pose):
    # high-confidence head-on fills q10/q50/q90 = -1.8/+0.1/+1.4 s (the robot
    # lingers after placing); back-face fills -6.2/-1.3/-0.05 s (seen late).
    win_front: tuple = (-2.2, -1.2, 0.6, 1.5)
    win_back: tuple = (-6.5, -3.7, -0.5, 1.0)
    win_low: tuple = (-5.0, -2.5, 0.6, 1.5)
    reload_penalty: float = 1.6
    reload_unseen_penalty: float = 0.6
    impossible: float = 8.0
    # Too close for one robot, but an event's fill time is not high
    # confidence (could be seconds off): a strong soft penalty instead.
    impossible_soft: float = 3.0
    # A fill whose read creeps up (step below this, fused score units) is
    # timed loosely: it gets the low-confidence window.
    soft_step: float = 0.3
    # A robot not tracked at all around the placement that could have driven
    # there (from its last to its next known position): weak evidence, never
    # more than a GUESS.
    e_unseen: float = 0.10
    # Two fills on adjacent pipes by one robot, the second inside the first's
    # placement window: a real double or a double read. When that robot is
    # the only one near, the other fill is its GUESS (noted), not unknown.
    double_near_m: float = 2.2      # robot to the other face's scoring pose
    double_rival_e: float = 0.15
    double_guess_dt: float = 1.2  # two coin-flip guesses this close on adjacent pipes: note them as a double


# ---------------------------------------------------------------- geometry


@dataclass
class Reef:
    """One alliance's REEF: faces, scoring poses and the drive-around obstacle."""
    alliance: str
    center: np.ndarray
    faces: dict                     # letters -> (center xy, normal xy)
    hidden: dict                    # letters -> face turned away from the main camera
    poly: np.ndarray                # (6, 2) obstacle hexagon (grown by ROBOT_R)
    apothem: float

    @classmethod
    def from_faces(cls, faces: Sequence, alliance: str, cam_pos=None) -> "Reef":
        fs = [f for f in faces if f.alliance == alliance]
        c = np.mean([np.asarray(f.center, float)[:2] for f in fs], axis=0)
        ap = float(np.mean([np.linalg.norm(np.asarray(f.center, float)[:2] - c) for f in fs]))
        out, hid = {}, {}
        for f in fs:
            fc, n = np.asarray(f.center, float)[:2], np.asarray(f.normal, float)[:2]
            out[f.letters] = (fc, n / np.linalg.norm(n))
            hid[f.letters] = (cam_pos is not None
                              and float(n @ (np.asarray(cam_pos, float)[:2] - fc)) < 0)
        grown = (ap + ROBOT_R) / math.cos(math.pi / 6)
        angs = sorted(math.atan2(n[1], n[0]) for _, n in out.values())
        verts = np.array([[c[0] + grown * math.cos(a + math.pi / 6), c[1] + grown * math.sin(a + math.pi / 6)]
                          for a in angs])
        return cls(alliance, c, out, hid, verts, ap)

    def face_of_branch(self, branch: str) -> str:
        return next(k for k in self.faces if branch[0] in k)

    def pose(self, letters: str) -> np.ndarray:
        fc, n = self.faces[letters]
        return fc + n * D_POSE

    def pose_fit(self, xy: np.ndarray, letters: str) -> np.ndarray:
        """(N,) in [0, 1]: how well robot centres ``xy`` (N, 2) fit scoring on the face."""
        fc, n = self.faces[letters]
        rel = np.atleast_2d(xy) - fc
        dn = rel @ n
        dt = rel @ np.array([-n[1], n[0]])
        g = np.exp(-0.5 * ((dn - D_POSE) / SIG_N) ** 2 - 0.5 * (dt / SIG_T) ** 2)
        return np.where(dn > 0.05, g, 0.0)

    def push_out(self, p: np.ndarray) -> np.ndarray:
        """A point inside the obstacle moved radially to its edge."""
        d = p - self.center
        r = float(np.linalg.norm(d))
        lim = self.apothem + ROBOT_R
        return p if r >= lim or r < 1e-6 else self.center + d / r * (lim + 1e-3)

    def _blocked(self, a, b) -> bool:
        """Does segment a-b pass through the (slightly shrunk) obstacle?"""
        poly = self.center + (self.poly - self.center) * 0.97
        t0, t1 = 0.0, 1.0
        d = b - a
        n = len(poly)
        for i in range(n):
            p, q = poly[i], poly[(i + 1) % n]
            e = q - p
            nrm = np.array([e[1], -e[0]])                 # outward for CCW vertex order
            if nrm @ (self.center - p) > 0:
                nrm = -nrm
            num = nrm @ (a - p)
            den = nrm @ d
            if abs(den) < 1e-12:
                if num > 0:
                    return False
                continue
            t = -num / den
            if den < 0:
                t0 = max(t0, t)
            else:
                t1 = min(t1, t)
            if t0 > t1:
                return False
        return t1 - t0 > 1e-6

    def path(self, a, b) -> float:
        """Shortest drive from a to b around this REEF (visibility graph)."""
        a = self.push_out(np.asarray(a, float))
        b = self.push_out(np.asarray(b, float))
        if not self._blocked(a, b):
            return float(np.linalg.norm(b - a))
        nodes = [a, b] + list(self.poly)
        dist = {0: 0.0}
        pq = [(0.0, 0)]
        seen = set()
        while pq:
            d0, i = heapq.heappop(pq)
            if i in seen:
                continue
            if i == 1:
                return d0
            seen.add(i)
            for j in range(len(nodes)):
                if j in seen or j == i:
                    continue
                if self._blocked(nodes[i], nodes[j]):
                    continue
                nd = d0 + float(np.linalg.norm(nodes[j] - nodes[i]))
                if nd < dist.get(j, np.inf):
                    dist[j] = nd
                    heapq.heappush(pq, (nd, j))
        return float(np.linalg.norm(b - a)) * 1.6


# ---------------------------------------------------------------- tracks


class TeamTracks:
    """Per-team trajectories from labelled track samples.

    rows: (t seconds, track_id, alliance, team or None, x, y, state). Labels
    outside the alliance lineup count as unlabelled. Track labels are noisy
    (swaps, gaps), so each sample is claimed by every team labelled on the
    same track within ``LABEL_VOTE_S``, in proportion to those labels'
    time-decayed votes (trust x share): a sample in a stable stretch belongs
    to one team; one near a label change is shared, and the joint solve
    decides. When two tracks claim the same team at the same time the more
    trusted claim is kept."""

    def __init__(self, rows: Iterable, lineups: Mapping[str, Sequence[str]]):
        lineup = {al: {str(t) for t in tms} for al, tms in lineups.items()}
        by = {}
        for t, tid, al, team, x, y, state in rows:
            by.setdefault(tid, []).append((float(t), al, (str(team) if team else None), float(x), float(y), state))
        claims = {}
        for tid, r in by.items():
            r.sort(key=lambda v: v[0])
            ts = np.array([v[0] for v in r])
            al = r[0][1]
            labels = [v[2] if (v[2] and v[2] in lineup.get(al, ())) else None for v in r]
            lab_idx = np.array([i for i, lb in enumerate(labels) if lb], int)
            lab_t = ts[lab_idx] if len(lab_idx) else np.zeros(0)
            lab_v = [labels[i] for i in lab_idx]
            for i, v in enumerate(r):
                if not len(lab_t):
                    break
                j0 = int(np.searchsorted(lab_t, v[0] - LABEL_VOTE_S))
                j1 = int(np.searchsorted(lab_t, v[0] + LABEL_VOTE_S, side="right"))
                if j1 <= j0:
                    continue
                w = np.exp(-np.abs(lab_t[j0:j1] - v[0]) / LABEL_VOTE_TAU)
                votes = {}
                for lb, wi in zip(lab_v[j0:j1], w):
                    votes[lb] = votes.get(lb, 0.0) + wi
                tot = sum(votes.values())
                st = v[5]
                tr = TRUST.get(st, TRUST_UNKNOWN_STATE) if st is not None else TRUST_UNKNOWN_STATE
                if labels[i] is None:
                    tr *= FILLED_LABEL_TRUST
                for lb, wv in votes.items():
                    share = wv / tot
                    if share < 0.1:
                        continue
                    key = (lb, round(v[0], 3))
                    c = (v[0], v[3], v[4], tr * share, tid, st, al)
                    if key not in claims or c[3] > claims[key][3]:
                        claims[key] = c
        self.teams = {}
        tmp = {}
        for (team, _), c in claims.items():
            tmp.setdefault(team, []).append(c)
        for team, cs in tmp.items():
            cs.sort(key=lambda c: c[0])
            self.teams[team] = {
                "t": np.array([c[0] for c in cs]), "xy": np.array([[c[1], c[2]] for c in cs]),
                "trust": np.array([c[3] for c in cs]), "track": [c[4] for c in cs],
                "state": [c[5] for c in cs], "alliance": cs[0][6]}

    @classmethod
    def from_identity(cls, ident) -> "TeamTracks":
        """Per-team samples from resolved identity (reef_identity.resolve):
        every tracklet sample counts for each team in proportion to the
        tracklet's posterior for it (trust = state trust x posterior), so a
        doubtful identity lowers the evidence rather than removing it. When
        two tracklets claim a team at the same time the more trusted wins."""
        self = cls.__new__(cls)
        claims = {}
        for t, src, al, team, x, y, st, pk in ident.samples(min_p=0.05):
            tr = (TRUST.get(st, TRUST_UNKNOWN_STATE) if st is not None else TRUST_UNKNOWN_STATE) * pk
            key = (team, round(t, 3))
            if key not in claims or tr > claims[key][3]:
                claims[key] = (t, x, y, tr, src, st, al)
        self.teams = {}
        tmp = {}
        for (team, _), c in claims.items():
            tmp.setdefault(team, []).append(c)
        for team, cs in tmp.items():
            cs.sort(key=lambda c: c[0])
            self.teams[team] = {
                "t": np.array([c[0] for c in cs]), "xy": np.array([[c[1], c[2]] for c in cs]),
                "trust": np.array([c[3] for c in cs]), "track": [c[4] for c in cs],
                "state": [c[5] for c in cs], "alliance": cs[0][6]}
        self.lineups = {al: list(v) for al, v in ident.lineups.items()}
        return self

    @classmethod
    def from_robot_tracks(cls, tracks, lineups) -> "TeamTracks":
        rows = []
        for tid, tr in tracks.tracks.items():
            states = tr.get("state") or [None] * len(tr["f"])
            for f, team, xy, st in zip(tr["f"], tr["team"], tr["xy"], states):
                rows.append((f / tracks.fps, tid, tr["alliance"], team, xy[0], xy[1], st))
        return cls(rows, lineups)

    def get(self, team: str):
        return self.teams.get(str(team))

    def speeds(self, team: str) -> np.ndarray:
        """(N,) speed at each sample from neighbours within 0.6 s (NaN if none)."""
        tr = self.teams[team]
        if "v" in tr:
            return tr["v"]
        t, xy = tr["t"], tr["xy"]
        v = np.full(len(t), np.nan)
        for i in range(len(t)):
            j0 = int(np.searchsorted(t, t[i] - 0.6))
            j1 = int(np.searchsorted(t, t[i] + 0.6, side="right")) - 1
            if j1 > j0 and t[j1] - t[j0] >= 0.15:
                v[i] = float(np.linalg.norm(xy[j1] - xy[j0]) / (t[j1] - t[j0]))
        tr["v"] = v
        return v


def team_tracks(tracks, lineups: Mapping[str, Sequence[str]], identity: bool = True, id_params=None):
    """(TeamTracks, Identity or None) from robot tracks: through the identity
    step (reef_identity) by default, else the tracker's own labels."""
    if not identity:
        return TeamTracks.from_robot_tracks(tracks, lineups), None
    from web.field import reef_identity as ri
    ident = ri.resolve(tracks, lineups, id_params)
    return TeamTracks.from_identity(ident), ident


# ---------------------------------------------------------------- per event


def timed_well(event: Mapping, p: Params) -> bool:
    """High-confidence fill time from a sharp read step."""
    st = event.get("read_step")
    return event.get("conf_level") == "high" and (st is None or st >= p.soft_step)


def window_for(event: Mapping, p: Params) -> tuple:
    """Placement window offsets for an event: tight for confident head-on
    fills, wide and skewed early for back-face / low-confidence / creeping
    ones."""
    if event.get("back"):
        return p.win_back
    return p.win_front if timed_well(event, p) else p.win_low


def prior_weight(dt: np.ndarray, win: tuple) -> np.ndarray:
    lo, clo, chi, hi = win
    w = np.ones_like(dt, float)
    w = np.where(dt < clo, 0.35 + 0.65 * (dt - lo) / max(clo - lo, 1e-6), w)
    w = np.where(dt > chi, 0.35 + 0.65 * (hi - dt) / max(hi - chi, 1e-6), w)
    return np.where((dt < lo) | (dt > hi), 0.0, np.clip(w, 0.0, 1.0))


def _pos_near(tr, t: float, tol: float = 0.7):
    """Nearest trusted sample within tol of t."""
    ok = tr["trust"] >= TRUSTED
    if not ok.any():
        return None
    ts = tr["t"][ok]
    j = int(np.argmin(np.abs(ts - t)))
    return tr["xy"][ok][j] if abs(ts[j] - t) <= tol else None


def event_evidence(event: Mapping, team: str, tt: TeamTracks, reef: Reef, p: Params) -> dict:
    """Evidence that ``team`` placed ``event`` (keys: pose, dwell, approach,
    bridge, E, tau, how)."""
    out = {"pose": 0.0, "dwell": None, "approach": 0.0, "bridge": 0.0, "E": 0.0, "tau": None, "how": "none"}
    tr = tt.get(team)
    if tr is None:
        # Never tracked at all: still a candidate, as weakly as any unseen robot.
        win = window_for(event, p)
        empty = {"t": np.zeros(0), "xy": np.zeros((0, 2)), "trust": np.zeros(0)}
        u, utau = _unseen(empty, float(event["t"]), event["t"] + win[0], event["t"] + win[3],
                          reef.pose(event["face"]), event["face"], reef, p)
        if u > 0:
            out.update(E=round(u, 3), tau=round(utau, 2), how="unseen", unseen=round(u, 3))
        return out
    t = float(event["t"])
    win = window_for(event, p)
    face = event["face"]
    P = reef.pose(face)
    ts = tr["t"]
    lo, hi = t + win[0], t + win[3]
    i0, i1 = int(np.searchsorted(ts, lo - 0.3)), int(np.searchsorted(ts, hi + 0.3, side="right"))
    # Pose + dwell.
    if i1 > i0:
        sl = slice(i0, i1)
        w = prior_weight(ts[sl] - t, win)
        g = reef.pose_fit(tr["xy"][sl], face)
        v = tt.speeds(team)[sl]
        dwell = np.where(np.isfinite(v), np.exp(-np.nan_to_num(v) / 0.8), 0.5)
        val = w * tr["trust"][sl] * g * (0.55 + 0.45 * dwell)
        k = int(np.argmax(val))
        if val[k] > 0:
            out.update(pose=round(float(val[k]), 3), dwell=round(float(dwell[k]), 2), tau=float(ts[sl][k]),
                       how="seen" if tr["trust"][sl][k] >= TRUSTED else "coasting")
    # Approach / leave around the best moment.
    if out["tau"] is not None and out["pose"] > 0.05:
        tau = out["tau"]
        here = np.linalg.norm(tr["xy"][i0:i1][int(np.argmin(np.abs(ts[i0:i1] - tau)))] - P)
        b = _pos_near(tr, tau - 2.5)
        a = _pos_near(tr, tau + 2.0)
        ap = 0.0
        if b is not None:
            ap += 0.5 * float(np.clip((np.linalg.norm(b - P) - here) / 1.5, 0, 1))
        if a is not None:
            ap += 0.5 * float(np.clip((np.linalg.norm(a - P) - here) / 1.5, 0, 1))
        out["approach"] = round(ap, 2)
    # Bridge across unseen stretches.
    trusted = np.nonzero(tr["trust"] >= TRUSTED)[0]
    best_b, best_tau = 0.0, None
    if len(trusted) >= 2:
        tt_ = ts[trusted]
        j0 = max(0, int(np.searchsorted(tt_, lo - 10)) - 1)
        j1 = min(len(trusted) - 1, int(np.searchsorted(tt_, hi + 10)))
        for j in range(j0, j1):
            a_i, b_i = trusted[j], trusted[j + 1]
            t_in, t_out = ts[a_i], ts[b_i]
            if t_out - t_in < 0.6 or t_out < lo or t_in > hi:
                continue
            grid = np.linspace(max(lo, t_in), min(hi, t_out), 9)
            overlap = float(prior_weight(grid - t, win).mean()) * (min(hi, t_out) - max(lo, t_in)) / max(hi - lo, 1e-6)
            p_in, p_out = tr["xy"][a_i], tr["xy"][b_i]
            d_in, d_out = reef.path(p_in, P), reef.path(P, p_out)
            avail = t_out - t_in
            req = (d_in + d_out) / V_MAX + 0.5
            feas = 1.0 / (1.0 + math.exp(-(avail - req) / 0.4))
            excess = max(0.0, d_in + d_out - reef.path(p_in, p_out))
            h_in = _heading(tr, a_i, P - p_in, before=True)
            h_out = _heading(tr, b_i, p_out - P, before=False)
            head = 0.4 + 0.6 * (h_in + h_out) / 2
            long_pen = math.exp(-max(0.0, avail - 8.0) / 10.0)
            hide = 1.0 if reef.hidden.get(face) else 0.75
            val = 0.65 * feas * math.exp(-excess / 2.5) * head * min(1.0, 2.5 * overlap) * long_pen * hide
            if val > best_b:
                best_b = val
                best_tau = float(np.clip(t_in + avail * d_in / max(d_in + d_out, 1e-6), lo, hi))
    out["bridge"] = round(best_b, 3)
    e = max(out["pose"], out["bridge"])
    if e > 0.05:
        e += 0.15 * out["approach"]
    out["E"] = round(float(min(1.0, e)), 3)
    if out["bridge"] > out["pose"]:
        out["tau"], out["how"] = best_tau, "bridged"
    if out["E"] < p.e_unseen and not ((ts >= lo) & (ts <= hi) & (tr["trust"] >= TRUSTED)).any():
        u, utau = _unseen(tr, t, lo, hi, P, face, reef, p)
        if u > out["E"]:
            out.update(E=round(u, 3), tau=utau, how="unseen", unseen=round(u, 3))
    if out["tau"] is not None:
        out["tau"] = round(out["tau"], 2)
    return out


def _unseen(tr, t: float, lo: float, hi: float, P: np.ndarray, face: str, reef: Reef,
            p: Params) -> tuple:
    """(value, tau): a robot with no trusted sample in the window that could
    have driven from its last known position to the face, placed and reached
    its next known position (either may be missing: match start / end)."""
    ts = tr["t"]
    ok = tr["trust"] >= TRUSTED
    before = np.nonzero(ok & (ts < lo))[0]
    after = np.nonzero(ok & (ts > hi))[0]
    a = before[-1] if len(before) else None
    b = after[0] if len(after) else None
    earliest, latest = lo, hi
    if a is not None:
        earliest = max(earliest, ts[a] + reef.path(tr["xy"][a], P) / V_MAX + 0.25)
    if b is not None:
        latest = min(latest, ts[b] - reef.path(P, tr["xy"][b]) / V_MAX - 0.25)
    if earliest > latest:
        return 0.0, None
    # Long absences say less (the robot could be anywhere), and so does a
    # detour: seen far away both before and after.
    span = (ts[b] if b is not None else hi + 10) - (ts[a] if a is not None else lo - 10)
    detour = 0.0
    if a is not None and b is not None:
        detour = max(0.0, reef.path(tr["xy"][a], P) + reef.path(P, tr["xy"][b]) - reef.path(tr["xy"][a], tr["xy"][b]))
    val = (p.e_unseen * (1.0 if reef.hidden.get(face) else 0.6) * math.exp(-max(0.0, span - 15.0) / 30.0)
           * math.exp(-max(0.0, detour - 3.0) / 6.0))
    return float(val), float(0.5 * (earliest + latest))


def _heading(tr, i: int, want: np.ndarray, before: bool) -> float:
    """0..1: was the robot moving along ``want`` at sample i (into a gap if
    ``before``, out of one if not)? 0.5 when slow or unknown."""
    ts, xy = tr["t"], tr["xy"]
    j = int(np.searchsorted(ts, ts[i] - 0.6)) if before else int(np.searchsorted(ts, ts[i] + 0.6, side="right")) - 1
    if j == i or not (0 <= j < len(ts)):
        return 0.5
    d = (xy[i] - xy[j]) if before else (xy[j] - xy[i])
    dt = abs(ts[i] - ts[j])
    if dt < 0.1 or np.linalg.norm(d) / dt < 0.3 or np.linalg.norm(want) < 1e-6:
        return 0.5
    c = float(d @ want / (np.linalg.norm(d) * np.linalg.norm(want)))
    return 0.5 + 0.5 * c


# ---------------------------------------------------------------- pairs


def pair_penalty(team: str, ei: Mapping, taui: float, ej: Mapping, tauj: float, tt: TeamTracks,
                 reef: Reef, p: Params) -> tuple:
    """(log penalty <= 0, reason) for ``team`` placing ei then ej."""
    dt = tauj - taui
    sure = timed_well(ei, p) and timed_well(ej, p)
    hard = p.impossible if sure else p.impossible_soft
    if dt < MIN_CYCLE_S:
        return -hard, f"{dt:.1f} s apart"
    travel = reef.path(reef.pose(ei["face"]), reef.pose(ej["face"])) if ei["face"] != ej["face"] else 0.0
    if travel / V_MAX + 0.5 > dt:
        return -hard, f"{travel:.1f} m in {dt:.1f} s"
    tr = tt.get(team)
    if tr is None:
        return _unseen_reload(ei, ej, dt, reef, p, "unseen")
    a, b = taui + 0.5, tauj - 0.5
    sel = (tr["t"] > a) & (tr["t"] < b) & (tr["trust"] >= TRUSTED)
    xy = tr["xy"][sel]
    if len(xy):
        st = np.asarray(CORAL_STATIONS[reef.alliance])
        if (np.min(np.linalg.norm(xy[:, None, :] - st[None], axis=2)) <= STATION_R):
            return 0.0, "station"
        v = tt.speeds(team)[sel]
        far = np.linalg.norm(xy - reef.center, axis=1) > reef.apothem + AWAY_R
        slow = np.nan_to_num(v, nan=9) < 0.4
        ts = tr["t"][sel]
        run, start = 0.0, None
        for k in range(len(ts)):
            if far[k] and slow[k]:
                start = ts[k] if start is None else start
                run = max(run, ts[k] - start)
            else:
                start = None
        if run >= 0.4:
            return 0.0, "stop away"
    cover = _coverage(tr["t"][sel], a, b)
    if cover < 0.5:
        return _unseen_reload(ei, ej, dt, reef, p, f"unseen {1 - cover:.0%}")
    pen = p.reload_penalty * (1.0 if dt < 10 else 0.6)
    return -pen, "no reload seen"


def _unseen_reload(ei: Mapping, ej: Mapping, dt: float, reef: Reef, p: Params, why: str) -> tuple:
    """Robot not seen between two placements: it may have reloaded, unless
    the time is too short for a CORAL-station round trip at a typical cycle
    speed, which leaves only a floor pickup (penalised like a seen robot
    that never reloaded)."""
    pi, pj = reef.pose(ei["face"]), reef.pose(ej["face"])
    trip = min(max(0.0, reef.path(pi, s) - STATION_R) + max(0.0, reef.path(s, pj) - STATION_R)
               for s in np.asarray(CORAL_STATIONS[reef.alliance], float))
    if dt < trip / V_CYCLE + RELOAD_S:
        return -p.reload_penalty, f"{why}; {dt:.1f} s is too short for a station"
    return -p.reload_unseen_penalty, why


def _coverage(ts: np.ndarray, a: float, b: float, tol: float = 0.5) -> float:
    if b <= a:
        return 1.0
    grid = np.arange(a, b, 0.25)
    if not len(grid):
        return 1.0
    if not len(ts):
        return 0.0
    j = np.searchsorted(ts, grid)
    d = np.minimum(np.abs(ts[np.clip(j, 0, len(ts) - 1)] - grid), np.abs(ts[np.clip(j - 1, 0, len(ts) - 1)] - grid))
    return float(np.mean(d <= tol))


# ---------------------------------------------------------------- joint solve


def solve_alliance(events: Sequence[Mapping], teams: Sequence[str], tt: TeamTracks, reef: Reef,
                   p: Params = Params(), auto_end: Optional[float] = None) -> list:
    """Joint scorer assignment for one alliance's placements.

    ``events``: dicts with t, face (letters), conf_level, back, and optional
    period ("auto"/"teleop"). Returns one dict per event (same order) with
    posterior, team, attr_conf, runner_up, status, tau, evidence, cycle."""
    teams = [str(t) for t in teams]
    order = sorted(range(len(events)), key=lambda i: events[i]["t"])
    ev = [events[i] for i in order]
    evid = [{k: event_evidence(e, k, tt, reef, p) for k in teams} for e in ev]
    taus = [{k: (evid[n][k]["tau"] if evid[n][k]["tau"] is not None
                 else ev[n]["t"] + 0.5 * (window_for(ev[n], p)[1] + window_for(ev[n], p)[2]))
             for k in teams} for n in range(len(ev))]
    ll = [{k: p.beta * math.log(evid[n][k]["E"] + p.eps) for k in teams} for n in range(len(ev))]
    ll_unk = p.beta * math.log(p.e_unknown)
    memo = {}

    def pen(k, i, j):
        key = (k, i, j)
        if key not in memo:
            memo[key] = pair_penalty(k, ev[i], taus[i][k], ev[j], taus[j][k], tt, reef, p)
        return memo[key]

    K = len(teams)
    beam = [(0.0, (-1,) * K, ())]
    for n in range(len(ev)):
        cand = []
        for score, last, asg in beam:
            cand.append((score + ll_unk, last, asg + (-1,)))
            for ki, k in enumerate(teams):
                s = score + ll[n][k]
                if last[ki] >= 0:
                    s += pen(k, last[ki], n)[0]
                nl = last[:ki] + (n,) + last[ki + 1:]
                cand.append((s, nl, asg + (ki,)))
        cand.sort(key=lambda c: -c[0])
        beam = cand[:p.beam]
    scores = np.array([b[0] for b in beam])
    w = np.exp(scores - scores.max())
    w /= w.sum()
    best = beam[0]
    res_sorted = []
    for n in range(len(ev)):
        post = np.zeros(K + 1)
        for wi, (_, _, asg) in zip(w, beam):
            post[asg[n] if asg[n] >= 0 else K] += wi
        names = teams + ["unknown"]
        posterior = {names[i]: round(float(post[i]), 3) for i in range(K + 1)}
        rank = sorted(range(K), key=lambda i: -post[i])
        b1, b2 = rank[0], rank[1] if K > 1 else None
        conf = float(post[b1])
        note = None
        if conf >= p.attr_min_conf:
            status = "confident"
        elif conf >= p.guess_min and evid[n][teams[b1]]["E"] > 0.05 and (
                post[b1] >= post[K] or all(evid[n][k]["E"] < 0.02 for k in teams if k != teams[b1])):
            status = "guess"             # ... or the only robot that could have
        else:
            status = "unknown"
        if status == "confident" and evid[n][teams[b1]]["how"] == "unseen":
            status, note = "guess", "not tracked near the placement; could have driven there"
        # Cycle term of the MAP assignment for the MAP robot of this event.
        cyc = None
        ki = best[2][n]
        if ki >= 0:
            prev = [m for m in range(n) if best[2][m] == ki]
            if prev:
                pv, why = pen(teams[ki], prev[-1], n)
                cyc = {"prev_t": ev[prev[-1]]["t"], "penalty": round(pv, 2), "why": why}
            else:
                cyc = {"prev_t": None, "penalty": 0.0, "why": "first"}
        res_sorted.append({
            "posterior": posterior, "team": teams[b1] if status != "unknown" else None,
            "best_guess": teams[b1], "attr_conf": round(conf, 3),
            "runner_up": teams[b2] if b2 is not None else None,
            "runner_up_conf": round(float(post[b2]), 3) if b2 is not None else None,
            "status": status, "tau": taus[n][teams[b1]], "map_team": teams[ki] if ki >= 0 else None,
            "evidence": evid[n], "cycle": cyc, "note": note,
            "cap": "guess" if status == "guess" and note else None})
    _doubles(ev, res_sorted, teams, tt, reef, p)
    out = [None] * len(events)
    for pos, i in enumerate(order):
        out[i] = res_sorted[pos]
    return out


LETTER_RING = "ABCDEFGHIJKL"


def _adjacent(b1: Optional[str], b2: Optional[str]) -> bool:
    if not b1 or not b2 or len(b1) != 1 or len(b2) != 1:
        return False
    d = abs(LETTER_RING.index(b1) - LETTER_RING.index(b2))
    return min(d, 12 - d) <= 1


def _doubles(ev: list, res: list, teams: list, tt: TeamTracks, reef: Reef, p: Params) -> None:
    """An unknown fill on a pipe next to one that robot r placed, inside this
    fill's placement window, with r near and no rival near: r's GUESS.
    Two such fills that the one-robot-one-coral physics left as coin-flip
    guesses for the same robot keep their guesses and get the same note."""
    for n, e in enumerate(ev):
        st = res[n]["status"]
        if st == "confident" or (st == "guess" and res[n].get("note")) or e.get("level") == "L1":
            continue
        win = window_for(e, p)
        lo, hi = e["t"] + win[0], e["t"] + win[3]
        best = None
        for m, f in enumerate(ev):
            r = res[m]
            if m == n or r["status"] == "unknown" or not _adjacent(e.get("branch"), f.get("branch")):
                continue
            k = r["best_guess"]
            if st == "guess" and (k != res[n]["best_guess"] or abs(f["t"] - e["t"]) > p.double_guess_dt):
                continue
            tau = r["tau"] if r["tau"] is not None else f["t"]
            if not (lo - 0.5 <= tau <= hi + 0.5):
                continue
            tr = tt.get(k)
            pos = _pos_near(tr, tau, tol=1.0) if tr is not None else None
            if pos is None or np.linalg.norm(pos - reef.pose(e["face"])) > p.double_near_m:
                continue
            if st == "unknown" and any(res[n]["evidence"][j]["E"] >= p.double_rival_e for j in teams if j != k):
                continue
            if best is None or r["attr_conf"] > best[1]["attr_conf"]:
                best = (m, r, tau)
        if best is None:
            continue
        m, r, tau = best
        k = r["best_guess"]
        note = (f"double with {f_slot(ev[m])} ({abs(ev[m]['t'] - e['t']):.1f} s apart, adjacent pipe): "
                "a real double or a double read")
        if st == "guess":
            res[n].update(cap="guess", note=note)
            continue
        res[n].update(
            best_guess=k, team=k, status="guess", tau=round(float(tau), 2), cap="guess",
            attr_conf=round(min(p.attr_min_conf - 0.01, max(res[n]["posterior"].get(k, 0.0), 0.5 * r["attr_conf"])), 3),
            note=note)


def f_slot(e: Mapping) -> str:
    return e.get("slot") or f"{e.get('branch')}{e.get('level')}@{e['t']:.1f}"


def track_at(tt: TeamTracks, team: str, t: float, tol: float = 1.0) -> Optional[str]:
    """The track id carrying ``team`` nearest t (for looking up its box)."""
    tr = tt.get(team)
    if tr is None or not len(tr["t"]):
        return None
    j = int(np.argmin(np.abs(tr["t"] - t)))
    return tr["track"][j] if abs(tr["t"][j] - t) <= tol else None
