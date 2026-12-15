"""Robot identity for 2025 REEF scorer attribution: which team is each piece
of track?

The tracker's slot ids (R1/R2/R3) and its team labels both slip: a slot can
jump to another robot (a position step no robot can drive), a robot can be
re-acquired under a new slot with no label, two slots can sit on one robot,
labels drop out, swap at close passes, or read a team from the other
alliance. Attribution needs per-team positions, so identity is resolved
first, per alliance, over the whole match:

1. **Tracklets.** Each source track is cut where a step is faster than
   ``V_MAX`` plus noise, where its label switches from one team to another,
   where samples are more than ``GAP_BREAK_S`` apart,
   at ambiguous crossings (two same-alliance tracks closer than ``CROSS_R``
   for a moment: cut both at the closest approach) and around long
   co-located stretches (duplicate tracks: cut out the shared stretch).
2. **Label evidence** per tracklet: its team labels as runs; a run's vote
   grows with its duration (square root, capped) and is 2.5x larger when the
   tracker marked it confirmed, so a lone or short-lived label weighs
   little and a long stable one dominates (on qm2's hand GT the tracker's
   labels are right ~99% of the time when present). Votes for team k count
   for k and against the other two; labels of the other alliance's teams
   count toward "none" (not a robot of this alliance, or a wrong read).
3. **Joint assignment.** Each tracklet is one of the alliance's three teams
   or "none" (duplicate / false track). A team holds at most one tracklet
   at a time; consecutive tracklets of a team are linked by a motion term
   (where the robot was last SEEN in its previous tracklet vs first seen in
   this one, for the gap between; coasting predictions are not sightings;
   impossible if farther than ``V_MAX`` allows plus slack, merely unlikely
   below that). "none" costs ``none_cost`` (less for a duplicate). Link and
   none terms scale with the tracklet's duration up to 1 s, so a slot
   flickering through 0.1 s pieces cannot outvote one long tracklet. Exact
   forward-backward over the lattice of states "last tracklet of each
   team", pruned to the ``beam`` best states per step, gives each
   tracklet's posterior over teams + none. Elimination falls out of it:
   an unlabelled tracklet concurrent with confidently-placed tracklets of
   two teams is the third (as sure as those two are); a label propagates
   along its tracklet and across links both ways.

Positions are field metres, times video seconds. Pure NumPy.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Mapping, Optional, Sequence

import numpy as np

V_MAX = 4.5
JUMP_NOISE_M = 0.7          # position noise allowed on one step
GAP_BREAK_S = 1.2           # samples this far apart start a new tracklet
CROSS_R = 0.8               # same-alliance tracks closer than this: ambiguous
DUP_MIN_S = 1.5             # ... for at least this long: duplicate (cut out)
OVERLAP_TOL_S = 0.25        # one team's consecutive tracklets may overlap this much
HANDOVER_MAX_S = 1.0        # ... or up to this much when co-located (slot hand-over)
HANDOVER_R = 1.2
FIELD_AREA = 17.55 * 8.05
LABEL_CAP = 8.0             # a label run's vote: sqrt(duration / 0.3 s), capped
NONE = "none"


@dataclass
class IdParams:
    a_for: float = 1.6           # log-lik per unit vote for the labelled team
    a_against: float = 0.6       # ... per unit vote for another lineup team
    wrong_alliance: float = 0.8  # ... per unit vote of an other-alliance label, toward none
    none_cost: float = 3.0
    dup_bonus: float = 2.5       # none is this much cheaper for a duplicate tracklet
    sigma0: float = 0.45         # link: position spread at zero gap (m)
    v_typ: float = 1.5           # ... growing this fast with the gap (m/s)
    link_slack_m: float = 4.0    # impossible beyond V_MAX * gap + this; footpoint
                                 # estimates jump 2-3 m within one robot's track
    jump_floor: float = 0.03     # ... and below it a jump is unlikely, not impossible
    beam: int = 600


@dataclass
class Tracklet:
    id: int
    src: str
    alliance: str
    t: np.ndarray
    xy: np.ndarray
    state: list
    labels: list
    confirmed: np.ndarray
    votes: dict = field(default_factory=dict)
    wrong: float = 0.0
    dup_frac: float = 0.0
    wrong_labels: dict = field(default_factory=dict)

    @property
    def t0(self) -> float:
        return float(self.t[0])

    @property
    def t1(self) -> float:
        return float(self.t[-1])

    @property
    def duration(self) -> float:
        return float(self.t[-1] - self.t[0])

    def _seen(self) -> np.ndarray:
        return np.flatnonzero([s != "coasting" for s in self.state])

    def head(self) -> tuple:
        """(t, xy) where the robot was first SEEN in this tracklet (coasting
        positions are the tracker's extrapolation, not a sighting); an
        all-coasting tracklet: its first sample (nearest the last sighting)."""
        seen = self._seen()
        i = int(seen[0]) if len(seen) else 0
        return float(self.t[i]), self.xy[i]

    def tail(self) -> tuple:
        """(t, xy) where the robot was last SEEN in this tracklet."""
        seen = self._seen()
        i = int(seen[-1]) if len(seen) else 0
        return float(self.t[i]), self.xy[i]


# ---------------------------------------------------------------- tracklets


def _samples(tracks) -> dict:
    """{src: (t, xy, state, labels, confirmed, alliance)} from a RobotTracks."""
    out = {}
    for tid, tr in tracks.tracks.items():
        t = np.asarray(tr["f"], float) / tracks.fps
        n = len(t)
        st = tr.get("state") or [None] * n
        cf = tr.get("confirmed") or [None] * n
        out[str(tid)] = (t, np.asarray(tr["xy"], float), list(st), list(tr["team"]),
                         np.array([bool(c) for c in cf]), tr["alliance"])
    return out


def _cuts_speed(t: np.ndarray, xy: np.ndarray) -> set:
    cuts = set()
    for i in range(1, len(t)):
        dt = t[i] - t[i - 1]
        if dt > GAP_BREAK_S or np.linalg.norm(xy[i] - xy[i - 1]) > V_MAX * dt + JUMP_NOISE_M:
            cuts.add(float(t[i]))
    return cuts


def _cuts_label(t: np.ndarray, labels: list) -> set:
    """Where the label switches from one team to another (a slot that slid
    onto another robot keeps moving smoothly; its label is the tell)."""
    cuts, last = set(), None
    for i, lb in enumerate(labels):
        lb = str(lb) if lb else None
        if lb is None:
            continue
        if last is not None and lb != last[0]:
            # Cut at the first sample after the last old label.
            cuts.add(float(t[last[1] + 1]))
        last = (lb, i)
    return cuts


def _cuts_close(src: dict) -> dict:
    """Cut times per source track from same-alliance close passes."""
    cuts = {k: set() for k in src}
    keys = sorted(src)
    for a_i, a in enumerate(keys):
        ta, xa, al_a = src[a][0], src[a][1], src[a][5]
        for b in keys[a_i + 1:]:
            tb, xb, al_b = src[b][0], src[b][1], src[b][5]
            if al_a != al_b or ta[-1] < tb[0] or tb[-1] < ta[0]:
                continue
            j = np.clip(np.searchsorted(tb, ta), 0, len(tb) - 1)
            j2 = np.clip(j - 1, 0, len(tb) - 1)
            jj = np.where(np.abs(tb[j2] - ta) < np.abs(tb[j] - ta), j2, j)
            same_t = np.abs(tb[jj] - ta) <= 0.11
            if not same_t.any():
                continue
            d = np.where(same_t, np.linalg.norm(xa - xb[jj], axis=1), np.inf)
            close = d < CROSS_R
            k = 0
            while k < len(ta):
                if not close[k]:
                    k += 1
                    continue
                k1 = k
                while k1 + 1 < len(ta) and close[k1 + 1]:
                    k1 += 1
                if ta[k1] - ta[k] >= DUP_MIN_S:
                    for c in (ta[k], ta[min(k1 + 1, len(ta) - 1)]):
                        cuts[a].add(float(c))
                        tb_c = tb[int(np.argmin(np.abs(tb - c)))]
                        cuts[b].add(float(tb_c))
                else:
                    m = k + int(np.argmin(d[k:k1 + 1]))
                    cuts[a].add(float(ta[m]))
                    cuts[b].add(float(tb[jj[m]]))
                k = k1 + 1
    return cuts


def _label_votes(tk: Tracklet, lineup: set, other: set) -> None:
    """Votes per team from label runs: sqrt(duration / 0.3 s) capped at
    LABEL_CAP, x2.5 when the tracker marked the run confirmed."""
    runs, cur = [], None
    for i, lb in enumerate(tk.labels):
        lb = str(lb) if lb else None
        if cur is not None and lb == cur[0]:
            cur[2] = i
        else:
            if cur is not None:
                runs.append(cur)
            cur = [lb, i, i]
    if cur is not None:
        runs.append(cur)
    dt_s = float(np.median(np.diff(tk.t))) if len(tk.t) > 1 else 0.2
    for lb, i0, i1 in runs:
        if lb is None:
            continue
        dur = float(tk.t[i1] - tk.t[i0]) + dt_s
        cf = float(tk.confirmed[i0:i1 + 1].mean()) if len(tk.confirmed) else 0.0
        w = (0.4 + 0.6 * cf) * min(LABEL_CAP, math.sqrt(dur / 0.3))
        if lb in lineup:
            tk.votes[lb] = tk.votes.get(lb, 0.0) + w
        elif lb in other:
            tk.wrong += w
            tk.wrong_labels[lb] = tk.wrong_labels.get(lb, 0.0) + w


def build_tracklets(tracks, lineups: Mapping[str, Sequence[str]]) -> list:
    src = _samples(tracks)
    close = _cuts_close(src)
    lineup = {al: {str(t) for t in tms} for al, tms in lineups.items()}
    out = []
    for key in sorted(src):
        t, xy, st, lab, cf, al = src[key]
        if al not in lineup:
            continue
        cuts = _cuts_speed(t, xy) | _cuts_label(t, lab) | close[key]
        bounds = [0] + [int(np.searchsorted(t, c)) for c in sorted(cuts)] + [len(t)]
        bounds = sorted(set(b for b in bounds if 0 <= b <= len(t)))
        for a, b in zip(bounds, bounds[1:]):
            if b <= a:
                continue
            tk = Tracklet(len(out), key, al, t[a:b], xy[a:b], st[a:b], lab[a:b], cf[a:b])
            other = set().union(*(v for k, v in lineup.items() if k != al))
            _label_votes(tk, lineup[al], other)
            out.append(tk)
    _dup_fracs(out)
    return out


def _dup_fracs(tks: list) -> None:
    by_al = {}
    for tk in tks:
        by_al.setdefault(tk.alliance, []).append(tk)
    for al, lst in by_al.items():
        for tk in lst:
            hit = np.zeros(len(tk.t), bool)
            for o in lst:
                if o is tk or o.src == tk.src or o.t1 < tk.t0 or o.t0 > tk.t1:
                    continue
                j = np.clip(np.searchsorted(o.t, tk.t), 0, len(o.t) - 1)
                near_t = np.abs(o.t[j] - tk.t) <= 0.11
                hit |= near_t & (np.linalg.norm(o.xy[j] - tk.xy, axis=1) < CROSS_R)
            tk.dup_frac = float(hit.mean()) if len(hit) else 0.0


# ---------------------------------------------------------------- scores


def label_ll(tk: Tracklet, team: str, p: IdParams) -> float:
    tot = sum(tk.votes.values())
    if team == NONE:
        return -p.a_against * tot + p.wrong_alliance * tk.wrong
    v = tk.votes.get(team, 0.0)
    return p.a_for * v - p.a_against * (tot - v)


def piece_weight(tk: Tracklet) -> float:
    """Link and none terms count per second of track, up to 1: a burst of
    0.1 s pieces (a slot flickering between two things) must not outvote
    one long tracklet by sheer number of links."""
    dt = float(np.median(np.diff(tk.t))) if len(tk.t) > 1 else 0.1
    return min(1.0, (tk.duration + dt) / 1.0)


def none_prior(tk: Tracklet, p: IdParams) -> float:
    c = p.none_cost
    if tk.dup_frac >= 0.6:
        c -= p.dup_bonus
    return -max(c, 0.0) * piece_weight(tk)


def link_ll(a: Optional[Tracklet], b: Tracklet, p: IdParams) -> Optional[float]:
    """log-likelihood of b continuing a (relative to a uniform field); None if impossible."""
    if a is None:
        return 0.0
    gap = b.t0 - a.t1
    if gap < -OVERLAP_TOL_S:
        # Overlap: a hand-over between two slots on one robot is fine if
        # short and co-located (where a was when b started).
        if gap < -HANDOVER_MAX_S:
            return None
        i = int(np.clip(np.searchsorted(a.t, b.t0), 0, len(a.t) - 1))
        d = float(np.linalg.norm(b.xy[0] - a.xy[i]))
        if d > HANDOVER_R:
            return None
        gap = 0.0
    else:
        # Distance and time from a's last sighting to b's first: coasting
        # predictions at either end can drift metres off the robot.
        (ta, pa), (tb, pb) = a.tail(), b.head()
        gap = max(tb - ta, 0.0)
        d = float(np.linalg.norm(pb - pa))
    if d > V_MAX * gap + p.link_slack_m:
        return None
    s = p.sigma0 + p.v_typ * gap
    rel = math.exp(-0.5 * (d / s) ** 2) / (2 * math.pi * s * s) * FIELD_AREA
    # After a long gap the robot could be anywhere: no worse than uniform.
    rel = max(rel, min(1.0, max(0.0, gap - 2.0) / 8.0))
    return math.log((1 - p.jump_floor) * rel + p.jump_floor)


# ---------------------------------------------------------------- solve


def solve(tks: Sequence[Tracklet], teams: Sequence[str], p: IdParams) -> list:
    """Posterior per tracklet: {team: p, ..., "none": p} (tracklets sorted by start)."""
    n = len(teams)
    order = sorted(range(len(tks)), key=lambda i: (tks[i].t0, tks[i].t1))
    opts_all = list(teams) + [NONE]
    alpha = [{(-1,) * n: 0.0}]
    edges = []
    for step, j in enumerate(order):
        b = tks[j]
        lab = {o: label_ll(b, o, p) for o in opts_all}
        npri = none_prior(b, p)
        pw = piece_weight(b)
        nxt, es = {}, []
        for s, a_s in alpha[-1].items():
            for o in opts_all:
                if o == NONE:
                    lw, s2 = lab[o] + npri, s
                else:
                    k = teams.index(o)
                    last = tks[s[k]] if s[k] >= 0 else None
                    ln = link_ll(last, b, p)
                    if ln is None:
                        continue
                    lw = lab[o] + ln * pw
                    s2 = s[:k] + (j,) + s[k + 1:]
                v = a_s + lw
                nxt[s2] = np.logaddexp(nxt[s2], v) if s2 in nxt else v
                es.append((s, o, s2, lw))
        if len(nxt) > p.beam:
            keep = sorted(nxt, key=nxt.get, reverse=True)[:p.beam]
            nxt = {s: nxt[s] for s in keep}
        es = [e for e in es if e[2] in nxt]
        alpha.append(nxt)
        edges.append(es)
    beta = [None] * (len(order) + 1)
    beta[-1] = {s: 0.0 for s in alpha[-1]}
    for step in range(len(order) - 1, -1, -1):
        bb = {}
        for s, o, s2, lw in edges[step]:
            if s2 not in beta[step + 1]:
                continue                     # a dead end after pruning
            v = lw + beta[step + 1][s2]
            bb[s] = np.logaddexp(bb[s], v) if s in bb else v
        beta[step] = bb
    Z = float(np.logaddexp.reduce(list(beta[0].values()))) if beta[0] else 0.0
    post = [None] * len(tks)
    for step, j in enumerate(order):
        acc = {}
        for s, o, s2, lw in edges[step]:
            if s not in alpha[step] or s2 not in beta[step + 1]:
                continue
            v = alpha[step][s] + lw + beta[step + 1][s2] - Z
            acc[o] = np.logaddexp(acc[o], v) if o in acc else v
        tot = np.logaddexp.reduce(list(acc.values())) if acc else 0.0
        post[j] = {o: float(np.exp(acc[o] - tot)) if o in acc else 0.0 for o in opts_all}
    return post


@dataclass
class Identity:
    tracklets: list
    post: list                    # per tracklet {team: p, "none": p}
    lineups: dict

    def map_team(self, i: int) -> tuple:
        d = self.post[i]
        k = max(d, key=d.get)
        return k, d[k]

    def samples(self, min_p: float = 0.05):
        """(t, src track, alliance, team, x, y, state, p) per tracklet sample and team."""
        for tk, d in zip(self.tracklets, self.post):
            for team, pk in d.items():
                if team == NONE or pk < min_p:
                    continue
                for i in range(len(tk.t)):
                    yield (float(tk.t[i]), tk.src, tk.alliance, team, float(tk.xy[i, 0]), float(tk.xy[i, 1]),
                           tk.state[i], pk)

    def team_at(self, src: str, t: float) -> Optional[tuple]:
        """(team, p) of the tracklet of source track ``src`` covering time t."""
        for tk, d in zip(self.tracklets, self.post):
            if tk.src == src and tk.t0 - 0.11 <= t <= tk.t1 + 0.11:
                return self.map_team(tk.id)
        return None

    def metrics(self, min_p: float = 0.8) -> dict:
        """Track-seconds resolved to a team at >= min_p, per alliance and all."""
        out = {}
        for al in sorted({tk.alliance for tk in self.tracklets}) + ["all"]:
            sel = [tk for tk in self.tracklets if al == "all" or tk.alliance == al]
            dt = [float(np.median(np.diff(tk.t))) if len(tk.t) > 1 else 0.2 for tk in sel]
            secs = [tk.duration + d for tk, d in zip(sel, dt)]
            tot = sum(secs)
            res = sum(s for tk, s in zip(sel, secs)
                      if self.map_team(tk.id)[0] != NONE and self.map_team(tk.id)[1] >= min_p)
            none = sum(s for tk, s in zip(sel, secs) if self.map_team(tk.id)[0] == NONE)
            raw = sum(s * float(np.mean([bool(lb) and str(lb) in self.lineups.get(tk.alliance, ())
                                         for lb in tk.labels])) for tk, s in zip(sel, secs))
            out[al] = {"track_s": round(tot, 1), "resolved_s": round(res, 1),
                       "resolved_frac": round(res / tot, 3) if tot else None,
                       "none_frac": round(none / tot, 3) if tot else None,
                       "raw_labelled_frac": round(raw / tot, 3) if tot else None,
                       "tracklets": len(sel)}
        return out


def resolve(tracks, lineups: Mapping[str, Sequence[str]], p: IdParams = None) -> Identity:
    p = p or IdParams()
    lineups = {al: [str(t) for t in tms] for al, tms in lineups.items()}
    tks = build_tracklets(tracks, lineups)
    post = [None] * len(tks)
    for al, teams in lineups.items():
        sub = [tk for tk in tks if tk.alliance == al]
        if not sub:
            continue
        loc = [Tracklet(i, tk.src, tk.alliance, tk.t, tk.xy, tk.state, tk.labels, tk.confirmed,
                        tk.votes, tk.wrong, tk.dup_frac, tk.wrong_labels) for i, tk in enumerate(sub)]
        ps = solve(loc, teams, p)
        for tk, d in zip(sub, ps):
            post[tk.id] = d
    for i, d in enumerate(post):
        if d is None:
            post[i] = {NONE: 1.0}
    return Identity(tks, post, lineups)
