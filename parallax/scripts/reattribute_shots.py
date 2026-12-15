#!/usr/bin/env python
"""Offline 3-D re-attribution of 60 Hz airborne ball events (prototype).

The live AirborneBallTracker picks a ball's shooter by tracing its image-space
track backward to the nearest robot box top. That is depth-blind: a robot
standing between the camera's line of sight and the real shooter "owns" the
stream (2026cur qm102 auto: 254 near-rail shooting, credited to 9023 parked by
the far wall). This script refits each stored event in 3-D instead:

  * every observed ball point is a camera ray (calibrated main view);
  * the ball follows p(t) = p0 + v t - g t^2/2 z  (6 unknowns, LINEAR in the
    ray constraints), so gravity + the 60 Hz timestamps fix the metric depth;
  * hub-bound shots also have to pass through the hub opening, which pins the
    depth even for short tracks;
  * the fitted arc is followed backward to shooter height, and the launch point
    is matched to the robots' FINAL-label field positions (meta.json), which
    also resolves events that were keyed to a slot ("B3") live.

Event timestamps are approximate (the event keeps <= 10 sampled points without
times; they are spread evenly over [t_launch, t_end]).

    .venv/bin/python scripts/reattribute_shots.py --replay 7c5b3118 [--team 254] [--window 11 17]
"""
from __future__ import annotations

import argparse
import bisect
import json
import math
import sqlite3
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from web import hud_labels, hud_render  # noqa: E402
from web.field import pass_gate as _pg  # noqa: E402

G = 9.81
SIGMA_PX = 3.0          # image noise per point
SIGMA_HUB = 0.45        # metres: how close a hub-bound arc must pass the opening centre
HUB_Z = 1.85
LAUNCH_Z = (0.15, 1.40)  # shooter exit height band
BACK_S = 0.9            # how far back from the first observation to look for the launch
MATCH_M = 1.0           # launch point -> robot match radius
AMBIG_M = 0.45          # runner-up within this much farther = ambiguous


# The linear monocular ballistic fit lives in web/field/pass_gate.py.
Cam = _pg.BallisticCam


def traj(p0, v, dt):
    return _pg.ballistic_traj(p0, v, dt, G)


def fit(cam: Cam, ts: np.ndarray, uv: np.ndarray, hub=None, t_hub=None):
    """Weighted linear LSQ for (p0, v) at ts[0]; two passes (depth reweighting).
    Returns (p0, v, reproj_rms_px, hub_miss_m) or None."""
    return _pg.ballistic_fit(cam, ts, uv, anchor=hub, t_anchor=t_hub,
                             sigma_px=SIGMA_PX, sigma_anchor=SIGMA_HUB, g=G)


TIMING = "u"   # "u": by horizontal image progress, "even": by index


def sample_times(pts: np.ndarray, t0: float, t1: float) -> np.ndarray:
    """Times for the stored (time-less) sample points. Missed 60 Hz steps make
    index spacing uneven; a ballistic ball's horizontal image motion is close
    to uniform in time, so spread by cumulative |du| when the track moves
    sideways enough, else by index."""
    if TIMING == "u":
        du = np.abs(np.diff(pts[:, 0]))
        span = float(du.sum())
        if span >= 25.0 and span >= 0.5 * float(np.abs(np.diff(pts[:, 1])).sum()):
            c = np.concatenate([[0.0], np.cumsum(du)]) / span
            return t0 + c * (t1 - t0)
    return np.linspace(t0, t1, len(pts))


def event_points(ev):
    """(times, uv): the exact timed raw detections ("obs", newer events) or
    the stored sample points spread over [t_launch, t_end]."""
    t0, t1 = float(ev["t_launch"]), float(ev["t_end"])
    obs = ev.get("obs")
    if obs:
        o = np.asarray(obs, float)
        return t0 + o[:, 0] / 1000.0, o[:, 1:3]
    pts = np.asarray(ev.get("pts") or (), float)
    if len(pts) < 3 or t1 - t0 < 1e-3:
        return None, None
    return sample_times(pts, t0, t1), pts


def best_fit(cam, ev, hub):
    ts, pts = event_points(ev)
    if ts is None or len(pts) < 3:
        return None
    t0, t1 = float(ts[0]), float(ts[-1])
    if t1 - t0 < 1e-3:
        return None
    if hub is not None and ev.get("hub_bound") and ev.get("kind") == "shooting":
        best = None
        for th in np.arange(t1, t1 + 1.0, 0.04):
            r = fit(cam, ts, pts, hub=hub, t_hub=th)
            if r is None:
                continue
            p0, v, rms, miss = r
            vz_h = v[2] - G * (th - t0)
            if vz_h > 1.0:             # must be at/after the apex when it reaches the hub
                continue
            cost = (rms / SIGMA_PX) ** 2 * len(pts) + (miss / SIGMA_HUB) ** 2
            if best is None or cost < best[0]:
                best = (cost, p0, v, rms, miss, th)
        if best is not None:
            _, p0, v, rms, miss, th = best
            return {"p0": p0, "v": v, "rms": rms, "hub_miss": miss, "t0": t0, "mode": "hub"}
    if t1 - t0 < 0.2 or len(pts) < 5:  # too short for gravity alone to fix depth
        return None
    r = fit(cam, ts, pts)
    if r is None:
        return None
    p0, v, rms, _ = r
    return {"p0": p0, "v": v, "rms": rms, "hub_miss": None, "t0": t0, "mode": "free"}


def launch_samples(f):
    """(tau, xyz) samples of the fitted arc going back from the first observation
    while it is inside the shooter-height band and above the carpet."""
    taus = -np.arange(0.0, BACK_S + 1e-9, 1.0 / 120.0)
    P = traj(f["p0"], f["v"], taus)
    keep = (P[:, 2] >= LAUNCH_Z[0]) & (P[:, 2] <= LAUNCH_Z[1])
    # stop once the arc dips below the carpet going backward
    below = np.nonzero(P[:, 2] < 0.0)[0]
    if len(below):
        keep[below[0]:] = False
    return taus[keep], P[keep]


class Rows:
    """Final-label robot positions per processed frame (meta.json)."""

    def __init__(self, frames, corr_by_label, fps):
        self.t, self.rows = [], []
        for f in frames:
            if f.get("frame_num") is None:
                continue
            out = []
            for r in f.get("robots") or ():
                pos = r.get("field_pos")
                if not pos:
                    continue
                team = hud_labels.final_label(r.get("team_number"), r.get("confirmed"),
                                              corr_by_label.get(r.get("slot")))[0]
                out.append({"slot": r.get("slot"), "team": team, "alliance": r.get("alliance"),
                            "x": float(pos[0]), "y": float(pos[1]), "state": r.get("state")})
            self.t.append(f["frame_num"] / fps)
            self.rows.append(out)

    def at(self, t):
        k = bisect.bisect_right(self.t, t) - 1
        return self.rows[max(0, k)]

    def window(self, t0, t1):
        a = bisect.bisect_left(self.t, t0)
        b = bisect.bisect_right(self.t, t1)
        return [(self.t[i], self.rows[i]) for i in range(a, b)]


def attribute(f, ev, rows: Rows, alliance):
    """Match the fitted launch arc to a robot: per robot key, min horizontal
    distance between the arc (shooter-height band) and the robot's position at
    that time. Returns (key, dist, runner_up_dist, launch_xy)."""
    taus, P = launch_samples(f)
    if len(P) == 0:
        return None
    t0 = f["t0"]
    best: dict = {}
    for (tau, p) in zip(taus[::3], P[::3]):
        for r in rows.at(t0 + tau):
            if alliance and r["alliance"] not in (alliance, None):
                continue
            key = r["team"] or r["slot"]
            d = math.hypot(p[0] - r["x"], p[1] - r["y"])
            if d < best.get(key, (1e9,))[0]:
                best[key] = (d, r["slot"])
    # launch point = arc point at shooter exit height (0.6 m) nearest to the first observation
    zs = P[:, 2]
    j = int(np.argmin(np.abs(zs - 0.6)))
    launch_xy = (float(P[j, 0]), float(P[j, 1]))
    if not best:
        return None, None, None, launch_xy
    ranked = sorted(best.items(), key=lambda kv: kv[1][0])
    key, (d, _slot) = ranked[0]
    d2 = ranked[1][1][0] if len(ranked) > 1 else None
    return key, d, d2, launch_xy


def resolve_untracked(launch_xy, t0, rows: Rows, alliance, span=1.5):
    """Launch point with no robot near it at t0 (the shooter had no track): the
    closest final-labelled robot of the alliance within +-span s."""
    best = None
    for t, rs in rows.window(t0 - span, t0 + span):
        for r in rs:
            if alliance and r["alliance"] not in (alliance, None):
                continue
            if not r["team"]:
                continue
            d = math.hypot(launch_xy[0] - r["x"], launch_xy[1] - r["y"])
            score = d + 0.4 * abs(t - t0)
            if best is None or score < best[0]:
                best = (score, r["team"], d)
    if best and best[2] <= MATCH_M:
        return best[1]
    return None


def team_of_live_key(key, t0, ev, rows: Rows):
    """Resolve the live key (team or slot) to the final team, through the
    robot_pos the tracker stored for the shooter."""
    pos = ev.get("robot_pos")
    if pos:
        cand = [(math.hypot(pos[0] - r["x"], pos[1] - r["y"]), r) for r in rows.at(t0)]
        if cand:
            d, r = min(cand, key=lambda c: c[0])
            if d <= 0.6 and r["team"]:
                return r["team"]
    return key


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--replay", required=True)
    ap.add_argument("--team", default="254")
    ap.add_argument("--window", nargs=2, type=float, help="print per-event detail in [t0, t1] (video s)")
    ap.add_argument("--db", default=str(REPO / "frc_scorer.db"))
    ap.add_argument("--json", type=Path, help="write per-event results here")
    ap.add_argument("--ff", type=Path, help="floor_fuel.json.gz to read (default: the replay's)")
    a = ap.parse_args(argv)

    con = sqlite3.connect(f"file:{a.db}?mode=ro", uri=True)
    rid, mp, ek, mk = con.execute("SELECT id, meta_path, event_key, match_key FROM replays "
                                  "WHERE id LIKE ?", (a.replay + "%",)).fetchone()
    out_dir = Path(mp).parent
    from web.field.output_push import unpush_meta
    # raw positions: FinalLabels' 0.6 m join assumes live == final rows
    meta = unpush_meta(json.loads(Path(mp).read_text()))
    st = meta["summary"]["hud_static"]
    w: list = []
    cal = hud_render._main_calibration(ek, st.get("camera"), st.get("calibration_version"), mk, w)
    cam = Cam(cal)
    from web.field.field_model import FieldModel
    from web.field.floor_fuel import load_floor_fuel
    from web.field.fuel_launch import _hub_targets_2026
    from web.field.occlusion import hub_prisms
    fm = FieldModel.load(st.get("field_season"))
    hubs = _hub_targets_2026((fm.length_m, fm.width_m), hub_prisms(fm), HUB_Z)
    ff = load_floor_fuel(a.ff or out_dir / "floor_fuel.json.gz")
    events = ff["ball_tracking"]["events"]
    fps = float((ff["ball_tracking"].get("video_fps")) or 60.0)
    rows = Rows(meta["frames"], {}, fps)

    old_hub, mid_hub, new_hub = Counter(), Counter(), Counter()
    old_pass, mid_pass, new_pass = Counter(), Counter(), Counter()
    stats = Counter()
    detail = []
    for ev in events:
        t0 = float(ev["t_launch"])
        kind = ev.get("kind")
        al = ev.get("alliance")
        hub_shot = bool(ev.get("hub_bound")) and kind == "shooting"
        m = int(ev.get("mult") or 1)
        old_key = str(ev.get("robot"))
        old_team = team_of_live_key(old_key, t0, ev, rows)
        hub = hubs.get(al) if hub_shot else None
        f = best_fit(cam, ev, hub)
        new_team, why = old_team, "kept"
        res = None
        if f is not None and f["rms"] <= 6.0:
            res = attribute(f, ev, rows, al)
            if res is not None:
                key, d, d2, lxy = res
                if key is not None and d <= MATCH_M:
                    if d2 is not None and d2 - d < AMBIG_M:
                        why = "3d-ambiguous"
                        new_team = key if key == old_team else old_team
                    else:
                        new_team, why = key, "3d"
                else:
                    t = resolve_untracked(lxy, t0, rows, al)
                    if t is not None:
                        new_team, why = t, "3d-untracked"
                    else:
                        why = "3d-no-robot"
        else:
            why = "no-fit" if f is None else "bad-fit"
        stats[why] += 1
        if why.startswith("3d") and new_team != old_team:
            stats["changed"] += 1
        if hub_shot:
            old_hub[old_key] += m
            mid_hub[str(old_team)] += m
            new_hub[str(new_team)] += m
        elif kind == "passing":
            old_pass[old_key] += m
            mid_pass[str(old_team)] += m
            new_pass[str(new_team)] += m
        if a.window and a.window[0] <= t0 <= a.window[1] and al in ("blue", "red"):
            lxy = res[3] if res else None
            detail.append((round(t0, 3), kind[:4], "hub" if hub_shot else "   ", al, old_key,
                           "->", str(new_team), why,
                           None if f is None else round(f["rms"], 1),
                           None if f is None or f["hub_miss"] is None else round(f["hub_miss"], 2),
                           None if lxy is None else (round(lxy[0], 2), round(lxy[1], 2)),
                           None if not res or res[1] is None else round(res[1], 2)))

    print(f"{mk} ({rid[:8]})  events {len(events)}  " + ", ".join(f"{k} {v}" for k, v in stats.most_common()))
    teams = sorted({k for k in list(old_hub) + list(new_hub)}, key=lambda k: -new_hub[k])
    print("hub shots: live key | + slot/label resolution | + 3-D launch point")
    for k in teams:
        print(f"  {k:>6s}  {old_hub[k]:4d} | {mid_hub[k]:4d} | {new_hub[k]:4d}")
    print(f"team {a.team}: hub shots {old_hub[a.team]} | {mid_hub[a.team]} | {new_hub[a.team]}   "
          f"passes {old_pass[a.team]} | {mid_pass[a.team]} | {new_pass[a.team]}")
    for d in detail:
        print("  ", *d)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
