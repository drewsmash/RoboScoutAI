"""Pass gate: is a 60 Hz "passing" ball really a pass?

The airborne tracker (web/field/airborne_ball_tracker.py) calls a ball a pass
when the robot it credits stands outside its own alliance zone. Nothing there
looks at the ball itself, so balls rolling on the carpet near a robot, balls
jostling in a hopper and tracks that hop between floor balls all became passes
(2026cur f1m1: 897 "passes", essentially all floor balls). A pass is a ball
SHOT from the neutral / opponent zone INTO the shooter's own alliance zone:
launched upward, on a free-flight arc, with a minimum speed.

``evaluate_pass`` checks exactly that, on the track's raw 60 Hz detections:

  1. brief       - enough samples over enough time to see the arc;
  2. jumpy       - a robust (RANSAC + refit) image parabola u(t), v(t) explains
                   most of the detections (a track hopping between balls does not);
  3. not_flying  - the image-vertical acceleration of that parabola is close to
                   gravity at the robot's depth (g_ratio = 2 a / (g * px per
                   vertical metre)); rolling / carried balls have g_ratio ~ 0;
  4. not_from_robot - a robust (IRLS, Huber + hard reject) monocular 3-D
                   ballistic fit pinned at the robot (launch height ``launch_z_m``)
                   explains the detections and passes near the robot;
  5. speed / flat - launch speed in range, upward launch speed high enough;
  6. lands_outside - the fitted arc comes down in (or near) the shooter's own
                   alliance zone.

Also home of the linear monocular ballistic fit (rays from a calibrated
camera; gravity + the 60 Hz timestamps fix the metric depth) used by
scripts/reattribute_shots.py.

Pure numpy / cv2; no I/O.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from itertools import combinations
from typing import Optional, Sequence

import cv2
import numpy as np

G = 9.81

REASONS = ("pass", "brief", "jumpy", "not_flying", "not_from_robot", "speed", "flat",
           "lands_outside", "nofit")


# --------------------------------------------------------------------------- 3-D fit

class BallisticCam:
    """A pose calibration (``rvec``/``tvec``/``K``/``D``/``mode``, ``project_checked``)
    prepared for the linear ballistic fit."""

    def __init__(self, cal):
        self.cal = cal
        self.R, _ = cv2.Rodrigues(np.asarray(cal.rvec, float))
        self.t = np.asarray(cal.tvec, float).reshape(3)
        self.f = float(np.asarray(cal.K)[0, 0])

    def normalize(self, uv: np.ndarray) -> np.ndarray:
        pts = np.asarray(uv, np.float64).reshape(-1, 1, 2)
        K = np.asarray(self.cal.K, float)
        if self.cal.mode == "pinhole":
            D = np.asarray(self.cal.D, float).reshape(-1, 1)
            return cv2.undistortPoints(pts, K, D).reshape(-1, 2)
        return cv2.fisheye.undistortPoints(pts, K, np.asarray(self.cal.D, float)).reshape(-1, 2)

    def depth(self, P: np.ndarray) -> np.ndarray:
        return (P @ self.R.T + self.t)[:, 2]


def ballistic_traj(p0, v, dt, g: float = G):
    """Positions p0 + v dt - g dt^2 / 2 z at the time offsets ``dt`` (N, 3)."""
    dt = np.asarray(dt, float).reshape(-1, 1)
    P = p0.reshape(1, 3) + v.reshape(1, 3) * dt
    P[:, 2] -= 0.5 * g * dt[:, 0] ** 2
    return P


def _ballistic_solve(cam: BallisticCam, ts, n, anchor, t_anchor, sigma_px, sigma_anchor,
                     point_w=None, g: float = G):
    """Weighted linear LSQ for (p0, v) at ts[0] from normalised rays ``n``; three
    passes (depth reweighting). ``point_w`` (N,) multiplies both rows of a point
    (IRLS weights; None = 1). Returns (p0, v) or None (a point behind the camera)."""
    dt = ts - ts[0]
    depth = np.full(len(ts), 10.0)
    keep = np.ones(len(ts), bool) if point_w is None else np.asarray(point_w, float) > 0.0
    idx = np.flatnonzero(keep)
    dtk = dt[idx]
    sol = None
    for _ in range(3):
        w = cam.f / sigma_px / np.maximum(1.0, depth[idx])
        if point_w is not None:
            w = w * np.asarray(point_w, float)[idx]
        # rows interleaved per point: (x, y), as in the per-point loop
        A = np.empty((len(idx), 2, 6))
        b = np.empty((len(idx), 2))
        for ax in (0, 1):
            c = n[idx, ax]
            a = cam.R[ax][None, :] - c[:, None] * cam.R[2][None, :]
            k = cam.t[ax] - c * cam.t[2]
            A[:, ax, :3] = w[:, None] * a
            A[:, ax, 3:] = w[:, None] * (a * dtk[:, None])
            b[:, ax] = w * (-k + 0.5 * g * dtk ** 2 * a[:, 2])
        A = list(A.reshape(-1, 6))
        b = list(b.reshape(-1))
        if anchor is not None and t_anchor is not None:
            th = t_anchor - ts[0]
            for ax in range(3):
                sa = sigma_anchor if np.isscalar(sigma_anchor) else float(sigma_anchor[ax])
                row = np.zeros(6)
                row[ax], row[3 + ax] = 1.0, th
                A.append(row / sa)
                b.append((anchor[ax] + (0.5 * g * th * th if ax == 2 else 0.0)) / sa)
        if len(A) < 6:
            return None
        A, b = np.asarray(A), np.asarray(b)
        x, *_ = np.linalg.lstsq(A, b, rcond=None)
        p0, v = x[:3], x[3:]
        P = ballistic_traj(p0, v, dt, g)
        dz = cam.depth(P)
        if np.any(dz <= 0.5):
            return None
        depth = dz
        sol = (p0, v)
    return sol


def ballistic_fit(cam: BallisticCam, ts: np.ndarray, uv: np.ndarray, anchor=None, t_anchor=None,
                  sigma_px: float = 3.0, sigma_anchor: float = 0.45, g: float = G):
    """Plain weighted linear LSQ for (p0, v) at ts[0]: every observation is a
    camera ray; ``anchor`` (x, y, z) at time ``t_anchor`` (same clock as ts) is
    an optional soft point constraint (``sigma_anchor`` metres).
    Returns (p0, v, reproj_rms_px, anchor_miss_m) or None."""
    n = cam.normalize(uv)
    sol = _ballistic_solve(cam, ts, n, anchor, t_anchor, sigma_px, sigma_anchor, g=g)
    if sol is None:
        return None
    p0, v = sol
    P = ballistic_traj(p0, v, ts - ts[0], g)
    uv_hat, ok = cam.cal.project_checked(P, margin_px=None)
    rms = float(np.sqrt(np.mean(np.sum((uv_hat - uv) ** 2, axis=1))))
    miss = None
    if anchor is not None and t_anchor is not None:
        miss = float(np.linalg.norm(ballistic_traj(p0, v, [t_anchor - ts[0]], g)[0] - np.asarray(anchor)))
    return p0, v, rms, miss


@dataclass
class RobustFit:
    p0: np.ndarray
    v: np.ndarray
    resid_px: np.ndarray       # per observation reprojection error
    inliers: np.ndarray        # bool (N,)
    inlier_frac: float
    rms_in_px: float           # rms over inliers
    miss_m: Optional[float]    # anchor miss, horizontal (m)
    anchor_dz_m: Optional[float]  # arc height - anchor height at t_anchor (m)
    cost: float


def _huber_w(r: np.ndarray, k: float, reject: float) -> np.ndarray:
    """sqrt of the IRLS Huber weight (rows are scaled, residuals squared), hard 0 past ``reject``."""
    w = np.where(r <= k, 1.0, np.sqrt(k / np.maximum(r, 1e-9)))
    return np.where(r > reject, 0.0, w)


def robust_ballistic_fit(cam: BallisticCam, ts: np.ndarray, uv: np.ndarray, anchor=None,
                         t_anchor=None, sigma_px: float = 3.0, sigma_anchor: float = 0.45,
                         huber_px: float = 4.0, inlier_px: float = 7.0, reject_px: float = 20.0,
                         init_mask: Optional[np.ndarray] = None, iters: int = 5,
                         g: float = G) -> Optional[RobustFit]:
    """IRLS version of ballistic_fit: Huber weights on the reprojection error,
    points past ``reject_px`` dropped, starting from ``init_mask`` (e.g. the
    image-parabola inliers). Inliers = reprojection error <= ``inlier_px``."""
    nrm = cam.normalize(uv)
    N = len(ts)
    w = np.ones(N) if init_mask is None else np.asarray(init_mask, float)
    dt = ts - ts[0]
    best = None
    for _ in range(max(1, iters)):
        sol = _ballistic_solve(cam, ts, nrm, anchor, t_anchor, sigma_px, sigma_anchor, point_w=w, g=g)
        if sol is None:
            break
        p0, v = sol
        uv_hat, _ok = cam.cal.project_checked(ballistic_traj(p0, v, dt, g), margin_px=None)
        r = np.sqrt(np.sum((uv_hat - uv) ** 2, axis=1))
        r = np.where(np.isfinite(r), r, 1e6)
        best = (p0, v, r)
        w_new = _huber_w(r, huber_px, reject_px)
        if np.count_nonzero(w_new) < 4:
            break
        if np.allclose(w_new, w, atol=1e-3):
            break
        w = w_new
    if best is None:
        return None
    p0, v, r = best
    inl = r <= inlier_px
    frac = float(np.mean(inl))
    rms_in = float(np.sqrt(np.mean(r[inl] ** 2))) if inl.any() else float("inf")
    miss = dz = None
    anchor_cost = 0.0
    if anchor is not None and t_anchor is not None:
        d = ballistic_traj(p0, v, [t_anchor - ts[0]], g)[0] - np.asarray(anchor, float)
        miss, dz = float(np.hypot(d[0], d[1])), float(d[2])
        sa = np.broadcast_to(np.asarray(sigma_anchor, float), (3,))
        anchor_cost = 0.5 * float(np.sum((d / sa) ** 2))
    rho = np.where(r <= huber_px, 0.5 * r ** 2, huber_px * (np.minimum(r, reject_px) - 0.5 * huber_px))
    cost = float(np.sum(rho) / sigma_px ** 2 + anchor_cost)
    return RobustFit(p0=p0, v=v, resid_px=r, inliers=inl, inlier_frac=frac, rms_in_px=rms_in,
                     miss_m=miss, anchor_dz_m=dz, cost=cost)


# --------------------------------------------------------------------------- 2-D fit

def robust_parabola(t: np.ndarray, uv: np.ndarray, inlier_px: float = 6.0,
                    max_samples: int = 300, refits: int = 3, seed: int = 0):
    """RANSAC + least-squares refit of u(t), v(t) as quadratics in t.

    Minimal samples are 3 observations (all triples for short tracks, else
    ``max_samples`` seeded random ones: deterministic). The consensus set is
    refit by plain LSQ ``refits`` times. Returns (cu, cv, inlier_mask, rms_in_px)
    with numpy.polyfit coefficient order (highest power first), or None."""
    t = np.asarray(t, float)
    uv = np.asarray(uv, float)
    N = len(t)
    if N < 3:
        return None
    X = np.stack([t ** 2, t, np.ones(N)], axis=1)
    if N <= 18:
        triples = list(combinations(range(N), 3))
    else:
        rng = np.random.default_rng(seed)
        triples = {tuple(sorted(rng.choice(N, 3, replace=False))) for _ in range(max_samples)}
        triples = sorted(triples)
    tri = np.asarray(triples, int).reshape(-1, 3)
    Xs = X[tri]                                            # (M, 3, 3)
    ok = np.abs(np.linalg.det(Xs)) >= 1e-12
    if not ok.any():
        return None
    tri, Xs = tri[ok], Xs[ok]
    coef = np.linalg.solve(Xs, uv[tri])                    # (M, 3, 2)
    pred = np.einsum("nk,mkc->mnc", X, coef)               # (M, N, 2)
    r = np.sqrt(np.sum((pred - uv[None]) ** 2, axis=2))    # (M, N)
    inl_all = r <= inlier_px
    cnt = inl_all.sum(axis=1)
    tie = np.minimum(r, inlier_px).sum(axis=1)
    order = np.lexsort((tie, -cnt))                        # most inliers, then smallest residual
    inl = inl_all[order[0]]
    coef = None
    for _ in range(max(1, refits)):
        if inl.sum() < 3:
            break
        coef, *_ = np.linalg.lstsq(X[inl], uv[inl], rcond=None)
        r = np.sqrt(np.sum((X @ coef - uv) ** 2, axis=1))
        new = r <= inlier_px
        if new.sum() < 3 or np.array_equal(new, inl):
            inl = new if new.sum() >= 3 else inl
            break
        inl = new
    if coef is None:
        return None
    r = np.sqrt(np.sum((X @ coef - uv) ** 2, axis=1))
    rms_in = float(np.sqrt(np.mean(r[inl] ** 2))) if inl.any() else float("inf")
    return coef[:, 0], coef[:, 1], inl, rms_in


# --------------------------------------------------------------------------- the gate

@dataclass
class PassGateConfig:
    # 1. enough of the arc seen
    min_obs: int = 8                      # raw detections
    min_dur_s: float = 0.25               # seconds between first and last detection
    # 2. image parabola (RANSAC + refit)
    parabola_inlier_px: float = 10.0      # px: a detection within this of u(t), v(t) is an inlier
    min_inlier_frac: float = 0.70         # fraction of the kept span's detections on the image parabola
    min_span_frac: float = 0.50           # the explained span must cover this much of the track
    # 3. free flight
    g_ratio_min: float = 0.40             # image-down acceleration / gravity at the robot's depth
    g_ratio_max: float = 3.00             # (a ball nearer the camera than its robot reads high)
    # 4. 3-D arc pinned at the robot
    launch_z_m: float = 0.60              # m: assumed launch (shooter exit) height
    launch_sigma_m: float = 0.45          # m: horizontal softness of the launch-point constraint
    launch_sigma_z_m: float = 0.45        # m: vertical softness of the launch-point constraint
    launch_z_band_m: tuple = (0.20, 1.70)  # m: arc height at the launch time (shooter exit, not carpet)
    launch_taus_s: Sequence[float] = (0.0, 0.04, 0.08, 0.12, 0.18, 0.25, 0.35, 0.5, 0.65, 0.8)  # s: launch before 1st obs
    sigma_px: float = 3.0                 # px: detection noise (weights of the ray rows)
    huber_px: float = 4.0                 # px: IRLS Huber knee
    reject_px: float = 20.0               # px: IRLS hard reject
    fit_inlier_px: float = 12.0           # px: 3-D reprojection inlier threshold (drag bends long arcs)
    min_inlier_frac_3d: float = 0.50      # fraction of the span's detections the 3-D arc must explain
    max_reproj_rms_px: float = 8.0        # px: rms over the 3-D inliers
    max_launch_miss_m: float = 1.50       # m: fitted arc vs robot centre, horizontal (shooter offset + position error)
    # 5. launch
    speed_min_mps: float = 3.0            # m/s: launch speed
    speed_max_mps: float = 14.0
    up_min_mps: float = 2.0               # m/s: upward launch speed
    # 6. landing
    check_landing: bool = True
    land_z_m: float = 0.08                # m: ball centre height at landing
    land_margin_m: float = 1.0            # m: may land this far past the alliance zone line

    def to_dict(self) -> dict:
        d = asdict(self)
        d["launch_taus_s"] = list(self.launch_taus_s)
        d["launch_z_band_m"] = list(self.launch_z_band_m)
        return d


@dataclass
class PassVerdict:
    ok: bool
    reason: str
    metrics: dict = field(default_factory=dict)


def inlier_span(inliers: np.ndarray, min_frac: float) -> tuple:
    """[i0, i1): the index span with the most inliers whose inlier fraction is
    >= ``min_frac``, starting and ending on an inlier ((0, 0) if none); ties go
    to the shorter span."""
    inl = np.asarray(inliers, bool)
    idx = np.flatnonzero(inl)
    if len(idx) == 0:
        return 0, 0
    c = np.concatenate([[0], np.cumsum(inl)])
    a, b = np.meshgrid(idx, idx, indexing="ij")            # span [a, b], both inliers
    k = c[b + 1] - c[a]
    good = (b >= a) & (k >= min_frac * (b + 1 - a) - 1e-9)
    k = np.where(good, k, -1)
    # most inliers, then the shortest span, then the earliest
    score = k * 100000 - (b - a)
    j = int(np.argmax(score))
    best = (int(k.flat[j]), int(a.flat[j]), int(b.flat[j]))
    return best[1], best[2] + 1


def px_per_vertical_m(cal, x: float, y: float) -> Optional[float]:
    """Image pixels per vertical metre at field (x, y), between z 0.5 and 1.5 m."""
    uv, ok = cal.project_checked([(x, y, 0.5), (x, y, 1.5)], margin_px=None)
    if not np.all(ok):
        return None
    d = float(abs(uv[0][1] - uv[1][1]))
    return d if d > 1e-6 and np.isfinite(d) else None


def _r(x, nd=3):
    return None if x is None else round(float(x), nd)


def evaluate_pass(obs_t_s, obs_uv, robot_xy, alliance, cal, field_length: float,
                  alliance_zone_x: float, cfg: Optional[PassGateConfig] = None,
                  cam: Optional[BallisticCam] = None) -> PassVerdict:
    """Gate one candidate pass.

    ``obs_t_s`` (N,) detection times (s, any origin), ``obs_uv`` (N, 2) pixels in
    ``cal``'s image, ``robot_xy`` the credited robot's field position (m),
    ``alliance`` "blue" | "red" (landing is measured in that alliance's frame:
    distance from its own driver-station wall). ``cam`` may pass a prepared
    BallisticCam for ``cal`` (speed only)."""
    cfg = cfg or PassGateConfig()
    m: dict = {"n": 0, "dur": 0.0, "g_ratio": None, "inlier_frac": None, "speed_mps": None,
               "up_mps": None, "land_ax_m": None, "launch_ax_m": None}
    if obs_t_s is None or obs_uv is None or robot_xy is None or cal is None:
        return PassVerdict(False, "nofit", m)
    ts = np.asarray(obs_t_s, float).reshape(-1)
    uv = np.asarray(obs_uv, float).reshape(-1, 2)
    if len(ts) != len(uv) or len(ts) == 0:
        return PassVerdict(False, "nofit", m)
    o = np.argsort(ts, kind="stable")
    ts, uv = ts[o], uv[o]
    n, dur = len(ts), float(ts[-1] - ts[0])
    m.update(n=int(n), dur=_r(dur))
    if n < cfg.min_obs or dur < cfg.min_dur_s:
        return PassVerdict(False, "brief", m)
    rx, ry = float(robot_xy[0]), float(robot_xy[1])
    try:
        ppm = px_per_vertical_m(cal, rx, ry)
    except Exception:
        ppm = None
    if not ppm:
        return PassVerdict(False, "nofit", m)

    # 2. robust image parabola; keep the span of the track it explains (a real
    # arc often gains a few detections of another ball at either end: the
    # tracker picks the ball up late off a stream, or follows it into the hub /
    # off the frame and on to another ball), then refit on that span.
    t = ts - ts[0]
    par = robust_parabola(t, uv, inlier_px=cfg.parabola_inlier_px)
    if par is None:
        return PassVerdict(False, "nofit", m)
    i0, i1 = inlier_span(par[2], cfg.min_inlier_frac)
    span_frac = (i1 - i0) / n
    m.update(span_frac=_r(span_frac), inlier_frac=_r(float(np.mean(par[2]))))
    if (i1 - i0 < cfg.min_obs or float(ts[i1 - 1] - ts[i0]) < cfg.min_dur_s
            or span_frac < cfg.min_span_frac):
        return PassVerdict(False, "jumpy", m)
    ts, uv = ts[i0:i1], uv[i0:i1]
    t = ts - ts[0]
    par = robust_parabola(t, uv, inlier_px=cfg.parabola_inlier_px)
    if par is None:
        return PassVerdict(False, "nofit", m)
    cu, cv, inl2, rms2 = par
    frac2 = float(np.mean(inl2))
    g_ratio = float(2.0 * cv[0] / (G * ppm))
    m.update(inlier_frac=_r(frac2), g_ratio=_r(g_ratio), rms2d_px=_r(rms2, 2))
    if frac2 < cfg.min_inlier_frac:
        return PassVerdict(False, "jumpy", m)
    # 3. free flight
    if not (cfg.g_ratio_min <= g_ratio <= cfg.g_ratio_max):
        return PassVerdict(False, "not_flying", m)

    # 4. 3-D arc pinned at the robot
    try:
        cam = cam if cam is not None else BallisticCam(cal)
    except Exception:
        return PassVerdict(False, "nofit", m)
    anchor = np.array([rx, ry, cfg.launch_z_m])
    best = None
    for tau in cfg.launch_taus_s:
        f = robust_ballistic_fit(cam, ts, uv, anchor=anchor, t_anchor=ts[0] - tau,
                                 sigma_px=cfg.sigma_px,
                                 sigma_anchor=(cfg.launch_sigma_m, cfg.launch_sigma_m, cfg.launch_sigma_z_m),
                                 huber_px=cfg.huber_px, inlier_px=cfg.fit_inlier_px,
                                 reject_px=cfg.reject_px, init_mask=inl2)
        if f is None:
            continue
        # prefer launch times at which the arc is at shooter height (in band)
        in_band = f.anchor_dz_m is not None and (
            cfg.launch_z_band_m[0] <= cfg.launch_z_m + f.anchor_dz_m <= cfg.launch_z_band_m[1])
        key = (not in_band, f.cost)
        if best is None or key < best[2]:
            best = (f, float(tau), key)
    if best is None:
        return PassVerdict(False, "nofit", m)
    f, tau, _key = best
    vl = f.v.copy()
    vl[2] += G * tau
    pl = ballistic_traj(f.p0, f.v, [-tau])[0]
    a, b, c = -0.5 * G, vl[2], pl[2] - cfg.land_z_m
    T = (-b - np.sqrt(max(b * b - 4 * a * c, 0.0))) / (2 * a)
    land = pl[:2] + vl[:2] * T
    blue = alliance != "red"
    land_ax = float(land[0] if blue else field_length - land[0])
    launch_ax = float(pl[0] if blue else field_length - pl[0])
    speed, up = float(np.linalg.norm(vl)), float(vl[2])
    m.update(inlier_frac_3d=_r(f.inlier_frac), reproj_rms_px=_r(f.rms_in_px, 2),
             launch_miss_m=_r(f.miss_m), launch_z_fit_m=_r(float(pl[2]), 2), tau_s=_r(tau),
             speed_mps=_r(speed, 2),
             up_mps=_r(up, 2), land_ax_m=_r(land_ax, 2), launch_ax_m=_r(launch_ax, 2))
    if (f.inlier_frac < cfg.min_inlier_frac_3d or f.rms_in_px > cfg.max_reproj_rms_px
            or f.miss_m is None or f.miss_m > cfg.max_launch_miss_m
            or not (cfg.launch_z_band_m[0] <= pl[2] <= cfg.launch_z_band_m[1])):
        return PassVerdict(False, "not_from_robot", m)
    # 5. launch
    if not (cfg.speed_min_mps <= speed <= cfg.speed_max_mps):
        return PassVerdict(False, "speed", m)
    if up < cfg.up_min_mps:
        return PassVerdict(False, "flat", m)
    # 6. landing in (or near) the own alliance zone. Not relaxed to "flies toward
    #    home": for a robot standing in the opponent's zone, the opponents' own
    #    HUB shots fly the same way and get credited to it (checked on 2026cur
    #    f1m1: 17 balls accepted that way were mostly red HUB shots).
    if cfg.check_landing and land_ax > alliance_zone_x + cfg.land_margin_m:
        return PassVerdict(False, "lands_outside", m)
    return PassVerdict(True, "pass", m)


def event_obs(ev) -> tuple:
    """(times s, uv) of a stored event's raw detections (``obs`` [t_ms, u, v]
    relative to ``t_launch``), or (None, None)."""
    get = ev.get if isinstance(ev, dict) else (lambda k, d=None: getattr(ev, k, d))
    obs = get("obs")
    if not obs:
        return None, None
    o = np.asarray(obs, float).reshape(-1, 3)
    return float(get("t_launch") or 0.0) + o[:, 0] / 1000.0, o[:, 1:3]
