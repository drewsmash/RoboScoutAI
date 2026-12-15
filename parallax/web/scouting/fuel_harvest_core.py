"""Floor-fuel harvesting attribution (2026 REBUILT): which robot intook how much
fuel, where, and from how dense a pile. Shared by the ``fuel_harvest`` metric
and the fuel playback endpoint (one code path, so their numbers agree).

Inputs per match: the compact floor-fuel doc (``MatchData.floor_fuel``,
floor_fuel_store.py; 2 Hz frames of a 0.25 m density grid) and the robot
positions (labelled team tracks cleaned by ``motion.clean_track``, plus the
unlabelled slot tracks as anonymous robots that absorb fuel changes near them
so labelled robots are not over-credited).

1. DENOISE. The 2 Hz density flickers a lot (qm8: ~1.4 m² of |change| per
   step against ~5-7 m² of fuel on the field). A centred running median over
   ``denoise_frames`` samples per cell removes 1-sample blips but keeps real
   step changes where they happened.
2. OWNERSHIP RUNS. Each frame a cell belongs to the nearest robot whose path
   since the previous frame passes within ``pickup_radius_m`` (else to
   nobody; ``settle_s`` extends a robot's hold after it moves away). Each
   cell's timeline is cut into runs of one owner (and at period changes). A
   run's change = density at its last frame - density just before its first
   frame: whatever flickered while the robot was there cancels, and
   consecutive runs share their boundary sample, so a cell's runs telescope
   to its real change.
3. Per robot per PHASE (auto, transition, shift1..4, endgame): intake =
   max(0, Σ drops - Σ gains) over its runs (gains next to a robot =
   bulldozed / spilled fuel, not intake), handed back to the runs in
   proportion to their drops (pickup events at the run ends, zones split by
   where the fuel was). Runs owned by nobody are netted per cell per phase:
   gains = ``landings`` (shots, passes, balls rolling, hub exits), drops =
   ``unattributed``.
4. DENSITY TARGETING of a pickup event: the local fuel density (disk mean of
   the filtered grid within ``pickup_radius_m``) at the dropped fuel's
   centroid, on the frame before the robot arrived, as a percentile of the
   same local density over every cell of that frame holding fuel (local >
   0.015 and observed recently). ``dense_m2`` = intake from cells whose local
   density >= 0.12 (FloorFuelConfig.tier_dense_min).

Calibration (2026cur, 272 alliance-matches): alliance intake (labelled +
unlabelled tracks) / fuel scored (TBA hubScore totalCount) median 1.38
[IQR 1.09-1.73]; / balls launched by the airborne-ball tracker (shots +
passes) 0.91; robots' paths shifted 30 s in time "intake" 0.24 x scored.

Ball counts = floor mass (m² of carpet covered) / ``ball_area_m2``.
"""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Optional

import cv2
import numpy as np

from web.field.floor_fuel import decode_grid
from web.scouting import field_rules
from web.scouting.geometry import field_dims, to_alliance
from web.scouting.games import rebuilt2026

DEFAULTS = {"pickup_radius_m": 0.75, "ball_area_m2": 0.017, "min_delta": 0.03,
            "settle_s": 0.0, "denoise_frames": 3}
BOUNDS = {"pickup_radius_m": (0.25, 3.0), "ball_area_m2": (0.005, 0.1),
          "min_delta": (0.0, 0.5), "settle_s": (0.0, 4.0), "denoise_frames": (1, 9)}

MAX_STEP_S = 1.5          # frame pairs further apart than this are skipped
NEAR_SAMPLE_S = 0.6       # a robot position needs a sample this close in time
ANON_DEDUP_M = 0.75       # an unlabelled track this close to a labelled robot is that robot
HAS_FUEL_LOCAL = 0.015    # FloorFuelConfig.tier_clear_max
DENSE_LOCAL = 0.12        # FloorFuelConfig.tier_dense_min
REF_MIN_CONF = 0.2        # reference cells must have been observed this recently
MIN_PICKUP_BALLS = 0.5    # a step counts as a pickup (n_pickups) at this many balls
ZONES = ("blue_alliance", "neutral", "red_alliance")
PHASES = ("auto", "transition", "shift1", "shift2", "shift3", "shift4", "endgame")
_CACHE_MAX = 4


def harvest_params(params: Optional[dict]) -> dict:
    p = {k: (params or {}).get(k, v) for k, v in DEFAULTS.items()}
    p["denoise_frames"] = int(p["denoise_frames"])
    for k in ("pickup_radius_m", "ball_area_m2", "min_delta", "settle_s"):
        p[k] = float(p[k])
    return p


@dataclass
class Robot:
    team: Optional[int]          # None = unlabelled slot track
    alliance: Optional[str]      # "red" | "blue" | None
    slot: Optional[str] = None


@dataclass
class MatchHarvest:
    match_key: str
    nx: int
    ny: int
    cell_m: float
    field_m: tuple
    alliance_zone_x: float
    ball_area_m2: float
    frame_idx: np.ndarray        # (F,) index into floor_fuel["frames"] of each valid frame
    t: np.ndarray                # (F,) t_match
    period: list                 # (F,) "auto" | "teleop"
    robots: list                 # [Robot]
    pos: np.ndarray              # (F, R, 2) field metres, nan = not seen
    # One row per (frame, robot) at which some of the robot's ownership runs
    # ended (index k into the valid frames: event time t[k]).
    step_k: np.ndarray
    step_r: np.ndarray
    drop_m2: np.ndarray
    gain_m2: np.ndarray
    intake_m2: np.ndarray
    zone_m2: np.ndarray          # (n, 3) intake split over ZONES (field zones)
    cx: np.ndarray               # drop-weighted centroid of the step's dropped fuel
    cy: np.ndarray
    pct: np.ndarray              # density-targeting percentile (nan = no reference)
    dense_m2: np.ndarray         # intake from dense (local >= DENSE_LOCAL) cells
    pickup_map: np.ndarray       # (ny, nx) intake m² credited per cell (all robots)
    landing_map: np.ndarray      # (ny, nx) unassigned gains m²
    steal_map: np.ndarray        # (ny, nx) intake m² in the robot's opponent zone
    robot_maps: np.ndarray       # (R, ny, nx) intake m² credited per robot per cell
    drop_total_m2: float
    attributed_drop_m2: float
    unattributed_m2: float
    zone_mass_start: dict = field(default_factory=dict)
    zone_mass_end: dict = field(default_factory=dict)
    teleop_zone_mass_drop_m2: float = 0.0   # Σ zone mass at teleop start - end (sanity)

    def balls(self, m2) -> float:
        return float(m2) / self.ball_area_m2

    def zone_side(self, z: int, alliance: Optional[str]) -> Optional[str]:
        """'own' | 'neutral' | 'opponent' of field zone index ``z`` for ``alliance``."""
        if z == 1:
            return "neutral"
        if alliance not in ("red", "blue"):
            return None
        own = 0 if alliance == "blue" else 2
        return "own" if z == own else "opponent"


# ----------------------------------------------------------------- helpers
def frame_grids(ff: dict) -> tuple:
    """(D, C) float32 (F, ny, nx) for every frame of a (compact or full) doc."""
    g = ff.get("grid") or {}
    nx, ny = int(g.get("nx") or 0), int(g.get("ny") or 0)
    scale = max(float(g.get("density_scale") or 255.0), 1.0)
    frames = ff.get("frames") or []
    if frames and all(fr.get("_d_u8") is not None for fr in frames):
        d = np.stack([np.asarray(fr["_d_u8"]) for fr in frames]).astype(np.float32) / scale
        c = np.stack([np.asarray(fr["_c_u8"]) for fr in frames]).astype(np.float32) / scale
        return d, c
    dd, cc = zip(*(decode_grid(fr, nx, ny, scale) for fr in frames)) if frames else ((), ())
    if not frames:
        return np.zeros((0, ny, nx), np.float32), np.zeros((0, ny, nx), np.float32)
    return np.stack(dd), np.stack(cc)


def temporal_median(d: np.ndarray, k: int) -> np.ndarray:
    """Centred running median over k (odd) frames along axis 0, edges padded."""
    if k <= 1 or len(d) < 3:
        return d
    k += (k + 1) % 2
    h = k // 2
    pad = np.concatenate([np.repeat(d[:1], h, 0), d, np.repeat(d[-1:], h, 0)])
    if k == 3:
        a, b, c = pad[:-2], pad[1:-1], pad[2:]
        return np.maximum(np.minimum(a, b), np.minimum(np.maximum(a, b), c))
    win = np.lib.stride_tricks.sliding_window_view(pad, k, axis=0)
    return np.median(win, axis=-1).astype(d.dtype)


def _positions(times: np.ndarray, ts: np.ndarray, xs: np.ndarray, ys: np.ndarray,
               near_s: float = NEAR_SAMPLE_S) -> np.ndarray:
    """(F, 2) positions at ``times``: linear interpolation between the
    neighbouring samples when both are within ``near_s``, else the nearest
    sample within ``near_s``, else nan."""
    out = np.full((len(times), 2), np.nan)
    if len(ts) == 0:
        return out
    o = np.argsort(ts, kind="stable")
    ts, xs, ys = ts[o], xs[o], ys[o]
    hi = np.clip(np.searchsorted(ts, times), 0, len(ts) - 1)
    lo = np.clip(hi - 1, 0, len(ts) - 1)
    dlo, dhi = np.abs(times - ts[lo]), np.abs(ts[hi] - times)
    both = (dlo <= near_s) & (dhi <= near_s) & (hi != lo) & (ts[hi] > ts[lo])
    w = np.where(both, (times - ts[lo]) / np.where(both, ts[hi] - ts[lo], 1.0), 0.0)
    w = np.clip(w, 0.0, 1.0)
    out[both, 0] = xs[lo[both]] + w[both] * (xs[hi[both]] - xs[lo[both]])
    out[both, 1] = ys[lo[both]] + w[both] * (ys[hi[both]] - ys[lo[both]])
    near = np.where(dlo <= dhi, lo, hi)
    one = ~both & (np.minimum(dlo, dhi) <= near_s)
    out[one, 0], out[one, 1] = xs[near[one]], ys[near[one]]
    return out


def robot_positions(md, times: np.ndarray) -> tuple:
    """([Robot], (F, R, 2)) for labelled lineup teams (motion-cleaned tracks)
    then unlabelled slot tracks (raw), the latter blanked where within
    ANON_DEDUP_M of a labelled robot (same robot, unlabelled for a moment)."""
    from web.scouting import ranking      # late: ranking imports motion (heavy-ish)
    robots, cols = [], []
    for team in sorted(md.teams):
        tm = md.teams[team]
        if not tm.samples:
            continue
        la, _ = md.station_of(team)
        alliance = tm.alliance or la or "blue"
        tr = ranking.cached_track(tm, alliance, md.year, {})
        ok = tr.valid & np.isfinite(tr.x) & np.isfinite(tr.y)
        robots.append(Robot(int(team), alliance))
        cols.append(_positions(times, tr.t[ok], tr.x[ok], tr.y[ok]))
    n_lab = len(robots)
    for slot in sorted(md.unidentified or {}):
        ss = md.unidentified[slot]
        if not ss:
            continue
        ts = np.fromiter((s.t_match for s in ss), float, len(ss))
        xs = np.fromiter((s.x for s in ss), float, len(ss))
        ys = np.fromiter((s.y for s in ss), float, len(ss))
        robots.append(Robot(None, ss[0].alliance or ("red" if str(slot)[:1].upper() == "R" else "blue"),
                            str(slot)))
        cols.append(_positions(times, ts, xs, ys))
    if not cols:
        return [], np.full((len(times), 0, 2), np.nan)
    pos = np.stack(cols, axis=1)
    if n_lab and len(robots) > n_lab:
        lab = pos[:, :n_lab]
        for j in range(n_lab, len(robots)):
            d = np.hypot(lab[:, :, 0] - pos[:, j:j + 1, 0], lab[:, :, 1] - pos[:, j:j + 1, 1])
            same = np.any(np.nan_to_num(d, nan=np.inf) <= ANON_DEDUP_M, axis=1)
            pos[same, j] = np.nan
    return robots, pos


def _phase_id(period: str, remaining) -> int:
    if period == "auto":
        return 0
    return PHASES.index(rebuilt2026.teleop_shift(float(remaining if remaining is not None else 0.0)))


def _disk_kernel(radius_m: float, cell_m: float) -> np.ndarray:
    r = max(0, int(np.floor(radius_m / cell_m + 1e-9)))
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
    k = ((xx * xx + yy * yy) * cell_m * cell_m <= radius_m * radius_m + 1e-9).astype(np.float32)
    return k / k.sum()


def local_density(grid: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    return cv2.filter2D(grid.astype(np.float32), -1, kernel, borderType=cv2.BORDER_CONSTANT)


# ----------------------------------------------------------------- core
def harvest_match(md, params: Optional[dict] = None) -> Optional[MatchHarvest]:
    """Attribute one match's floor-fuel changes to robots (see the module
    docstring), or None when the match has no usable floor-fuel doc. Memoised
    on the MatchData (which lives in the registry's event load cache)."""
    ff = getattr(md, "floor_fuel", None)
    if not ff or not ff.get("frames"):
        return None
    p = harvest_params(params)
    key = (id(ff), tuple(sorted(p.items())))
    cache = md.__dict__.setdefault("_harvest_cache", OrderedDict())
    hit = cache.get(key)
    if hit is not None:
        cache.move_to_end(key)
        return hit
    out = _harvest(md, ff, p)
    cache[key] = out
    while len(cache) > _CACHE_MAX:
        cache.popitem(last=False)
    return out


def _harvest(md, ff: dict, p: dict) -> Optional[MatchHarvest]:
    g = ff.get("grid") or {}
    nx, ny = int(g.get("nx") or 0), int(g.get("ny") or 0)
    cell = float(g.get("cell_m") or 0.25)
    if nx <= 0 or ny <= 0:
        return None
    year = int(getattr(md, "year", 2026) or 2026)
    L, W = (tuple(ff.get("field_m") or ()) or field_dims(year))[:2]
    rules = field_rules.auto_rules(year)
    az = float(rules.alliance_zone_x) if rules and rules.alliance_zone_x else 4.0
    frames = ff["frames"]
    valid = [i for i, fr in enumerate(frames)
             if fr.get("t_match") is not None and fr.get("period") in ("auto", "teleop")]
    if len(valid) < 2:
        return None
    vidx = np.asarray(valid)
    t = np.array([float(frames[i]["t_match"]) for i in valid])
    period = [frames[i]["period"] for i in valid]
    o = np.argsort(t, kind="stable")
    vidx, t, period = vidx[o], t[o], [period[i] for i in o]
    F = len(vidx)

    D_all, C_all = frame_grids(ff)
    D, C = D_all[vidx], C_all[vidx]
    M = temporal_median(D, p["denoise_frames"])
    robots, pos = robot_positions(md, t)
    R = len(robots)
    cell_area = cell * cell

    xs_c = (np.arange(nx) + 0.5) * cell
    zone_x = np.where(xs_c <= az, 0, np.where(xs_c >= L - az, 2, 1))     # (nx,)

    # Per-cell OWNERSHIP RUNS. Each frame, a cell belongs to the nearest robot
    # whose path since the previous frame passes within pickup_radius_m (else
    # to nobody); a robot keeps it ``settle_s`` longer after it moved away
    # (the cell is still occluded / the EMA is still catching up). Each cell's
    # timeline is cut into runs of one owner (and at period changes); a run's
    # change = filtered density at its last frame - just before its first
    # frame. Flicker INSIDE a run cancels; consecutive runs share their
    # boundary sample, so the runs of a cell telescope to its real change.
    ncell = nx * ny
    hz = float(ff.get("sample_hz") or 2.0)
    settle = int(round(p["settle_s"] * hz))
    cut = np.zeros(F, bool)
    cut[0] = True
    if F > 1:
        cut[1:] = (np.diff(t) > MAX_STEP_S) | np.array(
            [period[k] != period[k - 1] for k in range(1, F)], bool)
    gx = np.tile(xs_c, ny)
    gy = np.repeat((np.arange(ny) + 0.5) * cell, nx)
    owner = np.full((F, ncell), -1, np.int16)
    if R:
        rad2 = p["pickup_radius_m"] ** 2
        gx32, gy32 = gx.astype(np.float32)[:, None], gy.astype(np.float32)[:, None]
        for f in range(F):
            a = f if cut[f] else f - 1
            pa, pb = pos[a].copy(), pos[f].copy()
            pa = np.where(np.isnan(pa), pb, pa)
            pb = np.where(np.isnan(pb), pa, pb)
            here = np.flatnonzero(np.isfinite(pa[:, 0]) & np.isfinite(pa[:, 1]))
            if not len(here):
                continue
            ax_, ay_ = pa[here, 0].astype(np.float32), pa[here, 1].astype(np.float32)
            vx, vy = (pb[here, 0] - pa[here, 0]).astype(np.float32), (pb[here, 1] - pa[here, 1]).astype(np.float32)
            ll = np.maximum(vx * vx + vy * vy, np.float32(1e-9))
            u = np.clip(((gx32 - ax_) * vx + (gy32 - ay_) * vy) / ll, 0.0, 1.0)
            dx, dy = gx32 - (ax_ + u * vx), gy32 - (ay_ + u * vy)
            d2 = dx * dx + dy * dy                               # (ncell, present robots)
            j = np.argmin(d2, axis=1)
            owner[f] = np.where(d2[np.arange(ncell), j] <= rad2, here[j], -1)
    ext = owner
    for _ in range(settle):
        prev = np.vstack([np.full((1, ncell), -1, np.int16), ext[:-1]])
        prev[cut] = -1
        ext = np.where((ext < 0) & (prev >= 0), prev, ext)
    T = np.ascontiguousarray(ext.T)                          # (ncell, F)
    Mt = np.ascontiguousarray(M.reshape(F, ncell).T).astype(np.float64)
    start = np.empty((ncell, F), bool)
    start[:, 0] = True
    start[:, 1:] = (T[:, 1:] != T[:, :-1]) | cut[None, 1:]
    s_idx = np.flatnonzero(start.ravel())
    e_idx = np.r_[s_idx[1:], start.size] - 1
    rc, f0, f1 = s_idx // F, s_idx % F, e_idx % F
    bf = np.where(cut[f0], f0, f0 - 1)                       # sample before the run
    dv = Mt[rc, f1] - Mt[rc, bf]
    keep = np.abs(dv) >= max(p["min_delta"], 1e-6)
    ks, cidx, dv = f1[keep], rc[keep], dv[keep]
    best_r = T[cidx, f0[keep]].astype(np.int64)
    pre_f = bf[keep]
    iys, ixs = cidx // nx, cidx % nx
    drop = np.maximum(0.0, -dv) * cell_area
    gain = np.maximum(0.0, dv) * cell_area
    pcx, pcy = (ixs + 0.5) * cell, (iys + 0.5) * cell

    asg = best_r >= 0
    zc = zone_x[ixs]
    Rm = max(R, 1)
    gkey = ks * Rm + np.maximum(best_r, 0)
    n_keys = F * Rm
    g_drop = np.bincount(gkey[asg], drop[asg], n_keys)
    g_gain = np.bincount(gkey[asg], gain[asg], n_keys)
    g_dz = np.bincount(gkey[asg] * 3 + zc[asg], drop[asg], n_keys * 3).reshape(n_keys, 3)
    g_dx = np.bincount(gkey[asg], drop[asg] * pcx[asg], n_keys)
    g_dy = np.bincount(gkey[asg], drop[asg] * pcy[asg], n_keys)
    g_pre = np.full(n_keys, F - 1, np.int64)
    np.minimum.at(g_pre, gkey[asg], pre_f[asg])
    # Net intake per robot per PHASE (auto, transition, shift1..4, endgame),
    # handed back to the phase's runs in proportion to their drops (bulldozed
    # / spilled fuel appearing near the robot is not intake).
    ph = np.array([_phase_id(period[k], frames[int(vidx[k])].get("remaining"))
                   for k in range(F)], np.int64)
    sd, sg = g_drop.reshape(F, Rm), g_gain.reshape(F, Rm)
    n_ph = len(PHASES)
    w_net = np.zeros((n_ph, Rm))
    w_drop = np.zeros((n_ph, Rm))
    np.add.at(w_net, ph, sd - sg)
    np.add.at(w_drop, ph, sd)
    w_int = np.maximum(0.0, w_net)
    w_share = np.divide(w_int, w_drop, out=np.zeros_like(w_int), where=w_drop > 0)
    share = np.minimum(1.0, w_share[ph]).reshape(-1)      # per (frame, robot) key
    g_int = g_drop * share
    keys = np.flatnonzero((g_drop > 0) | (g_gain > 0))

    # cell credits of the intake (each dropped cell's share of its step's net)
    credit = np.where(asg, drop * share[gkey], 0.0)
    pickup_map = np.bincount(cidx, credit, ncell).reshape(ny, nx)
    # nobody's runs: net per cell per phase (endpoint noise of consecutive
    # unowned runs cancels), gains = landings, drops = unattributed
    un = ~asg
    u_net = np.bincount(ph[ks[un]] * ncell + cidx[un], (gain - drop)[un], n_ph * ncell)
    landing_map = np.maximum(0.0, u_net).reshape(n_ph, ny, nx).sum(axis=0)
    unattributed = float(np.maximum(0.0, -u_net).sum())
    robot_maps = (np.bincount(np.maximum(best_r, 0)[asg] * ncell + cidx[asg], credit[asg],
                              max(R, 1) * ncell).reshape(max(R, 1), ny, nx)
                  if R else np.zeros((0, ny, nx)))
    opp_zone = np.array([2 if rb.alliance == "blue" else 0 if rb.alliance == "red" else -1
                         for rb in robots] or [-1])
    is_steal = asg & (zc == opp_zone[np.maximum(best_r, 0)])
    steal_map = np.bincount(cidx[is_steal], credit[is_steal], ncell).reshape(ny, nx)

    # density targeting + dense share, on the frame before the robot arrived
    sk, sr = keys // Rm, keys % Rm
    pct = np.full(len(keys), np.nan)
    dense = np.zeros(len(keys))
    cxk = np.divide(g_dx[keys], g_drop[keys], out=np.full(len(keys), np.nan), where=g_drop[keys] > 0)
    cyk = np.divide(g_dy[keys], g_drop[keys], out=np.full(len(keys), np.nan), where=g_drop[keys] > 0)
    has_int = g_int[keys] > 0
    if has_int.any():
        kern = _disk_kernel(p["pickup_radius_m"], cell)
        LF = np.stack([local_density(M[f], kern) for f in range(F)])
        refs: dict = {}

        def ref(f):
            if f not in refs:
                obs = (C[f] >= REF_MIN_CONF) | (D[f] < 4.0 / 255.0)
                refs[f] = np.sort(LF[f][(LF[f] > HAS_FUEL_LOCAL) & obs])
            return refs[f]

        pre = g_pre[keys]
        for j in np.flatnonzero(has_int & np.isfinite(cxk)):
            f = int(pre[j])
            rr = ref(f)
            ix = min(nx - 1, max(0, int(cxk[j] / cell)))
            iy = min(ny - 1, max(0, int(cyk[j] / cell)))
            if len(rr):
                pct[j] = np.searchsorted(rr, LF[f, iy, ix] + 1e-6, side="right") / len(rr)
        sel = asg & (credit > 0)
        if sel.any():
            kpos = np.searchsorted(keys, gkey[sel])
            lf_c = LF[pre_f[sel], iys[sel], ixs[sel]]
            dense = np.bincount(kpos, credit[sel] * (lf_c >= DENSE_LOCAL), len(keys))

    def zmass(i):
        z = frames[int(vidx[i])].get("zones") or {}
        return {zn: float((z.get(zn) or {}).get("mass") or 0.0) for zn in ZONES}

    tele = [i for i in range(F) if period[i] == "teleop"]
    tdrop = 0.0
    if len(tele) >= 2:
        a, b = zmass(tele[0]), zmass(tele[-1])
        tdrop = sum(a.values()) - sum(b.values())

    return MatchHarvest(
        match_key=md.match_key, nx=nx, ny=ny, cell_m=cell, field_m=(float(L), float(W)),
        alliance_zone_x=az, ball_area_m2=p["ball_area_m2"], frame_idx=vidx, t=t,
        period=period, robots=robots, pos=pos,
        step_k=sk, step_r=sr, drop_m2=g_drop[keys], gain_m2=g_gain[keys],
        intake_m2=g_int[keys], zone_m2=g_dz[keys] * share[keys][:, None],
        cx=cxk, cy=cyk, pct=pct, dense_m2=dense,
        pickup_map=pickup_map, landing_map=landing_map, steal_map=steal_map,
        robot_maps=robot_maps, drop_total_m2=float(drop[asg].sum()) + unattributed,
        attributed_drop_m2=float(drop[asg].sum()), unattributed_m2=unattributed,
        zone_mass_start=zmass(0), zone_mass_end=zmass(F - 1),
        teleop_zone_mass_drop_m2=float(tdrop))


# ----------------------------------------------------------------- summaries
def robot_summary(h: MatchHarvest, r: int) -> dict:
    """Raw per-robot totals (m² and balls) for robot index ``r``."""
    m = h.step_r == r
    rb = h.robots[r]
    intake = h.intake_m2[m]
    per = np.array([h.period[k] for k in h.step_k[m]]) if m.any() else np.array([])
    z = h.zone_m2[m].sum(axis=0) if m.any() else np.zeros(3)
    side = {"own": 0.0, "neutral": 0.0, "opponent": 0.0}
    for zi in range(3):
        s = h.zone_side(zi, rb.alliance)
        if s:
            side[s] += float(z[zi])
    tot = float(intake.sum())
    pm = m & np.isfinite(h.pct) & (h.intake_m2 > 0)
    w = h.intake_m2[pm]
    b = h.ball_area_m2
    return {
        "intake_m2": tot, "intake_balls": tot / b,
        "auto_balls": float(intake[per == "auto"].sum()) / b if len(per) else 0.0,
        "teleop_balls": float(intake[per == "teleop"].sum()) / b if len(per) else 0.0,
        "own_balls": side["own"] / b, "neutral_balls": side["neutral"] / b,
        "steal_balls": side["opponent"] / b,
        "density_targeting": float((h.pct[pm] * w).sum() / w.sum()) if w.sum() > 0 else None,
        "dense_share": float(h.dense_m2[m].sum() / tot) if tot > 0 else None,
        "dense_m2": float(h.dense_m2[m].sum()),
        "pct_weight_m2": float(w.sum()), "pct_sum": float((h.pct[pm] * w).sum()),
        "n_pickups": int((intake / b >= MIN_PICKUP_BALLS).sum()),
    }


def pickup_events(h: MatchHarvest, min_balls: float = 0.0) -> list:
    """Per (step, robot) intake events for the playback timeline."""
    out = []
    for j in np.flatnonzero(h.intake_m2 > 0):
        balls = h.intake_m2[j] / h.ball_area_m2
        if balls < min_balls:
            continue
        rb = h.robots[int(h.step_r[j])]
        zi = int(np.argmax(h.zone_m2[j]))
        out.append({"t": round(float(h.t[int(h.step_k[j])]), 2), "team": rb.team,
                    "alliance": rb.alliance,
                    "x": round(float(h.cx[j]), 2) if np.isfinite(h.cx[j]) else None,
                    "y": round(float(h.cy[j]), 2) if np.isfinite(h.cy[j]) else None,
                    "balls": round(float(balls), 2), "zone": h.zone_side(zi, rb.alliance)})
    out.sort(key=lambda e: e["t"])
    return out


def alliance_cell(ix: int, iy: int, alliance: str, h: MatchHarvest, year: int = 2026) -> tuple:
    """Grid cell (ix, iy) of field cell (ix, iy) seen from ``alliance`` (own zone left)."""
    ax, ay = to_alliance((ix + 0.5) * h.cell_m, (iy + 0.5) * h.cell_m, alliance, year)
    return (min(h.nx - 1, max(0, int(ax // h.cell_m))),
            min(h.ny - 1, max(0, int(ay // h.cell_m))))


def phases(frames: list) -> list:
    """[{name, t0, t1}] for auto / transition / shift1..4 / endgame from frames'
    period + remaining (contiguous runs, in time order)."""
    out = []
    for fr in frames:
        t = fr.get("t_match")
        per = fr.get("period")
        if t is None or per not in ("auto", "teleop"):
            continue
        if per == "auto":
            name = "auto"
        elif fr.get("remaining") is not None:
            name = rebuilt2026.teleop_shift(float(fr["remaining"]))
        else:
            continue
        if out and out[-1]["name"] == name:
            out[-1]["t1"] = round(float(t), 2)
        else:
            out.append({"name": name, "t0": round(float(t), 2), "t1": round(float(t), 2)})
    return out


def path_length(tr) -> dict:
    """{"auto": m, "teleop": m, "all": m} driven along a cleaned motion Track
    (smoothed positions, never across a segment break or an invalid sample)."""
    out = {"auto": 0.0, "teleop": 0.0, "all": 0.0}
    if tr is None or len(tr) < 2:
        return out
    same = (tr.seg[1:] == tr.seg[:-1]) & (tr.seg[1:] >= 0)
    step = np.hypot(np.diff(tr.x), np.diff(tr.y))
    ok = same & np.isfinite(step)
    tele = tr.teleop[1:]
    out["teleop"] = float(step[ok & tele].sum())
    out["auto"] = float(step[ok & ~tele].sum())
    out["all"] = out["auto"] + out["teleop"]
    return out


def team_match_rows(md, h: Optional[MatchHarvest]) -> dict:
    """{team: per-match row} for every labelled robot of ``h`` — the numbers
    the fuel_harvest metric's per-match rows and the playback endpoint's
    ``team_totals`` both show. Raw (unrounded) values plus sums for pooling."""
    from web.scouting import ranking
    out = {}
    if h is None:
        return out
    for r, rb in enumerate(h.robots):
        if rb.team is None:
            continue
        s = robot_summary(h, r)
        tm = md.teams.get(rb.team)
        tr = ranking.cached_track(tm, rb.alliance or "blue", md.year, {}) if tm and tm.samples else None
        path = path_length(tr)
        tracked = ranking.valid_seconds(tr)
        s.update({"path_m": path["all"], "auto_path_m": path["auto"],
                  "teleop_path_m": path["teleop"], "tracked_s": tracked,
                  "balls_per_10m": 10.0 * s["intake_balls"] / path["all"] if path["all"] > 1.0 else None,
                  "balls_per_min": s["intake_balls"] / (tracked / 60.0) if tracked > 10.0 else None,
                  "steal_share": s["steal_balls"] / s["intake_balls"] if s["intake_balls"] > 0 else None})
        out[int(rb.team)] = s
    return out
