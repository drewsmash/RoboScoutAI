"""Shooting & passing (launch) detection via oriented inter-field ball-arc tracklets.

Pure NumPy + OpenCV (no PyTorch / YOLO) so it runs inside the live tracking job
(web/app.py), inside HUD post-rendering (web/hud_render.py), and standalone
offline (scripts/fuel_launch_bench.py, scripts/floor_fuel_run.py).

How it beats unoriented moving-yellow blob counting:
  1. Splits each woven interlaced frame into its two half-frames ``(f0, f1)``
     (1/60 s apart via ``bumper_register.split_fields``; falls back to
     consecutive distinct frames when a video is progressive).
  2. Extracts ball-sized yellow blobs that DISAPPEAR from ``f0`` and APPEAR in
     ``f1``, and links them into oriented airborne velocity vectors
     ``(u0, v0) -> (u1, v1)`` with ``(du, dv)``.
  3. Rejects hoppers & floor balls by requiring steep upward/arcing motion
     above robot boxes (not inside them) and horizontal direction aligned with
     the robot's 3-D projected target:
       * In own alliance zone (``ax <= alliance_zone_x + shoot_margin_m``):
         target = own 3-D HUB opening -> **shooting**.
       * Outside own alliance zone:
         target = own alliance zone -> **passing**.
  4. Resolves side-by-side teammates by backward-ray ownership (extrapolating
     each tracklet back to each robot's top edge) and merges evidence across
     main + corner views.
  5. Temporally smooths per-robot launch rate (~0.8 s window) to emit crisp
     per-frame shooting/passing states and volley intervals.
"""
from __future__ import annotations

import math
import time
from collections import deque
from dataclasses import asdict, dataclass
from typing import Mapping, Optional, Sequence

import cv2
import numpy as np

from web.field.floor_fuel import FloorFuelConfig, ViewSpec, perf_tick, score_yellow_fuel


@dataclass
class FuelLaunchConfig:
    # Airborne yellow chroma (slightly softer S/Lab-b than carpet fuel because
    # fast-moving balls blur against the dark arena background)
    hue_lo_0: float = 15.0
    hue_lo_1: float = 19.0
    hue_hi_1: float = 37.0
    hue_hi_0: float = 43.0
    sat_lo: float = 55.0
    sat_hi: float = 115.0
    val_lo: float = 65.0
    val_hi: float = 120.0
    lab_b_lo: float = 138.0
    lab_b_hi: float = 156.0
    lab_a_hi_1: float = 148.0
    lab_a_hi_0: float = 165.0

    # Inter-field motion & blob geometry
    motion_diff_min: float = 24.0     # max-channel |f1 - f0| to count as moving
    yellow_on_thresh: float = 0.32    # yellow prob in active field
    yellow_off_max: float = 0.18      # yellow prob in opposite field (truly moved away)
    blob_area_min_px: float = 8.0
    blob_area_max_px: float = 1200.0
    blob_max_aspect: float = 3.8
    # Link distance per 1/60 s field interval (scaled linearly by dt * 60)
    link_min_px: float = 4.0
    link_max_px: float = 68.0
    # Require upward or high-arcing motion (negative dv = moving UP in image)
    min_upward_px: float = 2.0        # per 1/60 s field when near robot top
    high_arc_min_speed_px: float = 5.5

    # Robot launch-corridor attribution & target alignment
    shoot_zone_margin_m: float = 0.85 # includes robots straddling alliance/hub line
    hub_z_m: float = 1.85             # 2026 REBUILT hub funnel rim height
    pass_target_z_m: float = 1.10
    corridor_up_m: float = 3.20       # 3-D height ceiling above floor for launch corridor
    corridor_up_mult: float = 2.4     # fallback pixel ceiling multiplier if 3-D proj fails
    corridor_fwd_mult: float = 1.35   # extend toward target side by 1.35 * box_w
    corridor_back_mult: float = 0.40  # slight margin behind robot
    dir_align_min_dx_px: float = 35.0 # enforce horizontal sign when target is >35 px off
    dir_align_tol_px: float = 4.0     # small tolerance for steep vertical launches

    # Temporal smoothing & volley extraction
    smooth_window_s: float = 0.85     # classical-only smoothing window
    net_smooth_window_s: float = 0.25 # LaunchNet already spans a 5-frame (~0.64 s) clip; avoid double-smoothing lag
    shoot_thresh: float = 0.22        # classical smoothed tracklets/sample threshold
    pass_thresh: float = 0.25
    net_shoot_thresh: float = 0.42    # calibrated streaming LaunchNet shooting threshold
    net_pass_thresh: float = 0.34     # calibrated streaming LaunchNet passing threshold
    high_hz_shoot_trigger: float = 0.24  # early trigger to crank up 60 Hz ball tracking
    high_hz_pass_trigger: float = 0.22
    defender_suppress_dist_m: float = 3.20  # suppress passing FP when guarding active opp shooter
    use_net: bool = True
    net_weights: str = "models/fuel_launch_net.pt"
    min_volley_s: float = 0.30
    merge_gap_s: float = 0.80

    def to_dict(self) -> dict:
        return asdict(self)


def _air_fuel_cfg(cfg: FuelLaunchConfig) -> FloorFuelConfig:
    return FloorFuelConfig(
        hue_lo_0=cfg.hue_lo_0, hue_lo_1=cfg.hue_lo_1,
        hue_hi_1=cfg.hue_hi_1, hue_hi_0=cfg.hue_hi_0,
        sat_lo=cfg.sat_lo, sat_hi=cfg.sat_hi,
        val_lo=cfg.val_lo, val_hi=cfg.val_hi,
        lab_b_lo=cfg.lab_b_lo, lab_b_hi=cfg.lab_b_hi,
        lab_a_hi_1=cfg.lab_a_hi_1, lab_a_hi_0=cfg.lab_a_hi_0,
    )


def _extract_blobs(mask_u8: np.ndarray, cfg: FuelLaunchConfig,
                   y_scale: float = 1.0, y_offset: float = 0.0) -> list[tuple[float, float, float]]:
    """Return ``[(u_full, v_full, area_full), ...]`` for ball-sized connected components.

    The detector itself goes through ``_extract_blobs_sparse`` (same blobs from
    the list of set pixels); this full-mask form is what it is tested against."""
    n, _labels, stats, centroids = cv2.connectedComponentsWithStats(mask_u8, connectivity=8)
    min_a = cfg.blob_area_min_px / y_scale
    max_a = cfg.blob_area_max_px / y_scale
    out = []
    for i in range(1, n):
        area = float(stats[i, cv2.CC_STAT_AREA])
        if area < min_a or area > max_a:
            continue
        bw = float(stats[i, cv2.CC_STAT_WIDTH])
        bh = float(stats[i, cv2.CC_STAT_HEIGHT]) * y_scale
        if min(bw, bh) < 1.0:
            continue
        if max(bw, bh) / min(bw, bh) > cfg.blob_max_aspect:
            continue
        out.append((
            float(centroids[i, 0]),
            float(centroids[i, 1]) * y_scale + y_offset,
            area * y_scale,
        ))
    return out


def sparse_components(ys: np.ndarray, xs: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """8-connected components of the pixels ``(ys[i], xs[i])`` of an otherwise
    empty mask: ``(area, width, height, centroids)`` per component, in the label
    order (and with the exact values) ``cv2.connectedComponentsWithStats`` gives
    for the full mask, background row left out. ``centroids`` is (N, 2) float64
    ``(x, y)`` in full-mask pixels. Each pixel is listed once.

    Labelling scans the whole image, and the moving-yellow masks hold a few
    hundred pixels scattered over a frame of a million. Components do not change
    when empty rows and columns are taken out, as long as a gap stays a gap, so
    the pixels are labelled on a small mask where every run of empty rows (or
    columns) is one row (column) wide. Area, box and centroid come from the real
    coordinates: OpenCV's centroid is ``double(sum of x) / area`` over integer
    sums, which is what is computed here. OpenCV labels in 2x2 blocks and numbers
    a component by its first block in raster order; the components are put in
    that order. (tests/test_fuel_step_speed.py holds all of it against OpenCV on
    full masks.)"""
    if len(xs) == 0:
        z = np.zeros(0, np.int32)
        return z, z, z, np.zeros((0, 2), np.float64)
    ys = np.asarray(ys, np.int64)
    xs = np.asarray(xs, np.int64)
    uy, iy = np.unique(ys, return_inverse=True)
    ux, ix = np.unique(xs, return_inverse=True)
    cy = np.zeros(len(uy), np.int64)
    cx = np.zeros(len(ux), np.int64)
    np.cumsum(np.minimum(np.diff(uy), 2), out=cy[1:])
    np.cumsum(np.minimum(np.diff(ux), 2), out=cx[1:])
    py, px = cy[iy], cx[ix]
    mask = np.zeros((int(cy[-1]) + 1, int(cx[-1]) + 1), np.uint8)
    mask[py, px] = 255
    n, labels = cv2.connectedComponents(mask, connectivity=8)
    k = n - 1
    lab = labels[py, px] - 1
    area = np.bincount(lab, minlength=k)
    sum_x = np.bincount(lab, weights=xs, minlength=k)      # exact: integers in float64
    sum_y = np.bincount(lab, weights=ys, minlength=k)
    by_label = np.argsort(lab, kind="stable")
    starts = np.zeros(k, np.int64)
    np.cumsum(area[:-1], out=starts[1:])
    xo, yo = xs[by_label], ys[by_label]
    width = np.maximum.reduceat(xo, starts) - np.minimum.reduceat(xo, starts) + 1
    height = np.maximum.reduceat(yo, starts) - np.minimum.reduceat(yo, starts) + 1
    block = (yo >> 1) * ((int(ux[-1]) >> 1) + 1) + (xo >> 1)
    order = np.argsort(np.minimum.reduceat(block, starts), kind="stable")
    area = area[order]
    a = area.astype(np.float64)
    centroids = np.empty((k, 2), np.float64)
    centroids[:, 0] = sum_x[order] / a
    centroids[:, 1] = sum_y[order] / a
    return (area.astype(np.int32), width[order].astype(np.int32),
            height[order].astype(np.int32), centroids)


def _extract_blobs_sparse(ys: np.ndarray, xs: np.ndarray, cfg: FuelLaunchConfig,
                          y_scale: float = 1.0, y_offset: float = 0.0) -> list[tuple[float, float, float]]:
    """``_extract_blobs`` of the mask whose set pixels are ``(ys, xs)``, without
    building or scanning the mask."""
    areas, widths, heights, centroids = sparse_components(ys, xs)
    min_a = cfg.blob_area_min_px / y_scale
    max_a = cfg.blob_area_max_px / y_scale
    out = []
    for i in range(len(areas)):
        area = float(areas[i])
        if area < min_a or area > max_a:
            continue
        bw = float(widths[i])
        bh = float(heights[i]) * y_scale
        if min(bw, bh) < 1.0:
            continue
        if max(bw, bh) / min(bw, bh) > cfg.blob_max_aspect:
            continue
        out.append((
            float(centroids[i, 0]),
            float(centroids[i, 1]) * y_scale + y_offset,
            area * y_scale,
        ))
    return out


class ProjectionMemo:
    """Remembers camera projections the fuel trackers ask for again and again.

    Between two analysis frames the 60 Hz ball tracker re-projects the same robot
    positions for every ball track on every field (a robot without a box needs 8
    projected corners). Each entry is the untouched result of the call it stands
    for, keyed by the calibration object and the exact arguments, so a hit is the
    value a fresh call returns. The 60 Hz tracker empties it at every analysis
    frame, so a calibration edited in place is picked up there."""

    def __init__(self, max_entries: int = 20000):
        self._d: dict = {}
        self.max_entries = int(max_entries)

    def clear(self) -> None:
        self._d.clear()

    def _put(self, key, val):
        if len(self._d) >= self.max_entries:
            self._d.clear()
        self._d[key] = val
        return val

    def fallback_box(self, cal, x: float, y: float,
                     image_size: Optional[tuple[int, int]] = None) -> Optional[list[float]]:
        """``project_robot_fallback_box(cal, x, y, image_size)`` (a fresh list)."""
        key = ("box", id(cal), x, y, image_size)
        try:
            box = self._d[key]
        except KeyError:
            box = project_robot_fallback_box(cal, x, y, image_size)
            box = self._put(key, None if box is None else tuple(box))
        return None if box is None else list(box)

    def visible(self, cal, point_xyz, margin_px, image_size) -> Optional[tuple]:
        """``cal.field_to_image_visible(point_xyz, margin_px=..., image_size=...)``."""
        key = ("uv", id(cal), tuple(point_xyz), margin_px, image_size)
        try:
            return self._d[key]
        except KeyError:
            return self._put(key, cal.field_to_image_visible(
                point_xyz, margin_px=margin_px, image_size=image_size))


def _score_yellow_pixels(bgr_flat: np.ndarray, cfg: FuelLaunchConfig) -> np.ndarray:
    """Fast yellow probability on an (N, 3) uint8 slice of moving pixels only."""
    n = len(bgr_flat)
    if n == 0:
        return np.zeros(0, np.float32)
    patch = bgr_flat.reshape(1, n, 3)
    return score_yellow_fuel(patch, _air_fuel_cfg(cfg)).reshape(n)


def ge_u8(arr: np.ndarray, thr: float) -> np.ndarray:
    """``arr >= thr`` for a uint8 array and any real threshold, as a bool array,
    compared in uint8. A Python float threshold makes NumPy widen the whole
    frame to float64 first; for integers ``x >= thr`` is ``x >= ceil(thr)``."""
    if thr <= 0:
        return np.ones(arr.shape, bool)
    if not thr <= 255:                   # above every uint8, or NaN
        return np.zeros(arr.shape, bool)
    return arr >= np.uint8(math.ceil(thr))


def _yellow_candidates(img: np.ndarray) -> np.ndarray:
    """Fast BGR superset of moving-yellow pixels: R>=55, G>=50, R>B+10, G>B+8
    (saturating differences), as a bool array."""
    b0, g0, r0 = cv2.split(img)
    return ((r0 >= np.uint8(55)) & (g0 >= np.uint8(50))
            & (cv2.subtract(r0, b0) >= np.uint8(10)) & (cv2.subtract(g0, b0) >= np.uint8(8)))


def _exceeds_by_more_than_14(d_inter: np.ndarray, d_edge: np.ndarray) -> np.ndarray:
    """``d_inter > d_edge + 14`` for two uint8 images without widening them: the
    saturating difference is above 14 exactly when the true one is."""
    return cv2.subtract(d_inter, d_edge) > np.uint8(14)


def _absdiff_max(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Bit-identical, ~19x faster OpenCV SIMD equivalent of ``cv2.absdiff(a, b).max(axis=2)``."""
    c0, c1, c2 = cv2.split(cv2.absdiff(a, b))
    return cv2.max(cv2.max(c0, c1), c2)


def is_duplicate_frame(a: Optional[np.ndarray], b: Optional[np.ndarray],
                       diff_px: int = 12, max_changed_frac: float = 0.01) -> bool:
    """True if ``b`` repeats ``a``'s camera image (an H.264 copy in a 30p-in-60p
    broadcast): fewer than ``max_changed_frac`` of the (8x strided) pixels change
    by more than ``diff_px``. Pass one camera view's crop; overlay graphics inside
    it (scoreboard, sponsor panels, captions) can animate at 60p while the camera
    repeats, so a max- or mean-based test misses copies. Main view, 2026cabl qm1
    + qm4: copies < 0.5% changed, real steps >= 2%."""
    if a is None or b is None or a.shape != b.shape:
        return False
    d = _absdiff_max(a[::8, ::8], b[::8, ::8])
    return float(np.count_nonzero(d > diff_px)) < max_changed_frac * d.size


def pick_motion_prev(cur: np.ndarray, prev1: Optional[np.ndarray],
                     prev2) -> Optional[np.ndarray]:
    """The frame to difference ``cur`` against for launch detection: frame fi-1,
    or fi-2 when fi-1 is a copy of ``cur``. ``prev2`` is the fi-2 view, None, or
    a function that returns it: it is only looked at when fi-1 does not do, so a
    caller can leave cutting that view out of the frame until then.

    In a 30p-in-60p broadcast every other frame repeats the one before it; when
    the sampled frame is the second of a pair, diffing it against fi-1 shows no
    motion at all and no launch can fire (2026cabl: 75-98% of samples; progressive,
    so LaunchNet uses this pair, not in-frame fields as on interlaced 2026cur). fi-2 is
    then the previous distinct frame, the same 1/30 s content step an undoubled
    pair gives, so callers keep the dt they already pass."""
    if prev1 is not None and not is_duplicate_frame(prev1, cur):
        return prev1
    if callable(prev2):
        prev2 = prev2()
    if prev2 is not None and not is_duplicate_frame(prev2, cur):
        return prev2
    return prev1


# A comb pixel only counts as interlacing if it also changed by this much since the
# previous frame (see is_interlaced_frame).
INTERLACE_MOTION_MIN = 12
# Inter-field difference a comb pixel needs (is_interlaced_frame / interlace_vote).
INTERLACE_COMB_DIFF_MIN = 24


def _moving_half_rows(bgr: np.ndarray, prev_bgr: np.ndarray, nh: int,
                      motion_min: int = INTERLACE_MOTION_MIN) -> tuple[np.ndarray, np.ndarray]:
    """(moving, motion): ``moving`` is a half-height uint8 0/1 mask, 1 where either
    scan line of the row pair changed by >= ``motion_min`` since ``prev_bgr``;
    ``motion`` is the full-height per-pixel change (``prev_bgr`` resized to ``bgr``)."""
    if prev_bgr.shape != bgr.shape:
        prev_bgr = cv2.resize(prev_bgr, (bgr.shape[1], bgr.shape[0]), interpolation=cv2.INTER_AREA)
    motion = _absdiff_max(prev_bgr, bgr)
    moving = (cv2.max(motion[0::2][:nh], motion[1::2][:nh]) >= motion_min).astype(np.uint8)
    return moving, motion


def _comb_mask(bgr: np.ndarray, nh: int, diff_min: int = INTERLACE_COMB_DIFF_MIN) -> np.ndarray:
    even = bgr[0::2]
    odd = bgr[1::2]
    e_mid = cv2.addWeighted(even[:nh], 0.5, even[1:nh + 1], 0.5, 0.0)
    d_inter = _absdiff_max(e_mid, odd[:nh])
    d_edge = _absdiff_max(even[:nh], even[1:nh + 1])
    return (ge_u8(d_inter, diff_min) & _exceeds_by_more_than_14(d_inter, d_edge)).astype(np.uint8)


def is_interlaced_frame(bgr: np.ndarray, min_comb_frac: float = 0.00015,
                        prev_bgr: Optional[np.ndarray] = None) -> bool:
    """Return True if ``bgr`` has genuine inter-field motion combing (30i woven
    into 60p), False if progressive (even & odd scanlines captured simultaneously).

    Pass ``prev_bgr`` (an earlier, different frame of the same view) whenever there
    is one: only comb pixels that also changed since it count. Real field combing
    appears only on things that move; static fine horizontal texture at scan-line
    pitch (bleacher slats, striped tape, LED panels, chair rails) combs the same in
    every frame. On 2026cabl qm48+ about 120 such pixels made 98-100% of progressive
    frames read as interlaced, so LaunchNet diffed two fields captured at the same
    instant, saw no motion and missed most shots."""
    nh = min(len(bgr[0::2]) - 1, len(bgr[1::2]))
    if nh < 4:
        return False
    comb = _comb_mask(bgr, nh)
    if prev_bgr is not None:
        comb &= _moving_half_rows(bgr, prev_bgr, nh)[0]
    er = cv2.erode(comb, np.ones((2, 3), np.uint8))
    return float(er.mean()) >= min_comb_frac


def interlace_vote(bgr: np.ndarray, prev_bgr: np.ndarray, min_comb_frac: float = 0.00015,
                   min_moving_frac: float = 0.002) -> Optional[bool]:
    """``is_interlaced_frame`` with ``prev_bgr``, or None when too little of the frame
    moved since ``prev_bgr`` to judge (a still scene shows no combing either way)."""
    nh = min(len(bgr[0::2]) - 1, len(bgr[1::2]))
    if nh < 4:
        return None
    moving = _moving_half_rows(bgr, prev_bgr, nh)[0]
    if float(moving.mean()) < min_moving_frac:
        return None
    comb = _comb_mask(bgr, nh) & moving
    return float(cv2.erode(comb, np.ones((2, 3), np.uint8)).mean()) >= min_comb_frac


def extract_field_tracklets(
    bgr: np.ndarray,
    cfg: FuelLaunchConfig,
    prev_bgr: Optional[np.ndarray] = None,
    dt_prev_s: float = 1.0 / 30.0,
    static_masks: Sequence = (),
    exclude_boxes: Sequence = (),
    info: Optional[dict] = None,
) -> tuple[list[tuple[float, float, float, float]], float]:
    """Extract oriented rising airborne ball tracklets ``[(u0, v0, du, dv), ...]``
    normalized to a 1/60 s field step, plus the actual ``dt_s`` used.

    With ``prev_bgr`` and an ``info`` dict, ``info["interlaced_vs_prev"]`` is set
    to the interlace decision made here: the value ``is_interlaced_frame(bgr,
    prev_bgr=prev_bgr)`` returns when ``cfg.motion_diff_min`` is that function's
    ``diff_min`` (INTERLACE_COMB_DIFF_MIN), so a caller need not run it again.

    Auto-detects interlaced 30i vs progressive 60p video via eroded vertical comb
    detection (``is_interlaced_frame``):
      * Interlaced: compares vertically aligned half-height fields ``(f0_mid, f1)``
        (1/60 s apart, zero ``warpAffine``).
      * Progressive: compares ``(prev_bgr, bgr)`` (1/60 s apart when fed adjacent
        60p frames, or ``dt_prev_s`` otherwise).
    """
    h, w = bgr.shape[:2]
    even = bgr[0::2]
    odd = bgr[1::2]
    nh = min(len(even) - 1, len(odd))
    use_interlaced = False
    f0_half = f1_half = diff_inter = motion = None
    if nh >= 4:
        f0_half = cv2.addWeighted(even[:nh], 0.5, even[1:nh + 1], 0.5, 0.0)
        f1_half = odd[:nh]
        diff_inter = _absdiff_max(f0_half, f1_half)
        if prev_bgr is None:
            use_interlaced = True
        else:
            d_edge = _absdiff_max(even[:nh], even[1:nh + 1])
            comb = (ge_u8(diff_inter, cfg.motion_diff_min)
                    & _exceeds_by_more_than_14(diff_inter, d_edge)).astype(np.uint8)
            # only combing on pixels that moved since prev_bgr (see is_interlaced_frame)
            moving, motion = _moving_half_rows(bgr, prev_bgr, nh)
            comb &= moving
            use_interlaced = float(cv2.erode(comb, np.ones((2, 3), np.uint8)).mean()) >= 0.00015
    if info is not None and prev_bgr is not None:
        info["interlaced_vs_prev"] = use_interlaced

    if use_interlaced and diff_inter is not None:
        a, b = f0_half, f1_half
        diff = diff_inter
        dt_s = 1.0 / 60.0
        y_scale, y_offset = 2.0, 1.0
        mh = nh
    else:
        a, b = prev_bgr, bgr
        if a.shape != b.shape:
            a = cv2.resize(a, (w, h), interpolation=cv2.INTER_AREA)
        diff = motion if motion is not None else _absdiff_max(a, b)
        dt_s = max(1.0 / 60.0, min(0.15, float(dt_prev_s)))
        y_scale, y_offset = 1.0, 0.0
        mh = h

    # Build exclusion mask at working resolution (overlay masks + FULL robot/person boxes)
    allow = np.ones((mh, w), np.uint8)
    inv_ys = 1.0 / y_scale
    for m in static_masks or ():
        mx, my, mw_m, mh_m = int(m[0]), int(m[1]), int(m[2]), int(m[3])
        ry0 = max(0, int((my - y_offset) * inv_ys))
        ry1 = min(mh, int((my + mh_m) * inv_ys) + 1)
        allow[ry0:ry1, max(0, mx):min(w, mx + mw_m)] = 0
    for box in exclude_boxes or ():
        if box is None or len(box) < 4:
            continue
        x1, y1, x2, y2 = int(box[0]), int(box[1]), int(box[2]), int(box[3])
        ry0 = max(0, int((y1 - y_offset) * inv_ys))
        ry1 = min(mh, int(y2 * inv_ys) + 1)
        allow[ry0:ry1, max(0, x1):min(w, x2)] = 0

    # Fast BGR yellow superset pre-filter: a moving yellow ball pixel in either `a` or `b`
    # always satisfies R>=55, G>=50, R>B+10, G>B+8; skips ~95% of non-yellow motion pixels!
    moving = ge_u8(diff, cfg.motion_diff_min) & (allow > 0)
    moving &= _yellow_candidates(a) | _yellow_candidates(b)
    my_i, mx_i = np.nonzero(moving)
    if len(mx_i) == 0:
        return [], dt_s

    pa_m = _score_yellow_pixels(a[my_i, mx_i], cfg)
    pb_m = _score_yellow_pixels(b[my_i, mx_i], cfg)

    on_a = (pa_m >= cfg.yellow_on_thresh) & (pb_m <= cfg.yellow_off_max)
    on_b = (pb_m >= cfg.yellow_on_thresh) & (pa_m <= cfg.yellow_off_max)
    blobs_a = _extract_blobs_sparse(my_i[on_a], mx_i[on_a], cfg, y_scale=y_scale, y_offset=y_offset)
    blobs_b = _extract_blobs_sparse(my_i[on_b], mx_i[on_b], cfg, y_scale=y_scale, y_offset=y_offset)
    if not blobs_a or not blobs_b:
        return [], dt_s

    scale = dt_s * 60.0
    d_min = cfg.link_min_px * scale
    d_max = cfg.link_max_px * scale

    ba = np.array(blobs_a, np.float64)
    bb = np.array(blobs_b, np.float64)
    du_mat = bb[None, :, 0] - ba[:, 0:1]
    dv_mat = bb[None, :, 1] - ba[:, 1:2]
    dist_mat = np.hypot(du_mat, dv_mat)

    pairs = []
    for i in range(len(ba)):
        js = np.nonzero((dist_mat[i] >= d_min) & (dist_mat[i] <= d_max))[0]
        if len(js) == 0:
            continue
        for j in js.tolist():
            ar = max(ba[i, 2], bb[j, 2]) / max(min(ba[i, 2], bb[j, 2]), 1.0)
            if ar <= 4.5:
                pairs.append((float(dist_mat[i, j]), i, j))
    pairs.sort(key=lambda x: x[0])

    used_a, used_b = set(), set()
    tracklets: list[tuple[float, float, float, float]] = []
    inv_scale = 1.0 / max(scale, 1e-3)
    for _d, i, j in pairs:
        if i in used_a or j in used_b:
            continue
        used_a.add(i)
        used_b.add(j)
        u0, v0 = float(ba[i, 0]), float(ba[i, 1])
        du = float(du_mat[i, j]) * inv_scale
        dv = float(dv_mat[i, j]) * inv_scale
        # Strictly require rising upward motion (rejects falling balls & rolling floor balls!)
        if dv <= -cfg.min_upward_px:
            tracklets.append((u0, v0, du, dv))

    return tracklets, dt_s


def project_robot_fallback_box(
    cal,
    x: float,
    y: float,
    image_size: Optional[tuple[int, int]] = None,
    half_size_m: float = 0.42,
    height_m: float = 0.85,
) -> Optional[list[float]]:
    """Project a 3-D robot bounding prism into image coords when its 2-D box is
    temporarily occluded/ghosted (so arcs rising ABOVE the robot are still caught)."""
    w, h = image_size or cal.image_size
    pts = []
    for dx in (-half_size_m, half_size_m):
        for dy in (-half_size_m, half_size_m):
            for dz in (0.0, height_m):
                uv = cal.field_to_image_visible((x + dx, y + dy, dz), margin_px=20.0, image_size=(w, h))
                if uv is not None:
                    pts.append(uv)
    if len(pts) < 4:
        return None
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    x1, x2 = max(0.0, min(xs)), min(float(w), max(xs))
    y1, y2 = max(0.0, min(ys)), min(float(h), max(ys))
    if (x2 - x1) < 12.0 or (y2 - y1) < 12.0:
        return None
    return [x1, y1, x2, y2]


def _hub_targets_2026(field_dims: tuple, prisms: Sequence, hub_z_m: float) -> dict[str, tuple[float, float, float]]:
    L, W = float(field_dims[0]), float(field_dims[1])
    out = {
        "blue": (4.62, W * 0.5, hub_z_m),
        "red": (L - 4.62, W * 0.5, hub_z_m),
    }
    for pr in prisms or ():
        c = np.asarray(pr.footprint, float).mean(axis=0)
        if c[0] < L * 0.5:
            out["blue"] = (float(c[0]), float(c[1]), hub_z_m)
        else:
            out["red"] = (float(c[0]), float(c[1]), hub_z_m)
    return out


class FuelLaunchDetector:
    """Multi-camera per-robot shooting & passing detector."""

    def __init__(self, field_dims: tuple, views: Sequence[ViewSpec],
                 cfg: Optional[FuelLaunchConfig] = None,
                 prisms: Sequence = (),
                 alliance_zone_x: Optional[float] = None):
        self.L, self.W = float(field_dims[0]), float(field_dims[1])
        self.cfg = cfg or FuelLaunchConfig()
        self.views: dict[str, ViewSpec] = {v.name: v for v in views}
        self.alliance_zone_x = (
            float(alliance_zone_x) if alliance_zone_x is not None else 4.03
        )
        self.hub_targets = _hub_targets_2026((self.L, self.W), prisms, self.cfg.hub_z_m)

        self._prev_frames: dict[str, tuple[float, np.ndarray]] = {}
        # robot_key -> deque of (t_s, shoot_score, pass_score, net_prob_or_none)
        self._history: dict[str, deque] = {}
        self._last_states: dict[str, dict] = {}
        self._last_tracklets: dict[str, list] = {}
        self._net_buf: deque = deque(maxlen=5)
        # (robot key, alliance fallback) -> what the current ``_net_buf`` gives that
        # robot: its clip and the buffer-only scalars, or None (under 2 frames).
        # Emptied on every buffer append, so an entry is reused only on the
        # frames between two appends (every other frame at 10 Hz analysis).
        self._net_clip_cache: dict = {}
        self._net_last_t: float = -1e9
        self._net_model = None
        self._net_device = None
        self.perf: Optional[dict] = None    # seconds per part (floor_fuel.perf_tick)
        self._load_net_if_available()

    def _load_net_if_available(self) -> None:
        if not self.cfg.use_net or not self.cfg.net_weights:
            return
        from pathlib import Path
        p = Path(self.cfg.net_weights)
        if not p.is_absolute():
            p = Path(__file__).resolve().parents[2] / p
        if not p.is_file():
            return
        try:
            import torch
            from web.field.fuel_launch_net import make_launch_net
            dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            ckpt = torch.load(str(p), map_location=dev, weights_only=True)
            model = make_launch_net().to(dev)
            model.load_state_dict(ckpt["state_dict"])
            model.eval()
            self._net_model = model
            self._net_device = dev
        except Exception:
            self._net_model = None
            self._net_device = None

    def reset(self) -> None:
        self._prev_frames.clear()
        self._history.clear()
        self._last_states.clear()
        self._last_tracklets.clear()
        self._net_buf.clear()
        self._net_clip_cache.clear()
        self._net_last_t = -1e9

    def _robot_target_3d(self, alliance: str, x: float, y: float) -> tuple[str, tuple[float, float, float]]:
        """Return ``(candidate_kind, target_xyz)`` from 2026 REBUILT rules."""
        ax = x if alliance == "blue" else (self.L - x)
        if ax <= self.alliance_zone_x + self.cfg.shoot_zone_margin_m:
            return "shooting", self.hub_targets.get(alliance, (4.62, self.W * 0.5, self.cfg.hub_z_m))
        # Passing / feeding from neutral or opponent zone back toward own alliance zone
        tx = self.alliance_zone_x * 0.55 if alliance == "blue" else (self.L - self.alliance_zone_x * 0.55)
        return "passing", (tx, y, self.cfg.pass_target_z_m)

    def _attribute_view(
        self,
        vspec: ViewSpec,
        tracklets: list[tuple[float, float, float, float]],
        robots: Sequence[dict],
    ) -> dict[str, tuple[float, float]]:
        """Attribute view tracklets to robots, returning ``{key: (shoot_score, pass_score)}``."""
        cfg = self.cfg
        cal = vspec.cal
        w, h = cal.image_size
        scores: dict[str, list[float]] = {r["key"]: [0.0, 0.0] for r in robots}
        if not tracklets or not robots:
            return {k: (0.0, 0.0) for k in scores}

        # Precompute each robot's launch corridor and target projection in this view
        rcands = []
        for r in robots:
            box = r.get("box")
            if box is None or len(box) < 4:
                continue
            x1, y1, x2, y2 = float(box[0]), float(box[1]), float(box[2]), float(box[3])
            bw, bh = max(8.0, x2 - x1), max(8.0, y2 - y1)
            rcx = 0.5 * (x1 + x2)
            rtop = y1

            alliance = str(r.get("alliance") or "blue")
            rx, ry = float(r["x"]), float(r["y"])
            kind, tgt3 = self._robot_target_3d(alliance, rx, ry)
            tgt_uv = cal.field_to_image_visible(tgt3, margin_px=600.0, image_size=(w, h))
            if tgt_uv is not None:
                dx_tgt = tgt_uv[0] - rcx
            else:
                # Fallback horizontal sign from field side in main view
                dx_tgt = (-100.0 if alliance == "blue" else 100.0) if not vspec.is_corner else 0.0

            # Asymmetric corridor skewed toward target direction, with 3-D height ceiling
            if dx_tgt >= 0:
                cx1 = x1 - cfg.corridor_back_mult * bw
                cx2 = x2 + cfg.corridor_fwd_mult * bw
            else:
                cx1 = x1 - cfg.corridor_fwd_mult * bw
                cx2 = x2 + cfg.corridor_back_mult * bw
            ceil_uv = cal.field_to_image_visible((rx, ry, cfg.corridor_up_m), margin_px=200.0, image_size=(w, h))
            cy1_px = max(0.0, y1 - cfg.corridor_up_mult * bh)
            cy1 = max(cy1_px, float(ceil_uv[1])) if (ceil_uv is not None and ceil_uv[1] < y1 - 15.0) else cy1_px
            cy2 = y1 + 0.05 * bh
            ax = rx if alliance == "blue" else (self.L - rx)
            in_opp_zone = ax > (self.L - self.alliance_zone_x - 0.5)
            rcands.append({
                "key": r["key"], "kind": kind, "rcx": rcx, "rtop": rtop,
                "bw": bw, "bh": bh, "dx_tgt": dx_tgt, "in_opp_zone": in_opp_zone,
                "corr": (cx1, cy1, cx2, cy2),
            })

        if not rcands:
            return {k: (0.0, 0.0) for k in scores}

        # Each tracklet votes for AT MOST ONE robot (nearest backward-ray owner)
        for u0, v0, du, dv in tracklets:
            best_key = None
            best_kind = None
            best_dist = 1e9
            best_weight = 0.0

            for rc in rcands:
                cx1, cy1, cx2, cy2 = rc["corr"]
                if not (cx1 <= u0 <= cx2 and cy1 <= v0 <= cy2):
                    continue
                # Must be rising upward near robot, or clearly above robot moving fast
                above_top = rc["rtop"] - v0
                if above_top < 0.35 * rc["bh"] and dv > -cfg.min_upward_px:
                    continue
                # Horizontal direction must align with target when target is off to one side
                dx_tgt = rc["dx_tgt"]
                if abs(dx_tgt) >= cfg.dir_align_min_dx_px:
                    sgn = 1.0 if dx_tgt > 0 else -1.0
                    if du * sgn < -cfg.dir_align_tol_px:
                        continue
                # Backward-ray ownership: trace (u0, v0) backward along (du, dv) to row y = rtop
                if dv < -1.0 and v0 < rc["rtop"]:
                    s = (rc["rtop"] - v0) / (-dv)
                    s = min(s, 18.0)
                    u_launch = u0 - du * s
                else:
                    u_launch = u0
                d_norm = abs(u_launch - rc["rcx"]) / max(rc["bw"], 20.0)
                if d_norm > 1.75:
                    continue
                # Prefer closer ray alignment + closer vertical proximity to robot top;
                # give shooting robots in their own alliance zone a tie-breaker over
                # passing candidates so nearby defenders don't steal their shots.
                shoot_bonus = -0.45 if rc["kind"] == "shooting" else 0.0
                cost = d_norm + 0.15 * max(0.0, above_top) / max(rc["bh"], 20.0) + shoot_bonus
                if cost < best_dist:
                    best_dist = cost
                    best_key = rc["key"]
                    best_kind = rc["kind"]
                    best_weight = 1.0 if dv <= -cfg.min_upward_px else 0.55

            if best_key is not None:
                if best_kind == "shooting":
                    scores[best_key][0] += best_weight
                else:
                    scores[best_key][1] += best_weight

        return {k: (v[0], v[1]) for k, v in scores.items()}

    def _build_net_clip(self, rk, rcur: dict, v_main: ViewSpec, main_wh: tuple,
                        static_masks: Sequence) -> Optional[tuple]:
        """One robot's LaunchNet input from the current ``_net_buf``:
        ``(clip, hub_rim_suppress, box_height, has_real_box, mean_clip_t)``, or
        None when the robot is in fewer than 2 buffered frames."""
        from web.field.fuel_launch_net import build_launch_clip
        mw, mh = main_wh
        frs, pfrs, rbs, obs, ts_clip, meta_clip = [], [], [], [], [], []
        for item in self._net_buf:
            rr = item["by_r"].get(rk)
            if rr is None:
                continue
            frs.append(item["bgr"])
            pfrs.append(item["prev_bgr"])
            rbs.append(rr["box"])
            obs.append([b for b in item["other"] if b != rr["box"]])
            ts_clip.append(float(item["t"]))
            meta_clip.append(rr)
        if len(frs) < 2:
            return None
        mid = len(frs) // 2
        rmid = meta_clip[mid]
        al = str(rmid.get("alliance") or rcur.get("alliance") or "blue")
        rx, ry = float(rmid["x"]), float(rmid["y"])
        kd_mid, tgt3 = self._robot_target_3d(al, rx, ry)
        tgt_uv = v_main.cal.field_to_image_visible(tgt3, margin_px=600.0, image_size=(mw, mh))
        rcx = 0.5 * (rbs[mid][0] + rbs[mid][2])
        bh = max(16.0, rbs[mid][3] - rbs[mid][1])
        dx_tgt = (tgt_uv[0] - rcx) if tgt_uv is not None else (-100.0 if al == "blue" else 100.0)
        clip = build_launch_clip(frs, rbs, dx_tgt, other_boxes_per_frame=obs,
                                 static_masks=static_masks, cfg=self.cfg,
                                 prev_frames_bgr=pfrs)
        # Hub-front overhead suppression: when a robot is parked directly in front of
        # its own Hub (<= 2.2 m), teammates' shots from behind the Hub or far corners
        # arrive at the Hub rim in the upper/forward half of the canonical 96x96 crop
        # while the immediate chassis-exit zone (y=42..68, x=12..49) has little motion.
        suppress = False
        if kd_mid == "shooting":
            d_hub = math.hypot(rx - float(tgt3[0]), ry - float(tgt3[1]))
            if d_hub <= 2.20:
                mov_y = clip[:10]
                near_exit = float(mov_y[:, 42:68, 12:49].sum()) / 255.0
                far_zone = (
                    float(mov_y[:, :42, :].sum())
                    + float(mov_y[:, 42:68, 49:].sum())
                ) / 255.0
                if far_zone >= 150.0 and (near_exit / (near_exit + far_zone)) < 0.22:
                    suppress = True
        has_real = 0.0 if rmid.get("fallback") else 1.0
        return clip, suppress, bh, has_real, float(np.mean(ts_clip))

    def update(
        self,
        t_s: float,
        view_frames: Mapping[str, np.ndarray],
        robots_by_view: Mapping[str, Sequence[dict]],
        person_boxes: Optional[Mapping[str, Sequence]] = None,
        all_robot_boxes: Optional[Mapping[str, Sequence]] = None,
        prev_view_frames: Optional[Mapping[str, np.ndarray]] = None,
        prev_dt_s: Optional[float] = None,
    ) -> dict[str, dict]:
        """Process one multi-view frame and return per-robot smoothed launch state.

        ``robots_by_view[view_name]`` is a list of dicts:
        ``{"key": team_or_slot, "alliance": "red"|"blue", "x": m, "y": m, "box": [x1,y1,x2,y2]}``.
        Optionally pass ``prev_view_frames`` (e.g. ``frame[fi - 1]`` at ``prev_dt_s = 1/60``)
        so progressive 60p videos get exact 1/60 s motion pairs identical to interlaced 30i.
        """
        person_boxes = person_boxes or {}
        all_robot_boxes = all_robot_boxes or {}
        prev_view_frames = prev_view_frames or {}
        per_robot_shoot: dict[str, float] = {}
        per_robot_pass: dict[str, float] = {}
        robot_meta: dict[str, tuple[float, float, str]] = {}
        self._last_tracklets = {}
        # Main view's interlace decision against the caller's previous frame, when
        # the tracklet pass below already made it on the same two images.
        main_inter_vs_prev: Optional[bool] = None

        for vname, bgr in view_frames.items():
            vspec = self.views.get(vname)
            if vspec is None or bgr is None:
                continue
            w, h = vspec.cal.image_size
            if bgr.shape[1] != w or bgr.shape[0] != h:
                bgr = cv2.resize(bgr, (w, h), interpolation=cv2.INTER_AREA)

            prev_from_caller = vname in prev_view_frames and prev_view_frames[vname] is not None
            if prev_from_caller:
                prev_bgr = prev_view_frames[vname]
                if prev_bgr.shape[1] != w or prev_bgr.shape[0] != h:
                    prev_bgr = cv2.resize(prev_bgr, (w, h), interpolation=cv2.INTER_AREA)
                dt_prev = float(prev_dt_s) if prev_dt_s is not None else (1.0 / 60.0)
            else:
                prev = self._prev_frames.get(vname)
                prev_bgr = prev[1] if prev is not None else None
                dt_prev = (float(t_s) - prev[0]) if prev is not None else (1.0 / 30.0)
            self._prev_frames[vname] = (float(t_s), bgr)

            rlist = list(robots_by_view.get(vname) or ())
            for r in rlist:
                robot_meta[r["key"]] = (float(r["x"]), float(r["y"]), str(r.get("alliance") or "blue"))
                per_robot_shoot.setdefault(r["key"], 0.0)
                per_robot_pass.setdefault(r["key"], 0.0)

            excl = list(person_boxes.get(vname) or ())
            if vname in all_robot_boxes:
                excl.extend(all_robot_boxes[vname])
            else:
                excl.extend(r["box"] for r in rlist if r.get("box") is not None)

            static_masks = list(getattr(vspec.cal, "masks", ()) or ()) + list(vspec.masks or ())
            _t = time.perf_counter()
            tl_info: dict = {}
            tracklets, _dt = extract_field_tracklets(
                bgr, self.cfg, prev_bgr=prev_bgr, dt_prev_s=dt_prev,
                static_masks=static_masks, exclude_boxes=excl, info=tl_info,
            )
            if (vname == "main" and prev_from_caller
                    and self.cfg.motion_diff_min == INTERLACE_COMB_DIFF_MIN):
                main_inter_vs_prev = tl_info.get("interlaced_vs_prev")
            _t = perf_tick(self.perf, "launch.tracklets", _t)
            self._last_tracklets[vname] = tracklets
            v_scores = self._attribute_view(vspec, tracklets, rlist)
            perf_tick(self.perf, "launch.attribute", _t)
            for rk, (sc_s, sc_p) in v_scores.items():
                # Take max across views (main + corners) so occluded-in-main shots still fire
                per_robot_shoot[rk] = max(per_robot_shoot.get(rk, 0.0), sc_s)
                per_robot_pass[rk] = max(per_robot_pass.get(rk, 0.0), sc_p)

        # Optional batched LaunchNet scoring on the rolling 5-frame main-view buffer
        net_probs: dict[str, float] = {}
        net_lags: dict[str, float] = {}
        main_real_keys: set[str] = set()
        corner_real_keys: set[str] = set()
        for vn, rlist_v in robots_by_view.items():
            for r in rlist_v or ():
                if r.get("box") is not None:
                    if vn == "main":
                        main_real_keys.add(str(r["key"]))
                    else:
                        corner_real_keys.add(str(r["key"]))
        real_box_keys = main_real_keys | corner_real_keys

        _t = time.perf_counter()
        if self._net_model is not None and "main" in view_frames and "main" in self.views:
            v_main = self.views["main"]
            mw, mh = v_main.cal.image_size
            mbgr = view_frames["main"]
            if mbgr.shape[1] != mw or mbgr.shape[0] != mh:
                mbgr = cv2.resize(mbgr, (mw, mh), interpolation=cv2.INTER_AREA)
            main_rlist = list(robots_by_view.get("main") or ())
            main_by_r = {}
            for r in main_rlist:
                box = r.get("box")
                if box is None:
                    box = project_robot_fallback_box(v_main.cal, float(r["x"]), float(r["y"]), (mw, mh))
                if box is not None:
                    main_by_r[r["key"]] = {**r, "box": box}
            # Also backfill robots seen in other views (or meta) that were occluded in main
            for rk, (rx, ry, al) in robot_meta.items():
                if rk not in main_by_r:
                    fb = project_robot_fallback_box(v_main.cal, rx, ry, (mw, mh))
                    if fb is not None:
                        main_by_r[rk] = {"key": rk, "alliance": al, "x": rx, "y": ry, "box": fb, "fallback": True}
            main_other = list(all_robot_boxes.get("main") or [r["box"] for r in main_rlist if r.get("box") is not None])
            main_other.extend(person_boxes.get("main") or ())
            main_prev = prev_view_frames.get("main")
            if main_prev is not None and (main_prev.shape[1] != mw or main_prev.shape[0] != mh):
                main_prev = cv2.resize(main_prev, (mw, mh), interpolation=cv2.INTER_AREA)
            if main_prev is None:
                main_is_inter = True
            elif main_inter_vs_prev is not None:
                # extract_field_tracklets ran this very test on (mbgr, main_prev)
                main_is_inter = main_inter_vs_prev
            else:
                main_is_inter = is_interlaced_frame(mbgr, prev_bgr=main_prev)
            if (float(t_s) - self._net_last_t) >= 0.16 or not self._net_buf:
                self._net_buf.append({
                    "t": float(t_s),
                    "bgr": mbgr, "prev_bgr": (None if main_is_inter else main_prev),
                    "by_r": main_by_r, "other": main_other,
                })
                self._net_last_t = float(t_s)
                self._net_clip_cache.clear()    # clips are a function of the buffer
            _t = perf_tick(self.perf, "launch.net_prep", _t)
            if len(self._net_buf) >= 2 and main_by_r:
                import torch
                static_masks = list(getattr(v_main.cal, "masks", ()) or ()) + list(v_main.masks or ())
                clips, scs, keys, lags, hub_rim_suppress = [], [], [], [], []
                for rk, rcur in main_by_r.items():
                    # Everything but the classical score and the lag depends only
                    # on the buffer (and on rcur's alliance as a fallback).
                    ck = (rk, rcur.get("alliance"))
                    if ck in self._net_clip_cache:
                        cached = self._net_clip_cache[ck]
                    else:
                        cached = self._net_clip_cache[ck] = self._build_net_clip(
                            rk, rcur, v_main, (mw, mh), static_masks)
                    if cached is None:
                        continue
                    clip, suppress, bh, has_real, mean_t = cached
                    clips.append(clip)
                    hub_rim_suppress.append(suppress)
                    cl_max = min(max(per_robot_shoot.get(rk, 0.0), per_robot_pass.get(rk, 0.0)), 3.0) / 3.0
                    scs.append([0.0, 0.0, 0.0, 0.0, min(bh / 300.0, 1.0), has_real, cl_max, 0.0])
                    keys.append(rk)
                    lags.append(max(0.0, float(t_s) - mean_t))
                _t = perf_tick(self.perf, "launch.net_clips", _t)
                if clips:
                    with torch.no_grad():
                        xb = torch.from_numpy(np.stack(clips).astype(np.float32) / 255.0).to(self._net_device)
                        sb = torch.from_numpy(np.array(scs, np.float32)).to(self._net_device)
                        ps = torch.sigmoid(self._net_model(xb, sb)).cpu().numpy()
                    for rk, p, lag, sup in zip(keys, ps.tolist(), lags, hub_rim_suppress):
                        pf = float(p) * (0.25 if sup else 1.0)
                        net_probs[rk] = pf
                        net_lags[rk] = float(lag)
                    _t = perf_tick(self.perf, "launch.net_forward", _t)

        # Update rolling temporal window per robot (avoid double-smoothing LaunchNet's 5-frame clip)
        use_net_scoring = self._net_model is not None
        win = float(self.cfg.net_smooth_window_s if use_net_scoring else self.cfg.smooth_window_s)
        s_thr = self.cfg.net_shoot_thresh if use_net_scoring else self.cfg.shoot_thresh
        p_thr = self.cfg.net_pass_thresh if use_net_scoring else self.cfg.pass_thresh

        raw_scores: dict[str, tuple[float, float, str, tuple[float, float, float], float]] = {}
        for rk, (rx, ry, alliance) in robot_meta.items():
            kind, tgt3 = self._robot_target_3d(alliance, rx, ry)
            hist = self._history.setdefault(rk, deque())
            if rk in net_probs:
                ns = net_probs[rk] if kind == "shooting" else 0.0
                np_ = net_probs[rk] if kind == "passing" else 0.0
                # If robot is occluded in main (fallback box) but clearly seen in a corner camera,
                # allow classical corner-view tracklets to rescue the occluded main LaunchNet score.
                if str(rk) in corner_real_keys and str(rk) not in main_real_keys:
                    ns = max(ns, min(1.0, per_robot_shoot.get(rk, 0.0) * 0.55))
                    np_ = max(np_, min(1.0, per_robot_pass.get(rk, 0.0) * 0.55))
                hist.append((float(t_s), ns, np_))
            elif not use_net_scoring:
                hist.append((float(t_s), per_robot_shoot.get(rk, 0.0), per_robot_pass.get(rk, 0.0)))
            else:
                # Corner-only robot when LaunchNet is active: soft-map classical score to [0, 1]
                cs = min(1.0, per_robot_shoot.get(rk, 0.0) * 0.55)
                cp = min(1.0, per_robot_pass.get(rk, 0.0) * 0.55)
                hist.append((float(t_s), cs, cp))
            while hist and (float(t_s) - hist[0][0]) > win:
                hist.popleft()
            mean_s = float(np.mean([h[1] for h in hist]))
            mean_p = float(np.mean([h[2] for h in hist]))
            win_lag = 0.5 * (float(t_s) - float(hist[0][0])) if len(hist) >= 2 else 0.0
            eff_lag = net_lags.get(rk, 0.0) + win_lag
            raw_scores[rk] = (mean_s, mean_p, kind, tgt3, eff_lag)

        # Opponent-zone defender-conflict filter: suppress passing FP when a robot
        # deep inside the opponent's alliance zone is near an active opponent shooter.
        active_shooters = [
            (rk, robot_meta[rk][0], robot_meta[rk][1], robot_meta[rk][2])
            for rk, (ms, _mp, _kd, _t3, _lg) in raw_scores.items()
            if ms >= s_thr * 0.65
        ]
        states: dict[str, dict] = {}
        for rk, (rx, ry, alliance) in robot_meta.items():
            mean_s, mean_p, kind, tgt3, eff_lag = raw_scores[rk]
            ax = rx if alliance == "blue" else (self.L - rx)
            if kind == "passing" and ax > (self.L - self.alliance_zone_x - 0.8) and mean_p > 0.0:
                if any(
                    sal != alliance and math.hypot(rx - sx, ry - sy) <= self.cfg.defender_suppress_dist_m
                    for _sk, sx, sy, sal in active_shooters
                ):
                    mean_p *= 0.20
            action = "idle"
            if mean_s >= s_thr and mean_s >= mean_p:
                action = "shooting"
            elif mean_p >= p_thr:
                action = "passing"
            hub_t = self.hub_targets.get(alliance, (4.625, self.W * 0.5, 1.85))
            d_hub = math.hypot(rx - float(hub_t[0]), ry - float(hub_t[1]))
            states[rk] = {
                "robot": rk,
                "alliance": alliance,
                "x": round(rx, 2),
                "y": round(ry, 2),
                "shoot_score": round(mean_s, 3),
                "pass_score": round(mean_p, 3),
                "action": action,
                "target": [round(tgt3[0], 2), round(tgt3[1], 2)],
                "t_lag_s": round(eff_lag, 3),
                "has_box": bool(str(rk) in real_box_keys),
                "dist_hub_m": round(d_hub, 2),
            }
        self._last_states = states
        perf_tick(self.perf, "launch.smooth", _t)
        return states

    def needs_high_hz(self) -> bool:
        """Return True when any robot is actively launching or near the launch
        threshold so the caller can crank up ball tracking to 60 Hz."""
        use_net = self._net_model is not None
        s_trig = self.cfg.high_hz_shoot_trigger if use_net else (self.cfg.shoot_thresh * 0.7)
        p_trig = self.cfg.high_hz_pass_trigger if use_net else (self.cfg.pass_thresh * 0.7)
        for st in self._last_states.values():
            if st.get("action") in ("shooting", "passing"):
                return True
            if float(st.get("shoot_score") or 0.0) >= s_trig:
                return True
            if float(st.get("pass_score") or 0.0) >= p_trig:
                return True
        return False

    def active_radar_actions(self) -> list[dict]:
        """Currently active shooting/passing robots for Radar arc rendering."""
        return [
            st for st in self._last_states.values()
            if st.get("action") in ("shooting", "passing")
        ]


def extract_volleys(timeline: Sequence[tuple[float, dict[str, dict]]],
                    min_volley_s: float = 0.30,
                    merge_gap_s: float = 0.80,
                    compensate_lag: bool = True,
                    field_dims: tuple[float, float] = (16.541, 8.069)) -> list[dict]:
    """Collapse per-frame robot states into clean shooting/passing volley intervals,
    preserving robot locations throughout each volley."""
    L, W = float(field_dims[0]), float(field_dims[1])
    by_robot: dict[str, list[tuple[float, dict]]] = {}
    for t_s, st_map in timeline:
        for rk, st in st_map.items():
            if st.get("action") in ("shooting", "passing"):
                by_robot.setdefault(rk, []).append((float(t_s), st))

    volleys = []
    for rk, pts in sorted(by_robot.items()):
        pts.sort(key=lambda p: p[0])
        cur = None
        for t, st in pts:
            act = st["action"]
            score = float(st["shoot_score"] if act == "shooting" else st["pass_score"])
            lag = float(st.get("t_lag_s") or 0.0) if compensate_lag else 0.0
            if cur is not None and cur["action"] == act and (t - cur["t_end"]) <= merge_gap_s:
                cur["t_end"] = t
                cur["scores"].append(score)
                cur["lags"].append(lag)
                cur["ts"].append(t)
                cur["xs"].append(float(st["x"]))
                cur["ys"].append(float(st["y"]))
            else:
                if cur is not None:
                    volleys.append(cur)
                cur = {
                    "robot": rk, "alliance": st["alliance"], "action": act,
                    "t_start": t, "t_end": t, "scores": [score], "lags": [lag],
                    "ts": [t], "xs": [float(st["x"])], "ys": [float(st["y"])],
                    "target": st["target"],
                }
        if cur is not None:
            volleys.append(cur)

    out = []
    for v in volleys:
        dur = v["t_end"] - v["t_start"]
        if dur < min_volley_s:
            continue
        med_lag = float(np.median(v["lags"])) if v["lags"] else 0.0
        t_start = max(0.0, v["t_start"] - med_lag)
        t_end = max(t_start + dur, v["t_end"] - med_lag)
        mx, my = float(np.mean(v["xs"])), float(np.mean(v["ys"]))
        is_red = str(v["alliance"]).lower() == "red"
        max_x, max_y = (L - mx, W - my) if is_red else (mx, my)
        tgt = v.get("target") or [4.62, W * 0.5]
        dists = [math.hypot(x - float(tgt[0]), y - float(tgt[1])) for x, y in zip(v["xs"], v["ys"])]
        # Subsample robot positions every ~0.5 s throughout the volley
        pos_samples = []
        last_pt = -1e9
        for pt, px, py in zip(v["ts"], v["xs"], v["ys"]):
            t_eff = max(0.0, pt - med_lag)
            if (t_eff - last_pt) >= 0.45 or not pos_samples:
                ax, ay = (L - px, W - py) if is_red else (px, py)
                pos_samples.append([round(t_eff, 2), round(px, 2), round(py, 2), round(ax, 2), round(ay, 2)])
                last_pt = t_eff
        out.append({
            "robot": v["robot"],
            "alliance": v["alliance"],
            "action": v["action"],
            "t_start": round(t_start, 2),
            "t_end": round(t_end, 2),
            "duration_s": round(dur, 2),
            "mean_score": round(float(np.mean(v["scores"])), 3),
            "mean_pos": [round(mx, 2), round(my, 2)],
            "mean_pos_alliance": [round(max_x, 2), round(max_y, 2)],
            "start_pos": [round(v["xs"][0], 2), round(v["ys"][0], 2)],
            "end_pos": [round(v["xs"][-1], 2), round(v["ys"][-1], 2)],
            "mean_dist_to_target_m": round(float(np.mean(dists)), 2) if dists else None,
            "positions": pos_samples,
            "target": v["target"],
        })
    out.sort(key=lambda x: (x["t_start"], x["robot"]))
    return out
