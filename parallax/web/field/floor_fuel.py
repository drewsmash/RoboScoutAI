"""Floor-fuel density & cluster tracking (2026 REBUILT).

Import-light (NumPy + OpenCV only; no torch / YOLO) so the exact same engine
runs inside the live tracking job (web/app.py), inside HUD post-rendering
(web/hud_render.py), and standalone offline (scripts/floor_fuel_run.py,
scripts/floor_fuel_bench.py).

Representation:
  * Fixed 2-D field grid in WPILib metres (origin blue-right, +x toward red,
    +y left of blue drivers), default cell_m = 0.25 m (67 x 33 on 2026 field).
  * Per cell:
      density    in [0, 1]  perspective-corrected floor occupancy fraction
      confidence in [0, 1]  1.0 when seen cleanly, decays while occluded
  * Derived outputs per emitted snapshot (~2 Hz):
      zones      blue_alliance / neutral / red_alliance mass (m^2) & obs_frac
      clusters   connected fuel regions with centroid, area, mass, contour_m
"""
from __future__ import annotations

import gzip
import json
import math
import time
from collections import deque
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Mapping, Optional, Sequence

import cv2
import numpy as np


def perf_tick(perf, key: str, t0: float) -> float:
    """Add the wall time since ``t0`` to ``perf[key]`` and return now. ``perf``
    is a plain dict of seconds, or None (nothing recorded): the fuel trackers
    carry one so the analysis job can report where a ``floor_fuel`` step goes."""
    t1 = time.perf_counter()
    if perf is not None:
        perf[key] = perf.get(key, 0.0) + (t1 - t0)
    return t1


FUEL_DIAMETER_M = 0.1501   # 5.91 in (2026 REBUILT FUEL ball)
FUEL_RADIUS_M = FUEL_DIAMETER_M * 0.5


@dataclass
class FloorFuelConfig:
    """All tunable parameters for floor-fuel estimation & clustering."""
    # Grid geometry
    cell_m: float = 0.25
    sub_div: int = 5                 # sub-cells per grid cell (0.05 m carpet pitch)
    ball_z_m: float = FUEL_RADIUS_M  # projection plane height (ball centre on carpet)
    sample_hz: float = 2.0

    # Soft yellow chroma ramps (OpenCV 8-bit HSV: H 0..179, S/V 0..255; Lab: 0..255)
    # Fuel balls are bright saturated yellow; grey carpet has low S and b* ~ 128;
    # red/orange bumpers have high a* (>155) and lower H (<16).
    hue_lo_0: float = 15.0           # ramp 0 -> 1 from hue_lo_0 to hue_lo_1
    hue_lo_1: float = 20.0
    hue_hi_1: float = 36.0           # ramp 1 -> 0 from hue_hi_1 to hue_hi_0
    hue_hi_0: float = 42.0
    sat_lo: float = 75.0             # ramp 0 -> 1 from sat_lo to sat_hi
    sat_hi: float = 135.0
    val_lo: float = 60.0             # ramp 0 -> 1 from val_lo to val_hi
    val_hi: float = 115.0
    lab_b_lo: float = 142.0          # yellow-blue opponent channel (128 = neutral)
    lab_b_hi: float = 162.0
    lab_a_hi_1: float = 145.0        # reject reddish/orange hues above this
    lab_a_hi_0: float = 162.0

    # Multi-camera BEV & grazing-angle fusion
    min_sin_elev: float = 0.04       # allow low corner cameras (~2.3 deg) to fill blind spots
    grazing_exp: float = 0.75        # damp 3-D sphere grazing inflation below ref_sin_elev
    ref_sin_elev: float = 0.28       # main-camera alliance-zone sin(elev); >= this = 1.0x
    view_weight_exp: float = 3.0     # fusion weight ~ sin_elev ** view_weight_exp (main dominates)
    cell_min_vis_frac: float = 0.30  # min unobstructed sub-cell fraction to observe a cell
    corner_min_range_m: float = 1.5  # blank corner-cam cells closer than this to the lens
    hub_margin_m: float = 0.25       # 3-D hub ray-occlusion footprint expansion (m)
    hub_z_extra_m: float = 0.35      # extra hub height above top tags (netting/hopper rim)

    # Dynamic occluder box padding (fractions of box width/height)
    robot_pad_up_frac: float = 0.32  # masks tall hoppers full of yellow fuel
    robot_pad_down_frac: float = 0.05
    robot_pad_side_frac: float = 0.08
    person_pad_frac: float = 0.08
    robot_footprint_m: float = 0.50  # carpet cells within this radius of robot pos -> occluded

    # Two-stage temporal filter
    burst_frames: int = 3            # ring buffer length for airborne-ball rejection
    burst_quantile: float = 0.0      # 0.0 = element-wise min across burst (kills 1-frame arcs)
    ema_tau_s: float = 0.60          # visible-cell EMA time constant (s)
    occluded_conf_tau_s: float = 8.0 # confidence decay while occluded (s)
    occluded_density_decay_tau_s: float = 0.0  # 0 = pure hold while occluded

    # Cluster & regional density extraction (two-tier: dense piles + sparse scattered regions)
    cluster_smooth_sigma_m: float = 0.30
    cluster_thresh: float = 0.16
    cluster_min_area_m2: float = 0.12
    cluster_min_mass: float = 0.06
    cluster_match_dist_m: float = 1.5
    cluster_contour_eps_m: float = 0.15

    # Local-area density scale (~1 m^2 neighborhood) for clear vs sparse vs dense
    local_density_sigma_m: float = 0.55
    tier_clear_max: float = 0.015       # local density < this = clear carpet (~0 balls/m^2)
    tier_dense_min: float = 0.12        # local density >= this = dense cluster (~6+ balls/m^2)
    cell_occupied_thresh: float = 0.05  # per-cell (0.25 m) threshold for occupied_frac
    sparse_cluster_thresh: float = 0.018
    sparse_cluster_min_area_m2: float = 0.75
    sparse_cluster_min_mass: float = 0.08
    sparse_dense_dilate_m: float = 0.55  # exclude dense-pile Gaussian halo from sparse regions

    # Individual floor piece tracking (hybrid mode: 2026 BEV peaks or YOLO + 2027-ready tracker)
    track_pieces: bool = True
    yolo_piece_weights: Optional[str] = None  # e.g. "models/fuel_yolo26s.pt" when available
    yolo_piece_rect: bool = False             # YOLOPieceConfig.rect (knob floor_fuel_yolo_rect)
    piece_peak_thresh: float = 0.28
    piece_smooth_sigma_m: float = 0.055
    piece_nms_radius_m: float = 0.14
    piece_min_sin_elev: float = 0.08
    piece_min_hits: int = 2
    piece_match_gate_m: float = 0.42
    piece_max_missed_visible: int = 2
    piece_max_missed_occluded: int = 12

    # Sparse JSON storage (4/255 ~= 0.016 preserves isolated spread-out balls)
    sparse_min_u8: int = 4

    def to_dict(self) -> dict:
        return asdict(self)


def _ramp_up(x: np.ndarray, lo: float, hi: float) -> np.ndarray:
    if hi <= lo:
        return (x >= hi).astype(np.float32)
    return np.clip((x - lo) / (hi - lo), 0.0, 1.0).astype(np.float32)


def _ramp_down(x: np.ndarray, lo: float, hi: float) -> np.ndarray:
    if hi <= lo:
        return (x <= lo).astype(np.float32)
    return np.clip((hi - x) / (hi - lo), 0.0, 1.0).astype(np.float32)


_YELLOW_FIELDS = (
    "hue_lo_0", "hue_lo_1", "hue_hi_1", "hue_hi_0", "sat_lo", "sat_hi",
    "val_lo", "val_hi", "lab_b_lo", "lab_b_hi", "lab_a_hi_1", "lab_a_hi_0",
)
_YELLOW_LUTS: dict[tuple, tuple] = {}


def _yellow_luts(cfg) -> tuple:
    """Five (256,) float32 tables ``(hue, sat, val, lab_b, lab_a)`` holding the
    chroma ramps of ``cfg`` at every 8-bit channel value, cached per set of ramp
    limits. The hue table is ``ramp_up * ramp_down``, the first product
    ``score_yellow_fuel`` forms."""
    key = tuple(getattr(cfg, f) for f in _YELLOW_FIELDS)
    luts = _YELLOW_LUTS.get(key)
    if luts is None:
        x = np.arange(256, dtype=np.float32)
        t_h = _ramp_up(x, cfg.hue_lo_0, cfg.hue_lo_1)
        t_h *= _ramp_down(x, cfg.hue_hi_1, cfg.hue_hi_0)
        luts = (
            t_h,
            _ramp_up(x, cfg.sat_lo, cfg.sat_hi),
            _ramp_up(x, cfg.val_lo, cfg.val_hi),
            _ramp_up(x, cfg.lab_b_lo, cfg.lab_b_hi),
            _ramp_down(x, cfg.lab_a_hi_1, cfg.lab_a_hi_0),
        )
        if len(_YELLOW_LUTS) >= 32:
            _YELLOW_LUTS.clear()
        _YELLOW_LUTS[key] = luts
    return luts


def score_yellow_fuel_reference(bgr: np.ndarray, cfg: FloorFuelConfig) -> np.ndarray:
    """``score_yellow_fuel`` written out as float ramps on every pixel: the
    definition the table version must equal bit for bit (kept for the tests)."""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)

    h = hsv[:, :, 0].astype(np.float32)
    s = hsv[:, :, 1].astype(np.float32)
    v = hsv[:, :, 2].astype(np.float32)
    a = lab[:, :, 1].astype(np.float32)
    b = lab[:, :, 2].astype(np.float32)

    p = _ramp_up(h, cfg.hue_lo_0, cfg.hue_lo_1)
    p *= _ramp_down(h, cfg.hue_hi_1, cfg.hue_hi_0)
    p *= _ramp_up(s, cfg.sat_lo, cfg.sat_hi)
    p *= _ramp_up(v, cfg.val_lo, cfg.val_hi)
    p *= _ramp_up(b, cfg.lab_b_lo, cfg.lab_b_hi)
    p *= _ramp_down(a, cfg.lab_a_hi_1, cfg.lab_a_hi_0)
    return p


def score_yellow_fuel(bgr: np.ndarray, cfg: FloorFuelConfig) -> np.ndarray:
    """Per-pixel soft probability in [0, 1] that a BGR pixel is yellow FUEL.

    Every ramp depends on one 8-bit channel, so each is a 256-entry table and
    the score is the same chain of float32 products as the reference
    (``((((hue * sat) * val) * lab_b) * lab_a)``), without the per-pixel float
    conversions, subtractions, divisions and clips."""
    t_h, t_s, t_v, t_b, t_a = _yellow_luts(cfg)
    h, s, v = cv2.split(cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV))
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    p = cv2.LUT(h, t_h)
    np.multiply(p, cv2.LUT(s, t_s), out=p)
    np.multiply(p, cv2.LUT(v, t_v), out=p)
    np.multiply(p, cv2.LUT(cv2.extractChannel(lab, 2), t_b), out=p)
    np.multiply(p, cv2.LUT(cv2.extractChannel(lab, 1), t_a), out=p)
    return p


def _expand_poly(poly: np.ndarray, margin: float) -> np.ndarray:
    poly = np.asarray(poly, np.float64)
    if margin <= 0.0 or len(poly) < 3:
        return poly
    c = poly.mean(axis=0)
    d = poly - c
    n = np.linalg.norm(d, axis=1, keepdims=True)
    return poly + d / np.maximum(n, 1e-9) * margin


def _points_in_convex_poly(pts_xy: np.ndarray, poly: np.ndarray) -> np.ndarray:
    """(N,) bool: whether 2-D points lie inside convex polygon ``poly`` (M, 2)."""
    poly = np.asarray(poly, np.float64)
    if len(poly) < 3:
        return np.zeros(len(pts_xy), bool)
    # Ensure CCW winding
    area2 = 0.0
    for i in range(len(poly)):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % len(poly)]
        area2 += x1 * y2 - x2 * y1
    if area2 < 0:
        poly = poly[::-1]
    x = pts_xy[:, 0:1]
    y = pts_xy[:, 1:2]
    p0 = poly
    p1 = np.roll(poly, -1, axis=0)
    ex = (p1[:, 0] - p0[:, 0])[None, :]
    ey = (p1[:, 1] - p0[:, 1])[None, :]
    cross = ex * (y - p0[:, 1][None, :]) - ey * (x - p0[:, 0][None, :])
    return np.all(cross >= -1e-9, axis=1)


def _ray_hits_prism_3d(cam_xyz: np.ndarray, targets_xyz: np.ndarray,
                       poly: np.ndarray, z_bottom: float, z_top: float) -> np.ndarray:
    """(N,) bool: whether segment cam_xyz -> targets_xyz[i] intersects the
    vertical convex prism (poly, [z_bottom, z_top]) before reaching the target."""
    poly = np.asarray(poly, np.float64)
    n = len(targets_xyz)
    if n == 0 or len(poly) < 3:
        return np.zeros(n, bool)

    # Ensure CCW winding so outward normal of edge (p0 -> p1) is (ey, -ex)
    area2 = 0.0
    for i in range(len(poly)):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % len(poly)]
        area2 += x1 * y2 - x2 * y1
    if area2 < 0:
        poly = poly[::-1]

    c = np.asarray(cam_xyz, np.float64).reshape(3)
    d = np.asarray(targets_xyz, np.float64) - c[None, :]  # (N, 3)

    t_enter = np.zeros(n, np.float64)
    t_exit = np.ones(n, np.float64)

    # 2-D Cyrus-Beck against prism footprint edges
    m = len(poly)
    for i in range(m):
        p0 = poly[i]
        p1 = poly[(i + 1) % m]
        # Outward normal for CCW edge
        nx = p1[1] - p0[1]
        ny = -(p1[0] - p0[0])
        num = nx * (p0[0] - c[0]) + ny * (p0[1] - c[1])  # scalar: >0 if c is inside halfspace
        den = nx * d[:, 0] + ny * d[:, 1]                # >0 moving outward, <0 moving inward
        # Halfspace is (p - p0) . n <= 0  <=>  den * t <= num
        eps = 1e-12
        pos = den > eps
        neg = den < -eps
        zero_out = (~pos) & (~neg) & (num < -eps)
        t_exit = np.where(zero_out, -1.0, t_exit)
        with np.errstate(divide="ignore", invalid="ignore"):
            t = num / den
        t_exit = np.where(pos, np.minimum(t_exit, t), t_exit)
        t_enter = np.where(neg, np.maximum(t_enter, t), t_enter)

    # Vertical slab z_bottom <= c_z + d_z * t <= z_top
    dz = d[:, 2]
    for bound, sign in ((z_bottom, -1.0), (z_top, 1.0)):
        # sign * (c_z + dz * t - bound) <= 0  <=>  (sign * dz) * t <= sign * (bound - c_z)
        den = sign * dz
        num = sign * (bound - c[2])
        eps = 1e-12
        pos = den > eps
        neg = den < -eps
        zero_out = (~pos) & (~neg) & (num < -eps)
        t_exit = np.where(zero_out, -1.0, t_exit)
        with np.errstate(divide="ignore", invalid="ignore"):
            t = num / den
        t_exit = np.where(pos, np.minimum(t_exit, t), t_exit)
        t_enter = np.where(neg, np.maximum(t_enter, t), t_enter)

    # Hit strictly along segment before target (small epsilon avoids grazing self-hit)
    return (t_exit > t_enter + 1e-4) & (t_enter < 0.995) & (t_exit > 0.005)


@dataclass
class ViewSpec:
    """One calibrated camera view feeding FloorFuelTracker."""
    name: str
    cal: object                         # CameraCalibration
    crop: Optional[tuple] = None        # (x, y, w, h) in full broadcast frame, or None
    masks: Sequence = ()                # [(x, y, w, h), ...] in view-local pixels
    is_corner: bool = False


class ViewBEVMap:
    """Precomputed field->image lookup table for one calibrated camera view."""

    def __init__(self, spec: ViewSpec, field_dims: tuple, cfg: FloorFuelConfig,
                 prisms: Sequence = ()):
        self.spec = spec
        self.name = spec.name
        self.cfg = cfg
        self.perf: Optional[dict] = None    # seconds per part (see perf_tick)
        L, W = float(field_dims[0]), float(field_dims[1])
        self.L, self.W = L, W
        self.nx = max(1, int(math.ceil(L / cfg.cell_m)))
        self.ny = max(1, int(math.ceil(W / cfg.cell_m)))
        sd = max(1, int(cfg.sub_div))
        self.sd = sd
        self.sub_nx = self.nx * sd
        self.sub_ny = self.ny * sd
        sub_m = cfg.cell_m / sd

        xs = (np.arange(self.sub_nx, dtype=np.float64) + 0.5) * sub_m
        ys = (np.arange(self.sub_ny, dtype=np.float64) + 0.5) * sub_m
        X, Y = np.meshgrid(xs, ys)
        in_field = (X <= L) & (Y <= W)
        n = X.size
        pts = np.stack([X.ravel(), Y.ravel(), np.full(n, cfg.ball_z_m)], axis=1)

        cal = spec.cal
        w, h = cal.image_size
        self.view_size = (int(w), int(h))
        uv, ok = cal.project_checked(pts, margin_px=0.0, image_size=(w, h))
        ok &= in_field.ravel()

        # Respect view top crop & static overlay masks
        top_crop = float(getattr(cal, "robot_track_top_crop", 0.0) or 0.0)
        if top_crop > 0:
            with np.errstate(invalid="ignore"):
                ok &= uv[:, 1] >= top_crop * float(h)

        all_masks = list(getattr(cal, "masks", ()) or ()) + list(spec.masks or ())
        for m in all_masks:
            mx, my, mw, mh = m
            with np.errstate(invalid="ignore"):
                inside = ((uv[:, 0] >= mx) & (uv[:, 0] < mx + mw)
                          & (uv[:, 1] >= my) & (uv[:, 1] < my + mh))
            ok &= ~inside

        # Camera ray elevation angle & min-range check
        cc = getattr(cal, "camera_center", None)
        if cc is not None:
            cc = np.asarray(cc, np.float64).reshape(3)
            vec = pts - cc[None, :]
            dist3 = np.linalg.norm(vec, axis=1)
            horiz = np.hypot(vec[:, 0], vec[:, 1])
            sin_elev = np.where(dist3 > 1e-6, np.maximum(0.0, -vec[:, 2] / dist3), 0.0)
            ok &= sin_elev >= float(cfg.min_sin_elev)
            if spec.is_corner and cfg.corner_min_range_m > 0:
                ok &= horiz >= float(cfg.corner_min_range_m)

            # 3-D ray-prism occlusion for fixed structures (hubs)
            for prism in prisms or ():
                exp_poly = _expand_poly(prism.footprint, cfg.hub_margin_m)
                z_top = float(prism.z_top) + float(cfg.hub_z_extra_m)
                z_bot = float(getattr(prism, "z_bottom", 0.0))
                blocked = _ray_hits_prism_3d(cc, pts, exp_poly, z_bot, z_top)
                ok &= ~blocked
        else:
            sin_elev = np.full(n, cfg.ref_sin_elev, np.float64)

        # Reshape LUTs for cv2.remap (invalid entries mapped to -1 so BORDER_CONSTANT=0)
        valid_2d = ok.reshape(self.sub_ny, self.sub_nx)
        u_2d = np.where(valid_2d, uv[:, 0].reshape(self.sub_ny, self.sub_nx), -1.0)
        v_2d = np.where(valid_2d, uv[:, 1].reshape(self.sub_ny, self.sub_nx), -1.0)
        self.map_u = u_2d.astype(np.float32)
        self.map_v = v_2d.astype(np.float32)
        self.valid_sub = valid_2d
        # The image rectangle the bilinear lookup can read: every valid map point
        # with the 2x2 pixels it interpolates and one more pixel each way (OpenCV
        # rounds the map to 1/32 px). project_frame scores only this rectangle
        # (the floor is the lower part of a view); the rest of ``_p_yellow``
        # stays 0 and is never sampled. ``(row0, row1, col0, col1)``, end open.
        self._need_box = (0, 0, 0, 0)
        mu, mv = self.map_u[valid_2d], self.map_v[valid_2d]
        if mu.size:
            self._need_box = (
                max(0, int(math.floor(float(mv.min()))) - 1),
                min(int(h), int(math.floor(float(mv.max()))) + 3),
                max(0, int(math.floor(float(mu.min()))) - 1),
                min(int(w), int(math.floor(float(mu.max()))) + 3),
            )
        self._p_yellow = np.zeros((int(h), int(w)), np.float32)

        sin_2d = sin_elev.reshape(self.sub_ny, self.sub_nx).astype(np.float32)
        # Per-cell mean sin(elev) over statically valid sub-cells
        sv = sin_2d.reshape(self.ny, sd, self.nx, sd)
        vv = valid_2d.reshape(self.ny, sd, self.nx, sd).astype(np.float32)
        vsum = vv.sum(axis=(1, 3))
        self.cell_sin_elev = np.where(vsum > 0, (sv * vv).sum(axis=(1, 3)) / np.maximum(vsum, 1.0), 0.0).astype(np.float32)
        # Grazing-angle damping & fusion weight per cell
        ratio = np.clip(self.cell_sin_elev / max(cfg.ref_sin_elev, 1e-3), 0.0, 1.0)
        self.grazing_scale = np.where(
            vsum > 0, np.power(np.maximum(ratio, 1e-4), cfg.grazing_exp), 0.0
        ).astype(np.float32)
        self.fusion_weight = np.where(
            vsum > 0, np.power(np.maximum(self.cell_sin_elev, 0.0), cfg.view_weight_exp), 0.0
        ).astype(np.float32)
        # Sub-grid weights for fine (0.05 m) individual piece detection
        piece_ok = valid_2d & (sin_2d >= float(cfg.piece_min_sin_elev))
        self.piece_sub_weight = np.where(
            piece_ok, np.power(np.maximum(sin_2d, 0.0), cfg.view_weight_exp), 0.0
        ).astype(np.float32)

    def build_occluder_mask(self, robot_boxes: Sequence = (),
                            person_boxes: Sequence = ()) -> np.ndarray:
        """(H, W) uint8 mask (255 = occluded by robot/person, 0 = clear)."""
        w, h = self.view_size
        mask = np.zeros((h, w), np.uint8)
        cfg = self.cfg
        for box in robot_boxes or ():
            if box is None or len(box) < 4:
                continue
            x1, y1, x2, y2 = float(box[0]), float(box[1]), float(box[2]), float(box[3])
            bw, bh = max(0.0, x2 - x1), max(0.0, y2 - y1)
            if bw < 2 or bh < 2:
                continue
            ix1 = max(0, int(math.floor(x1 - cfg.robot_pad_side_frac * bw)))
            iy1 = max(0, int(math.floor(y1 - cfg.robot_pad_up_frac * bh)))
            ix2 = min(w, int(math.ceil(x2 + cfg.robot_pad_side_frac * bw)))
            iy2 = min(h, int(math.ceil(y2 + cfg.robot_pad_down_frac * bh)))
            if ix2 > ix1 and iy2 > iy1:
                mask[iy1:iy2, ix1:ix2] = 255
        for box in person_boxes or ():
            if box is None or len(box) < 4:
                continue
            x1, y1, x2, y2 = float(box[0]), float(box[1]), float(box[2]), float(box[3])
            bw, bh = max(0.0, x2 - x1), max(0.0, y2 - y1)
            if bw < 2 or bh < 2:
                continue
            ix1 = max(0, int(math.floor(x1 - cfg.person_pad_frac * bw)))
            iy1 = max(0, int(math.floor(y1 - cfg.person_pad_frac * bh)))
            ix2 = min(w, int(math.ceil(x2 + cfg.person_pad_frac * bw)))
            iy2 = min(h, int(math.ceil(y2 + cfg.person_pad_frac * bh)))
            if ix2 > ix1 and iy2 > iy1:
                mask[iy1:iy2, ix1:ix2] = 255
        return mask

    def project_frame(self, bgr: np.ndarray, robot_boxes: Sequence = (),
                      person_boxes: Sequence = (),
                      return_sub: bool = False):
        """Project one view's BGR frame onto the (ny, nx) field grid.

        Returns ``(cell_density, cell_vis_frac)`` both float32 of shape (ny, nx).
        When ``return_sub=True``, returns ``(cell_density, cell_vis_frac, bev_y, clear_sub)``
        so individual piece peak-finding reuses the same chroma + remap pass.
        """
        w, h = self.view_size
        if bgr.shape[1] != w or bgr.shape[0] != h:
            bgr = cv2.resize(bgr, (w, h), interpolation=cv2.INTER_AREA)

        _t = time.perf_counter()
        # Yellow score over the rectangle the lookup reads (a per-pixel function,
        # so scoring the rectangle gives the values of scoring the whole frame).
        p_yellow = self._p_yellow
        r0, r1, c0, c1 = self._need_box
        if r1 > r0 and c1 > c0:
            p_yellow[r0:r1, c0:c1] = score_yellow_fuel(bgr[r0:r1, c0:c1], self.cfg)
        _t = perf_tick(self.perf, "tracker.chroma", _t)
        occ = self.build_occluder_mask(robot_boxes, person_boxes)

        bev_y = cv2.remap(p_yellow, self.map_u, self.map_v,
                          interpolation=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
        bev_occ = cv2.remap(occ, self.map_u, self.map_v,
                            interpolation=cv2.INTER_NEAREST,
                            borderMode=cv2.BORDER_CONSTANT, borderValue=255)
        _t = perf_tick(self.perf, "tracker.remap", _t)

        clear = self.valid_sub & (bev_occ == 0)
        sd = self.sd
        clear_blk = clear.reshape(self.ny, sd, self.nx, sd).astype(np.float32)
        y_blk = bev_y.reshape(self.ny, sd, self.nx, sd)

        clear_cnt = clear_blk.sum(axis=(1, 3))
        vis_frac = (clear_cnt / float(sd * sd)).astype(np.float32)
        raw_mean = np.where(
            clear_cnt > 0, (y_blk * clear_blk).sum(axis=(1, 3)) / np.maximum(clear_cnt, 1.0), 0.0
        ).astype(np.float32)
        # Apply grazing-angle density compensation and clamp to [0, 1]
        cell_density = np.clip(raw_mean * self.grazing_scale, 0.0, 1.0).astype(np.float32)
        # Cells with too few unobstructed sub-cells do not count as observed
        vis_frac = np.where(vis_frac >= self.cfg.cell_min_vis_frac, vis_frac, 0.0).astype(np.float32)
        perf_tick(self.perf, "tracker.cell_reduce", _t)
        if return_sub:
            return cell_density, vis_frac, bev_y, clear
        return cell_density, vis_frac


def compute_local_density(density: np.ndarray, floor_mask: np.ndarray | None,
                          cell_m: float = 0.25, sigma_m: float = 0.50,
                          cap: float | None = None) -> np.ndarray:
    """Smooth per-cell density over a ~1 m^2 neighborhood to separate scattered
    low-density fuel from truly clear carpet. Setting ``cap`` (e.g. 0.25) limits
    dense-pile bleed into adjacent clear carpet without weakening isolated balls."""
    d = np.asarray(density, np.float32)
    if cap is not None and cap > 0:
        d = np.minimum(d, float(cap))
    if sigma_m > 0:
        sig = float(sigma_m) / max(float(cell_m), 1e-6)
        loc = cv2.GaussianBlur(d, (0, 0), sigmaX=sig, sigmaY=sig)
    else:
        loc = d.copy()
    if floor_mask is not None:
        loc = np.where(floor_mask, loc, 0.0)
    return loc.astype(np.float32)


def _build_non_floor_mask(field_dims: tuple, cell_m: float,
                          prisms: Sequence) -> np.ndarray:
    """(ny, nx) bool mask: True for cells inside fixed structures (hubs) or outside field."""
    L, W = float(field_dims[0]), float(field_dims[1])
    nx = max(1, int(math.ceil(L / cell_m)))
    ny = max(1, int(math.ceil(W / cell_m)))
    xs = (np.arange(nx, dtype=np.float64) + 0.5) * cell_m
    ys = (np.arange(ny, dtype=np.float64) + 0.5) * cell_m
    X, Y = np.meshgrid(xs, ys)
    non_floor = (X > L) | (Y > W)
    pts = np.stack([X.ravel(), Y.ravel()], axis=1)
    for prism in prisms or ():
        inside = _points_in_convex_poly(pts, prism.footprint).reshape(ny, nx)
        non_floor |= inside
    return non_floor


class FloorFuelTracker:
    """Stateful multi-camera floor-fuel density & cluster tracker."""

    def __init__(self, field_dims: tuple, views: Sequence[ViewSpec],
                 config: Optional[FloorFuelConfig] = None,
                 prisms: Sequence = (),
                 alliance_zone_x: Optional[float] = None):
        self.cfg = config or FloorFuelConfig()
        self.L, self.W = float(field_dims[0]), float(field_dims[1])
        self.nx = max(1, int(math.ceil(self.L / self.cfg.cell_m)))
        self.ny = max(1, int(math.ceil(self.W / self.cfg.cell_m)))
        self.cell_area_m2 = self.cfg.cell_m * self.cfg.cell_m
        self.alliance_zone_x = (
            float(alliance_zone_x) if alliance_zone_x is not None else self.L / 3.0
        )

        self.view_maps: dict[str, ViewBEVMap] = {
            v.name: ViewBEVMap(v, (self.L, self.W), self.cfg, prisms=prisms)
            for v in views
        }
        self.non_floor = _build_non_floor_mask((self.L, self.W), self.cfg.cell_m, prisms)
        self.floor_mask = ~self.non_floor

        # Precompute zone boolean masks on the grid
        cx = (np.arange(self.nx, dtype=np.float64) + 0.5) * self.cfg.cell_m
        az = self.alliance_zone_x
        self._zone_masks = {
            "blue_alliance": self.floor_mask & (cx[None, :] <= az),
            "neutral": self.floor_mask & (cx[None, :] > az) & (cx[None, :] < self.L - az),
            "red_alliance": self.floor_mask & (cx[None, :] >= self.L - az),
        }

        # Precompute cell centres in metres for centroid / footprint checks
        xs = (np.arange(self.nx, dtype=np.float32) + 0.5) * self.cfg.cell_m
        ys = (np.arange(self.ny, dtype=np.float32) + 0.5) * self.cfg.cell_m
        self._grid_x, self._grid_y = np.meshgrid(xs, ys)

        # Stateful grids
        self.density = np.zeros((self.ny, self.nx), np.float32)
        self.confidence = np.zeros((self.ny, self.nx), np.float32)
        self.staleness = np.full((self.ny, self.nx), 1e6, np.float32)
        self.last_observed = np.zeros((self.ny, self.nx), bool)

        # Short-window ring buffer for airborne-ball rejection
        self._burst: deque[tuple[np.ndarray, np.ndarray]] = deque(
            maxlen=max(1, int(self.cfg.burst_frames))
        )
        self._last_state_t: Optional[float] = None
        self._last_emit_t: Optional[float] = None

        # Cluster ID tracking
        self._next_cluster_id: int = 1
        self._prev_clusters: list[dict] = []

        # Hybrid individual floor-piece tracker (reuses the same 0.05 m BEV pass)
        self.sd = max(1, int(self.cfg.sub_div))
        self.sub_m = self.cfg.cell_m / self.sd
        self.sub_nx = self.nx * self.sd
        self.sub_ny = self.ny * self.sd
        self._floor_sub = ~np.repeat(np.repeat(self.non_floor, self.sd, axis=0), self.sd, axis=1)
        self._piece_tracker = None
        self._yolo_piece_det = None
        self._last_pieces: list[dict] = []
        self.perf: Optional[dict] = None    # seconds per part (see set_perf)
        if self.cfg.track_pieces:
            from web.field.piece_tracker import FieldPieceTracker, PieceTrackerConfig
            self._piece_tracker = FieldPieceTracker(
                (self.L, self.W),
                PieceTrackerConfig(
                    sub_m=self.sub_m,
                    smooth_sigma_m=self.cfg.piece_smooth_sigma_m,
                    peak_thresh=self.cfg.piece_peak_thresh,
                    nms_radius_m=self.cfg.piece_nms_radius_m,
                    min_sin_elev=self.cfg.piece_min_sin_elev,
                    view_weight_exp=self.cfg.view_weight_exp,
                    min_hits=self.cfg.piece_min_hits,
                    match_gate_m=self.cfg.piece_match_gate_m,
                    max_missed_visible=self.cfg.piece_max_missed_visible,
                    max_missed_occluded=self.cfg.piece_max_missed_occluded,
                ),
            )
            if self.cfg.yolo_piece_weights:
                wp = Path(self.cfg.yolo_piece_weights)
                if not wp.is_absolute():
                    wp = Path(__file__).resolve().parents[2] / wp
                if wp.is_file():
                    try:
                        from web.field.yolo_piece_detector import YOLOPieceConfig, YOLOPieceDetector
                        self._yolo_piece_det = YOLOPieceDetector(
                            (self.L, self.W), views,
                            cfg=YOLOPieceConfig(weights=str(wp),
                                                rect=bool(self.cfg.yolo_piece_rect)),
                            prisms=prisms,
                        )
                    except Exception:
                        self._yolo_piece_det = None

    def set_perf(self, perf: Optional[dict]) -> None:
        """Record per-part wall time (``tracker.*`` keys, seconds) into ``perf``,
        or stop recording with None."""
        self.perf = perf
        for vmap in self.view_maps.values():
            vmap.perf = perf
        if self._yolo_piece_det is not None:
            self._yolo_piece_det.perf = perf

    def reset(self) -> None:
        self.density.fill(0.0)
        self.confidence.fill(0.0)
        self.staleness.fill(1e6)
        self.last_observed.fill(False)
        self._burst.clear()
        self._last_state_t = None
        self._last_emit_t = None
        self._next_cluster_id = 1
        self._prev_clusters = []
        self._last_pieces = []
        if self._piece_tracker is not None:
            self._piece_tracker.reset()

    def _extract_sub_peaks(self, bev_sub: np.ndarray,
                           obs_sub: np.ndarray) -> list[tuple[float, float, float]]:
        sig = max(0.6, self.cfg.piece_smooth_sigma_m / self.sub_m)
        resp = cv2.GaussianBlur(bev_sub, (0, 0), sigmaX=sig, sigmaY=sig)
        resp = np.where(obs_sub, resp, 0.0)
        dil = cv2.dilate(resp, np.ones((3, 3), np.uint8))
        is_peak = (resp >= self.cfg.piece_peak_thresh) & (resp >= dil - 1e-6)
        ys, xs = np.nonzero(is_peak)
        if len(xs) == 0:
            return []
        scores = resp[ys, xs]
        order = np.argsort(-scores)
        min_d2 = float(self.cfg.piece_nms_radius_m) ** 2
        kept: list[tuple[float, float, float]] = []
        for idx in order.tolist():
            px, py = int(xs[idx]), int(ys[idx])
            cx, cy = float(px), float(py)
            if 1 <= px < self.sub_nx - 1:
                l, m, r = float(resp[py, px - 1]), float(resp[py, px]), float(resp[py, px + 1])
                den_x = l - 2.0 * m + r
                if abs(den_x) > 1e-6:
                    cx += float(np.clip(0.5 * (l - r) / den_x, -0.5, 0.5))
            if 1 <= py < self.sub_ny - 1:
                u, m, d = float(resp[py - 1, px]), float(resp[py, px]), float(resp[py + 1, px])
                den_y = u - 2.0 * m + d
                if abs(den_y) > 1e-6:
                    cy += float(np.clip(0.5 * (u - d) / den_y, -0.5, 0.5))
            xm = (cx + 0.5) * self.sub_m
            ym = (cy + 0.5) * self.sub_m
            if not (0.0 <= xm <= self.L and 0.0 <= ym <= self.W):
                continue
            if any((xm - kx) ** 2 + (ym - ky) ** 2 < min_d2 for kx, ky, _ in kept):
                continue
            kept.append((xm, ym, float(scores[idx])))
        return kept

    def fuse_views(self, view_frames: Mapping[str, np.ndarray],
                   robot_boxes: Optional[Mapping[str, Sequence]] = None,
                   person_boxes: Optional[Mapping[str, Sequence]] = None,
                   robot_positions_m: Sequence = (),
                   return_piece_dets: bool = False):
        """Project and fuse all provided views into one instantaneous (density, observed)."""
        num = np.zeros((self.ny, self.nx), np.float32)
        den = np.zeros((self.ny, self.nx), np.float32)
        want_pieces = bool(return_piece_dets and self._piece_tracker is not None)
        if want_pieces:
            sub_num = np.zeros((self.sub_ny, self.sub_nx), np.float32)
            sub_den = np.zeros((self.sub_ny, self.sub_nx), np.float32)
        robot_boxes = robot_boxes or {}
        person_boxes = person_boxes or {}

        _t = time.perf_counter()
        for name, bgr in view_frames.items():
            vmap = self.view_maps.get(name)
            if vmap is None or bgr is None:
                continue
            if want_pieces:
                d_v, vis_v, bev_y, clear_sub = vmap.project_frame(
                    bgr,
                    robot_boxes=robot_boxes.get(name, ()),
                    person_boxes=person_boxes.get(name, ()),
                    return_sub=True,
                )
                sw = np.where(clear_sub, vmap.piece_sub_weight, 0.0)
                sub_num += bev_y * sw
                sub_den += sw
            else:
                d_v, vis_v = vmap.project_frame(
                    bgr,
                    robot_boxes=robot_boxes.get(name, ()),
                    person_boxes=person_boxes.get(name, ()),
                )
            w = vis_v * vmap.fusion_weight
            num += d_v * w
            den += w
        # tracker.project = the whole per-view loop (chroma + remap + cell_reduce
        # are inside it, the rest is the sub-grid fusion)
        _t = perf_tick(self.perf, "tracker.project", _t)

        observed = (den > 1e-6) & self.floor_mask
        fused = np.where(observed, num / np.maximum(den, 1e-6), 0.0).astype(np.float32)

        # Mask cells physically underneath tracked robots on the carpet
        r_rad = float(self.cfg.robot_footprint_m)
        if r_rad > 0 and robot_positions_m:
            r2 = r_rad * r_rad
            for pos in robot_positions_m:
                if pos is None or len(pos) < 2:
                    continue
                rx, ry = float(pos[0]), float(pos[1])
                if not (math.isfinite(rx) and math.isfinite(ry)):
                    continue
                under = ((self._grid_x - rx) ** 2 + (self._grid_y - ry) ** 2) <= r2
                observed &= ~under

        if not want_pieces:
            return fused, observed

        obs_sub = (sub_den > 1e-6) & self._floor_sub
        bev_sub = np.where(obs_sub, sub_num / np.maximum(sub_den, 1e-6), 0.0).astype(np.float32)
        if r_rad > 0 and robot_positions_m:
            r_px = int(math.ceil(r_rad / self.sub_m))
            obs_u8 = obs_sub.astype(np.uint8)
            for pos in robot_positions_m:
                if pos is None or len(pos) < 2:
                    continue
                rx, ry = float(pos[0]), float(pos[1])
                if not (math.isfinite(rx) and math.isfinite(ry)):
                    continue
                sx, sy = int(round(rx / self.sub_m)), int(round(ry / self.sub_m))
                cv2.circle(bev_sub, (sx, sy), r_px, 0.0, -1)
                cv2.circle(obs_u8, (sx, sy), r_px, 0, -1)
            obs_sub = obs_u8 > 0
        _t = perf_tick(self.perf, "tracker.fuse", _t)
        if self._yolo_piece_det is not None:
            piece_dets, _ = self._yolo_piece_det.detect(
                view_frames, robot_boxes=robot_boxes, person_boxes=person_boxes,
            )
            # Filter any YOLO detections falling on non-floor / under robot footprint
            if r_rad > 0 and robot_positions_m:
                r2_f = r_rad * r_rad
                piece_dets = [
                    d for d in piece_dets
                    if not any(
                        (d[0] - float(p[0])) ** 2 + (d[1] - float(p[1])) ** 2 <= r2_f
                        for p in robot_positions_m if p is not None and len(p) >= 2
                    )
                ]
        else:
            piece_dets = self._extract_sub_peaks(bev_sub, obs_sub)
        obs_piece_cell = obs_sub.reshape(self.ny, self.sd, self.nx, self.sd).mean(axis=(1, 3)) >= 0.30
        perf_tick(self.perf, "tracker.piece_detect", _t)
        return fused, observed, piece_dets, obs_piece_cell

    def push_frame(self, view_frames: Mapping[str, np.ndarray],
                   robot_boxes: Optional[Mapping[str, Sequence]] = None,
                   person_boxes: Optional[Mapping[str, Sequence]] = None,
                   robot_positions_m: Sequence = (),
                   t_s: Optional[float] = None) -> tuple[np.ndarray, np.ndarray]:
        """Ingest one multi-view frame into the airborne-rejection burst buffer
        and (when enabled + ``t_s`` given) step the individual piece tracker."""
        if self._piece_tracker is not None and t_s is not None:
            fused, observed, piece_dets, obs_piece_cell = self.fuse_views(
                view_frames, robot_boxes=robot_boxes, person_boxes=person_boxes,
                robot_positions_m=robot_positions_m, return_piece_dets=True,
            )
            _t = time.perf_counter()
            pieces = self._piece_tracker.update(
                float(t_s), piece_dets, obs_grid=obs_piece_cell, obs_cell_m=self.cfg.cell_m,
            )
            self._last_pieces = [p.to_dict() for p in pieces]
            perf_tick(self.perf, "tracker.piece_track", _t)
        else:
            fused, observed = self.fuse_views(
                view_frames, robot_boxes=robot_boxes, person_boxes=person_boxes,
                robot_positions_m=robot_positions_m,
            )
        self._burst.append((fused, observed))
        return fused, observed

    def _burst_reduce(self) -> tuple[np.ndarray, np.ndarray]:
        """Reduce the burst ring buffer to suppress 1-frame airborne balls."""
        if not self._burst:
            return np.zeros((self.ny, self.nx), np.float32), np.zeros((self.ny, self.nx), bool)
        if len(self._burst) == 1:
            return self._burst[0]

        vals = np.stack([b[0] for b in self._burst], axis=0)   # (K, ny, nx)
        obs = np.stack([b[1] for b in self._burst], axis=0)    # (K, ny, nx)
        obs_cnt = obs.sum(axis=0)
        any_obs = obs_cnt > 0

        q = float(np.clip(self.cfg.burst_quantile, 0.0, 1.0))
        if q <= 0.0:
            # Element-wise minimum over observed entries in the burst
            masked = np.where(obs, vals, np.inf)
            reduced = np.where(any_obs, masked.min(axis=0), 0.0).astype(np.float32)
        else:
            masked = np.where(obs, vals, np.nan)
            with np.errstate(all="ignore"):
                reduced = np.nanquantile(masked, q, axis=0)
            reduced = np.where(any_obs & np.isfinite(reduced), reduced, 0.0).astype(np.float32)
        return reduced, any_obs

    def step_state(self, t_s: float) -> None:
        """Advance stateful density/confidence grids using the current burst buffer."""
        obs_density, observed = self._burst_reduce()
        dt = 0.0 if self._last_state_t is None else max(0.0, float(t_s) - self._last_state_t)
        self._last_state_t = float(t_s)

        first_seen = observed & (self.staleness > 1e5)
        if self.cfg.ema_tau_s > 0 and dt > 0:
            alpha = 1.0 - math.exp(-dt / self.cfg.ema_tau_s)
        else:
            alpha = 1.0

        # Observed cells: initialize directly on first sighting, EMA thereafter
        new_density = np.where(
            first_seen, obs_density,
            np.where(observed, (1.0 - alpha) * self.density + alpha * obs_density, self.density),
        )
        # Optional slow decay for long-occluded cells
        if self.cfg.occluded_density_decay_tau_s > 0 and dt > 0:
            dec = math.exp(-dt / self.cfg.occluded_density_decay_tau_s)
            new_density = np.where(~observed, new_density * dec, new_density)

        self.density = np.where(self.floor_mask, np.clip(new_density, 0.0, 1.0), 0.0).astype(np.float32)
        self.staleness = np.where(observed, 0.0, self.staleness + dt).astype(np.float32)
        if self.cfg.occluded_conf_tau_s > 0:
            self.confidence = np.where(
                self.floor_mask & (self.staleness < 1e5),
                np.exp(-self.staleness / self.cfg.occluded_conf_tau_s),
                0.0,
            ).astype(np.float32)
        else:
            self.confidence = observed.astype(np.float32)
        self.last_observed = observed

    def _zone_of(self, x_m: float) -> str:
        if x_m <= self.alliance_zone_x:
            return "blue_alliance"
        if x_m >= self.L - self.alliance_zone_x:
            return "red_alliance"
        return "neutral"

    def compute_zones(self) -> dict:
        loc_sparse = compute_local_density(
            self.density, self.floor_mask, self.cfg.cell_m, self.cfg.local_density_sigma_m,
            cap=0.25,
        )
        loc_dense = compute_local_density(
            self.density, self.floor_mask, self.cfg.cell_m, self.cfg.cluster_smooth_sigma_m,
        )
        clear_max = float(self.cfg.tier_clear_max)
        dense_min = float(self.cfg.tier_dense_min)
        occ_thr = float(self.cfg.cell_occupied_thresh)

        # Count tracked individual pieces per zone
        piece_counts = {"blue_alliance": 0, "neutral": 0, "red_alliance": 0}
        for p in self._last_pieces:
            piece_counts[self._zone_of(float(p["x"]))] += 1

        out = {}
        for zname, zmask in self._zone_masks.items():
            n_cells = int(zmask.sum())
            if n_cells == 0:
                out[zname] = {
                    "mass": 0.0, "mean_density": 0.0, "obs_frac": 0.0,
                    "occupied_frac": 0.0, "clear_frac": 1.0,
                    "sparse_frac": 0.0, "dense_frac": 0.0,
                    "piece_count": piece_counts.get(zname, 0),
                }
                continue
            d_vals = self.density[zmask]
            ls_vals = loc_sparse[zmask]
            ld_vals = loc_dense[zmask]
            mass = float(d_vals.sum() * self.cell_area_m2)
            mean_d = float(d_vals.mean())
            obs_frac = float(self.last_observed[zmask].mean())
            occ_frac = float((d_vals >= occ_thr).mean())
            is_dense = ld_vals >= dense_min
            is_clear = (~is_dense) & (ls_vals < clear_max)
            clear_frac = float(is_clear.mean())
            dense_frac = float(is_dense.mean())
            sparse_frac = max(0.0, 1.0 - clear_frac - dense_frac)
            out[zname] = {
                "mass": round(mass, 3),
                "mean_density": round(mean_d, 4),
                "obs_frac": round(obs_frac, 3),
                "occupied_frac": round(occ_frac, 3),
                "clear_frac": round(clear_frac, 3),
                "sparse_frac": round(sparse_frac, 3),
                "dense_frac": round(dense_frac, 3),
                "piece_count": piece_counts.get(zname, 0),
            }
        return out

    def _components_to_clusters(self, binary: np.ndarray, tier: str,
                                min_area_m2: float, min_mass: float) -> tuple[list[dict], np.ndarray]:
        cfg = self.cfg
        n_labels, labels = cv2.connectedComponents(binary, connectivity=8)
        kept_mask = np.zeros_like(binary, np.uint8)
        raw = []
        for lbl in range(1, n_labels):
            mask = labels == lbl
            n_cells = int(mask.sum())
            area = n_cells * self.cell_area_m2
            if area < min_area_m2:
                continue
            d_vals = self.density[mask]
            mass = float(d_vals.sum() * self.cell_area_m2)
            if mass < min_mass:
                continue
            kept_mask[mask] = 1
            w = np.maximum(d_vals, 1e-4)
            cx = float((self._grid_x[mask] * w).sum() / w.sum())
            cy = float((self._grid_y[mask] * w).sum() / w.sum())
            peak = float(d_vals.max())
            mean_d = float(d_vals.mean())

            cnts, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL,
                                       cv2.CHAIN_APPROX_SIMPLE)
            contour_m = []
            if cnts:
                biggest = max(cnts, key=cv2.contourArea)
                eps_px = max(0.5, cfg.cluster_contour_eps_m / cfg.cell_m)
                approx = cv2.approxPolyDP(biggest, eps_px, True).reshape(-1, 2)
                contour_m = [
                    [round((float(px) + 0.5) * cfg.cell_m, 2),
                     round((float(py) + 0.5) * cfg.cell_m, 2)]
                    for px, py in approx
                ]

            raw.append({
                "id": 0,
                "tier": tier,
                "cx": round(cx, 2),
                "cy": round(cy, 2),
                "area_m2": round(area, 3),
                "mass": round(mass, 3),
                "mean_density": round(mean_d, 3),
                "peak_density": round(peak, 3),
                "zone": self._zone_of(cx),
                "contour_m": contour_m,
            })
        return raw, kept_mask

    def extract_clusters(self) -> list[dict]:
        """Extract two-tier floor-fuel regions: tight ``dense`` piles and broader
        ``sparse`` scattered-fuel regions (excluding dense-pile Gaussian halos)."""
        cfg = self.cfg
        # Tier 1: dense clusters (tight piles / mounds)
        if cfg.cluster_smooth_sigma_m > 0:
            sigma_cells = cfg.cluster_smooth_sigma_m / cfg.cell_m
            smooth = cv2.GaussianBlur(self.density, (0, 0), sigmaX=sigma_cells, sigmaY=sigma_cells)
        else:
            smooth = self.density
        smooth = np.where(self.floor_mask, smooth, 0.0)
        dense_bin = (smooth >= cfg.cluster_thresh).astype(np.uint8)
        raw, dense_kept = self._components_to_clusters(
            dense_bin, "dense", cfg.cluster_min_area_m2, cfg.cluster_min_mass,
        )

        # Tier 2: sparse scattered regions (broad low-density areas outside kept dense halos)
        if cfg.sparse_cluster_thresh > 0:
            loc_sparse = compute_local_density(
                self.density, self.floor_mask, cfg.cell_m, cfg.local_density_sigma_m,
                cap=0.25,
            )
            dil_r = max(1, int(round(cfg.sparse_dense_dilate_m / cfg.cell_m)))
            if dense_kept.any():
                k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * dil_r + 1, 2 * dil_r + 1))
                dense_halo = cv2.dilate(dense_kept, k) > 0
            else:
                dense_halo = np.zeros_like(dense_kept, bool)
            sparse_bin = ((loc_sparse >= cfg.sparse_cluster_thresh) & self.floor_mask & (~dense_halo)).astype(np.uint8)
            sparse_raw, _ = self._components_to_clusters(
                sparse_bin, "sparse", cfg.sparse_cluster_min_area_m2, cfg.sparse_cluster_min_mass,
            )
            raw.extend(sparse_raw)

        # Greedy nearest-centroid ID matching against previous snapshot (same tier preferred)
        used_prev = set()
        raw.sort(key=lambda c: (0 if c["tier"] == "dense" else 1, -c["mass"]))
        max_d = float(cfg.cluster_match_dist_m)
        for c in raw:
            best_i, best_d = None, max_d
            for i, p in enumerate(self._prev_clusters):
                if i in used_prev or p.get("tier") != c["tier"]:
                    continue
                d = math.hypot(c["cx"] - p["cx"], c["cy"] - p["cy"])
                if d <= best_d:
                    best_d, best_i = d, i
            if best_i is not None:
                c["id"] = self._prev_clusters[best_i]["id"]
                used_prev.add(best_i)
            else:
                c["id"] = self._next_cluster_id
                self._next_cluster_id += 1

        self._prev_clusters = raw
        return raw

    def snapshot(self, frame_num: int, t_match: Optional[float] = None,
                 period: Optional[str] = None,
                 remaining: Optional[float] = None) -> dict:
        """Encode current tracker state into one JSON-serializable frame record."""
        d_u8 = np.clip(np.rint(self.density * 255.0), 0, 255).astype(np.uint8)
        c_u8 = np.clip(np.rint(self.confidence * 255.0), 0, 255).astype(np.uint8)
        ys, xs = np.nonzero(d_u8 >= int(self.cfg.sparse_min_u8))
        cells = [
            [int(x), int(y), int(d_u8[y, x]), int(c_u8[y, x])]
            for y, x in zip(ys.tolist(), xs.tolist())
        ]
        return {
            "frame_num": int(frame_num),
            "t_match": round(float(t_match), 3) if t_match is not None else None,
            "period": period,
            "remaining": round(float(remaining), 2) if remaining is not None else None,
            "zones": self.compute_zones(),
            "clusters": self.extract_clusters(),
            "pieces": list(self._last_pieces),
            "cells": cells,
        }

    def radar_payload(self) -> dict:
        """Current hybrid Radar overlay payload: density grid, clusters, and individual pieces."""
        return {
            "density": self.density,
            "clusters": list(self._prev_clusters),
            "pieces": list(self._last_pieces),
        }

    def update(self, frame_num: int, t_s: float,
               view_frames: Mapping[str, np.ndarray],
               robot_boxes: Optional[Mapping[str, Sequence]] = None,
               person_boxes: Optional[Mapping[str, Sequence]] = None,
               robot_positions_m: Sequence = (),
               t_match: Optional[float] = None,
               period: Optional[str] = None,
               remaining: Optional[float] = None,
               force_emit: bool = False) -> Optional[dict]:
        """Ingest one tracking frame; advance state and return a snapshot at sample_hz."""
        self.push_frame(
            view_frames, robot_boxes=robot_boxes, person_boxes=person_boxes,
            robot_positions_m=robot_positions_m, t_s=t_s,
        )
        period_s = 1.0 / max(float(self.cfg.sample_hz), 1e-3)
        should_emit = (
            force_emit
            or self._last_emit_t is None
            or (float(t_s) - self._last_emit_t) >= period_s - 1e-6
        )
        if not should_emit:
            return None
        _t = time.perf_counter()
        self.step_state(t_s)
        self._last_emit_t = float(t_s)
        snap = self.snapshot(
            frame_num=frame_num, t_match=t_match, period=period, remaining=remaining,
        )
        perf_tick(self.perf, "tracker.emit", _t)
        return snap

    def build_document(self, frames: list[dict], season: str = "2026-rebuilt-welded",
                       meta: Optional[dict] = None) -> dict:
        doc = {
            "version": 1,
            "season": season,
            "field_m": [round(self.L, 4), round(self.W, 4)],
            "grid": {
                "cell_m": self.cfg.cell_m,
                "nx": self.nx,
                "ny": self.ny,
                "origin": "wpilib_blue_right",
                "density_scale": 255,
                "encoding": "sparse_u8",
            },
            "sample_hz": self.cfg.sample_hz,
            "config": self.cfg.to_dict(),
            "frames": frames,
        }
        if meta:
            doc["meta"] = meta
        return doc


# ------------------------------------------------------------------ I/O helpers

def decode_grid(frame_rec: dict, nx: int, ny: int,
                density_scale: float = 255.0) -> tuple[np.ndarray, np.ndarray]:
    """Reconstruct dense (ny, nx) float32 (density, confidence) grids from a frame record.

    Compact frames (web/scouting/floor_fuel_store.py) carry the grids as uint8
    (ny, nx) arrays ``_d_u8`` / ``_c_u8`` instead of sparse ``cells``."""
    d_u8 = frame_rec.get("_d_u8")
    if d_u8 is not None and getattr(d_u8, "shape", None) == (ny, nx):
        inv = 1.0 / max(float(density_scale), 1.0)
        c_u8 = frame_rec.get("_c_u8")
        conf = (np.asarray(c_u8, np.float32) * inv if c_u8 is not None
                else np.zeros((ny, nx), np.float32))
        return np.asarray(d_u8, np.float32) * inv, conf
    density = np.zeros((ny, nx), np.float32)
    conf = np.zeros((ny, nx), np.float32)
    scale = max(float(density_scale), 1.0)
    for row in frame_rec.get("cells") or ():
        ix, iy, d, c = int(row[0]), int(row[1]), int(row[2]), int(row[3])
        if 0 <= ix < nx and 0 <= iy < ny:
            density[iy, ix] = d / scale
            conf[iy, ix] = c / scale
    return density, conf


def save_floor_fuel(path, doc: dict) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(doc, separators=(",", ":"))
    if p.suffix == ".gz":
        with gzip.open(p, "wt", encoding="utf-8") as fh:
            fh.write(text)
    else:
        p.write_text(text, encoding="utf-8")
    return p


def load_floor_fuel(path) -> dict:
    p = Path(path)
    if p.suffix == ".gz":
        with gzip.open(p, "rt", encoding="utf-8") as fh:
            return json.load(fh)
    return json.loads(p.read_text(encoding="utf-8"))
