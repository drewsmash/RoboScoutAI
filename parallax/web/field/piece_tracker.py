"""Individual floor game-piece detection & field-space multi-piece tracking.

Designed to carry straight into 2027 (fewer, distinct game pieces):
  * ``FieldPieceTracker`` is detector-agnostic: it consumes field-space
    detections ``[(x_m, y_m, conf), ...]`` (from a 2027 YOLO game-piece
    detector, or from 2026 BEV peak detection below) plus an optional floor
    visibility grid, and maintains persistent tracked pieces with:
      - greedy / Hungarian nearest-neighbor association (with velocity prediction)
      - multi-frame confirmation (``min_hits``, rejects 1-frame airborne flashes
        while keeping rolling floor pieces!)
      - occlusion-aware coasting (holds pieces briefly while a robot/person
        occludes their cell; retires quickly if the carpet is clearly empty)
  * ``detect_bev_pieces`` extracts individual 2026 FUEL balls directly from
    the fine (0.05 m/px) multi-camera BEV yellow probability map using a
    scale-invariant matched filter + hard-sphere NMS (min separation ~0.14 m).
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Mapping, Optional, Sequence

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from web.field.floor_fuel import (
    FUEL_DIAMETER_M,
    FloorFuelConfig,
    ViewBEVMap,
    ViewSpec,
    _build_non_floor_mask,
    score_yellow_fuel,
)


@dataclass
class PieceTrackerConfig:
    # 2026 BEV peak detector (0.05 m/px sub-grid)
    piece_diameter_m: float = FUEL_DIAMETER_M
    sub_m: float = 0.05               # BEV pitch in metres (0.15 m ball = 3 px)
    smooth_sigma_m: float = 0.055     # matched-filter Gaussian sigma
    peak_thresh: float = 0.28         # minimum BEV yellow score at ball centre
    nms_radius_m: float = 0.14        # physical hard-sphere min separation
    min_sin_elev: float = 0.08        # corner cams below this smear balls too much for point peaks
    view_weight_exp: float = 3.0

    # Multi-piece field-space tracker (2026 & 2027 shared)
    match_gate_m: float = 0.42        # max association distance per step (0.1 s -> ~4 m/s)
    min_hits: int = 2                 # frames to confirm (kills 1-frame airborne flashes)
    max_missed_visible: int = 2       # retire quickly when carpet is unobstructed & empty
    max_missed_occluded: int = 12     # hold ~1.2 s while robot/person occludes the ball
    pos_ema: float = 0.55             # measurement weight on position update
    vel_ema: float = 0.35             # velocity smoothing
    vel_decay: float = 0.70           # velocity damping when coasting
    max_speed_mps: float = 4.5        # clamp predicted rolling speed

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class TrackedPiece:
    piece_id: int
    x: float
    y: float
    vx: float = 0.0
    vy: float = 0.0
    conf: float = 0.5
    hits: int = 1
    age: int = 1
    missed: int = 0
    occluded: bool = False
    last_t: float = 0.0

    @property
    def confirmed(self) -> bool:
        return self.hits >= 2

    def to_dict(self) -> dict:
        return {
            "id": int(self.piece_id),
            "x": round(float(self.x), 3),
            "y": round(float(self.y), 3),
            "vx": round(float(self.vx), 2),
            "vy": round(float(self.vy), 2),
            "conf": round(float(self.conf), 3),
            "state": "occluded" if self.missed > 0 else "visible",
            "age": int(self.age),
        }


class FieldPieceTracker:
    """Detector-agnostic 2-D field-space tracker for individual floor game pieces."""

    def __init__(self, field_dims: tuple, cfg: Optional[PieceTrackerConfig] = None):
        self.L, self.W = float(field_dims[0]), float(field_dims[1])
        self.cfg = cfg or PieceTrackerConfig()
        self.tracks: dict[int, TrackedPiece] = {}
        self._next_id: int = 1
        self._last_t: Optional[float] = None

    def reset(self) -> None:
        self.tracks.clear()
        self._next_id = 1
        self._last_t = None

    def _is_occluded(self, x: float, y: float,
                     obs_grid: Optional[np.ndarray], cell_m: float) -> bool:
        if obs_grid is None:
            return False
        ny, nx = obs_grid.shape
        ix = min(max(int(x / cell_m), 0), nx - 1)
        iy = min(max(int(y / cell_m), 0), ny - 1)
        return not bool(obs_grid[iy, ix])

    def update(self, t_s: float, detections: Sequence[tuple],
               obs_grid: Optional[np.ndarray] = None,
               obs_cell_m: float = 0.25) -> list[TrackedPiece]:
        """Update tracks from field detections ``[(x_m, y_m, conf), ...]``.

        Returns confirmed active ``TrackedPiece`` objects (sorted by id).
        """
        cfg = self.cfg
        dt = 0.1 if self._last_t is None else max(1e-3, min(1.0, float(t_s) - self._last_t))
        self._last_t = float(t_s)

        # 1) Predict track positions
        tids = list(self.tracks.keys())
        pred = np.zeros((len(tids), 2), np.float64)
        for i, tid in enumerate(tids):
            tr = self.tracks[tid]
            px = tr.x + tr.vx * dt
            py = tr.y + tr.vy * dt
            pred[i, 0] = min(max(px, 0.0), self.L)
            pred[i, 1] = min(max(py, 0.0), self.W)

        dets = [
            (float(d[0]), float(d[1]), float(d[2]) if len(d) > 2 else 0.8)
            for d in (detections or ())
            if 0.0 <= float(d[0]) <= self.L and 0.0 <= float(d[1]) <= self.W
        ]

        matched_t: set[int] = set()
        matched_d: set[int] = set()

        # 2) Hungarian assignment within match_gate_m
        if len(tids) > 0 and len(dets) > 0:
            det_xy = np.array([[d[0], d[1]] for d in dets], np.float64)
            dx = pred[:, 0:1] - det_xy[None, :, 0]
            dy = pred[:, 1:2] - det_xy[None, :, 1]
            dist = np.hypot(dx, dy)
            gate = float(cfg.match_gate_m)
            big = 1e6
            cost = np.where(dist <= gate, dist, big)
            rows, cols = linear_sum_assignment(cost)
            for r, c in zip(rows.tolist(), cols.tolist()):
                if dist[r, c] > gate:
                    continue
                tid = tids[r]
                tr = self.tracks[tid]
                nx, ny, nconf = dets[c]
                inst_vx = (nx - tr.x) / dt
                inst_vy = (ny - tr.y) / dt
                spd = math.hypot(inst_vx, inst_vy)
                if spd > cfg.max_speed_mps:
                    s = cfg.max_speed_mps / spd
                    inst_vx *= s
                    inst_vy *= s
                tr.vx = (1.0 - cfg.vel_ema) * tr.vx + cfg.vel_ema * inst_vx
                tr.vy = (1.0 - cfg.vel_ema) * tr.vy + cfg.vel_ema * inst_vy
                tr.x = (1.0 - cfg.pos_ema) * pred[r, 0] + cfg.pos_ema * nx
                tr.y = (1.0 - cfg.pos_ema) * pred[r, 1] + cfg.pos_ema * ny
                tr.conf = 0.5 * tr.conf + 0.5 * nconf
                tr.hits += 1
                tr.age += 1
                tr.missed = 0
                tr.occluded = False
                tr.last_t = float(t_s)
                matched_t.add(tid)
                matched_d.add(c)

        # 3) Age unmatched tracks (hold longer if occluded, retire fast if clearly empty)
        to_drop = []
        for i, tid in enumerate(tids):
            if tid in matched_t:
                continue
            tr = self.tracks[tid]
            tr.missed += 1
            tr.age += 1
            tr.vx *= cfg.vel_decay
            tr.vy *= cfg.vel_decay
            tr.x = float(pred[i, 0])
            tr.y = float(pred[i, 1])
            occ = self._is_occluded(tr.x, tr.y, obs_grid, obs_cell_m)
            tr.occluded = occ
            limit = cfg.max_missed_occluded if (occ and tr.hits >= cfg.min_hits) else cfg.max_missed_visible
            if tr.hits < cfg.min_hits or tr.missed > limit:
                to_drop.append(tid)
        for tid in to_drop:
            del self.tracks[tid]

        # 4) Spawn new tracks for unmatched detections (skip if already right on a coasting track)
        for j, (dx, dy, dconf) in enumerate(dets):
            if j in matched_d:
                continue
            tid = self._next_id
            self._next_id += 1
            self.tracks[tid] = TrackedPiece(
                piece_id=tid, x=dx, y=dy, conf=dconf, hits=1, age=1,
                missed=0, occluded=False, last_t=float(t_s),
            )

        out = [tr for tr in self.tracks.values() if tr.hits >= cfg.min_hits]
        out.sort(key=lambda t: t.piece_id)
        return out


class BEVPieceDetector:
    """2026 zero-training individual ball detector on fine (0.05 m/px) multi-cam BEV.

    Projects each calibrated view's yellow probability map + occluder mask onto
    the 0.05 m carpet grid, fuses across views weighted by sin(elev)^3, runs a
    scale-invariant Gaussian matched filter, and extracts local maxima with
    hard-sphere NMS (min separation ``nms_radius_m``).
    """

    def __init__(self, field_dims: tuple, views: Sequence[ViewSpec],
                 fuel_cfg: Optional[FloorFuelConfig] = None,
                 piece_cfg: Optional[PieceTrackerConfig] = None,
                 prisms: Sequence = ()):
        self.L, self.W = float(field_dims[0]), float(field_dims[1])
        self.fuel_cfg = fuel_cfg or FloorFuelConfig()
        self.cfg = piece_cfg or PieceTrackerConfig()

        # Build dedicated BEV maps with sub_div matching sub_m (cell_m=0.25, sub_div=5 -> 0.05 m)
        sub_div = max(1, int(round(self.fuel_cfg.cell_m / self.cfg.sub_m)))
        self.sub_m = self.fuel_cfg.cell_m / sub_div
        bev_cfg = FloorFuelConfig(**{
            **self.fuel_cfg.to_dict(),
            "sub_div": sub_div,
            "min_sin_elev": self.cfg.min_sin_elev,
            "view_weight_exp": self.cfg.view_weight_exp,
        })
        self.bev_cfg = bev_cfg
        self.view_maps: dict[str, ViewBEVMap] = {
            v.name: ViewBEVMap(v, (self.L, self.W), bev_cfg, prisms=prisms)
            for v in views
        }
        any_vm = next(iter(self.view_maps.values()), None)
        self.sub_ny = any_vm.sub_ny if any_vm else int(math.ceil(self.W / self.sub_m))
        self.sub_nx = any_vm.sub_nx if any_vm else int(math.ceil(self.L / self.sub_m))
        self.ny = any_vm.ny if any_vm else int(math.ceil(self.W / self.fuel_cfg.cell_m))
        self.nx = any_vm.nx if any_vm else int(math.ceil(self.L / self.fuel_cfg.cell_m))
        self.sd = sub_div

        # Precompute per-subcell sin_elev weights for fast fusion
        self._sub_weights: dict[str, np.ndarray] = {}
        for name, vm in self.view_maps.items():
            # Expand cell fusion weight to sub-grid
            w_sub = np.repeat(np.repeat(vm.fusion_weight, self.sd, axis=0), self.sd, axis=1)
            self._sub_weights[name] = np.where(vm.valid_sub, w_sub, 0.0).astype(np.float32)

        # Non-floor mask (hub footprints) at sub-grid resolution
        non_floor_cell = _build_non_floor_mask((self.L, self.W), self.fuel_cfg.cell_m, prisms)
        self.floor_sub = ~np.repeat(np.repeat(non_floor_cell, self.sd, axis=0), self.sd, axis=1)

    def detect(self, view_frames: Mapping[str, np.ndarray],
               robot_boxes: Optional[Mapping[str, Sequence]] = None,
               person_boxes: Optional[Mapping[str, Sequence]] = None,
               robot_positions_m: Sequence = ()) -> tuple[list[tuple[float, float, float]], np.ndarray]:
        """Return ``(detections, obs_cell_mask)`` where ``detections`` is a list
        of ``(x_m, y_m, conf)`` and ``obs_cell_mask`` is ``(ny, nx)`` bool."""
        robot_boxes = robot_boxes or {}
        person_boxes = person_boxes or {}

        num = np.zeros((self.sub_ny, self.sub_nx), np.float32)
        den = np.zeros((self.sub_ny, self.sub_nx), np.float32)

        for name, bgr in view_frames.items():
            vm = self.view_maps.get(name)
            if vm is None or bgr is None:
                continue
            w, h = vm.view_size
            if bgr.shape[1] != w or bgr.shape[0] != h:
                bgr = cv2.resize(bgr, (w, h), interpolation=cv2.INTER_AREA)
            p_y = score_yellow_fuel(bgr, self.bev_cfg)
            occ = vm.build_occluder_mask(robot_boxes.get(name, ()), person_boxes.get(name, ()))
            bev_y = cv2.remap(p_y, vm.map_u, vm.map_v,
                              interpolation=cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
            bev_occ = cv2.remap(occ, vm.map_u, vm.map_v,
                                interpolation=cv2.INTER_NEAREST,
                                borderMode=cv2.BORDER_CONSTANT, borderValue=255)
            wt = np.where(bev_occ == 0, self._sub_weights[name], 0.0)
            num += bev_y * wt
            den += wt

        obs_sub = (den > 1e-6) & self.floor_sub
        bev = np.where(obs_sub, num / np.maximum(den, 1e-6), 0.0).astype(np.float32)

        # Mask robot ground footprints
        r_rad = float(self.fuel_cfg.robot_footprint_m)
        if r_rad > 0 and robot_positions_m:
            r_px = int(math.ceil(r_rad / self.sub_m))
            for pos in robot_positions_m:
                if pos is None or len(pos) < 2:
                    continue
                sx = int(round(float(pos[0]) / self.sub_m))
                sy = int(round(float(pos[1]) / self.sub_m))
                cv2.circle(bev, (sx, sy), r_px, 0.0, -1)
                obs_u8 = obs_sub.astype(np.uint8)
                cv2.circle(obs_u8, (sx, sy), r_px, 0, -1)
                obs_sub = obs_u8 > 0

        # Cell-level observation mask for tracker occlusion-hold
        obs_cell = obs_sub.reshape(self.ny, self.sd, self.nx, self.sd).mean(axis=(1, 3)) >= 0.30

        # Scale-invariant matched filter (Gaussian sigma ~ 0.055 m matches a 0.15 m sphere)
        sig = max(0.6, self.cfg.smooth_sigma_m / self.sub_m)
        resp = cv2.GaussianBlur(bev, (0, 0), sigmaX=sig, sigmaY=sig)
        resp = np.where(obs_sub, resp, 0.0)

        # Local maxima via 3x3 dilation (0.15 m neighborhood) + greedy hard-sphere NMS
        k3 = np.ones((3, 3), np.uint8)
        dil = cv2.dilate(resp, k3)
        is_peak = (resp >= self.cfg.peak_thresh) & (resp >= dil - 1e-6)
        ys, xs = np.nonzero(is_peak)
        if len(xs) == 0:
            return [], obs_cell

        scores = resp[ys, xs]
        order = np.argsort(-scores)
        min_d2 = float(self.cfg.nms_radius_m) ** 2
        kept: list[tuple[float, float, float]] = []

        for idx in order.tolist():
            px, py = int(xs[idx]), int(ys[idx])
            # Sub-pixel parabolic refinement in 3x3 neighborhood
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

        return kept, obs_cell
