"""YOLO-backed individual floor game-piece detector for ``FieldPieceTracker``.

Implements the detector-agnostic contract expected by
``web.field.piece_tracker.FieldPieceTracker``:
    ``detect(view_frames, ...) -> (list[PieceDetection], obs_grid)``

Runs a single-class ``fuel_ball`` YOLO model (e.g. ``models/fuel_yolo26s.pt``)
across calibrated camera views, projects each box's bottom-center (or center at
ball radius ``z = 0.075 m``) into field meters, filters out boxes inside robot /
person masks or hub prisms, and merges multi-view sightings via spatial NMS.

Also exposes ``detect_airborne_boxes(...)`` so launch/shooting pipelines can
optionally fuse learned airborne ball boxes (especially for low-arc passes or
washed-out arena lighting).
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Optional, Sequence

import cv2
import numpy as np

from web.field.floor_fuel import ViewSpec, perf_tick


@dataclass
class YOLOPieceConfig:
    weights: str = "models/fuel_yolo26s.pt"
    imgsz: int = 1280
    conf: float = 0.25
    iou: float = 0.55
    ball_radius_m: float = 0.075
    merge_dist_m: float = 0.14
    max_field_margin_m: float = 0.15
    # Run the model on the smallest stride-32 rectangle that holds every view at
    # its ``imgsz`` scale, in place of ``imgsz`` squares (a 1920x723 view fills
    # 38% of a 1280 square). Same image scale, less grey padding: about 2.5x
    # fewer pixels on the GPU, but boxes near the padded edges can move, so the
    # detections are close to, not equal to, the square ones (knob
    # floor_fuel_yolo_rect).
    rect: bool = False


def rect_imgsz(shapes_hw: Sequence[tuple[int, int]], imgsz: int, stride: int = 32) -> tuple[int, int]:
    """``(height, width)`` of the smallest stride-multiple rectangle that holds
    every ``(h, w)`` image scaled so its longer side is ``imgsz``: the scale the
    square letterbox uses, so each image is resized exactly as before."""
    need_h = need_w = stride
    for h, w in shapes_hw:
        r = float(imgsz) / max(h, w)
        need_h = max(need_h, int(round(h * r)))
        need_w = max(need_w, int(round(w * r)))
    return (int(math.ceil(need_h / stride) * stride), int(math.ceil(need_w / stride) * stride))


def _greedy_merge(raw_dets: Sequence[tuple], merge_dist_m: float) -> list[tuple[float, float, float]]:
    """Greedy spatial NMS over ``(score, x, y, ...)`` rows already sorted best
    first: keep a row unless a kept one lies within ``merge_dist_m`` of it.
    Returns ``[(x, y, min(1, score)), ...]`` in keep order.

    A few hundred balls a frame made the all-pairs test the detector's main CPU
    cost, so kept points are bucketed on a grid of ``2 * merge_dist_m`` cells and
    a row is only compared with the 3x3 cells around it. Two points within
    ``merge_dist_m`` are at most one cell apart, so the same rows are compared
    with the same expression and the same rows are kept."""
    kept: list[tuple[float, float, float]] = []
    r2 = merge_dist_m ** 2
    cell = 2.0 * float(merge_dist_m)
    if not cell > 0.0:
        for row in raw_dets:
            score, x, y = row[0], row[1], row[2]
            if any((x - kx) ** 2 + (y - ky) ** 2 <= r2 for kx, ky, _ks in kept):
                continue
            kept.append((x, y, min(1.0, score)))
        return kept
    grid: dict[tuple[int, int], list[tuple[float, float]]] = {}
    for row in raw_dets:
        score, x, y = row[0], row[1], row[2]
        ci, cj = math.floor(x / cell), math.floor(y / cell)
        dup = False
        for i in (ci - 1, ci, ci + 1):
            for j in (cj - 1, cj, cj + 1):
                bucket = grid.get((i, j))
                if bucket and any((x - kx) ** 2 + (y - ky) ** 2 <= r2 for kx, ky in bucket):
                    dup = True
                    break
            if dup:
                break
        if dup:
            continue
        kept.append((x, y, min(1.0, score)))
        grid.setdefault((ci, cj), []).append((x, y))
    return kept


class YOLOPieceDetector:
    """Multi-camera YOLO detector projecting individual game pieces onto field meters."""

    def __init__(
        self,
        field_dims: tuple[float, float],
        views: Sequence[ViewSpec],
        cfg: Optional[YOLOPieceConfig] = None,
        prisms: Sequence = (),
        model=None,
    ):
        self.L, self.W = float(field_dims[0]), float(field_dims[1])
        self.cfg = cfg or YOLOPieceConfig()
        self.views: dict[str, ViewSpec] = {v.name: v for v in views}
        self.prisms = list(prisms or ())
        self._model = model
        self.perf: Optional[dict] = None    # seconds per part (floor_fuel.perf_tick)
        if self._model is None:
            p = Path(self.cfg.weights)
            if not p.is_absolute():
                p = Path(__file__).resolve().parents[2] / p
            if not p.is_file():
                raise FileNotFoundError(f"YOLO fuel weights not found: {p}")
            from ultralytics import YOLO
            self._model = YOLO(str(p))

    def detect(
        self,
        view_frames: Mapping[str, np.ndarray],
        robot_boxes: Optional[Mapping[str, Sequence]] = None,
        person_boxes: Optional[Mapping[str, Sequence]] = None,
    ) -> tuple[list[tuple[float, float, float]], Optional[np.ndarray]]:
        robot_boxes = robot_boxes or {}
        person_boxes = person_boxes or {}
        vnames = [vn for vn in view_frames if vn in self.views and view_frames[vn] is not None]
        if not vnames:
            return [], None

        imgs = []
        scales = []
        for vn in vnames:
            vspec = self.views[vn]
            w, h = vspec.cal.image_size
            im = view_frames[vn]
            if im.shape[1] != w or im.shape[0] != h:
                im = cv2.resize(im, (w, h), interpolation=cv2.INTER_AREA)
            imgs.append(im)
            scales.append((w, h))

        _t = time.perf_counter()
        imgsz = self.cfg.imgsz
        if self.cfg.rect:
            imgsz = rect_imgsz([im.shape[:2] for im in imgs], self.cfg.imgsz)
        results = self._model.predict(
            imgs, imgsz=imgsz, conf=self.cfg.conf, iou=self.cfg.iou, verbose=False,
        )
        _t = perf_tick(self.perf, "tracker.piece_yolo_predict", _t)

        raw_dets: list[tuple[float, float, float, str]] = []  # (conf, x, y, view)
        for vn, res, (w, h) in zip(vnames, results or (), scales):
            if res is None or res.boxes is None or len(res.boxes) == 0:
                continue
            vspec = self.views[vn]
            excl = list(robot_boxes.get(vn) or ()) + list(person_boxes.get(vn) or ())
            masks = list(getattr(vspec.cal, "masks", ()) or ()) + list(vspec.masks or ())
            xyxy = res.boxes.xyxy.cpu().numpy()
            confs = res.boxes.conf.cpu().numpy()
            for box, cf in zip(xyxy, confs):
                u = 0.5 * float(box[0] + box[2])
                v = 0.5 * float(box[1] + box[3])
                # Skip detections inside scoreboard / static masks or robot/person boxes
                if any(m[0] <= u <= m[0] + m[2] and m[1] <= v <= m[1] + m[3] for m in masks):
                    continue
                if any(b[0] <= u <= b[2] and b[1] <= v <= b[3] for b in excl):
                    continue
                try:
                    xy = vspec.cal.image_to_field((u, v), z=self.cfg.ball_radius_m)
                except Exception:
                    continue
                if xy is None or not (np.isfinite(xy[0]) and np.isfinite(xy[1])):
                    continue
                x, y = float(xy[0]), float(xy[1])
                m_m = self.cfg.max_field_margin_m
                if not (-m_m <= x <= self.L + m_m and -m_m <= y <= self.W + m_m):
                    continue
                # Slight preference for elevated main view when merging duplicates
                score = float(cf) * (1.05 if not vspec.is_corner else 0.95)
                raw_dets.append((score, x, y, vn))

        # Greedy multi-view spatial NMS in field meters
        raw_dets.sort(key=lambda t: -t[0])
        kept = _greedy_merge(raw_dets, self.cfg.merge_dist_m)
        perf_tick(self.perf, "tracker.piece_yolo_project", _t)
        return kept, None
