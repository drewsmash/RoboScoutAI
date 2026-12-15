#!/usr/bin/env python3
"""Benchmark FloorFuelTracker against Blender-simulated 3-D ball ground truth.

Reads exact per-frame positions of all 504 fuel balls + robots from the match
glTF (.glb), aligns them to the broadcast video via ``*.hud.jsonl``, runs
``FloorFuelTracker``, and reports:
  1. Grid spatial correlation (r), MAE, and binary IoU (visible & all cells)
  2. Zone mass correlation (r) and normalized MAE (blue / neutral / red / total)
  3. Cluster precision, recall, F1, and centroid error (m)
  4. Hopper & airborne false-positive leakage onto empty carpet cells
  5. Side-by-side visual diagnostic PNGs (camera views + GT BEV + Pred BEV)

Example:
    .venv/bin/python scripts/floor_fuel_bench.py \
        --out data/eval/floor_fuel/sim_qm8_v1
"""
from __future__ import annotations

import argparse
import json
import math
import struct
import sys
import time
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from web.field.calibration import CameraCalibration
from web.field.field_model import FieldModel
from web.field.floor_fuel import (
    FUEL_RADIUS_M,
    FloorFuelConfig,
    FloorFuelTracker,
    ViewSpec,
    save_floor_fuel,
    score_yellow_fuel,
)
from web.field.occlusion import hub_prisms
from web.scouting import field_rules

DEFAULT_VIDEO = REPO / "data/blender_sim/renders/full_v1/full_sim.mp4"
DEFAULT_HUD_JSONL = REPO / "data/blender_sim/renders/full_v1/full_sim.mp4.hud.jsonl"
DEFAULT_GLB = REPO / "data/blender_sim/manta_qm8_drive/manta-2026cur-qm8-30fps.glb"
DEFAULT_SIDECAR = REPO / "data/blender_sim/manta_qm8_drive/manta-2026cur-qm8-30fps.json"
DEFAULT_CAMERAS = REPO / "data/blender_sim/manta_qm8_drive/real_cameras.json"

# Standard broadcast overlay masks for Curie 2026 (same as stored 2026cur calibrations)
DEFAULT_VIEW_MASKS = {
    "main": [(0, 0, 1920, 125)],   # top scoreboard + fuel counter badges
    "corner_left": [(509, 278, 450, 76), (0, 0, 956, 44), (932, 1, 28, 375)],
    "corner_right": [(0, 278, 450, 74), (8, 1, 951, 45), (1, 1, 21, 373)],
}


# ------------------------------------------------------------------ glTF truth

class GLBMatchTruth:
    """Fast pure-NumPy reader for Manta Blender glTF fuel + robot tracks."""

    def __init__(self, glb_path: Path, sidecar_path: Path):
        with open(sidecar_path, "r", encoding="utf-8") as f:
            sidecar = json.load(f)
        self.L = float(sidecar["field"]["lengthM"])
        self.W = float(sidecar["field"]["widthM"])
        self.fps = float(sidecar.get("fps", 30.0))

        with open(glb_path, "rb") as f:
            f.read(12)
            c0_len, _ = struct.unpack("<II", f.read(8))
            gltf = json.loads(f.read(c0_len))
            c1_len, _ = struct.unpack("<II", f.read(8))
            bin_data = f.read(c1_len)

        def read_accessor(acc_idx: int) -> np.ndarray:
            acc = gltf["accessors"][acc_idx]
            bv = gltf["bufferViews"][acc["bufferView"]]
            offset = bv.get("byteOffset", 0) + acc.get("byteOffset", 0)
            ctype = {5126: np.float32, 5123: np.uint16, 5125: np.uint32}[acc["componentType"]]
            ncomp = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}[acc["type"]]
            arr = np.frombuffer(bin_data, dtype=ctype, count=acc["count"] * ncomp, offset=offset)
            return arr.reshape(acc["count"], ncomp) if ncomp > 1 else arr

        anim = gltf["animations"][0]
        node_names = {i: n.get("name", "") for i, n in enumerate(gltf["nodes"])}
        self.fuel: list[dict] = []
        self.robots: list[dict] = []
        by_name: dict[str, dict] = {}
        for ch in anim["channels"]:
            name = node_names.get(ch["target"]["node"], "")
            if not (name.startswith("fuel_") or name.startswith("robot_")):
                continue
            # Ignore robot child nodes (_turret, _hopper)
            if name.startswith("robot_") and ("_turret" in name or "_hopper" in name):
                continue
            samp = anim["samplers"][ch["sampler"]]
            times = read_accessor(samp["input"])
            vals = read_accessor(samp["output"])
            by_name.setdefault(name, {"name": name})[ch["target"]["path"]] = (times, vals)

        for name in sorted(by_name):
            tr = by_name[name]
            if "translation" not in tr:
                continue
            if name.startswith("fuel_"):
                self.fuel.append(tr)
            else:
                self.robots.append(tr)

    def _sample_vec(self, times: np.ndarray, vals: np.ndarray, t_q: float) -> np.ndarray:
        idx = int(np.searchsorted(times, t_q, side="right") - 1)
        idx = max(0, min(idx, len(times) - 1))
        return vals[idx]

    def sample(self, glb_frame: int) -> dict:
        """Sample exact WPILib (x, y, z) of robots & categorised fuel balls."""
        t_q = float(glb_frame) / self.fps
        halfL, halfW = self.L * 0.5, self.W * 0.5

        robot_xyz = []
        for r in self.robots:
            X, Y, Z = self._sample_vec(*r["translation"], t_q)
            robot_xyz.append((float(X + halfL), float(-Z + halfW), float(Y)))
        robot_arr = np.array(robot_xyz, np.float64) if robot_xyz else np.zeros((0, 3))

        floor_pts = []
        held_pts = []
        air_pts = []
        for f in self.fuel:
            if "scale" in f:
                s = self._sample_vec(*f["scale"], t_q)
                if s[0] < 0.5:
                    continue
            X, Y, Z = self._sample_vec(*f["translation"], t_q)
            x, y, z = float(X + halfL), float(-Z + halfW), float(Y)
            if not (0.0 <= x <= self.L and 0.0 <= y <= self.W):
                continue  # outpost chutes / outside field walls
            if z <= 0.22:
                # Carpet or bump fuel (z=0.075 on carpet, up to ~0.22 on bump/2nd layer)
                floor_pts.append((x, y, z))
            else:
                # Held inside a robot hopper vs airborne
                is_held = False
                if len(robot_arr):
                    d2 = np.hypot(robot_arr[:, 0] - x, robot_arr[:, 1] - y)
                    if float(d2.min()) <= 0.58 and z <= 1.25:
                        is_held = True
                if is_held:
                    held_pts.append((x, y, z))
                else:
                    air_pts.append((x, y, z))

        return {
            "robots": robot_arr,
            "floor": np.array(floor_pts, np.float64) if floor_pts else np.zeros((0, 3)),
            "held": np.array(held_pts, np.float64) if held_pts else np.zeros((0, 3)),
            "air": np.array(air_pts, np.float64) if air_pts else np.zeros((0, 3)),
        }


def rasterize_gt_grid(floor_xyz: np.ndarray, field_dims: tuple,
                      cell_m: float = 0.25, sub_div: int = 5,
                      floor_mask: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Rasterize true floor fuel spheres as 0.15 m disks into (gt_density, gt_count)."""
    L, W = float(field_dims[0]), float(field_dims[1])
    nx = max(1, int(math.ceil(L / cell_m)))
    ny = max(1, int(math.ceil(W / cell_m)))
    sub_m = cell_m / sub_div
    occ = np.zeros((ny * sub_div, nx * sub_div), np.uint8)
    counts = np.zeros((ny, nx), np.int32)
    r_px = max(1, int(round(FUEL_RADIUS_M / sub_m)))

    for x, y, _z in floor_xyz:
        sx = int(round(x / sub_m))
        sy = int(round(y / sub_m))
        cv2.circle(occ, (sx, sy), r_px, 1, -1)
        ix = min(max(int(x / cell_m), 0), nx - 1)
        iy = min(max(int(y / cell_m), 0), ny - 1)
        counts[iy, ix] += 1

    density = occ.reshape(ny, sub_div, nx, sub_div).mean(axis=(1, 3)).astype(np.float32)
    if floor_mask is not None:
        density = np.where(floor_mask, density, 0.0)
        counts = np.where(floor_mask, counts, 0)
    return density, counts


def project_oracle_robot_boxes(robot_xyz: np.ndarray, views: list[ViewSpec],
                               half_xy: float = 0.48, z_top: float = 0.72) -> dict:
    """Project 3-D robot cuboids into each camera view to form oracle occluder boxes."""
    out = {v.name: [] for v in views}
    if len(robot_xyz) == 0:
        return out
    corners_local = np.array([
        [dx, dy, dz]
        for dx in (-half_xy, half_xy)
        for dy in (-half_xy, half_xy)
        for dz in (0.0, z_top)
    ], np.float64)
    for v in views:
        w, h = v.cal.image_size
        for rx, ry, rz in robot_xyz:
            pts = corners_local + np.array([rx, ry, max(0.0, rz)])
            uv, ok = v.cal.project_checked(pts, margin_px=200.0, image_size=(w, h))
            if ok.sum() < 4:
                continue
            pts_ok = uv[ok]
            x1, y1 = float(pts_ok[:, 0].min()), float(pts_ok[:, 1].min())
            x2, y2 = float(pts_ok[:, 0].max()), float(pts_ok[:, 1].max())
            x1, y1 = max(0.0, x1), max(0.0, y1)
            x2, y2 = min(float(w), x2), min(float(h), y2)
            if x2 - x1 >= 8 and y2 - y1 >= 8:
                out[v.name].append([x1, y1, x2, y2])
    return out


def load_sim_views(cameras_path: Path, use_corners: bool = True) -> list[ViewSpec]:
    """Build ViewSpecs from real_cameras.json."""
    raw = json.loads(cameras_path.read_text())
    cams = raw["cameras"]
    mapping = [("main", "main", False)]
    if use_corners:
        mapping += [("blueCorner", "corner_left", True), ("redCorner", "corner_right", True)]
    views = []
    for src_key, name, is_corner in mapping:
        c = cams[src_key]
        cal = CameraCalibration(
            K=np.array(c["K"], float),
            D=np.array(c["D"], float),
            rvec=np.array(c["rvec"], float).reshape(3, 1),
            tvec=np.array(c["tvec"], float).reshape(3, 1),
            image_size=tuple(c["image_size"]),
            crop_region=tuple(c["crop"]),
            field_season="2026-rebuilt-welded",
            mode="pinhole",
            masks=list(DEFAULT_VIEW_MASKS.get(name, ())),
        )
        views.append(ViewSpec(
            name=name, cal=cal, crop=tuple(c["crop"]),
            masks=list(DEFAULT_VIEW_MASKS.get(name, ())),
            is_corner=is_corner,
        ))
    return views


def load_hud_map(hud_jsonl: Path) -> dict[int, dict]:
    """out_frame -> hud record (contains glb 'frame', 't', 'period', 'displayTime')."""
    out = {}
    with open(hud_jsonl, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            out[int(rec["out_frame"])] = rec
    return out


def extract_clusters_from_grid(density: np.ndarray, floor_mask: np.ndarray,
                               cfg: FloorFuelConfig) -> list[dict]:
    """Stateless cluster extraction (used identically on GT grid)."""
    ny, nx = density.shape
    cell_area = cfg.cell_m * cfg.cell_m
    xs = (np.arange(nx, dtype=np.float32) + 0.5) * cfg.cell_m
    ys = (np.arange(ny, dtype=np.float32) + 0.5) * cfg.cell_m
    gx, gy = np.meshgrid(xs, ys)
    if cfg.cluster_smooth_sigma_m > 0:
        sig = cfg.cluster_smooth_sigma_m / cfg.cell_m
        smooth = cv2.GaussianBlur(density, (0, 0), sigmaX=sig, sigmaY=sig)
    else:
        smooth = density
    smooth = np.where(floor_mask, smooth, 0.0)
    binary = (smooth >= cfg.cluster_thresh).astype(np.uint8)
    n_labels, labels = cv2.connectedComponents(binary, connectivity=8)
    out = []
    for lbl in range(1, n_labels):
        mask = labels == lbl
        area = int(mask.sum()) * cell_area
        if area < cfg.cluster_min_area_m2:
            continue
        vals = density[mask]
        mass = float(vals.sum() * cell_area)
        if mass < cfg.cluster_min_mass:
            continue
        w = np.maximum(vals, 1e-4)
        cx = float((gx[mask] * w).sum() / w.sum())
        cy = float((gy[mask] * w).sum() / w.sum())
        cnts, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
        contour_m = []
        if cnts:
            biggest = max(cnts, key=cv2.contourArea)
            eps = max(0.5, cfg.cluster_contour_eps_m / cfg.cell_m)
            approx = cv2.approxPolyDP(biggest, eps, True).reshape(-1, 2)
            contour_m = [[(float(px) + 0.5) * cfg.cell_m, (float(py) + 0.5) * cfg.cell_m]
                         for px, py in approx]
        out.append({"cx": cx, "cy": cy, "area_m2": area, "mass": mass, "contour_m": contour_m})
    return out


# ------------------------------------------------------------------ rendering

def _render_bev_panel(density: np.ndarray, title: str, field_dims: tuple,
                      cell_m: float, clusters: list[dict],
                      robots: np.ndarray | None = None,
                      ball_dots: np.ndarray | None = None,
                      obs_mask: np.ndarray | None = None,
                      px_per_m: float = 48.0) -> np.ndarray:
    L, W = field_dims
    pw = int(round(L * px_per_m))
    ph = int(round(W * px_per_m))
    canvas = np.full((ph + 30, pw, 3), 30, np.uint8)
    field_img = np.full((ph, pw, 3), 48, np.uint8)

    # Perceptual two-scale heatmap (matches Radar._draw_floor_fuel: crisp dense + halo-free sparse)
    d = np.clip(density.astype(np.float32), 0.0, 1.0)
    sig_sp = 0.50 / max(cell_m, 0.05)
    sig_dn = 0.22 / max(cell_m, 0.05)
    d_sp = cv2.GaussianBlur(np.minimum(d, 0.25), (0, 0), sigmaX=sig_sp, sigmaY=sig_sp)
    d_dn = cv2.GaussianBlur(d, (0, 0), sigmaX=sig_dn, sigmaY=sig_dn)
    sp_up = cv2.resize(np.flipud(d_sp), (pw, ph), interpolation=cv2.INTER_LINEAR)
    dn_up = cv2.resize(np.flipud(d_dn), (pw, ph), interpolation=cv2.INTER_LINEAR)
    sharp_up = cv2.resize(np.flipud(d), (pw, ph), interpolation=cv2.INTER_LINEAR)

    t_sp = np.clip((sp_up - 0.015) / 0.11, 0.0, 1.0) ** 0.70 * 0.45
    t_dn = np.where(dn_up >= 0.09,
                    0.38 + 0.62 * np.clip((dn_up - 0.09) / 0.65, 0.0, 1.0) ** 0.80,
                    0.0)
    t_dot = np.clip((sharp_up - 0.06) / 0.55, 0.0, 1.0) ** 0.75 * 0.65
    t = np.maximum(np.maximum(t_sp, t_dn), t_dot)

    low_w = np.clip(t * 2.0, 0.0, 1.0)
    hi_w = np.clip((t - 0.5) * 2.0, 0.0, 1.0)
    heat = np.zeros((ph, pw, 3), np.float32)
    heat[:, :, 0] = np.where(t <= 0.5, 45.0 - 25.0 * low_w, 20.0 * (1.0 - hi_w))
    heat[:, :, 1] = np.where(t <= 0.5, 195.0 + 35.0 * low_w, 230.0 - 35.0 * hi_w)
    heat[:, :, 2] = np.where(t <= 0.5, 170.0 + 75.0 * low_w, 245.0 + 10.0 * hi_w)
    alpha = np.where(t > 0.01, 0.18 + 0.62 * np.power(t, 0.75), 0.0)
    alpha = np.clip(alpha, 0.0, 0.80)[:, :, None]
    field_img = np.clip(field_img * (1.0 - alpha) + heat * alpha, 0, 255).astype(np.uint8)

    # Subtle blue tint on currently occluded cells
    if obs_mask is not None:
        o_flip = np.flipud((~obs_mask).astype(np.uint8))
        o_up = cv2.resize(o_flip, (pw, ph), interpolation=cv2.INTER_NEAREST) > 0
        field_img[o_up] = np.clip(field_img[o_up].astype(np.float32) * 0.72 + np.array([40, 15, 10]), 0, 255).astype(np.uint8)

    def f2p(x, y):
        return (int(round(x * px_per_m)), int(round((W - y) * px_per_m)))

    # Midline & alliance zone lines
    cv2.line(field_img, f2p(L / 2, 0), f2p(L / 2, W), (100, 100, 100), 1)
    cv2.line(field_img, f2p(4.0, 0), f2p(4.0, W), (120, 80, 50), 1)
    cv2.line(field_img, f2p(L - 4.0, 0), f2p(L - 4.0, W), (50, 80, 120), 1)

    if ball_dots is not None and len(ball_dots):
        for bx, by, _ in ball_dots:
            cv2.circle(field_img, f2p(bx, by), 2, (210, 255, 255), -1)

    for c in clusters:
        pts = c.get("contour_m") or []
        tier = c.get("tier", "dense")
        if len(pts) >= 3:
            poly = np.array([f2p(p[0], p[1]) for p in pts], np.int32)
            col = (50, 210, 220) if tier == "sparse" else (255, 255, 255)
            cv2.polylines(field_img, [poly], True, col, 1, cv2.LINE_AA)
        cv2.circle(field_img, f2p(c["cx"], c["cy"]), 3,
                   (50, 210, 220) if tier == "sparse" else (0, 255, 255), -1)

    if robots is not None and len(robots):
        for rx, ry, _ in robots:
            cv2.circle(field_img, f2p(rx, ry), 7, (255, 160, 60), 2, cv2.LINE_AA)

    canvas[30:, :] = field_img
    cv2.putText(canvas, title, (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.58,
                (240, 240, 240), 1, cv2.LINE_AA)
    return canvas


def save_diagnostic_panel(out_path: Path, main_bgr: np.ndarray, main_boxes: list,
                          cfg: FloorFuelConfig, field_dims: tuple,
                          gt_density: np.ndarray, pred_density: np.ndarray,
                          obs_mask: np.ndarray, gt_clusters: list, pred_clusters: list,
                          gt_sample: dict, t_match: float) -> None:
    """Write a combined diagnostic PNG: annotated main view over GT vs Pred BEV."""
    vis_main = main_bgr.copy()
    py = score_yellow_fuel(main_bgr, cfg)
    # Tint detected yellow softly green-cyan on main view for inspection
    tint = np.zeros_like(vis_main)
    tint[:, :, 1] = 255
    mask_y = (py > 0.35)[:, :, None]
    vis_main = np.where(mask_y, (vis_main * 0.65 + tint * 0.35).astype(np.uint8), vis_main)
    for b in main_boxes:
        cv2.rectangle(vis_main, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), (255, 200, 0), 2)

    gt_mass = float(gt_density.sum() * cfg.cell_m * cfg.cell_m)
    pr_mass = float(pred_density.sum() * cfg.cell_m * cfg.cell_m)
    p_gt = _render_bev_panel(
        gt_density, f"GT floor fuel  t={t_match:.1f}s  balls={len(gt_sample['floor'])}  mass={gt_mass:.2f}m2  clusters={len(gt_clusters)}",
        field_dims, cfg.cell_m, gt_clusters, robots=gt_sample["robots"], ball_dots=gt_sample["floor"],
    )
    p_pr = _render_bev_panel(
        pred_density, f"PRED floor fuel  mass={pr_mass:.2f}m2  clusters={len(pred_clusters)}  obs={obs_mask.mean()*100:.0f}%",
        field_dims, cfg.cell_m, pred_clusters, robots=gt_sample["robots"], obs_mask=obs_mask,
    )
    bot = np.hstack([p_gt, p_pr])
    top_h = int(round(vis_main.shape[0] * bot.shape[1] / vis_main.shape[1]))
    top = cv2.resize(vis_main, (bot.shape[1], top_h), interpolation=cv2.INTER_AREA)
    out = np.vstack([top, bot])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), out)


# ------------------------------------------------------------------ evaluation

def match_clusters(gt_clusters: list, pred_clusters: list,
                   max_dist_m: float = 1.5, min_mass: float = 0.15) -> tuple[int, int, int, list[float]]:
    """Greedy nearest-centroid matching between GT and predicted dense clusters."""
    gt = [c for c in gt_clusters if c.get("tier", "dense") == "dense" and c["mass"] >= min_mass]
    pr = [c for c in pred_clusters if c.get("tier", "dense") == "dense" and c["mass"] >= min_mass]
    used_pr = set()
    tp = 0
    dists = []
    for g in sorted(gt, key=lambda c: -c["mass"]):
        best_j, best_d = None, max_dist_m
        for j, p in enumerate(pr):
            if j in used_pr:
                continue
            d = math.hypot(g["cx"] - p["cx"], g["cy"] - p["cy"])
            if d <= best_d:
                best_d, best_j = d, j
        if best_j is not None:
            tp += 1
            used_pr.add(best_j)
            dists.append(best_d)
    fp = len(pr) - tp
    fn = len(gt) - tp
    return tp, fp, fn, dists


def leakage_at_elevated(points_xyz: np.ndarray, main_cal: CameraCalibration,
                        pred_density: np.ndarray, gt_density: np.ndarray,
                        cell_m: float, ball_z_m: float) -> list[float]:
    """Measure predicted floor density at the carpet shadow of elevated (hopper/air) balls."""
    if len(points_xyz) == 0:
        return []
    ny, nx = pred_density.shape
    uv, ok = main_cal.project_checked(points_xyz, margin_px=0.0)
    leaks = []
    for i in range(len(points_xyz)):
        if not ok[i]:
            continue
        xy = main_cal.image_to_field((float(uv[i, 0]), float(uv[i, 1])), z=ball_z_m)
        if xy is None:
            continue
        ix = int(xy[0] / cell_m)
        iy = int(xy[1] / cell_m)
        if 0 <= ix < nx and 0 <= iy < ny and gt_density[iy, ix] < 0.05:
            leaks.append(float(pred_density[iy, ix]))
    return leaks


def run_benchmark(args) -> dict:
    t0 = time.perf_counter()
    fm = FieldModel.load("2026-rebuilt-welded")
    prisms = hub_prisms(fm)
    rules = field_rules.auto_rules(2026)
    az = rules.alliance_zone_x if rules else fm.length_m / 3.0

    truth = GLBMatchTruth(Path(args.glb), Path(args.sidecar))
    hud_map = load_hud_map(Path(args.hud_jsonl))
    views = load_sim_views(Path(args.cameras), use_corners=not args.main_only)

    cfg = FloorFuelConfig(
        cell_m=args.cell_m,
        sample_hz=args.sample_hz,
        burst_frames=args.burst_frames,
        burst_quantile=args.burst_quantile,
        grazing_exp=args.grazing_exp,
        ema_tau_s=args.ema_tau_s,
        robot_pad_up_frac=args.robot_pad_up,
        robot_footprint_m=0.0 if args.no_robot_mask else args.robot_footprint_m,
    )
    tracker = FloorFuelTracker((truth.L, truth.W), views, config=cfg,
                               prisms=prisms, alliance_zone_x=az)

    # Determine which 60 fps output frames to sample:
    # At sample_hz (e.g. 2 Hz = every 30 frames of 60 fps), take a burst of
    # `burst_frames` frames spaced by `burst_step` (default 6 frames = 0.1 s).
    cap = cv2.VideoCapture(str(args.video))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video {args.video}")
    vid_fps = cap.get(cv2.CAP_PROP_FPS) or 60.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    max_frame = min(total_frames, int(args.max_s * vid_fps)) if args.max_s > 0 else total_frames
    step_frames = max(1, int(round(vid_fps / cfg.sample_hz)))
    burst_step = max(1, int(round(vid_fps * 0.10)))  # 0.1 s = 10 fps

    emit_frames = list(range(burst_step * (cfg.burst_frames - 1), max_frame, step_frames))
    needed_set = set()
    emit_set = set(emit_frames)
    for ef in emit_frames:
        for k in range(cfg.burst_frames):
            needed_set.add(max(0, ef - k * burst_step))
    max_needed = max(needed_set) if needed_set else 0

    diag_times = [float(x) for x in args.diag_times.split(",") if x.strip()]
    saved_diags = set()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Accumulators
    corrs_all, corrs_vis = [], []
    maes_all, maes_vis = [], []
    ious_all, ious_vis = [], []
    zone_gt = {z: [] for z in ("blue_alliance", "neutral", "red_alliance", "total")}
    zone_pr = {z: [] for z in ("blue_alliance", "neutral", "red_alliance", "total")}
    c_tp = c_fp = c_fn = 0
    c_dists: list[float] = []
    hopper_leaks: list[float] = []
    air_leaks: list[float] = []
    loc_empty_all: list[np.ndarray] = []
    loc_sparse_all: list[np.ndarray] = []
    loc_dense_all: list[np.ndarray] = []
    snapshots: list[dict] = []

    main_cal = next(v.cal for v in views if v.name == "main")
    cell_area = cfg.cell_m * cfg.cell_m

    fi = 0
    while fi <= max_needed:
        if fi not in needed_set:
            if not cap.grab():
                break
            fi += 1
            continue
        ok, full_bgr = cap.read()
        if not ok:
            break

        hrec = hud_map.get(fi)
        if hrec is None:
            fi += 1
            continue
        glb_f = int(hrec["frame"])
        t_match = float(hrec["t"])
        period = str(hrec.get("period", "")).lower()
        remaining = hrec.get("displayTime")

        # Crop views
        view_frames = {}
        for v in views:
            cx, cy, cw, ch = v.crop
            view_frames[v.name] = full_bgr[cy:cy + ch, cx:cx + cw]

        gt_sample = truth.sample(glb_f)
        if args.no_robot_mask:
            rboxes = {v.name: [] for v in views}
            rpos = ()
        else:
            rboxes = project_oracle_robot_boxes(gt_sample["robots"], views)
            rpos = [(float(r[0]), float(r[1])) for r in gt_sample["robots"]]

        is_emit = fi in emit_set
        snap = tracker.update(
            frame_num=fi, t_s=t_match, view_frames=view_frames,
            robot_boxes=rboxes, robot_positions_m=rpos,
            t_match=t_match, period=period, remaining=remaining,
            force_emit=is_emit,
        )

        if is_emit and snap is not None:
            snapshots.append(snap)
            gt_d, _gt_cnt = rasterize_gt_grid(
                gt_sample["floor"], (truth.L, truth.W),
                cell_m=cfg.cell_m, sub_div=cfg.sub_div,
                floor_mask=tracker.floor_mask,
            )
            pr_d = tracker.density
            fm_mask = tracker.floor_mask
            vis_mask = tracker.last_observed & fm_mask

            # Spatial correlation, MAE, binary IoU (>0.15)
            for m, c_list, mae_list, iou_list in (
                (fm_mask, corrs_all, maes_all, ious_all),
                (vis_mask, corrs_vis, maes_vis, ious_vis),
            ):
                if int(m.sum()) > 10:
                    g_v = gt_d[m]
                    p_v = pr_d[m]
                    if g_v.std() > 1e-5 and p_v.std() > 1e-5:
                        c_list.append(float(np.corrcoef(g_v, p_v)[0, 1]))
                    mae_list.append(float(np.abs(p_v - g_v).mean()))
                    gb = g_v >= 0.15
                    pb = p_v >= 0.15
                    union = int((gb | pb).sum())
                    if union > 0:
                        iou_list.append(float((gb & pb).sum()) / union)

            # Zone masses
            tot_g = tot_p = 0.0
            for zn, zm in tracker._zone_masks.items():
                gm = float(gt_d[zm].sum() * cell_area)
                pm = float(pr_d[zm].sum() * cell_area)
                zone_gt[zn].append(gm)
                zone_pr[zn].append(pm)
                tot_g += gm
                tot_p += pm
            zone_gt["total"].append(tot_g)
            zone_pr["total"].append(tot_p)

            # Clusters
            gt_cl = extract_clusters_from_grid(gt_d, fm_mask, cfg)
            tp, fp, fn, ds = match_clusters(gt_cl, snap["clusters"])
            c_tp += tp; c_fp += fp; c_fn += fn
            c_dists.extend(ds)

            # Hopper & airborne leakage
            hopper_leaks.extend(leakage_at_elevated(
                gt_sample["held"], main_cal, pr_d, gt_d, cfg.cell_m, cfg.ball_z_m,
            ))
            air_leaks.extend(leakage_at_elevated(
                gt_sample["air"], main_cal, pr_d, gt_d, cfg.cell_m, cfg.ball_z_m,
            ))

            # Low-density (1-4 balls/m^2) vs clear (0 balls/m^2) separation on 1 m^2 windows
            k4 = np.ones((4, 4), np.float32)
            gt_loc_balls = cv2.filter2D(_gt_cnt.astype(np.float32), -1, k4, borderType=cv2.BORDER_CONSTANT)
            pr_loc_d = cv2.filter2D(pr_d, -1, k4 / 16.0, borderType=cv2.BORDER_CONSTANT)
            vis_loc = cv2.filter2D(vis_mask.astype(np.float32), -1, k4 / 16.0, borderType=cv2.BORDER_CONSTANT) >= 0.75
            if vis_loc.any():
                loc_empty_all.append(pr_loc_d[vis_loc & (gt_loc_balls == 0)])
                loc_sparse_all.append(pr_loc_d[vis_loc & (gt_loc_balls >= 1) & (gt_loc_balls <= 4)])
                loc_dense_all.append(pr_loc_d[vis_loc & (gt_loc_balls >= 8)])

            # Diagnostic PNGs at requested timestamps
            for dt_target in diag_times:
                if dt_target not in saved_diags and t_match >= dt_target:
                    saved_diags.add(dt_target)
                    save_diagnostic_panel(
                        out_dir / f"diag_t{int(round(dt_target)):03d}s.png",
                        view_frames["main"], rboxes.get("main", []), cfg,
                        (truth.L, truth.W), gt_d, pr_d, tracker.last_observed,
                        gt_cl, snap["clusters"], gt_sample, t_match,
                    )
        fi += 1

    cap.release()
    elapsed = time.perf_counter() - t0

    # Aggregate metrics
    zone_summary = {}
    for zn in ("blue_alliance", "neutral", "red_alliance", "total"):
        g = np.array(zone_gt[zn], float)
        p = np.array(zone_pr[zn], float)
        r = float(np.corrcoef(g, p)[0, 1]) if len(g) > 2 and g.std() > 1e-5 and p.std() > 1e-5 else None
        mae = float(np.abs(p - g).mean()) if len(g) else None
        ratio = float(p.mean() / max(g.mean(), 1e-6)) if len(g) else None
        zone_summary[zn] = {
            "gt_mean_m2": round(float(g.mean()), 3) if len(g) else None,
            "pred_mean_m2": round(float(p.mean()), 3) if len(p) else None,
            "pred_over_gt": round(ratio, 3) if ratio is not None else None,
            "corr_r": round(r, 4) if r is not None else None,
            "mae_m2": round(mae, 3) if mae is not None else None,
        }

    prec = c_tp / max(c_tp + c_fp, 1)
    rec = c_tp / max(c_tp + c_fn, 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-9)

    le = np.concatenate(loc_empty_all) if loc_empty_all else np.zeros(0, np.float32)
    ls = np.concatenate(loc_sparse_all) if loc_sparse_all else np.zeros(0, np.float32)
    ld = np.concatenate(loc_dense_all) if loc_dense_all else np.zeros(0, np.float32)
    # Exact Mann-Whitney U / AUROC for sparse (1-4 balls/m^2) vs clear (0 balls/m^2)
    sparse_auroc = None
    tpr_at_5fpr = None
    if len(le) > 0 and len(ls) > 0:
        p95_e = float(np.quantile(le, 0.95))
        tpr_at_5fpr = float((ls > max(p95_e, 1e-4)).mean())
        # Rank-based AUROC on subsampled arrays (fast & exact up to 50k)
        rng = np.random.default_rng(0)
        e_sub = le if len(le) <= 25000 else rng.choice(le, 25000, replace=False)
        s_sub = ls if len(ls) <= 25000 else rng.choice(ls, 25000, replace=False)
        e_sorted = np.sort(e_sub)
        less = np.searchsorted(e_sorted, s_sub, side="left")
        le_eq = np.searchsorted(e_sorted, s_sub, side="right")
        sparse_auroc = float(((less + 0.5 * (le_eq - less)) / len(e_sorted)).mean())

    report = {
        "n_snapshots": len(snapshots),
        "elapsed_s": round(elapsed, 2),
        "ms_per_snapshot": round(1000.0 * elapsed / max(len(snapshots), 1), 1),
        "config": cfg.to_dict(),
        "flags": {"main_only": args.main_only, "no_robot_mask": args.no_robot_mask},
        "grid_all": {
            "corr_r": round(float(np.mean(corrs_all)), 4) if corrs_all else None,
            "mae": round(float(np.mean(maes_all)), 4) if maes_all else None,
            "iou_015": round(float(np.mean(ious_all)), 4) if ious_all else None,
        },
        "grid_visible": {
            "corr_r": round(float(np.mean(corrs_vis)), 4) if corrs_vis else None,
            "mae": round(float(np.mean(maes_vis)), 4) if maes_vis else None,
            "iou_015": round(float(np.mean(ious_vis)), 4) if ious_vis else None,
        },
        "low_density_vs_clear_1m2": {
            "clear_mean_d": round(float(le.mean()), 4) if len(le) else None,
            "clear_p95_d": round(float(np.quantile(le, 0.95)), 4) if len(le) else None,
            "sparse_1to4_mean_d": round(float(ls.mean()), 4) if len(ls) else None,
            "dense_8plus_mean_d": round(float(ld.mean()), 4) if len(ld) else None,
            "sparse_vs_clear_auroc": round(sparse_auroc, 4) if sparse_auroc is not None else None,
            "sparse_tpr_at_5pct_fpr": round(tpr_at_5fpr, 4) if tpr_at_5fpr is not None else None,
        },
        "zones": zone_summary,
        "clusters": {
            "tp": c_tp, "fp": c_fp, "fn": c_fn,
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
            "median_err_m": round(float(np.median(c_dists)), 3) if c_dists else None,
            "mean_err_m": round(float(np.mean(c_dists)), 3) if c_dists else None,
        },
        "leakage": {
            "hopper_samples": len(hopper_leaks),
            "hopper_mean_density": round(float(np.mean(hopper_leaks)), 4) if hopper_leaks else None,
            "hopper_frac_gt015": round(float(np.mean([v >= 0.15 for v in hopper_leaks])), 4) if hopper_leaks else None,
            "air_samples": len(air_leaks),
            "air_mean_density": round(float(np.mean(air_leaks)), 4) if air_leaks else None,
            "air_frac_gt015": round(float(np.mean([v >= 0.15 for v in air_leaks])), 4) if air_leaks else None,
        },
    }

    (out_dir / "report.json").write_text(json.dumps(report, indent=2))
    if args.save_json:
        doc = tracker.build_document(snapshots, meta={"source": str(args.video)})
        save_floor_fuel(out_dir / "floor_fuel.json.gz", doc)
    return report


def main():
    ap = argparse.ArgumentParser(description="Benchmark FloorFuelTracker on Blender sim GT")
    ap.add_argument("--video", default=str(DEFAULT_VIDEO))
    ap.add_argument("--hud-jsonl", default=str(DEFAULT_HUD_JSONL))
    ap.add_argument("--glb", default=str(DEFAULT_GLB))
    ap.add_argument("--sidecar", default=str(DEFAULT_SIDECAR))
    ap.add_argument("--cameras", default=str(DEFAULT_CAMERAS))
    ap.add_argument("--out", default=str(REPO / "data/eval/floor_fuel/sim_qm8_v1"))
    ap.add_argument("--sample-hz", type=float, default=2.0)
    ap.add_argument("--cell-m", type=float, default=0.25)
    ap.add_argument("--burst-frames", type=int, default=3)
    ap.add_argument("--burst-quantile", type=float, default=0.0)
    ap.add_argument("--grazing-exp", type=float, default=0.75)
    ap.add_argument("--ema-tau-s", type=float, default=0.60)
    ap.add_argument("--robot-pad-up", type=float, default=0.32)
    ap.add_argument("--robot-footprint-m", type=float, default=0.50)
    ap.add_argument("--max-s", type=float, default=0.0, help="Limit match seconds (0 = full)")
    ap.add_argument("--main-only", action="store_true")
    ap.add_argument("--no-robot-mask", action="store_true")
    ap.add_argument("--save-json", action="store_true")
    ap.add_argument("--diag-times", default="2,18,50,95,135")
    args = ap.parse_args()

    rep = run_benchmark(args)
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
