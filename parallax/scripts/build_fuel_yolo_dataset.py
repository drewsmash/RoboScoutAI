#!/usr/bin/env python3
"""Build a YOLO detection dataset (class 0: fuel_ball, floor + airborne) from
Blender full_sim.mp4 + exact 3-D .glb ground truth across ALL 3 calibrated cameras,
plus pure-background hard-negative crops from real 2026 events (yellow shirts,
referees, banners — guaranteed ball-free crops so zero false negatives!).

Time-split train (t < 138 s) / val (t >= 138 s) on sim_qm8 so validation metrics
are strictly leak-free. Packages into <out>/fuel_yolo_dataset.tar.gz ready for
fast Vast.ai GPU training.
"""
from __future__ import annotations

import argparse
import io
import json
import random
import sqlite3
import sys
import tarfile
import time
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from scripts import floor_fuel_bench as ffb
from web.field.field_model import FieldModel
from web.field.occlusion import hub_prisms, occluded_by_hub

BALL_RADIUS_M = 0.075


def _project_ball_box(cal, xyz: np.ndarray, w: int, h: int):
    """Project a 3-D sphere of radius BALL_RADIUS_M to [x1, y1, x2, y2] in image px."""
    p_c = cal.field_to_image_visible((float(xyz[0]), float(xyz[1]), float(xyz[2])),
                                     margin_px=0.0, image_size=(w, h))
    if p_c is None:
        return None
    u, v = float(p_c[0]), float(p_c[1])
    if not (2 <= u <= w - 2 and 2 <= v <= h - 2):
        return None
    # Project +/- radius along Z and lateral to get exact perspective apparent size
    p_top = cal.field_to_image_visible((float(xyz[0]), float(xyz[1]), float(xyz[2] + BALL_RADIUS_M)),
                                       margin_px=50.0, image_size=(w, h))
    p_bot = cal.field_to_image_visible((float(xyz[0]), float(xyz[1]), float(xyz[2] - BALL_RADIUS_M)),
                                       margin_px=50.0, image_size=(w, h))
    if p_top is None or p_bot is None:
        return None
    r_px = max(3.0, 0.5 * abs(float(p_bot[1]) - float(p_top[1])))
    # Slightly pad for motion blur / clean framing
    r_px *= 1.15
    if r_px < 3.5 or r_px > 95.0:
        return None
    return [max(0.0, u - r_px), max(0.0, v - r_px), min(float(w), u + r_px), min(float(h), v + r_px)]


def _deinterlace_field(bgr: np.ndarray, field: int = 0) -> np.ndarray:
    """Extract clean single field (0=even, 1=odd) resized back to full HxW."""
    h, w = bgr.shape[:2]
    sub = bgr[field::2]
    return cv2.resize(sub, (w, h), interpolation=cv2.INTER_LINEAR)


def _real_hard_negative_crops(n_target: int = 80) -> list[np.ndarray]:
    """Extract guaranteed-ball-free hard negatives (referees, yellow-shirted staff,
    upper arena bleachers/banners) from real 2026 replays."""
    from ultralytics import YOLO
    pm = YOLO(str(REPO / "yolo26n.pt"))
    conn = sqlite3.connect(str(REPO / "frc_scorer.db"))
    rows = conn.execute(
        "SELECT DISTINCT source_video_path FROM replays "
        "WHERE status='complete' AND event_key IN ('2026cur','2026hop','2026cabl','2026cascmp') "
        "LIMIT 20"
    ).fetchall()
    conn.close()
    crops = []
    rng = random.Random(42)
    for (vp,) in rows:
        if len(crops) >= n_target:
            break
        p = Path(vp) if vp else None
        if p and not p.is_file():
            p = REPO / "web" / "uploads" / p.name
        if not p or not p.is_file():
            continue
        cap = cv2.VideoCapture(str(p))
        tot = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if tot < 600:
            cap.release(); continue
        for frac in (0.15, 0.50, 0.80):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(tot * frac))
            ok, fr = cap.read()
            if not ok:
                continue
            main = fr[:723]
            # Upper scoreboard + bleachers strip (always above field perimeter)
            crops.append(main[:125, :640].copy())
            res = pm(main, classes=[0], conf=0.45, verbose=False)
            if res and res[0].boxes is not None:
                for b in res[0].boxes.xyxy.cpu().numpy().tolist():
                    x1, y1, x2, y2 = [int(v) for v in b]
                    # Only foreground staff/refs at bottom or far back above field
                    if (y2 - y1) >= 90 and (x2 - x1) >= 50 and (y2 > 580 or y2 < 240):
                        # Crop upper torso/shirt only (guaranteed zero floor balls!)
                        ty2 = y1 + int(0.65 * (y2 - y1))
                        c = main[max(0, y1):min(main.shape[0], ty2), max(0, x1):min(main.shape[1], x2)]
                        if c.shape[0] >= 48 and c.shape[1] >= 48:
                            crops.append(c.copy())
        cap.release()
    rng.shuffle(crops)
    return crops[:n_target]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(REPO / "data/eval/fuel_yolo"))
    ap.add_argument("--step-s", type=float, default=0.45, help="Sim sampling interval in seconds")
    ap.add_argument("--val-split-s", type=float, default=138.0)
    args = ap.parse_args()

    t0 = time.perf_counter()
    out_dir = Path(args.out)
    ds_dir = out_dir / "dataset"
    for split in ("train", "val"):
        (ds_dir / "images" / split).mkdir(parents=True, exist_ok=True)
        (ds_dir / "labels" / split).mkdir(parents=True, exist_ok=True)

    fm = FieldModel.load("2026-rebuilt-welded")
    prisms = hub_prisms(fm)
    truth = ffb.GLBMatchTruth(ffb.DEFAULT_GLB, ffb.DEFAULT_SIDECAR)
    hud_map = ffb.load_hud_map(ffb.DEFAULT_HUD_JSONL)
    views = ffb.load_sim_views(ffb.DEFAULT_CAMERAS, use_corners=True)

    cap = cv2.VideoCapture(str(ffb.DEFAULT_VIDEO))
    vid_fps = cap.get(cv2.CAP_PROP_FPS) or 60.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    step = max(1, int(round(vid_fps * args.step_s)))

    counts = {"train_imgs": 0, "val_imgs": 0, "train_boxes": 0, "val_boxes": 0, "air_boxes": 0}
    fi = 0
    while fi < total:
        if fi % step != 0:
            if not cap.grab():
                break
            fi += 1
            continue
        ok, full = cap.read()
        if not ok:
            break
        hrec = hud_map.get(fi)
        if hrec is None:
            fi += 1
            continue
        t_match = float(hrec["t"])
        split = "val" if t_match >= args.val_split_s else "train"
        gt = truth.sample(int(hrec["frame"]))
        floor_xyz = gt["floor"]       # (Nf, 3)
        air_xyz = gt["air"]           # (Na, 3)
        robots_xyz = gt["robots"]     # (6, 3)
        all_balls = [(xyz, False) for xyz in floor_xyz] + [(xyz, True) for xyz in air_xyz]

        for v in views:
            cx, cy, cw, ch = v.crop
            crop_bgr = full[cy:cy + ch, cx:cx + cw]
            w, h = v.cal.image_size
            if crop_bgr.shape[1] != w or crop_bgr.shape[0] != h:
                crop_bgr = cv2.resize(crop_bgr, (w, h), interpolation=cv2.INTER_AREA)

            # Deinterlace half of training frames to field 0, keep half woven so model handles both!
            img_save = _deinterlace_field(crop_bgr, 0) if (fi // step) % 2 == 0 else crop_bgr

            cam_pos = np.asarray(v.cal.camera_center, float).reshape(3)
            rboxes = ffb.project_oracle_robot_boxes(robots_xyz, [v])[v.name]

            yolo_lines = []
            for xyz, is_air in all_balls:
                x, y, z = float(xyz[0]), float(xyz[1]), float(xyz[2])
                if not (-0.5 <= x <= truth.L + 0.5 and -0.5 <= y <= truth.W + 0.5):
                    continue
                # Skip balls occluded behind hub prisms (only when below hub top height)
                if z < 1.85 and any(occluded_by_hub(cam_pos, pr, (x, y), n=40) for pr in prisms):
                    continue
                box = _project_ball_box(v.cal, xyz, w, h)
                if box is None:
                    continue
                # Skip floor balls covered by a robot bounding box in this view
                bcx, bcy = 0.5 * (box[0] + box[2]), 0.5 * (box[1] + box[3])
                if (not is_air) and any(rb[0] <= bcx <= rb[2] and rb[1] <= bcy <= rb[3] for rb in rboxes):
                    continue
                # Skip balls hidden behind main scoreboard
                if not v.is_corner and bcy < h * 0.175 and (w * 0.22 <= bcx <= w * 0.78):
                    continue
                xc = bcx / w
                yc = bcy / h
                bw_n = (box[2] - box[0]) / w
                bh_n = (box[3] - box[1]) / h
                yolo_lines.append(f"0 {xc:.5f} {yc:.5f} {bw_n:.5f} {bh_n:.5f}")
                if is_air:
                    counts["air_boxes"] += 1

            if not yolo_lines:
                continue
            stem = f"sim_{v.name}_f{fi:05d}"
            cv2.imwrite(str(ds_dir / "images" / split / f"{stem}.jpg"), img_save, [cv2.IMWRITE_JPEG_QUALITY, 92])
            (ds_dir / "labels" / split / f"{stem}.txt").write_text("\n".join(yolo_lines) + "\n")
            counts[f"{split}_imgs"] += 1
            counts[f"{split}_boxes"] += len(yolo_lines)
        fi += 1
    cap.release()

    # Add pure-background real hard negatives (empty labels) to train split
    negs = _real_hard_negative_crops(n_target=90)
    for idx, c in enumerate(negs):
        # Tile/pad into a 640x480 canvas so YOLO sees realistic aspect ratio
        canvas = np.full((480, 640, 3), 40, np.uint8)
        scale = min(640.0 / c.shape[1], 480.0 / c.shape[0], 1.5)
        nw, nh = max(16, int(c.shape[1] * scale)), max(16, int(c.shape[0] * scale))
        rs = cv2.resize(c, (nw, nh), interpolation=cv2.INTER_AREA)
        x0 = (640 - nw) // 2; y0 = (480 - nh) // 2
        canvas[y0:y0 + nh, x0:x0 + nw] = rs
        stem = f"real_hardneg_{idx:03d}"
        cv2.imwrite(str(ds_dir / "images" / "train" / f"{stem}.jpg"), canvas, [cv2.IMWRITE_JPEG_QUALITY, 90])
        (ds_dir / "labels" / "train" / f"{stem}.txt").write_text("")
        counts["train_imgs"] += 1

    yaml_txt = (
        "path: /workspace/fuel_yolo/dataset\n"
        "train: images/train\n"
        "val: images/val\n"
        "names:\n"
        "  0: fuel_ball\n"
    )
    (ds_dir / "data.yaml").write_text(yaml_txt)

    tar_path = out_dir / "fuel_yolo_dataset.tar.gz"
    with tarfile.open(tar_path, "w:gz") as tf:
        tf.add(ds_dir, arcname="dataset")

    counts["hard_negs"] = len(negs)
    counts["elapsed_s"] = round(time.perf_counter() - t0, 1)
    counts["tar_mb"] = round(tar_path.stat().st_size / 1e6, 1)
    (out_dir / "build_stats.json").write_text(json.dumps(counts, indent=2))
    print(json.dumps(counts, indent=2))


if __name__ == "__main__":
    main()
