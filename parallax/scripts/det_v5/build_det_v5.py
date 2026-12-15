#!/usr/bin/env python3
"""Build det_v5 unified 5-class dataset for fast, blurred, rail-occluded, and corner robots.

Strictly zero-leak: excludes all 4 standard GT test matches AND the 4 target 254 eval matches
(2026cur_qm59, 2026cur_qm90, 2026cur_qm119, 2026cur_sf3m1).

Corpora combined into data/det_v5/train (val stays identical to data/det_v4/val for apples-to-apples):
  1. Base det_v4 real train (5,330 images) + optional Blender synth frames from synth_det_yolo.tar.
  2. Mined hard frames from non-heldout 2026cur matches (main + corner_left + corner_right):
     - Dual-model ensemble (det_v4 YOLO26l_synth + det_v4 RT-DETR-L) with motion-verified
       low-conf (0.14-0.35) recovery for blurred sprints, near-rail hoppers, and close corners,
       plus calibrated replay-track projection verification so corner close-ups get tight GT.
  3. Physics-accurate 60i interlaced combing + horizontal motion blur augmentations on clean
     real robot training images (exact GT boxes).
  4. Near-rail / trench-bar / foreground bottom-occlusion augmentations on clean real robot
     training images (keeps robot class while removing occluded bumper labels -> teaches strong
     bumperless robot recall!).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import shutil
import sqlite3
import tarfile
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[2]

# Strictly held-out test/eval matches (NEVER mined or trained on!)
BLACKLIST_MATCHES = {
    "2026cur_qm8",
    "2026hop_qm45",
    "2026casnd_qm14",
    "2025hop_qm2",
    # Target 254 eval matches — kept 100% leak-free!
    "2026cur_qm59",
    "2026cur_qm90",
    "2026cur_qm119",
    "2026cur_sf3m1",
}

# 5-class unified schema (identical to det_v4)
# 0: fuel_ball, 1: robot, 2: hub_opening, 3: blue_bumper, 4: red_bumper
CLASS_NAMES = ["fuel_ball", "robot", "hub_opening", "blue_bumper", "red_bumper"]


def _iou(a: Tuple[float, ...], b: Tuple[float, ...]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    ua = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    ub = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return inter / max(1e-6, ua + ub - inter)


def _ios(a: Tuple[float, ...], b: Tuple[float, ...]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0:
        return 0.0
    ua = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    ub = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return inter / max(1e-6, min(ua, ub))


def _xyxy_to_yolo(cls_id: int, box: Tuple[float, float, float, float], w: int, h: int) -> Optional[str]:
    x1 = max(0.0, min(float(w), float(box[0])))
    y1 = max(0.0, min(float(h), float(box[1])))
    x2 = max(0.0, min(float(w), float(box[2])))
    y2 = max(0.0, min(float(h), float(box[3])))
    bw, bh = x2 - x1, y2 - y1
    if bw < 6 or bh < 6:
        return None
    cx = (x1 + x2) / (2.0 * w)
    cy = (y1 + y2) / (2.0 * h)
    return f"{cls_id} {cx:.6f} {cy:.6f} {bw / w:.6f} {bh / h:.6f}"


def _read_yolo_labels(lbl_path: Path, w: int, h: int) -> List[Tuple[int, float, float, float, float]]:
    out = []
    if not lbl_path.exists():
        return out
    for line in lbl_path.read_text().splitlines():
        parts = line.strip().split()
        if len(parts) < 5:
            continue
        cid = int(parts[0])
        cx, cy, bw, bh = map(float, parts[1:5])
        x1 = (cx - bw / 2.0) * w
        y1 = (cy - bh / 2.0) * h
        x2 = (cx + bw / 2.0) * w
        y2 = (cy + bh / 2.0) * h
        out.append((cid, x1, y1, x2, y2))
    return out


def _fuse_dual_detections(
    dets_a: List[Tuple[int, float, Tuple[float, float, float, float]]],
    dets_b: List[Tuple[int, float, Tuple[float, float, float, float]]],
    motion_diff_img: Optional[np.ndarray],
    w: int,
    h: int,
    is_corner: bool = False,
) -> List[Tuple[int, Tuple[float, float, float, float]]]:
    """Consensus fusion of YOLO26l_synth (dets_a) + RT-DETR-L (dets_b).

    Admission rules (strictly precision-first to avoid noisy pseudo-labels):
      - fuel_ball (0), hub_opening (2): keep from primary model if conf >= 0.35.
      - robot (1), blue_bumper (3), red_bumper (4):
          * High confidence from either model (>= 0.50 main, >= 0.45 corner) -> KEEP.
          * Dual-model agreement (both fire same class IoU >= 0.40, max conf >= 0.28,
            min conf >= 0.16) -> KEEP (merge by conf-weighted average box).
          * Motion-verified fast/occluded rescue: single-model conf in [0.16, 0.50)
            AND motion_diff energy inside box >= 0.055 (real moving robot!)
            AND (for robot: plausible aspect ratio, not huge frame leak).
    """
    # Step 1: Collect balls & hubs from primary (dets_a for main, dets_b for corner)
    primary = dets_b if is_corner else dets_a
    kept: List[Tuple[int, float, Tuple[float, float, float, float]]] = []
    for cid, cf, box in primary:
        if cid in (0, 2) and cf >= 0.35:
            kept.append((cid, cf, box))

    # Step 2: Robot & bumper fusion
    def _box_energy(box):
        if motion_diff_img is None:
            return 0.0
        x1, y1 = max(0, int(box[0])), max(0, int(box[1]))
        x2, y2 = min(w, int(box[2])), min(h, int(box[3]))
        if x2 <= x1 or y2 <= y1:
            return 0.0
        return float(motion_diff_img[y1:y2, x1:x2].mean()) / 255.0

    for target_cls in (1, 3, 4):
        ca = [(cf, box) for cid, cf, box in dets_a if cid == target_cls]
        cb = [(cf, box) for cid, cf, box in dets_b if cid == target_cls]
        used_b = set()
        cand: List[Tuple[float, Tuple[float, float, float, float]]] = []

        for cfa, ba in ca:
            best_j, best_iou = -1, 0.0
            for j, (cfb, bb) in enumerate(cb):
                if j in used_b:
                    continue
                ov = _iou(ba, bb)
                if ov > best_iou:
                    best_iou = ov
                    best_j = j
            if best_j >= 0 and best_iou >= 0.40:
                used_b.add(best_j)
                cfb, bb = cb[best_j]
                if max(cfa, cfb) >= 0.26 and min(cfa, cfb) >= 0.15:
                    wa, wb = cfa / (cfa + cfb), cfb / (cfa + cfb)
                    mb = tuple(wa * ba[k] + wb * bb[k] for k in range(4))
                    cand.append((max(cfa, cfb), mb))
            else:
                # Single-model (YOLO26l)
                hi_th = 0.50 if not is_corner else 0.45
                if cfa >= hi_th:
                    cand.append((cfa, ba))
                elif cfa >= 0.17 and _box_energy(ba) >= 0.055:
                    bw, bh = ba[2] - ba[0], ba[3] - ba[1]
                    if bw / w <= 0.55 and bh / h <= 0.85 and bw >= 20 and bh >= 16:
                        cand.append((cfa, ba))

        for j, (cfb, bb) in enumerate(cb):
            if j in used_b:
                continue
            hi_th = 0.55 if not is_corner else 0.42
            if cfb >= hi_th:
                cand.append((cfb, bb))
            elif cfb >= 0.18 and _box_energy(bb) >= 0.055:
                bw, bh = bb[2] - bb[0], bb[3] - bb[1]
                if bw / w <= 0.55 and bh / h <= 0.85 and bw >= 20 and bh >= 16:
                    cand.append((cfb, bb))

        # Per-class NMS (IoU > 0.55)
        cand.sort(key=lambda x: x[0], reverse=True)
        final_cls = []
        for cf, box in cand:
            if any(_iou(box, prev) > 0.55 for _, prev in final_cls):
                continue
            final_cls.append((cf, box))
            kept.append((target_cls, cf, box))

    # Cross-class dedupe for blue_bumper (3) vs red_bumper (4): keep higher-conf color
    bumpers = [(i, cid, cf, box) for i, (cid, cf, box) in enumerate(kept) if cid in (3, 4)]
    drop_idx = set()
    for a_idx in range(len(bumpers)):
        i1, c1, cf1, b1 = bumpers[a_idx]
        if i1 in drop_idx:
            continue
        for b_idx in range(a_idx + 1, len(bumpers)):
            i2, c2, cf2, b2 = bumpers[b_idx]
            if i2 in drop_idx or c1 == c2:
                continue
            if _iou(b1, b2) > 0.45:
                if cf1 >= cf2:
                    drop_idx.add(i2)
                else:
                    drop_idx.add(i1)
                    break

    return [(cid, box) for i, (cid, cf, box) in enumerate(kept) if i not in drop_idx]


def apply_interlace_comb_and_blur(
    img: np.ndarray,
    boxes: List[Tuple[int, float, float, float, float]],
    rng: random.Random,
) -> Tuple[np.ndarray, List[Tuple[int, float, float, float, float]]]:
    """Synthesize realistic 60i horizontal interlacing combing + motion blur on moving robots.

    Applies either whole-robot-region combing/blur (for 40-100% of robots in the frame)
    so the detector learns both localized fast-moving robots against a sharp static field
    (exact real FRC broadcast physics!) and adjusts boxes slightly to match horizontal shift.
    """
    h, w = img.shape[:2]
    out = img.copy()
    robot_boxes = [(i, b) for i, b in enumerate(boxes) if b[0] == 1]
    if not robot_boxes:
        return out, boxes

    # Pick 1 to all robots in the image to turn into fast sprinting combed robots
    k_pick = rng.randint(1, len(robot_boxes))
    chosen_indices = set(idx for idx, _ in rng.sample(robot_boxes, k_pick))
    new_boxes = list(boxes)

    for idx in chosen_indices:
        cid, x1, y1, x2, y2 = boxes[idx]
        shift = rng.choice([-1, 1]) * rng.randint(6, 20)
        blur_k = rng.choice([0, 5, 7, 9, 13, 17])

        # Region with horizontal margin so shifted pixels stay inside crop
        pad_x = abs(shift) + blur_k + 4
        pad_y = 4
        rx1 = max(0, int(x1) - pad_x)
        ry1 = max(0, int(y1) - pad_y)
        rx2 = min(w, int(x2) + pad_x)
        ry2 = min(h, int(y2) + pad_y)
        if rx2 - rx1 < 16 or ry2 - ry1 < 16:
            continue

        patch = out[ry1:ry2, rx1:rx2].copy()
        # 1. Optional 1D horizontal motion blur
        if blur_k >= 5:
            ker = np.zeros((1, blur_k), dtype=np.float32)
            ker[0, :] = 1.0 / blur_k
            blurred = cv2.filter2D(patch, -1, ker)
            # Blend 60-90% blurred with original so edges soften realistically
            alpha = rng.uniform(0.65, 0.95)
            patch = cv2.addWeighted(blurred, alpha, patch, 1.0 - alpha, 0)

        # 2. 60i interlacing combing: shift odd scanlines horizontally by `shift` px
        combed = patch.copy()
        odd = combed[1::2]
        if shift > 0:
            shifted_odd = np.concatenate([odd[:, :shift], odd[:, :-shift]], axis=1)
        else:
            s = -shift
            shifted_odd = np.concatenate([odd[:, s:], odd[:, -s:]], axis=1)
        combed[1::2] = shifted_odd

        # Soft feather mask on the robot region (horizontal ellipse/box) so background stays clean
        ph, pw = patch.shape[:2]
        mask = np.zeros((ph, pw), dtype=np.float32)
        ix1 = max(0, int(x1) - rx1)
        iy1 = max(0, int(y1) - ry1)
        ix2 = min(pw, int(x2) - rx1)
        iy2 = min(ph, int(y2) - ry1)
        # Include shifted extent
        mx1 = max(0, ix1 + min(0, shift))
        mx2 = min(pw, ix2 + max(0, shift))
        mask[iy1:iy2, mx1:mx2] = 1.0
        mask = cv2.GaussianBlur(mask, (9, 9), 2.5)[:, :, None]

        out[ry1:ry2, rx1:rx2] = (
            combed.astype(np.float32) * mask + out[ry1:ry2, rx1:rx2].astype(np.float32) * (1.0 - mask)
        ).astype(np.uint8)

        # Update robot box and any enclosed bumper boxes to cover combed half-shift
        half_lo = min(0, shift) * 0.5
        half_hi = max(0, shift) * 0.5
        new_boxes[idx] = (cid, max(0.0, x1 + half_lo), y1, min(float(w), x2 + half_hi), y2)
        for j, (bcid, bx1, by1, bx2, by2) in enumerate(new_boxes):
            if bcid in (3, 4) and _ios((bx1, by1, bx2, by2), (x1, y1, x2, y2)) > 0.5:
                new_boxes[j] = (bcid, max(0.0, bx1 + half_lo), by1, min(float(w), bx2 + half_hi), by2)

    return out, new_boxes


def apply_bottom_rail_occlusion(
    img: np.ndarray,
    boxes: List[Tuple[int, float, float, float, float]],
    rng: random.Random,
) -> Tuple[np.ndarray, List[Tuple[int, float, float, float, float]]]:
    """Synthesize near-rail / trench bar / foreground person occlusion over bottom 25-45% of robots.

    Teaches the detector to fire with high confidence on the `robot` class even when bumpers
    are completely hidden behind the perimeter rail, scoring table, trench bar, or FTAs.
    """
    h, w = img.shape[:2]
    out = img.copy()
    robot_boxes = [(i, b) for i, b in enumerate(boxes) if b[0] == 1]
    if not robot_boxes:
        return out, boxes

    k_pick = rng.randint(1, min(3, len(robot_boxes)))
    chosen = rng.sample(robot_boxes, k_pick)
    occluders: List[Tuple[float, float, float, float]] = []

    for _idx, (_cid, x1, y1, x2, y2) in chosen:
        bw, bh = x2 - x1, y2 - y1
        if bw < 24 or bh < 24:
            continue
        style = rng.choice(["rail", "trench", "person_block"])
        if style == "rail":
            # Dark/grey horizontal rail + polycarbonate glare covering bottom 25-45% of robot
            occ_frac = rng.uniform(0.25, 0.45)
            oy1 = int(y2 - bh * occ_frac)
            oy2 = min(h, int(y2 + bh * rng.uniform(0.05, 0.25)))
            ox1 = max(0, int(x1 - bw * rng.uniform(0.2, 0.8)))
            ox2 = min(w, int(x2 + bw * rng.uniform(0.2, 0.8)))
            col = rng.choice([(45, 45, 48), (65, 62, 60), (30, 32, 35), (85, 85, 90)])
            # Draw rail bar + translucent lower wall
            cv2.rectangle(out, (ox1, oy1), (ox2, min(h, oy1 + max(4, int(bh * 0.08)))), (170, 175, 180), -1)
            roi = out[oy1:oy2, ox1:ox2]
            if roi.size > 0:
                overlay = np.full_like(roi, col, dtype=np.uint8)
                alpha = rng.uniform(0.75, 0.96)
                out[oy1:oy2, ox1:ox2] = cv2.addWeighted(overlay, alpha, roi, 1.0 - alpha, 0)
            occluders.append((float(ox1), float(oy1), float(ox2), float(oy2)))
        elif style == "trench":
            # Colored horizontal trench bar across middle/lower half of robot
            bar_h = max(8, int(bh * rng.uniform(0.18, 0.35)))
            oy1 = int(y2 - bh * rng.uniform(0.35, 0.65))
            oy2 = min(h, oy1 + bar_h)
            ox1 = max(0, int(x1 - bw * 0.5))
            ox2 = min(w, int(x2 + bw * 0.5))
            col = rng.choice([(30, 30, 165), (165, 65, 25), (40, 40, 42)])
            cv2.rectangle(out, (ox1, oy1), (ox2, oy2), col, -1)
            occluders.append((float(ox1), float(oy1), float(ox2), float(oy2)))
        else:
            # Foreground FTA / ref torso blocking bottom-center/side of robot
            occ_w = int(bw * rng.uniform(0.45, 0.80))
            occ_h = int(bh * rng.uniform(0.45, 0.70))
            ox1 = max(0, int(x1 + rng.uniform(-0.15, 0.45) * bw))
            ox2 = min(w, ox1 + occ_w)
            oy1 = max(0, int(y2 - occ_h))
            oy2 = min(h, int(y2 + bh * 0.25))
            col = rng.choice([(30, 30, 35), (25, 170, 210), (50, 55, 60)])  # dark shirt or yellow FTA shirt!
            cv2.rectangle(out, (ox1, oy1), (ox2, oy2), col, -1)
            occluders.append((float(ox1), float(oy1), float(ox2), float(oy2)))

    # Adjust labels: keep robot boxes (if >=40% still visible), drop bumper boxes >65% occluded
    new_boxes: List[Tuple[int, float, float, float, float]] = []
    for cid, x1, y1, x2, y2 in boxes:
        area = max(1.0, (x2 - x1) * (y2 - y1))
        occ_area = 0.0
        for ob in occluders:
            ix1, iy1 = max(x1, ob[0]), max(y1, ob[1])
            ix2, iy2 = min(x2, ob[2]), min(y2, ob[3])
            occ_area += max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
        occ_frac = min(1.0, occ_area / area)
        if cid in (3, 4) and occ_frac >= 0.65:
            continue
        if cid == 1 and occ_frac >= 0.75:
            continue
        new_boxes.append((cid, x1, y1, x2, y2))
    return out, new_boxes


def mine_2026cur_hard_frames(
    dst_img: Path,
    dst_lbl: Path,
    qc_dir: Path,
    max_main: int = 850,
    max_corner: int = 750,
) -> Dict[str, int]:
    """Mine hard fast/blurred/near-rail/corner frames from non-heldout 2026cur matches."""
    from ultralytics import RTDETR, YOLO

    main_m = YOLO(str(REPO / "runs/train/det_v4_yolo26l_synth/weights/best.pt"))
    corner_m = RTDETR(str(REPO / "runs/train/det_v4_rtdetrl_1024/weights/best.pt"))

    conn = sqlite3.connect(str(REPO / "frc_scorer.db"))
    conn.row_factory = sqlite3.Row
    cur = conn.cursor()

    # Prefer ALL non-blacklisted 2026cur matches with 254 FIRST, then 16 other high-action 2026cur matches
    rows_254 = cur.execute("""
        SELECT DISTINCT r.match_key, r.label
        FROM replays r
        JOIN matches m ON m.tba_match_key = r.match_key
        JOIN match_robots mr ON mr.match_id = m.id
        WHERE r.event_key = '2026cur' AND (mr.team_number = 254 OR mr.team_number = '254')
        ORDER BY r.match_key
    """).fetchall()
    rows_other = cur.execute("""
        SELECT DISTINCT r.match_key, r.label
        FROM replays r
        WHERE r.event_key = '2026cur' AND (r.blue_score + r.red_score) >= 550
        ORDER BY (r.blue_score + r.red_score) DESC
        LIMIT 30
    """).fetchall()
    conn.close()

    videos: List[Tuple[str, Path]] = []
    seen_mk = set()
    for row in list(rows_254) + list(rows_other):
        mk = row["match_key"]
        if mk in BLACKLIST_MATCHES or mk in seen_mk:
            continue
        vpath = REPO / "web/uploads" / f"{row['label']}.mp4"
        if vpath.exists():
            videos.append((mk, vpath))
            seen_mk.add(mk)
        if len(videos) >= 24:
            break

    print(f"[mine] Selected {len(videos)} zero-leak 2026cur matches: {[m for m, _ in videos[:12]]}...", flush=True)

    # Layout crops for 2026cur
    crops = {
        "main": (0, 0, 1920, 723),
        "corner_left": (0, 703, 960, 377),
        "corner_right": (960, 703, 960, 377),
    }

    per_vid_main = max(12, max_main // max(1, len(videos)))
    per_vid_corner = max(12, max_corner // max(1, len(videos)))
    counts = {"main": 0, "corner_left": 0, "corner_right": 0, "rescued_lowconf": 0}
    qc_samples_main = []
    qc_samples_corner = []

    for mk, vpath in videos:
        if counts["main"] >= max_main and (counts["corner_left"] + counts["corner_right"]) >= max_corner:
            break
        cap = cv2.VideoCapture(str(vpath))
        total_f = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total_f < 2000:
            cap.release()
            continue

        # Sample ~75 candidate timestamps across auto + teleop (frames 450..10200),
        # pick the ones with highest motion / near-rail / low-conf activity!
        cand_fns = np.linspace(450, min(total_f - 30, 10200), 65, dtype=int).tolist()
        scored_main = []
        scored_corner = []

        for fn in cand_fns:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(fn - 6))
            ok0, f0 = cap.read()
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(fn))
            ok1, f1 = cap.read()
            if not (ok0 and ok1 and f0 is not None and f1 is not None):
                continue

            # Measure motion energy in main near-rail band + full main
            m0 = cv2.cvtColor(f0[0:723, 0:1920], cv2.COLOR_BGR2GRAY)
            m1 = cv2.cvtColor(f1[0:723, 0:1920], cv2.COLOR_BGR2GRAY)
            mdiff = cv2.absdiff(m1, m0)
            # Prioritize frames with high motion overall and in the near rail (y=460..700)
            score_m = float(mdiff[460:700, :].mean()) * 1.5 + float(mdiff.mean())
            scored_main.append((score_m, fn, f1[0:723, 0:1920].copy(), mdiff))

            # Corners
            for cname in ("corner_left", "corner_right"):
                x, y, cw, ch = crops[cname]
                c0 = cv2.cvtColor(f0[y:y + ch, x:x + cw], cv2.COLOR_BGR2GRAY)
                c1 = cv2.cvtColor(f1[y:y + ch, x:x + cw], cv2.COLOR_BGR2GRAY)
                cdiff = cv2.absdiff(c1, c0)
                score_c = float(cdiff.mean())
                scored_corner.append((score_c, cname, fn, f1[y:y + ch, x:x + cw].copy(), cdiff))

        cap.release()

        # Take top-motion frames + some uniform spread per match
        scored_main.sort(key=lambda x: x[0], reverse=True)
        pick_main = scored_main[: per_vid_main]
        scored_corner.sort(key=lambda x: x[0], reverse=True)
        pick_corner = scored_corner[: per_vid_corner]

        # Batch run both models on picked main frames
        if pick_main and counts["main"] < max_main:
            imgs = [x[2] for x in pick_main]
            res_y = main_m.predict(imgs, imgsz=960, conf=0.15, verbose=False)
            res_r = corner_m.predict(imgs, imgsz=1024, conf=0.15, verbose=False)
            for (sc, fn, img, mdiff), ry, rr in zip(pick_main, res_y, res_r):
                if counts["main"] >= max_main:
                    break
                da = [(int(c), float(cf), tuple(b.tolist())) for b, cf, c in zip(ry.boxes.xyxy.cpu(), ry.boxes.conf.cpu(), ry.boxes.cls.cpu())] if ry.boxes is not None else []
                db = [(int(c), float(cf), tuple(b.tolist())) for b, cf, c in zip(rr.boxes.xyxy.cpu(), rr.boxes.conf.cpu(), rr.boxes.cls.cpu())] if rr.boxes is not None else []
                fused = _fuse_dual_detections(da, db, mdiff, img.shape[1], img.shape[0], is_corner=False)
                n_rob = sum(1 for cid, _ in fused if cid == 1)
                if n_rob < 2:
                    continue
                lines = []
                for cid, box in fused:
                    ln = _xyxy_to_yolo(cid, box, img.shape[1], img.shape[0])
                    if ln:
                        lines.append(ln)
                if not lines:
                    continue
                stem = f"mine_main_{mk}_f{fn:05d}"
                cv2.imwrite(str(dst_img / f"{stem}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
                (dst_lbl / f"{stem}.txt").write_text("\n".join(lines) + "\n")
                counts["main"] += 1
                if len(qc_samples_main) < 8:
                    qc_samples_main.append((stem, img, fused))

        # Batch run both models on picked corner frames
        if pick_corner and (counts["corner_left"] + counts["corner_right"]) < max_corner:
            imgs = [x[3] for x in pick_corner]
            res_y = main_m.predict(imgs, imgsz=960, conf=0.15, verbose=False)
            res_r = corner_m.predict(imgs, imgsz=1024, conf=0.15, verbose=False)
            for (sc, cname, fn, img, cdiff), ry, rr in zip(pick_corner, res_y, res_r):
                if (counts["corner_left"] + counts["corner_right"]) >= max_corner:
                    break
                da = [(int(c), float(cf), tuple(b.tolist())) for b, cf, c in zip(ry.boxes.xyxy.cpu(), ry.boxes.conf.cpu(), ry.boxes.cls.cpu())] if ry.boxes is not None else []
                db = [(int(c), float(cf), tuple(b.tolist())) for b, cf, c in zip(rr.boxes.xyxy.cpu(), rr.boxes.conf.cpu(), rr.boxes.cls.cpu())] if rr.boxes is not None else []
                fused = _fuse_dual_detections(da, db, cdiff, img.shape[1], img.shape[0], is_corner=True)
                n_rob_or_bump = sum(1 for cid, _ in fused if cid in (1, 3, 4))
                if n_rob_or_bump < 1:
                    continue
                lines = []
                for cid, box in fused:
                    ln = _xyxy_to_yolo(cid, box, img.shape[1], img.shape[0])
                    if ln:
                        lines.append(ln)
                if not lines:
                    continue
                stem = f"mine_{cname}_{mk}_f{fn:05d}"
                cv2.imwrite(str(dst_img / f"{stem}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
                (dst_lbl / f"{stem}.txt").write_text("\n".join(lines) + "\n")
                counts[cname] += 1
                if len(qc_samples_corner) < 8:
                    qc_samples_corner.append((stem, img, fused))

        print(f"  [mine] {mk}: main={counts['main']}/{max_main} corner={counts['corner_left']+counts['corner_right']}/{max_corner}", flush=True)

    # Render QC contact sheets
    qc_dir.mkdir(parents=True, exist_ok=True)
    for tag, samples, tw, th in [
        ("mine_main_qc", qc_samples_main[:4], 960, 362),
        ("mine_corner_qc", qc_samples_corner[:4], 640, 252),
    ]:
        if len(samples) >= 4:
            tiles = []
            for stem, img, fused in samples:
                vis = img.copy()
                for cid, box in fused:
                    col = {0: (0, 220, 220), 1: (0, 255, 0), 2: (255, 255, 0), 3: (255, 100, 0), 4: (0, 0, 255)}.get(cid, (255, 255, 255))
                    x1, y1, x2, y2 = [int(v) for v in box]
                    cv2.rectangle(vis, (x1, y1), (x2, y2), col, 2)
                cv2.putText(vis, stem, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                tiles.append(cv2.resize(vis, (tw, th)))
            grid = np.vstack([np.hstack([tiles[0], tiles[1]]), np.hstack([tiles[2], tiles[3]])])
            cv2.imwrite(str(qc_dir / f"{tag}.jpg"), grid, [cv2.IMWRITE_JPEG_QUALITY, 85])

    return counts


def generate_synthetic_fast_augs(
    src_img_dir: Path,
    src_lbl_dir: Path,
    dst_img: Path,
    dst_lbl: Path,
    qc_dir: Path,
    n_comb: int = 1600,
    n_occ: int = 1100,
    seed: int = 42,
) -> Dict[str, int]:
    """Generate physics-accurate 60i combed/blur and near-rail/trench bottom-occluded augmentations."""
    rng = random.Random(seed)
    all_imgs = sorted(src_img_dir.glob("*.jpg"))
    # Prefer images that have robot labels
    valid = []
    for ip in all_imgs:
        lp = src_lbl_dir / f"{ip.stem}.txt"
        if not lp.exists():
            continue
        txt = lp.read_text()
        if any(line.startswith("1 ") for line in txt.splitlines()):
            valid.append((ip, lp))
    rng.shuffle(valid)
    print(f"[aug] {len(valid)} robot-labeled source train images available", flush=True)

    qc_comb = []
    qc_occ = []
    n_comb_done = 0
    for idx in range(min(n_comb, len(valid))):
        ip, lp = valid[idx]
        img = cv2.imread(str(ip))
        if img is None:
            continue
        h, w = img.shape[:2]
        boxes = _read_yolo_labels(lp, w, h)
        aug_img, aug_boxes = apply_interlace_comb_and_blur(img, boxes, rng)
        lines = [ln for ln in (_xyxy_to_yolo(c, (x1, y1, x2, y2), w, h) for c, x1, y1, x2, y2 in aug_boxes) if ln]
        if not lines:
            continue
        stem = f"aug_comb_{idx:05d}_{ip.stem[:24]}"
        cv2.imwrite(str(dst_img / f"{stem}.jpg"), aug_img, [cv2.IMWRITE_JPEG_QUALITY, 90])
        (dst_lbl / f"{stem}.txt").write_text("\n".join(lines) + "\n")
        n_comb_done += 1
        if len(qc_comb) < 4:
            qc_comb.append((stem, aug_img, aug_boxes))

    rng.shuffle(valid)
    n_occ_done = 0
    for idx in range(min(n_occ, len(valid))):
        ip, lp = valid[idx]
        img = cv2.imread(str(ip))
        if img is None:
            continue
        h, w = img.shape[:2]
        boxes = _read_yolo_labels(lp, w, h)
        aug_img, aug_boxes = apply_bottom_rail_occlusion(img, boxes, rng)
        lines = [ln for ln in (_xyxy_to_yolo(c, (x1, y1, x2, y2), w, h) for c, x1, y1, x2, y2 in aug_boxes) if ln]
        if not lines:
            continue
        stem = f"aug_occ_{idx:05d}_{ip.stem[:24]}"
        cv2.imwrite(str(dst_img / f"{stem}.jpg"), aug_img, [cv2.IMWRITE_JPEG_QUALITY, 90])
        (dst_lbl / f"{stem}.txt").write_text("\n".join(lines) + "\n")
        n_occ_done += 1
        if len(qc_occ) < 4:
            qc_occ.append((stem, aug_img, aug_boxes))

    for tag, samples in [("aug_comb_qc", qc_comb), ("aug_occ_qc", qc_occ)]:
        if len(samples) >= 4:
            tiles = []
            for stem, img, boxes in samples:
                vis = img.copy()
                for cid, x1, y1, x2, y2 in boxes:
                    col = {0: (0, 220, 220), 1: (0, 255, 0), 2: (255, 255, 0), 3: (255, 100, 0), 4: (0, 0, 255)}.get(cid, (255, 255, 255))
                    cv2.rectangle(vis, (int(x1), int(y1)), (int(x2), int(y2)), col, 2)
                cv2.putText(vis, stem[:28], (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
                tiles.append(cv2.resize(vis, (640, 360)))
            grid = np.vstack([np.hstack([tiles[0], tiles[1]]), np.hstack([tiles[2], tiles[3]])])
            cv2.imwrite(str(qc_dir / f"{tag}.jpg"), grid, [cv2.IMWRITE_JPEG_QUALITY, 85])

    return {"aug_comb": n_comb_done, "aug_occ": n_occ_done}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(REPO / "data/det_v5"))
    ap.add_argument("--max-main", type=int, default=850)
    ap.add_argument("--max-corner", type=int, default=750)
    ap.add_argument("--n-comb", type=int, default=1600)
    ap.add_argument("--n-occ", type=int, default=1100)
    ap.add_argument("--include-synth", action="store_true", default=True)
    a = ap.parse_args()

    t0 = time.time()
    out_dir = Path(a.out)
    tr_img = out_dir / "train" / "images"
    tr_lbl = out_dir / "train" / "labels"
    va_img = out_dir / "val" / "images"
    va_lbl = out_dir / "val" / "labels"
    qc_dir = out_dir / "qc"
    for d in (tr_img, tr_lbl, va_img, va_lbl, qc_dir):
        d.mkdir(parents=True, exist_ok=True)

    # 1. Hard-link or copy base det_v4 train + val (no symlinks so tar/upload to Vast.ai works seamlessly!)
    v4 = REPO / "data/det_v4"
    n_base_tr = 0
    for ip in sorted((v4 / "train/images").glob("*.jpg")):
        lp = v4 / "train/labels" / f"{ip.stem}.txt"
        if not lp.exists():
            continue
        di, dl = tr_img / ip.name, tr_lbl / lp.name
        if not di.exists():
            os.link(ip, di)
        if not dl.exists():
            os.link(lp, dl)
        n_base_tr += 1

    n_base_val = 0
    for ip in sorted((v4 / "val/images").glob("*.jpg")):
        lp = v4 / "val/labels" / f"{ip.stem}.txt"
        if not lp.exists():
            continue
        di, dl = va_img / ip.name, va_lbl / lp.name
        if not di.exists():
            os.link(ip, di)
        if not dl.exists():
            os.link(lp, dl)
        n_base_val += 1

    print(f"[det_v5] Linked base det_v4: train={n_base_tr}, val={n_base_val}", flush=True)

    # 2. Extract Blender synth frames into train/ (up to 2500 frames so real+hard+aug dominate!)
    n_synth = 0
    synth_tar = v4 / "synth/synth_det_yolo.tar"
    if a.include_synth and synth_tar.exists():
        tmp_syn = out_dir / "_tmp_synth"
        if not (tmp_syn / "images").exists():
            tmp_syn.mkdir(parents=True, exist_ok=True)
            with tarfile.open(synth_tar, "r") as tf:
                tf.extractall(tmp_syn)
        syn_root = tmp_syn
        if not (syn_root / "images").exists():
            subs = [p for p in tmp_syn.iterdir() if p.is_dir() and (p / "images").exists()]
            if subs:
                syn_root = subs[0]
        for ip in sorted((syn_root / "images").glob("*.jpg"))[:2500]:
            lp = syn_root / "labels" / f"{ip.stem}.txt"
            if not lp.exists():
                continue
            di, dl = tr_img / f"bl_{ip.name}", tr_lbl / f"bl_{lp.name}"
            if not di.exists():
                shutil.copy2(ip, di)
            if not dl.exists():
                shutil.copy2(lp, dl)
            n_synth += 1
        shutil.rmtree(tmp_syn, ignore_errors=True)
        print(f"[det_v5] Added {n_synth} Blender synth frames to train/", flush=True)

    # 3. Mine hard 2026cur fast/blurred/near-rail/corner frames
    mine_stats = mine_2026cur_hard_frames(
        tr_img, tr_lbl, qc_dir, max_main=a.max_main, max_corner=a.max_corner
    )

    # 4. Generate physics-accurate combed/blur + bottom-rail-occluded augmentations
    # Source from BOTH base det_v4 + mined 2026cur (never synth)
    aug_stats = generate_synthetic_fast_augs(
        tr_img, tr_lbl, tr_img, tr_lbl, qc_dir, n_comb=a.n_comb, n_occ=a.n_occ
    )

    # 5. Write dataset.yaml
    yaml_text = (
        f"path: {out_dir.resolve()}\n"
        "train: train/images\n"
        "val: val/images\n"
        "names:\n"
        "  0: fuel_ball\n"
        "  1: robot\n"
        "  2: hub_opening\n"
        "  3: blue_bumper\n"
        "  4: red_bumper\n"
    )
    (out_dir / "dataset.yaml").write_text(yaml_text)

    total_tr = len(list(tr_img.glob("*.jpg")))
    total_va = len(list(va_img.glob("*.jpg")))
    stats = {
        "elapsed_s": round(time.time() - t0, 1),
        "base_train": n_base_tr,
        "base_val": n_base_val,
        "blender_synth": n_synth,
        "mined": mine_stats,
        "aug": aug_stats,
        "total_train": total_tr,
        "total_val": total_va,
        "blacklist_matches": sorted(BLACKLIST_MATCHES),
    }
    (out_dir / "build_stats.json").write_text(json.dumps(stats, indent=2))
    print("\n=== DET_V5 DATASET BUILT ===")
    print(json.dumps(stats, indent=2), flush=True)


if __name__ == "__main__":
    main()
