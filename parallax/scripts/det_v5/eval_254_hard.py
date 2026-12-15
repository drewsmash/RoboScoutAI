#!/usr/bin/env python3
"""Evaluate det_v4 vs det_v5 specifically on the 4 held-out 254 matches (qm59, qm90, qm119, sf3m1).

Measures:
  1. Main-view mean robot/bumper detections per frame, near-rail robot recall, and
     recall on the exact 8 visually-confirmed hard failure frames (blurred sprints,
     near-rail hoppers, under-trench passes).
  2. Corner-view (corner_left / corner_right) detections per frame and confidence on
     the exact visually-confirmed close-range / frame-edge 254 corner frames.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from ultralytics import RTDETR, YOLO

REPO = Path(__file__).resolve().parents[2]

HARD_MAIN = [
    ("qm90", "video_22370a87df86a339a0f1eaa58c0b0adc.mp4", 4290, (469, 521, 636, 658), "blur sprint"),
    ("qm90", "video_22370a87df86a339a0f1eaa58c0b0adc.mp4", 6450, (1177, 511, 1387, 669), "near-rail hopper"),
    ("qm90", "video_22370a87df86a339a0f1eaa58c0b0adc.mp4", 372, (1555, 595, 1715, 720), "under red trench"),
    ("sf3m1", "video_b3722b5693e433d23ec363f3be067662.mp4", 3354, (583, 528, 778, 688), "near-rail hopper w/ balls"),
    ("sf3m1", "video_b3722b5693e433d23ec363f3be067662.mp4", 3558, (851, 506, 1019, 647), "near-rail behind FTA"),
    ("sf3m1", "video_b3722b5693e433d23ec363f3be067662.mp4", 1116, (932, 463, 1104, 641), "near-rail black robot"),
    ("qm119", "video_f7c91373f64e47a34be4b7ee702230d0.mp4", 3570, (402, 494, 617, 671), "near-rail hopper w/ balls"),
    ("qm59", "video_1d97e6d340fd435aaa686e688d781940.mp4", 690, (253, 441, 401, 575), "under blue trench"),
]

HARD_CORNER = [
    ("sf3m1", "video_b3722b5693e433d23ec363f3be067662.mp4", 3762, "left", "blurred sprint across corner_left"),
    ("qm90", "video_22370a87df86a339a0f1eaa58c0b0adc.mp4", 4050, "right", "edge hopper corner_right"),
    ("qm119", "video_f7c91373f64e47a34be4b7ee702230d0.mp4", 5202, "right", "close 254 bumper corner_right"),
    ("qm119", "video_f7c91373f64e47a34be4b7ee702230d0.mp4", 8118, "right", "close black hopper corner_right"),
]

MATCH_VIDEOS = [
    ("qm59", "video_1d97e6d340fd435aaa686e688d781940.mp4", "blue"),
    ("qm90", "video_22370a87df86a339a0f1eaa58c0b0adc.mp4", "red"),
    ("qm119", "video_f7c91373f64e47a34be4b7ee702230d0.mp4", "red"),
    ("sf3m1", "video_b3722b5693e433d23ec363f3be067662.mp4", "red"),
]


def _iou(a, b):
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0:
        return 0.0
    ua = max(1.0, (a[2] - a[0]) * (a[3] - a[1]))
    ub = max(1.0, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / (ua + ub - inter)


def _load(path: str):
    return RTDETR(path) if "rtdetr" in path.lower() else YOLO(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--main-models", required=True, help="name=path:imgsz,...")
    ap.add_argument("--corner-models", required=True, help="name=path:imgsz,...")
    ap.add_argument("--n-sweep", type=int, default=60)
    a = ap.parse_args()

    def parse(s):
        out = []
        for part in s.split(","):
            name, rest = part.split("=", 1)
            p, sz = rest.rsplit(":", 1)
            out.append((name, p, int(sz)))
        return out

    main_specs = parse(a.main_models)
    corner_specs = parse(a.corner_models)

    print("=== 1. HARD MAIN FRAMES (8 visually-confirmed 254 failure cases) ===")
    for name, p, sz in main_specs:
        m = _load(p)
        hits_35, hits_20, confs = 0, 0, []
        details = []
        for mk, vf, fn, gt_box, desc in HARD_MAIN:
            cap = cv2.VideoCapture(str(REPO / "web/uploads" / vf))
            cap.set(cv2.CAP_PROP_POS_FRAMES, fn)
            ok, fr = cap.read()
            cap.release()
            res = m.predict(fr[0:723, 0:1920], imgsz=sz, conf=0.05, verbose=False)[0]
            best_cf = 0.0
            for b in res.boxes:
                cls = m.names[int(b.cls[0])]
                if cls not in ("robot", "blue_bumper", "red_bumper"):
                    continue
                xy = b.xyxy[0].cpu().tolist()
                if _iou(xy, gt_box) >= 0.25:
                    best_cf = max(best_cf, float(b.conf[0]))
            confs.append(best_cf)
            if best_cf >= 0.35:
                hits_35 += 1
            if best_cf >= 0.20:
                hits_20 += 1
            details.append(f"{mk}@{fn}:{best_cf:.2f}")
        print(f"  {name:<22} hits@0.35={hits_35}/8 hits@0.20={hits_20}/8 mean_cf={np.mean(confs):.3f} | {' '.join(details)}")

    print("\n=== 2. 4-MATCH MAIN SWEEP (conf>=0.35) ===")
    for name, p, sz in main_specs:
        m = _load(p)
        for mk, vf, ally in MATCH_VIDEOS:
            cap = cv2.VideoCapture(str(REPO / "web/uploads" / vf))
            fns = np.linspace(450, 10200, a.n_sweep, dtype=int)
            n_rob, n_ab, n_near = 0, 0, 0
            for fn in fns:
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(fn))
                ok, fr = cap.read()
                if not ok:
                    continue
                res = m.predict(fr[0:723, 0:1920], imgsz=sz, conf=0.35, verbose=False)[0]
                for b in res.boxes:
                    cls = m.names[int(b.cls[0])]
                    xy = b.xyxy[0].cpu().tolist()
                    if cls == "robot":
                        n_rob += 1
                        if xy[3] > 520:
                            n_near += 1
                    elif cls == f"{ally}_bumper":
                        n_ab += 1
            cap.release()
            print(f"  {name:<22} {mk:<6}: rob/fr={n_rob/len(fns):.2f} ally_bump/fr={n_ab/len(fns):.2f} near_rail_rob={n_near}")

    print("\n=== 3. HARD CORNER FRAMES (conf>=0.35 / conf>=0.20) ===")
    for name, p, sz in corner_specs:
        m = _load(p)
        for mk, vf, fn, side, desc in HARD_CORNER:
            cap = cv2.VideoCapture(str(REPO / "web/uploads" / vf))
            cap.set(cv2.CAP_PROP_POS_FRAMES, fn)
            ok, fr = cap.read()
            cap.release()
            crop = fr[703:1080, 0:960] if side == "left" else fr[703:1080, 960:1920]
            res = m.predict(crop, imgsz=sz, conf=0.15, verbose=False)[0]
            dets = [
                f"{m.names[int(b.cls[0])][:3]}:{float(b.conf[0]):.2f}"
                for b in res.boxes
                if m.names[int(b.cls[0])] in ("robot", "blue_bumper", "red_bumper")
            ]
            print(f"  {name:<22} {mk}@{fn} ({side}, {desc}): {dets[:6]}")


if __name__ == "__main__":
    main()
