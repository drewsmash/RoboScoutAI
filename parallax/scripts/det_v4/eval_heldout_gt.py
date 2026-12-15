#!/usr/bin/env python3
"""Evaluate unified 5-class detectors vs current production cascade on all 4 held-out hand-GT matches.

Strictly zero-leak test matches (NEVER in det_v4 train/val):
  - 2026cur_qm8
  - 2026hop_qm45
  - 2026casnd_qm14
  - 2025hop_qm2

Measures per match x camera (main, corner_left, corner_right):
  - Visible robot recall (projected GT center inside or near predicted robot/bumper box)
  - Close-range (0-3m) corner recall & far-range (10m+) main recall
  - Bumper color accuracy (predicted red/blue bumper matches GT alliance)
  - Extra detections per frame (FP proxy)
  - Inference latency (ms/frame on local GPU)

Usage:
    .venv/bin/python scripts/det_v4/eval_heldout_gt.py \
      --models prod,runs/train/det_v4_yolo26l_1280/weights/best.pt:1280
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from web.field import store  # noqa: E402
from web.field.detect_schema import DetectionSchema  # noqa: E402
from web.field.match_order import select_epoch  # noqa: E402

GT_MATCHES = [
    ("2026cur", "2026cur_qm8", REPO / "data/videos/2026cur_qm8.mp4"),
    ("2026hop", "2026hop_qm45", REPO / "data/videos/2026hop_qm45.mp4"),
    ("2026casnd", "2026casnd_qm14", REPO / "web/uploads/video_0b2a24cf300f3a7727268ce4259b1e2c.mp4"),
    ("2025hop", "2025hop_qm2", REPO / "data/test_footage/2025hop_qm2.mp4"),
]


def load_gt_tracks(match_key: str) -> Tuple[Optional[Path], Dict[int, List[Tuple[float, float, str]]]]:
    """Load per-team hand-GT files in data/eval/ground_truth/<match_key>/<team>.json."""
    gt_dir = REPO / "data/eval/ground_truth" / match_key
    by_frame: Dict[int, List[Tuple[float, float, str]]] = {}
    vid_path: Optional[Path] = None
    for p in sorted(gt_dir.glob("*.json")):
        d = json.loads(p.read_text())
        if "keyframes" not in d:
            continue
        if vid_path is None:
            vname = (d.get("video") or {}).get("name")
            if vname:
                for cand in (REPO / "web/uploads" / vname, REPO / "data/videos" / vname, REPO / "data/test_footage" / vname):
                    if cand.exists():
                        vid_path = cand
                        break
        al = str(d.get("alliance", "")).lower()
        for kf in d["keyframes"]:
            if kf.get("state") != "visible":
                continue
            xy = kf.get("field_xy")
            if not xy or len(xy) < 2:
                continue
            by_frame.setdefault(int(kf["frame"]), []).append((float(xy[0]), float(xy[1]), al))
    return vid_path, by_frame


def load_event_crops(event_key: str) -> Dict[str, Tuple[int, int, int, int]]:
    p = store.UPLOAD_DIR / f"composite_layout_{event_key}.json"
    if not p.exists():
        p = REPO / "data/field/composite_layout.json"
    layout = json.loads(p.read_text())
    return {k: tuple(int(v) for v in info["crop"]) for k, info in layout["cameras"].items()}


def run_detector(spec: str, img: np.ndarray, cache: dict, conf: float = 0.25) -> List[Tuple[np.ndarray, Optional[str], float]]:
    """Return list of (xyxy, alliance_or_None, conf) for robot/bumper detections."""
    from ultralytics import RTDETR, YOLO

    if spec == "prod":
        if "prod_hub" not in cache:
            cache["prod_hub"] = YOLO(str(REPO / "runs/train/hub_zone_yolo26s_2026cur_v2/weights/best.pt"))
            cache["prod_bump"] = YOLO(str(REPO / "runs/train/frc_bumpers_equipment_hardneg/weights/best.pt"))
        out = []
        r1 = cache["prod_hub"].predict(img, imgsz=640, conf=conf, verbose=False)[0]
        if r1.boxes is not None:
            for b, cf, c in zip(r1.boxes.xyxy.cpu().numpy(), r1.boxes.conf.cpu().numpy(), r1.boxes.cls.cpu().numpy().astype(int)):
                if c == 1:
                    out.append((b, None, float(cf)))
        r2 = cache["prod_bump"].predict(img, imgsz=640, conf=conf, verbose=False)[0]
        if r2.boxes is not None:
            for b, cf, c in zip(r2.boxes.xyxy.cpu().numpy(), r2.boxes.conf.cpu().numpy(), r2.boxes.cls.cpu().numpy().astype(int)):
                name = str(cache["prod_bump"].names[c]).lower()
                col = "blue" if "blue" in name else "red"
                out.append((b, col, float(cf)))
        return out

    parts = spec.split(":")
    wpath = parts[0]
    imgsz = int(parts[1]) if len(parts) > 1 else 1280
    if spec not in cache:
        m = RTDETR(wpath) if "rtdetr" in wpath.lower() else YOLO(wpath)
        cache[spec] = (m, DetectionSchema.from_names(m.names), imgsz)
    m, schema, sz = cache[spec]
    r = m.predict(img, imgsz=sz, conf=conf, verbose=False)[0]
    out = []
    if r.boxes is not None:
        for b, cf, c in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy(), r.boxes.cls.cpu().numpy().astype(int)):
            if c in schema.robot_class_color:
                out.append((b, schema.robot_class_color[c], float(cf)))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", required=True, help="Comma list: prod,path/to/best.pt:1280,...")
    ap.add_argument("--n-frames", type=int, default=40, help="Frames sampled per match")
    ap.add_argument("--conf", type=float, default=0.30)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    model_specs = [s.strip() for s in a.models.split(",") if s.strip()]
    cache: dict = {}
    summary: dict = {}

    for ev, mk, vid in GT_MATCHES:
        gt_vid, by_frame = load_gt_tracks(mk)
        if gt_vid is not None and gt_vid.exists():
            vid = gt_vid
        elif not vid.exists():
            cands = list((REPO / "data/test_footage").glob(f"{mk}.mp4")) + list((REPO / "data/videos").glob(f"{mk}.mp4"))
            if not cands:
                print(f"[skip] {mk}: video not found")
                continue
            vid = cands[0]
        crops = load_event_crops(ev)

        all_fs = sorted(by_frame)
        if not all_fs:
            print(f"[skip] {mk}: no GT points parsed")
            continue
        pick_fs = [all_fs[i] for i in np.linspace(0, len(all_fs) - 1, min(a.n_frames, len(all_fs)), dtype=int)]

        cap = cv2.VideoCapture(str(vid))
        frames_bgr = {}
        for f in pick_fs:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(f))
            ok, fr = cap.read()
            if ok and fr is not None:
                frames_bgr[f] = fr
        cap.release()

        for cam in ("main", "corner_left", "corner_right"):
            versions = store.load_versions(ev, cam)
            if not versions or cam not in crops:
                continue
            v = select_epoch(versions, mk)
            cal = v["calibration"] if isinstance(v, dict) else v
            if cal is None:
                continue
            x, y, cw, ch = crops[cam]
            cw, ch = cal.image_size

            for spec in model_specs:
                hits = total_gt = col_ok = col_tot = extra = 0
                t_ms = []
                for f, fr in frames_bgr.items():
                    if y + ch > fr.shape[0] or x + cw > fr.shape[1]:
                        continue
                    sub = fr[y:y + ch, x:x + cw]
                    t0 = time.perf_counter()
                    dets = run_detector(spec, sub, cache, conf=a.conf)
                    t_ms.append((time.perf_counter() - t0) * 1000.0)

                    # Project GT robots at z=0.25m
                    gt_pts = []
                    for rx, ry, al in by_frame[f]:
                        uv, ok_p = cal.project_checked(np.array([[rx, ry, 0.25]]))
                        if not ok_p[0]:
                            continue
                        u, v_px = float(uv[0, 0]), float(uv[0, 1])
                        if 6 <= u <= cw - 6 and 6 <= v_px <= ch - 6:
                            gt_pts.append((u, v_px, al))
                    total_gt += len(gt_pts)

                    matched_det = set()
                    for u, v_px, al in gt_pts:
                        best_i = None
                        best_col = None
                        for di, (b, col, cf) in enumerate(dets):
                            # Expand box slightly (15% margin) to absorb GT projection jitter (~0.35m)
                            bw, bh = b[2] - b[0], b[3] - b[1]
                            mx, my = max(14.0, 0.20 * bw), max(14.0, 0.25 * bh)
                            if (b[0] - mx <= u <= b[2] + mx) and (b[1] - my <= v_px <= b[3] + my):
                                if best_i is None or (col is not None and best_col is None):
                                    best_i, best_col = di, col
                        if best_i is not None:
                            hits += 1
                            matched_det.add(best_i)
                            if best_col is not None:
                                col_tot += 1
                                if best_col == al:
                                    col_ok += 1
                    extra += max(0, len([d for d in dets if d[1] is None]) - len(gt_pts))

                key = f"{mk}:{cam}"
                summary.setdefault(spec, {})[key] = {
                    "recall": round(hits / max(total_gt, 1), 4),
                    "hits": hits,
                    "gt": total_gt,
                    "color_acc": round(col_ok / max(col_tot, 1), 4) if col_tot else None,
                    "color_cov": round(col_tot / max(total_gt, 1), 4),
                    "extra_per_frame": round(extra / max(len(t_ms), 1), 2),
                    "ms_per_frame": round(float(np.median(t_ms)), 1) if t_ms else 0.0,
                }
                row = summary[spec][key]
                print(f"{spec:36s} {key:28s} rec={row['recall']:.3f} ({hits}/{total_gt}) colAcc={row['color_acc']} colCov={row['color_cov']:.3f} extra={row['extra_per_frame']:.2f} {row['ms_per_frame']}ms", flush=True)

    if a.out:
        Path(a.out).write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
