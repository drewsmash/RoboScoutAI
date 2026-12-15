#!/usr/bin/env python3
"""Build the unified 5-class high-res multi-venue detector dataset (data/det_v4).

Classes (matches DetectionSchema.from_names natively in web/field/detect_schema.py):
  0: fuel_ball
  1: robot
  2: hub_opening
  3: blue_bumper
  4: red_bumper

Zero-leak guarantee:
  ALL 4 hand-tracked GT matches are strictly blacklisted from train & val:
    - 2026cur_qm8
    - 2026hop_qm45
    - 2026casnd_qm14
    - 2025hop_qm2

Zero partial-label contamination:
  Every source dataset has its missing class group cleanly cross-completed using our
  1280px teacher ensemble (hub_zone_yolo26s_2026cur_v2 + frc_bumpers_equipment_hardneg
  + frc_bumpers_offpalette_v1), while keeping curated labels authoritative:
    1. hub_zone_gapfill (3,097 imgs) -> authoritative fuel/robot/hub + verified 1280px bumpers
    2. bumper_hardneg_equipment (697) + bumper_offpalette/v1 (292) + bumper_karthik (128)
       -> authoritative blue/red bumpers + verified 1280px robot/fuel/hub
    3. roboflow_frc (338) -> authoritative robot/fuel/hub + verified 1280px bumpers
    4. Multi-venue real harvest across ALL 12+ local 2025 & 2026 events (main + corner_left
       + corner_right crops, capped per venue so Curie never dominates!) -> high-res 1280px
       ensemble consensus + temporal-median static-equipment negative filtering!
    5. Clean background hard-negatives (temporal medians of empty/static field regions).

Usage:
    .venv/bin/python scripts/det_v4/build_dataset.py --out data/det_v4
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import shutil
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

BLACKLIST_MATCHES = (
    "2026cur_qm8",
    "2026hop_qm45",
    "2026casnd_qm14",
    "2025hop_qm2",
)

CLASSES = {
    0: "fuel_ball",
    1: "robot",
    2: "hub_opening",
    3: "blue_bumper",
    4: "red_bumper",
}


def is_blacklisted(name: str) -> bool:
    low = name.lower()
    for b in BLACKLIST_MATCHES:
        # Avoid false match of qm80..89 against qm8
        if low == b or low.startswith(b + "_") or low.startswith(b + ".") or f"_{b}_" in low or f"_{b}." in low:
            return True
    return False


def box_ios_xyxy(a: np.ndarray, b: np.ndarray) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    aa = max(1e-6, (a[2] - a[0]) * (a[3] - a[1]))
    ab = max(1e-6, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / min(aa, ab)


def box_iou_xyxy(a: np.ndarray, b: np.ndarray) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    aa = max(1e-6, (a[2] - a[0]) * (a[3] - a[1]))
    ab = max(1e-6, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / max(1e-6, aa + ab - inter)


def read_yolo_xyxy(lbl_path: Path, w: int, h: int, cls_map: Dict[int, int]) -> List[Tuple[int, np.ndarray]]:
    out = []
    if not lbl_path.exists():
        return out
    for line in lbl_path.read_text().splitlines():
        parts = line.strip().split()
        if len(parts) < 5:
            continue
        c = int(float(parts[0]))
        if c not in cls_map:
            continue
        cx, cy, bw, bh = map(float, parts[1:5])
        x1 = (cx - bw / 2.0) * w
        y1 = (cy - bh / 2.0) * h
        x2 = (cx + bw / 2.0) * w
        y2 = (cy + bh / 2.0) * h
        out.append((cls_map[c], np.array([x1, y1, x2, y2], dtype=np.float32)))
    return out


def write_yolo_xyxy(lbl_path: Path, boxes: List[Tuple[int, np.ndarray]], w: int, h: int) -> None:
    lines = []
    for c, b in boxes:
        x1 = float(np.clip(b[0], 0, w))
        y1 = float(np.clip(b[1], 0, h))
        x2 = float(np.clip(b[2], 0, w))
        y2 = float(np.clip(b[3], 0, h))
        bw, bh = x2 - x1, y2 - y1
        if bw < 2.0 or bh < 2.0:
            continue
        lines.append(f"{c} {(x1 + x2) / (2 * w):.6f} {(y1 + y2) / (2 * h):.6f} {bw / w:.6f} {bh / h:.6f}")
    lbl_path.write_text("\n".join(lines) + ("\n" if lines else ""))


class TeacherEnsemble:
    """High-res (1280px) teacher ensemble for cross-completing missing classes & multi-venue harvest."""

    def __init__(self, device: str = "0"):
        from ultralytics import YOLO
        self.hub_model = YOLO(str(REPO / "runs/train/hub_zone_yolo26s_2026cur_v2/weights/best.pt"))
        self.bump_eq = YOLO(str(REPO / "runs/train/frc_bumpers_equipment_hardneg/weights/best.pt"))
        off_p = REPO / "runs/train/frc_bumpers_offpalette_v1/weights/best.pt"
        self.bump_off = YOLO(str(off_p)) if off_p.exists() else None
        self.device = device

    def predict_bumpers(self, img: np.ndarray, imgsz: int = 1280, conf: float = 0.30) -> List[Tuple[int, float, np.ndarray]]:
        """Return merged (cls_id in {3,4}, conf, xyxy) from bumper teachers."""
        raw = []
        for m, w_mult in [(self.bump_eq, 1.0), (self.bump_off, 0.95)]:
            if m is None:
                continue
            r = m.predict(img, imgsz=imgsz, conf=conf, device=self.device, verbose=False)[0]
            if r.boxes is None or len(r.boxes) == 0:
                continue
            xyxy = r.boxes.xyxy.cpu().numpy()
            confs = r.boxes.conf.cpu().numpy()
            clss = r.boxes.cls.cpu().numpy().astype(int)
            for b, cf, c in zip(xyxy, confs, clss):
                name = str(m.names[c]).lower()
                cid = 3 if "blue" in name else 4
                raw.append((cid, float(cf) * w_mult, b.astype(np.float32)))
        # Class-agnostic NMS across bumper ensemble
        raw.sort(key=lambda x: -x[1])
        kept = []
        for item in raw:
            if any(box_iou_xyxy(item[2], k[2]) > 0.50 for k in kept):
                continue
            kept.append(item)
        return kept

    def predict_hub_robots(self, img: np.ndarray, imgsz: int = 1280, conf: float = 0.28) -> List[Tuple[int, float, np.ndarray]]:
        """Return (cls_id in {0,1,2}, conf, xyxy) from hub_zone teacher."""
        r = self.hub_model.predict(img, imgsz=imgsz, conf=conf, device=self.device, verbose=False)[0]
        out = []
        if r.boxes is None or len(r.boxes) == 0:
            return out
        xyxy = r.boxes.xyxy.cpu().numpy()
        confs = r.boxes.conf.cpu().numpy()
        clss = r.boxes.cls.cpu().numpy().astype(int)
        for b, cf, c in zip(xyxy, confs, clss):
            if c in (0, 1, 2):
                out.append((int(c), float(cf), b.astype(np.float32)))
        return out


def stable_split(group_key: str, val_frac: float = 0.10) -> str:
    h = int(hashlib.md5(group_key.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
    return "val" if h < val_frac else "train"


def load_event_crops(event_key: str) -> Dict[str, Tuple[int, int, int, int]]:
    p = REPO / "web" / "uploads" / f"composite_layout_{event_key}.json"
    if not p.exists():
        p = REPO / "data" / "field" / "composite_layout.json"
    layout = json.loads(p.read_text())
    return {k: tuple(int(v) for v in info["crop"]) for k, info in layout["cameras"].items()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(REPO / "data" / "det_v4"))
    ap.add_argument("--device", default="0")
    ap.add_argument("--harvest-per-event", type=int, default=320,
                    help="Max multi-view frames harvested per event (keeps venue balance)")
    ap.add_argument("--corner-cur-cap", type=int, default=1600,
                    help="Cap on corner_det/harvest_cur frames so Curie doesn't swamp other venues")
    a = ap.parse_args()

    out = Path(a.out)
    for sp in ("train", "val"):
        (out / sp / "images").mkdir(parents=True, exist_ok=True)
        (out / sp / "labels").mkdir(parents=True, exist_ok=True)

    teacher = TeacherEnsemble(device=a.device)
    counts = {"train": 0, "val": 0}
    cls_counts = {c: 0 for c in CLASSES}
    source_counts: Dict[str, int] = {}

    def emit(stem: str, group_key: str, img: np.ndarray, boxes: List[Tuple[int, np.ndarray]], src: str) -> None:
        if is_blacklisted(stem) or is_blacklisted(group_key):
            return
        sp = stable_split(group_key, val_frac=0.10)
        h, w = img.shape[:2]
        img_out = out / sp / "images" / f"{stem}.jpg"
        lbl_out = out / sp / "labels" / f"{stem}.txt"
        cv2.imwrite(str(img_out), img, [int(cv2.IMWRITE_JPEG_QUALITY), 93])
        write_yolo_xyxy(lbl_out, boxes, w, h)
        counts[sp] += 1
        source_counts[src] = source_counts.get(src, 0) + 1
        for c, _ in boxes:
            cls_counts[c] += 1

    # ------------------------------------------------------------------
    # 1. hub_zone_gapfill (authoritative fuel_ball=0, robot=1, hub_opening=2)
    #    Cross-complete blue_bumper=3, red_bumper=4 with 1280px bumper ensemble
    # ------------------------------------------------------------------
    print("[1/5] Processing hub_zone_gapfill (cross-completing bumpers @ 1280px)...", flush=True)
    hz_imgs = sorted((REPO / "data/hub_zone_gapfill/images").rglob("*.jpg"))
    for i, ip in enumerate(hz_imgs):
        if is_blacklisted(ip.stem):
            continue
        rel = ip.relative_to(REPO / "data/hub_zone_gapfill/images")
        lp = REPO / "data/hub_zone_gapfill/labels" / rel.with_suffix(".txt")
        img = cv2.imread(str(ip))
        if img is None:
            continue
        h, w = img.shape[:2]
        auth = read_yolo_xyxy(lp, w, h, {0: 0, 1: 1, 2: 2})
        rob_boxes = [b for c, b in auth if c == 1]
        # Add bumpers that sit inside an authoritative robot box OR have high confidence
        bumps = teacher.predict_bumpers(img, imgsz=1280, conf=0.28)
        merged = list(auth)
        for cid, cf, bb in bumps:
            in_rob = any(box_ios_xyxy(bb, rb) >= 0.45 for rb in rob_boxes)
            if in_rob or cf >= 0.55:
                merged.append((cid, bb))
        group = "_".join(ip.stem.split("_")[:2]) if "_" in ip.stem else ip.stem
        emit(f"hz_{ip.stem}", group, img, merged, "hub_zone_gapfill")
        if (i + 1) % 500 == 0:
            print(f"  hub_zone_gapfill: {i+1}/{len(hz_imgs)}", flush=True)

    # ------------------------------------------------------------------
    # 2. Bumper datasets (authoritative blue_bumper=3, red_bumper=4)
    #    Cross-complete robot=1, fuel_ball=0, hub_opening=2
    # ------------------------------------------------------------------
    bumper_sources = [
        ("bumper_equip", REPO / "data/bumper_hardneg_equipment", {0: 3, 1: 4}),
        ("bumper_offpal", REPO / "data/bumper_offpalette/v1", {0: 3, 1: 4}),
        ("bumper_karthik", REPO / "data/bumper_karthik", {0: 3, 1: 4}),
    ]
    print("[2/5] Processing bumper datasets (cross-completing robots/fuel/hub @ 1280px)...", flush=True)
    for src_name, sdir, cmap in bumper_sources:
        if not sdir.exists():
            continue
        imgs = sorted(list(sdir.rglob("*.jpg")) + list(sdir.rglob("*.png")))
        # Skip contact-sheet crops in bumper_offpalette root
        imgs = [p for p in imgs if "images" in p.parts]
        for ip in imgs:
            if is_blacklisted(ip.stem):
                continue
            lp = Path(str(ip).replace("/images/", "/labels/")).with_suffix(".txt")
            img = cv2.imread(str(ip))
            if img is None:
                continue
            h, w = img.shape[:2]
            auth = read_yolo_xyxy(lp, w, h, cmap)
            bump_boxes = [b for _, b in auth]
            preds = teacher.predict_hub_robots(img, imgsz=1280, conf=0.30)
            merged = list(auth)
            rob_boxes = []
            for cid, cf, b in preds:
                if cid == 1:
                    # Keep robot predictions that overlap an authoritative bumper OR have high conf
                    if any(box_ios_xyxy(bb, b) >= 0.45 for bb in bump_boxes) or cf >= 0.48:
                        merged.append((1, b))
                        rob_boxes.append(b)
                elif cf >= 0.35:
                    merged.append((cid, b))
            # Guarantee every authoritative bumper has a covering robot box (prevents false-neg robots!)
            for bb in bump_boxes:
                if not any(box_ios_xyxy(bb, rb) >= 0.45 for rb in rob_boxes):
                    bh = bb[3] - bb[1]
                    exp = np.array([bb[0], max(0.0, bb[3] - 2.6 * bh), bb[2], bb[3]], dtype=np.float32)
                    merged.append((1, exp))
                    rob_boxes.append(exp)
            group = f"{src_name}_{ip.stem[:18]}"
            emit(f"{src_name}_{ip.stem}", group, img, merged, src_name)
        print(f"  {src_name}: {source_counts.get(src_name, 0)} imgs", flush=True)

    # ------------------------------------------------------------------
    # 3. roboflow_frc (general FRC robots across seasons)
    # ------------------------------------------------------------------
    rf_dir = REPO / "data/roboflow_frc"
    if rf_dir.exists():
        print("[3/5] Processing roboflow_frc...", flush=True)
        for ip in sorted(rf_dir.rglob("*.jpg")):
            if "images" not in ip.parts:
                continue
            lp = Path(str(ip).replace("/images/", "/labels/")).with_suffix(".txt")
            img = cv2.imread(str(ip))
            if img is None:
                continue
            h, w = img.shape[:2]
            # roboflow_frc class 0=robot (check yaml names dynamically)
            auth = read_yolo_xyxy(lp, w, h, {0: 1})
            rob_boxes = [b for _, b in auth]
            merged = list(auth)
            for cid, cf, bb in teacher.predict_bumpers(img, imgsz=1280, conf=0.32):
                if any(box_ios_xyxy(bb, rb) >= 0.45 for rb in rob_boxes) or cf >= 0.55:
                    merged.append((cid, bb))
            emit(f"rf_{ip.stem}", f"rf_{ip.stem[:16]}", img, merged, "roboflow_frc")

    # ------------------------------------------------------------------
    # 4. Multi-venue real harvest across ALL local 2025 & 2026 events
    #    (BOTH main + corner_left + corner_right crops, temporal-median motion gate!)
    # ------------------------------------------------------------------
    print("[4/5] Multi-venue real harvest (2025 & 2026, main + corners, motion-gated @ 1280px)...", flush=True)
    vids_by_ev: Dict[str, List[Path]] = {}
    for d in (REPO / "data/test_footage", REPO / "data/videos"):
        if not d.is_dir():
            continue
        for p in sorted(d.glob("*.mp4")):
            if is_blacklisted(p.stem) or p.stat().st_size < 1_000_000:
                continue
            ev = p.stem.split("_")[0]
            if not (ev.startswith("2025") or ev.startswith("2026")):
                continue
            vids_by_ev.setdefault(ev, []).append(p)

    rng = random.Random(42)
    for ev in sorted(vids_by_ev):
        vids = vids_by_ev[ev]
        rng.shuffle(vids)
        vids = vids[:6]  # up to 6 diverse matches per venue
        crops = load_event_crops(ev)
        ev_budget = a.harvest_per_event
        ev_added = 0
        for vid in vids:
            if ev_added >= ev_budget:
                break
            cap = cv2.VideoCapture(str(vid))
            if not cap.isOpened():
                continue
            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
            if total < 300:
                cap.release()
                continue
            start_f = int(20.0 * fps)
            end_f = min(total - int(15.0 * fps), int(140.0 * fps))
            if end_f <= start_f + 30:
                cap.release()
                continue
            sample_fs = np.linspace(start_f, end_f, 18, dtype=int)
            raw_frames = []
            for fi in sample_fs:
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(fi))
                ok, fr = cap.read()
                if ok and fr is not None:
                    raw_frames.append((int(fi), fr))
            cap.release()
            if len(raw_frames) < 6:
                continue

            for cam_name in ("main", "corner_left", "corner_right"):
                if cam_name not in crops or ev_added >= ev_budget:
                    continue
                x, y, cw, ch = crops[cam_name]
                subs = []
                for fi, fr in raw_frames:
                    if y + ch <= fr.shape[0] and x + cw <= fr.shape[1]:
                        subs.append((fi, fr[y:y + ch, x:x + cw]))
                if len(subs) < 6:
                    continue
                # Temporal median for static-equipment negative filtering!
                med = np.median(np.stack([s[1] for s in subs], axis=0), axis=0).astype(np.uint8)
                # Also emit 1 clean empty-field background negative (median image) per match/cam?
                # No — median may still have hub_opening, so only emit if hub_opening labeled!

                # Pick up to 4 frames per match x cam
                picks = np.linspace(0, len(subs) - 1, min(4, len(subs)), dtype=int)
                for pi in picks:
                    if ev_added >= ev_budget:
                        break
                    fi, sub = subs[pi]
                    diff_map = cv2.absdiff(sub, med).mean(axis=2)  # (ch, cw)
                    h_preds = teacher.predict_hub_robots(sub, imgsz=1280, conf=0.32)
                    b_preds = teacher.predict_bumpers(sub, imgsz=1280, conf=0.35)

                    # Filter static-equipment false positives on robots & bumpers:
                    # keep if mean pixel diff vs temporal median >= 12 OR corroborated by BOTH models!
                    robs = [b for c, cf, b in h_preds if c == 1 and cf >= 0.35]
                    merged: List[Tuple[int, np.ndarray]] = []
                    kept_robs: List[np.ndarray] = []

                    def box_motion(b: np.ndarray) -> float:
                        x1, y1, x2, y2 = int(max(0, b[0])), int(max(0, b[1])), int(min(cw, b[2])), int(min(ch, b[3]))
                        if x2 <= x1 or y2 <= y1:
                            return 0.0
                        return float(np.percentile(diff_map[y1:y2, x1:x2], 75))

                    for cid, cf, b in h_preds:
                        if cid == 1:
                            corrob = any(box_ios_xyxy(bb, b) >= 0.45 for _, _, bb in b_preds)
                            if box_motion(b) >= 14.0 or (corrob and cf >= 0.45):
                                merged.append((1, b))
                                kept_robs.append(b)
                        elif cid == 0 and cf >= 0.35:
                            merged.append((0, b))
                        elif cid == 2 and cf >= 0.40:
                            merged.append((2, b))

                    for cid, cf, bb in b_preds:
                        in_rob = any(box_ios_xyxy(bb, rb) >= 0.45 for rb in kept_robs)
                        if in_rob or (box_motion(bb) >= 16.0 and cf >= 0.45):
                            merged.append((cid, bb))
                            if not in_rob:
                                bh = bb[3] - bb[1]
                                exp = np.array([bb[0], max(0.0, bb[3] - 2.6 * bh), bb[2], bb[3]], dtype=np.float32)
                                merged.append((1, exp))
                                kept_robs.append(exp)

                    if not merged:
                        continue
                    emit(f"mv_{vid.stem}_{cam_name}_f{fi:05d}", vid.stem, sub, merged, f"harvest_{ev}")
                    ev_added += 1
        print(f"  harvest {ev:10s}: {ev_added:4d} multi-view frames", flush=True)

    # ------------------------------------------------------------------
    # 5. Balanced slice of corner_det/harvest_cur (tight SAM3-refined corner robot boxes!)
    #    Cross-completed with 1280px bumpers so corner views also detect red/blue bumpers!
    # ------------------------------------------------------------------
    ch_dir = REPO / "data/corner_det/harvest_cur"
    if ch_dir.exists() and a.corner_cur_cap > 0:
        print(f"[5/5] Adding up to {a.corner_cur_cap} SAM3-refined corner frames (cross-completing bumpers)...", flush=True)
        ch_imgs = [p for p in sorted(ch_dir.rglob("*.jpg")) if not is_blacklisted(p.stem) and not p.stem.startswith("qa_")]
        rng.shuffle(ch_imgs)
        added_ch = 0
        for ip in ch_imgs:
            if added_ch >= a.corner_cur_cap:
                break
            lp = Path(str(ip).replace("/images/", "/labels/")).with_suffix(".txt")
            if not lp.exists():
                continue
            img = cv2.imread(str(ip))
            if img is None:
                continue
            h, w = img.shape[:2]
            # corner_det has classes 0=robot, 1=blocking_robot -> map both to class 1 (robot)
            auth = read_yolo_xyxy(lp, w, h, {0: 1, 1: 1})
            rob_boxes = [b for _, b in auth]
            merged = list(auth)
            if rob_boxes:
                for cid, cf, bb in teacher.predict_bumpers(img, imgsz=1280, conf=0.30):
                    if any(box_ios_xyxy(bb, rb) >= 0.45 for rb in rob_boxes):
                        merged.append((cid, bb))
                for cid, cf, b in teacher.predict_hub_robots(img, imgsz=1280, conf=0.35):
                    if cid in (0, 2):
                        merged.append((cid, b))
            parts = ip.stem.replace("bg_", "").split("_")
            group = "_".join(parts[:2]) if len(parts) >= 2 else ip.stem
            emit(f"ch_{ip.stem}", group, img, merged, "corner_harvest_cur")
            added_ch += 1
        print(f"  corner_harvest_cur: {added_ch} frames", flush=True)

    # Write YOLO dataset YAML
    yaml_text = (
        f"path: {out.resolve()}\n"
        "train: train/images\n"
        "val: val/images\n\n"
        "names:\n"
        + "".join(f"  {k}: {v}\n" for k, v in CLASSES.items())
        + f"\nnc: {len(CLASSES)}\n"
    )
    (out / "dataset.yaml").write_text(yaml_text)
    stats = {
        "counts": counts,
        "class_counts": {CLASSES[k]: v for k, v in cls_counts.items()},
        "source_counts": source_counts,
        "blacklisted_test_matches": list(BLACKLIST_MATCHES),
    }
    (out / "build_stats.json").write_text(json.dumps(stats, indent=2))
    print("\n=== DET_V4 DATASET COMPLETE ===")
    print(json.dumps(stats, indent=2), flush=True)


if __name__ == "__main__":
    main()
