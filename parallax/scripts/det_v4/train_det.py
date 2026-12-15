#!/usr/bin/env python3
"""Train unified 5-class high-res (1280px) FRC multi-view detectors (det_v4).

Supports training & comparing multiple architectures on the same zero-leak dataset:
  - yolo26l  @ 1280px (end-to-end NMS-free YOLO26 large — flagship accuracy)
  - yolo26m  @ 1280px (faster high-res deployment option)
  - rtdetr-l @ 1024px (transformer encoder-decoder baseline for clustered robots)

Optionally merges Blender synthetic frames (with exact close-range corner blockers
and off-palette lighting) via --synth-yolo <dir>.

Usage:
    python scripts/det_v4/train_det.py --data /workspace/det_v4/dataset.yaml \
      --arch yolo26l --imgsz 1280 --epochs 80 --batch 16 --out /workspace/det_v4_runs
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import time
from pathlib import Path

from ultralytics import RTDETR, YOLO


def merge_synth_into_dataset(base_dir: Path, synth_dir: Path, max_synth: int = 5000) -> int:
    """Link synthetic YOLO images/labels into base_dir/train (never val!)."""
    s_imgs = sorted((synth_dir / "images").glob("*.jpg"))[:max_synth]
    dst_i = base_dir / "train" / "images"
    dst_l = base_dir / "train" / "labels"
    added = 0
    for ip in s_imgs:
        lp = synth_dir / "labels" / f"{ip.stem}.txt"
        if not lp.exists():
            continue
        ti = dst_i / f"bl_{ip.name}"
        tl = dst_l / f"bl_{ip.stem}.txt"
        if not ti.exists():
            os.symlink(ip.resolve(), ti)
        if not tl.exists():
            os.symlink(lp.resolve(), tl)
        added += 1
    return added


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="Path to dataset.yaml")
    ap.add_argument("--arch", choices=["yolo26l", "yolo26m", "yolo26s", "rtdetr-l"], default="yolo26l")
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--epochs", type=int, default=75)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--device", default="0")
    ap.add_argument("--out", required=True)
    ap.add_argument("--name", default=None)
    ap.add_argument("--synth-yolo", default=None, help="Optional Blender det_yolo/ dir to symlink into train/")
    ap.add_argument("--max-synth", type=int, default=5000)
    ap.add_argument("--resume-weights", default=None)
    a = ap.parse_args()

    data_yaml = Path(a.data).resolve()
    base_dir = data_yaml.parent
    # Ensure dataset.yaml path matches current machine
    yaml_txt = data_yaml.read_text()
    lines = []
    for ln in yaml_txt.splitlines():
        if ln.startswith("path:"):
            lines.append(f"path: {base_dir}")
        else:
            lines.append(ln)
    data_yaml.write_text("\n".join(lines) + "\n")

    if a.synth_yolo:
        n_syn = merge_synth_into_dataset(base_dir, Path(a.synth_yolo), max_synth=a.max_synth)
        print(f"[det_v4] Linked {n_syn} Blender synthetic frames into {base_dir / 'train'}", flush=True)

    run_name = a.name or f"det_v4_{a.arch}_{a.imgsz}"
    out_dir = Path(a.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    if a.arch == "rtdetr-l":
        model = RTDETR(a.resume_weights or "rtdetr-l.pt")
    else:
        model = YOLO(a.resume_weights or f"{a.arch}.pt")

    # Color is class-defining for blue_bumper (3) vs red_bumper (4):
    # keep hsv_h modest (0.015) so blue & red never bleed across classes!
    train_kwargs = dict(
        data=str(data_yaml),
        epochs=a.epochs,
        imgsz=a.imgsz,
        batch=a.batch,
        device=a.device,
        workers=a.workers,
        project=str(out_dir),
        name=run_name,
        exist_ok=True,
        pretrained=True,
        optimizer="AdamW",
        lr0=0.001 if a.arch != "rtdetr-l" else 0.0002,
        lrf=0.01,
        cos_lr=True,
        weight_decay=0.0005,
        warmup_epochs=3.0,
        patience=20,
        amp=True,
        hsv_h=0.015,
        hsv_s=0.65,
        hsv_v=0.40,
        degrees=3.0,
        translate=0.10,
        scale=0.50,
        fliplr=0.50,
        flipud=0.0,
        mosaic=1.0,
        mixup=0.08,
        copy_paste=0.10,
        close_mosaic=12,
        save=True,
        save_period=15,
        plots=True,
        seed=42,
        verbose=True,
    )
    print(f"[det_v4] Starting {run_name}: imgsz={a.imgsz} epochs={a.epochs} batch={a.batch}", flush=True)
    res = model.train(**train_kwargs)

    best = out_dir / run_name / "weights" / "best.pt"
    eval_m = RTDETR(str(best)) if a.arch == "rtdetr-l" else YOLO(str(best))
    val = eval_m.val(data=str(data_yaml), imgsz=a.imgsz, device=a.device)

    per_cls = {}
    for cid, cname in eval_m.names.items():
        if hasattr(val.box, "ap50") and cid < len(val.box.ap50):
            per_cls[cname] = {
                "mAP50": round(float(val.box.ap50[cid]), 4),
                "mAP50-95": round(float(val.box.ap[cid]), 4),
            }

    summary = {
        "run_name": run_name,
        "arch": a.arch,
        "imgsz": a.imgsz,
        "epochs": a.epochs,
        "elapsed_min": round((time.time() - t0) / 60.0, 2),
        "best_pt": str(best),
        "mAP50": round(float(val.box.map50), 4),
        "mAP50-95": round(float(val.box.map), 4),
        "precision": round(float(val.box.mp), 4),
        "recall": round(float(val.box.mr), 4),
        "per_class": per_cls,
    }
    (out_dir / run_name / "summary.json").write_text(json.dumps(summary, indent=2))
    print("\n=== DET_V4 TRAINING SUMMARY ===")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
