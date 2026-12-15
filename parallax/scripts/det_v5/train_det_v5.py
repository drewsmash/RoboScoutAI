#!/usr/bin/env python3
"""Train det_v5 unified 5-class detectors (fine-tuned from det_v4 weights on RTX 5090 / 4090).

Trains:
  - yolo26l @ 1280px (fine-tuned from det_v4_yolo26l_synth/weights/best.pt)
  - rtdetr-l @ 1024px (fine-tuned from det_v4_rtdetrl_1024/weights/best.pt)
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from ultralytics import RTDETR, YOLO


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--arch", choices=["yolo26l", "rtdetr-l"], required=True)
    ap.add_argument("--weights", required=True, help="Starting weights (e.g. det_v4 best.pt)")
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--epochs", type=int, default=45)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--device", default="0")
    ap.add_argument("--out", required=True)
    ap.add_argument("--name", required=True)
    a = ap.parse_args()

    data_yaml = Path(a.data).resolve()
    base_dir = data_yaml.parent
    lines = []
    for ln in data_yaml.read_text().splitlines():
        if ln.startswith("path:"):
            lines.append(f"path: {base_dir}")
        else:
            lines.append(ln)
    data_yaml.write_text("\n".join(lines) + "\n")

    out_dir = Path(a.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    model = RTDETR(a.weights) if a.arch == "rtdetr-l" else YOLO(a.weights)

    train_kwargs = dict(
        data=str(data_yaml),
        epochs=a.epochs,
        imgsz=a.imgsz,
        batch=a.batch,
        device=a.device,
        workers=a.workers,
        project=str(out_dir),
        name=a.name,
        exist_ok=True,
        pretrained=True,
        optimizer="AdamW",
        lr0=0.0004 if a.arch != "rtdetr-l" else 0.0001,
        lrf=0.01,
        cos_lr=True,
        weight_decay=0.0005,
        warmup_epochs=3.0,
        patience=15,
        amp=True,
        hsv_h=0.015,
        hsv_s=0.65,
        hsv_v=0.40,
        degrees=3.0,
        translate=0.10,
        scale=0.50,
        fliplr=0.50,
        flipud=0.0,
        mosaic=0.0 if a.arch == "rtdetr-l" else 0.85,
        mixup=0.0 if a.arch == "rtdetr-l" else 0.08,
        copy_paste=0.0 if a.arch == "rtdetr-l" else 0.10,
        erasing=0.10 if a.arch == "rtdetr-l" else 0.15,
        close_mosaic=0 if a.arch == "rtdetr-l" else 10,
        save=True,
        save_period=15,
        plots=True,
        seed=42,
        verbose=True,
    )
    print(f"[det_v5] Starting {a.name}: arch={a.arch} imgsz={a.imgsz} epochs={a.epochs} batch={a.batch}", flush=True)
    model.train(**train_kwargs)

    best = out_dir / a.name / "weights" / "best.pt"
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
        "run_name": a.name,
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
    (out_dir / a.name / "summary.json").write_text(json.dumps(summary, indent=2))
    print("\n=== DET_V5 TRAINING SUMMARY ===")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
