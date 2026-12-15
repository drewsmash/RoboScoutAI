#!/usr/bin/env python3
"""Train domain-randomized YOLO26s fuel_ball (floor + airborne) detector on Vast.ai."""
from __future__ import annotations

import argparse
import json
import tarfile
import time
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tar", required=True)
    ap.add_argument("--work", default="/workspace/fuel_yolo")
    ap.add_argument("--model", default="yolo26s.pt")
    ap.add_argument("--epochs", type=int, default=55)
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--batch", type=int, default=16)
    args = ap.parse_args()

    t0 = time.perf_counter()
    work = Path(args.work)
    work.mkdir(parents=True, exist_ok=True)
    ds_dir = work / "dataset"
    if not (ds_dir / "data.yaml").is_file():
        with tarfile.open(args.tar, "r:gz") as tf:
            tf.extractall(work)

    # Fix path inside data.yaml to match local work dir
    (ds_dir / "data.yaml").write_text(
        f"path: {ds_dir}\ntrain: images/train\nval: images/val\nnames:\n  0: fuel_ball\n"
    )

    from ultralytics import YOLO
    model = YOLO(args.model)
    res = model.train(
        data=str(ds_dir / "data.yaml"),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=0,
        workers=8,
        project=str(work / "runs"),
        name="fuel_yolo26s",
        exist_ok=True,
        # Strong sim-to-real domain randomization (arena lighting, exposure, motion/scale)
        hsv_h=0.030,
        hsv_s=0.65,
        hsv_v=0.45,
        degrees=4.0,
        translate=0.12,
        scale=0.55,
        fliplr=0.5,
        mosaic=1.0,
        mixup=0.15,
        erasing=0.20,
        close_mosaic=10,
        patience=15,
        cos_lr=True,
        amp=True,
        verbose=True,
    )
    metrics = {}
    if hasattr(res, "results_dict"):
        metrics = {k: round(float(v), 4) for k, v in res.results_dict.items()}
    metrics["elapsed_s"] = round(time.perf_counter() - t0, 1)
    (work / "val_metrics.json").write_text(json.dumps(metrics, indent=2))
    print("DONE:", json.dumps(metrics, indent=2), flush=True)


if __name__ == "__main__":
    main()
