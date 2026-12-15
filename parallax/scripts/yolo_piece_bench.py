#!/usr/bin/env python3
"""Benchmark Vast.ai-trained models/fuel_yolo26s.pt on:
  1. Blender full_sim.mp4 held-out validation split (t >= 138 s):
     - Isolated visible floor pieces (NN >= 0.35 m, 2027 regime): P / R / F1 / median cm
     - All visible floor pieces: P / R / F1 / median cm
     - Airborne ball 2-D detection recall on main view (IoU / center match)
  2. Real 2026cur_qm84 broadcast frames (saving visual diagnostics showing
     sim-to-real floor + airborne detections on unseen real FRC video).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from scripts import floor_fuel_bench as ffb
from scripts import floor_fuel_run as ffr
from web.field.field_model import FieldModel
from web.field.occlusion import hub_prisms, occluded_by_hub
from web.field.piece_tracker import FieldPieceTracker, PieceTrackerConfig
from web.field.yolo_piece_detector import YOLOPieceConfig, YOLOPieceDetector


def _match_2d(gt_xy: np.ndarray, pr_xy: np.ndarray, max_d: float = 0.25):
    if len(gt_xy) == 0 or len(pr_xy) == 0:
        return 0, len(pr_xy), len(gt_xy), []
    dmat = np.hypot(gt_xy[:, None, 0] - pr_xy[None, :, 0], gt_xy[:, None, 1] - pr_xy[None, :, 1])
    ri, ci = linear_sum_assignment(dmat)
    errs = []
    tp = 0
    for r, c in zip(ri, ci):
        if dmat[r, c] <= max_d:
            tp += 1
            errs.append(float(dmat[r, c]))
    return tp, len(pr_xy) - tp, len(gt_xy) - tp, errs


def bench_sim(weights: Path, val_start_s: float = 138.0, conf: float = 0.25) -> dict:
    t0 = time.perf_counter()
    fm = FieldModel.load("2026-rebuilt-welded")
    prisms = hub_prisms(fm)
    truth = ffb.GLBMatchTruth(ffb.DEFAULT_GLB, ffb.DEFAULT_SIDECAR)
    hud_map = ffb.load_hud_map(ffb.DEFAULT_HUD_JSONL)
    views = ffb.load_sim_views(ffb.DEFAULT_CAMERAS, use_corners=True)
    v_main = views[0]

    det = YOLOPieceDetector(
        (truth.L, truth.W), views,
        cfg=YOLOPieceConfig(weights=str(weights), conf=conf, imgsz=1280),
        prisms=prisms,
    )
    tracker = FieldPieceTracker((truth.L, truth.W), PieceTrackerConfig(min_hits=2, max_missed_visible=2))

    cap = cv2.VideoCapture(str(ffb.DEFAULT_VIDEO))
    vid_fps = cap.get(cv2.CAP_PROP_FPS) or 60.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    step = max(1, int(round(vid_fps / 2.0)))  # 2 Hz

    iso_tp = iso_fp = iso_fn = 0
    all_tp = all_fp = all_fn = 0
    iso_errs, all_errs = [], []
    air_gt_n = air_hit_n = 0
    n_ticks = 0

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
        if hrec is None or float(hrec["t"]) < val_start_s:
            fi += 1
            continue
        t_match = float(hrec["t"])
        vframes = {v.name: full[v.crop[1]:v.crop[1] + v.crop[3], v.crop[0]:v.crop[0] + v.crop[2]] for v in views}
        gt = truth.sample(int(hrec["frame"]))
        rboxes = ffb.project_oracle_robot_boxes(gt["robots"], views)

        dets, _ = det.detect(vframes, robot_boxes=rboxes)
        tracks = tracker.update(t_match, dets)
        pr_xy = np.array([[p.x, p.y] for p in tracks if p.missed == 0], float).reshape(-1, 2)

        # Visible GT floor balls (visible from AT LEAST ONE camera — main or corners — & outside robots)
        vis_floor = []
        for xyz in gt["floor"]:
            x, y, z = float(xyz[0]), float(xyz[1]), float(xyz[2])
            if not (0.0 <= x <= truth.L and 0.0 <= y <= truth.W):
                continue
            if any(np.hypot(rx - x, ry - y) <= 0.55 for rx, ry, _ in gt["robots"]):
                continue
            seen_any = False
            for v in views:
                cp = np.asarray(v.cal.camera_center, float).reshape(3)
                if not any(occluded_by_hub(cp, pr, (x, y), n=25) for pr in prisms):
                    uv = v.cal.field_to_image_visible((x, y, z), margin_px=0.0, image_size=v.cal.image_size)
                    if uv is not None:
                        seen_any = True
                        break
            if seen_any:
                vis_floor.append([x, y])
        gt_all = np.array(vis_floor, float).reshape(-1, 2)

        # Isolated subset (NN >= 0.35 m -> 2027 regime)
        if len(gt_all) >= 2:
            d_nn = np.hypot(gt_all[:, None, 0] - gt_all[None, :, 0], gt_all[:, None, 1] - gt_all[None, :, 1])
            np.fill_diagonal(d_nn, 99.0)
            iso_mask = d_nn.min(axis=1) >= 0.35
            gt_iso = gt_all[iso_mask]
        else:
            gt_iso = gt_all

        if n_ticks >= 2:  # after tracker warmup (min_hits=2)
            tp, fp, fn, errs = _match_2d(gt_all, pr_xy, max_d=0.25)
            all_tp += tp; all_fp += fp; all_fn += fn; all_errs.extend(errs)
            # For isolated subset, also restrict predictions to those >= 0.35 m from non-isolated GT
            if len(gt_iso) > 0:
                non_iso = gt_all[~iso_mask] if len(gt_all) >= 2 else np.zeros((0, 2))
                if len(non_iso) > 0 and len(pr_xy) > 0:
                    d_ni = np.hypot(pr_xy[:, None, 0] - non_iso[None, :, 0], pr_xy[:, None, 1] - non_iso[None, :, 1]).min(axis=1)
                    pr_iso = pr_xy[d_ni >= 0.30]
                else:
                    pr_iso = pr_xy
                tp2, fp2, fn2, errs2 = _match_2d(gt_iso, pr_iso, max_d=0.25)
                iso_tp += tp2; iso_fp += fp2; iso_fn += fn2; iso_errs.extend(errs2)

        # Airborne ball 2-D recall on main view
        if len(gt["air"]) > 0:
            mw, mh = v_main.cal.image_size
            res_m = det._model.predict(vframes["main"], imgsz=1280, conf=conf, verbose=False)[0]
            xyxy_m = res_m.boxes.xyxy.cpu().numpy() if (res_m.boxes is not None and len(res_m.boxes) > 0) else np.zeros((0, 4))
            b_centers = np.column_stack([0.5 * (xyxy_m[:, 0] + xyxy_m[:, 2]), 0.5 * (xyxy_m[:, 1] + xyxy_m[:, 3])]) if len(xyxy_m) else np.zeros((0, 2))
            for xyz in gt["air"]:
                uv = v_main.cal.field_to_image_visible((float(xyz[0]), float(xyz[1]), float(xyz[2])),
                                                       margin_px=0.0, image_size=(mw, mh))
                if uv is None or uv[1] < mh * 0.18:
                    continue
                air_gt_n += 1
                if len(b_centers) > 0 and np.hypot(b_centers[:, 0] - uv[0], b_centers[:, 1] - uv[1]).min() <= 28.0:
                    air_hit_n += 1

        n_ticks += 1
        fi += 1
    cap.release()

    def _prf(tp, fp, fn, errs):
        p = tp / max(tp + fp, 1)
        r = tp / max(tp + fn, 1)
        f1 = 2 * p * r / max(p + r, 1e-9)
        return {
            "P": round(p, 4), "R": round(r, 4), "F1": round(f1, 4),
            "median_cm": round(float(np.median(errs)) * 100.0, 1) if errs else None,
            "tp": tp, "fp": fp, "fn": fn,
        }

    return {
        "n_val_ticks": n_ticks,
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "ms_per_tick": round(1000.0 * (time.perf_counter() - t0) / max(n_ticks, 1), 1),
        "isolated_2027_regime": _prf(iso_tp, iso_fp, iso_fn, iso_errs),
        "all_visible_floor": _prf(all_tp, all_fp, all_fn, all_errs),
        "airborne_2d_recall": {
            "hits": air_hit_n, "total": air_gt_n,
            "recall": round(air_hit_n / max(air_gt_n, 1), 4),
        },
    }


def save_real_diag(weights: Path, out_dir: Path, conf: float = 0.25) -> dict:
    """Run trained YOLO fuel detector zero-shot on real 2026cur_qm84 frames."""
    from ultralytics import YOLO
    model = YOLO(str(weights))
    vpath = ffr._resolve_video("028898b7-9a04-45a2-a016-2d58e3c06512", REPO / "frc_scorer.db", None)
    cap = cv2.VideoCapture(str(vpath))
    out_dir.mkdir(parents=True, exist_ok=True)
    counts = {}
    for fi in (3060, 6120, 8100):
        cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
        ok, full = cap.read()
        if not ok:
            continue
        main = full[:723]
        res = model.predict(main, imgsz=1280, conf=conf, verbose=False)[0]
        vis = main.copy()
        n_det = 0
        if res.boxes is not None:
            for b, cf in zip(res.boxes.xyxy.cpu().numpy(), res.boxes.conf.cpu().numpy()):
                n_det += 1
                col = (0, 255, 255) if cf >= 0.45 else (0, 180, 255)
                cv2.rectangle(vis, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), col, 2)
        cv2.putText(vis, f"Real 2026cur_qm84 f={fi} | fuel_yolo26s dets={n_det} (conf>={conf})",
                    (12, 705), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2, cv2.LINE_AA)
        cv2.imwrite(str(out_dir / f"real_qm84_yolo_f{fi}.png"), vis)
        counts[f"f{fi}"] = n_det
    cap.release()
    return counts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default=str(REPO / "models/fuel_yolo26s.pt"))
    ap.add_argument("--out", default=str(REPO / "data/eval/fuel_yolo/bench_report.json"))
    ap.add_argument("--conf", type=float, default=0.25)
    args = ap.parse_args()

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    rep = {
        "sim_val": bench_sim(Path(args.weights), conf=args.conf),
        "real_qm84_zero_shot_dets": save_real_diag(Path(args.weights), out_p.parent / "diag", conf=args.conf),
    }
    out_p.write_text(json.dumps(rep, indent=2))
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
