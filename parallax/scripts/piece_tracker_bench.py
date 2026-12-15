#!/usr/bin/env python3
"""Benchmark individual floor game-piece tracking on Blender 3-D GT + real 2026cur_qm8.

Evaluates BEVPieceDetector + FieldPieceTracker point-by-point against exact
.glb ball coordinates, split into:
  * Isolated / spread-out visible balls (nearest neighbor >= 0.35 m: 2027 regime)
  * All visible floor balls (including packed piles)
  * All floor balls (including occluded)

Also renders visual comparisons on both Blender sim and real 2026cur_qm8
showing: (1) individual balls only, and (2) individual balls + density heatmap.
"""
from __future__ import annotations

import argparse
import json
import math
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
from web.field.floor_fuel import FloorFuelConfig, FloorFuelTracker, decode_grid, load_floor_fuel
from web.field.occlusion import hub_prisms
from web.field.piece_tracker import BEVPieceDetector, FieldPieceTracker, PieceTrackerConfig
from web.field.radar import Radar, RadarTrack


def match_points(gt_xy: np.ndarray, pred_xy: np.ndarray,
                 gate_m: float = 0.25) -> tuple[list[tuple[int, int, float]], list[int], list[int]]:
    """Hungarian 1-to-1 point matching within ``gate_m``."""
    ng, np_ = len(gt_xy), len(pred_xy)
    if ng == 0 or np_ == 0:
        return [], list(range(ng)), list(range(np_))
    dx = gt_xy[:, 0:1] - pred_xy[None, :, 0]
    dy = gt_xy[:, 1:2] - pred_xy[None, :, 1]
    dist = np.hypot(dx, dy)
    big = 1e6
    cost = np.where(dist <= gate_m, dist, big)
    rows, cols = linear_sum_assignment(cost)
    matches = []
    mg, mp = set(), set()
    for r, c in zip(rows.tolist(), cols.tolist()):
        if dist[r, c] <= gate_m:
            matches.append((r, c, float(dist[r, c])))
            mg.add(r); mp.add(c)
    fn = [i for i in range(ng) if i not in mg]
    fp = [j for j in range(np_) if j not in mp]
    return matches, fn, fp


def isolated_mask(pts_xy: np.ndarray, min_nn_m: float = 0.35) -> np.ndarray:
    """True for each point whose nearest neighbor is >= min_nn_m away."""
    n = len(pts_xy)
    if n == 0:
        return np.zeros(0, bool)
    if n == 1:
        return np.ones(1, bool)
    dx = pts_xy[:, 0:1] - pts_xy[None, :, 0]
    dy = pts_xy[:, 1:2] - pts_xy[None, :, 1]
    d = np.hypot(dx, dy)
    np.fill_diagonal(d, np.inf)
    return d.min(axis=1) >= min_nn_m


def _is_visible_cell(xy: np.ndarray, obs_cell: np.ndarray, cell_m: float) -> np.ndarray:
    if len(xy) == 0:
        return np.zeros(0, bool)
    ny, nx = obs_cell.shape
    ix = np.clip((xy[:, 0] / cell_m).astype(int), 0, nx - 1)
    iy = np.clip((xy[:, 1] / cell_m).astype(int), 0, ny - 1)
    return obs_cell[iy, ix]


def render_sim_diag(out_path: Path, main_bgr: np.ndarray, fm: FieldModel,
                    gt_xy: np.ndarray, pred_pieces: list, obs_cell: np.ndarray,
                    matches: list, fn_idx: list, fp_idx: list,
                    robots: np.ndarray, t_match: float) -> None:
    radar = Radar(fm.length_m, fm.width_m, px_per_m=52, field_model=fm)
    rtracks = [RadarTrack(pos=(float(r[0]), float(r[1])), alliance=None) for r in robots]

    # Left panel: clean individual tracked pieces on Radar
    p_clean = radar.render(rtracks, pieces=pred_pieces)
    cv2.putText(p_clean, f"TRACKED INDIVIDUAL BALLS  t={t_match:.1f}s  n={len(pred_pieces)} (GT floor={len(gt_xy)})",
                (8, p_clean.shape[0] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1, cv2.LINE_AA)

    # Right panel: GT match diagnostic (green=TP, red=FP, cyan hollow=missed GT)
    p_eval = radar._get_fuel_base().copy()
    for _gi, pi, _d in matches:
        p = pred_pieces[pi]
        u, v = radar.field_to_pixel((p.x, p.y))
        cv2.circle(p_eval, (int(u), int(v)), 4, (60, 230, 60), -1, cv2.LINE_AA)
    for pi in fp_idx:
        p = pred_pieces[pi]
        u, v = radar.field_to_pixel((p.x, p.y))
        cv2.circle(p_eval, (int(u), int(v)), 4, (40, 40, 255), -1, cv2.LINE_AA)
    for gi in fn_idx:
        u, v = radar.field_to_pixel((float(gt_xy[gi, 0]), float(gt_xy[gi, 1])))
        cv2.circle(p_eval, (int(u), int(v)), 4, (240, 220, 40), 1, cv2.LINE_AA)
    for rt in rtracks:
        radar._draw_track(p_eval, rt)
    cv2.putText(p_eval, f"GT MATCH (0.25m): TP={len(matches)} (green)  FP={len(fp_idx)} (red)  FN={len(fn_idx)} (cyan)",
                (8, p_eval.shape[0] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1, cv2.LINE_AA)

    bot = np.hstack([p_clean, p_eval])
    top_h = int(round(main_bgr.shape[0] * bot.shape[1] / main_bgr.shape[1]))
    top = cv2.resize(main_bgr, (bot.shape[1], top_h), interpolation=cv2.INTER_AREA)
    out = np.vstack([top, bot])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), out)


def run_sim_benchmark(out_dir: Path, max_s: float = 0.0,
                      peak_thresh: float = 0.28, gate_m: float = 0.25) -> dict:
    t0 = time.perf_counter()
    fm = FieldModel.load("2026-rebuilt-welded")
    prisms = hub_prisms(fm)
    truth = ffb.GLBMatchTruth(ffb.DEFAULT_GLB, ffb.DEFAULT_SIDECAR)
    hud_map = ffb.load_hud_map(ffb.DEFAULT_HUD_JSONL)
    views = ffb.load_sim_views(ffb.DEFAULT_CAMERAS, use_corners=True)

    fuel_cfg = FloorFuelConfig()
    piece_cfg = PieceTrackerConfig(peak_thresh=peak_thresh)
    det = BEVPieceDetector((truth.L, truth.W), views, fuel_cfg=fuel_cfg,
                           piece_cfg=piece_cfg, prisms=prisms)
    tracker = FieldPieceTracker((truth.L, truth.W), cfg=piece_cfg)

    cap = cv2.VideoCapture(str(ffb.DEFAULT_VIDEO))
    vid_fps = cap.get(cv2.CAP_PROP_FPS) or 60.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    max_frame = min(total_frames, int(max_s * vid_fps)) if max_s > 0 else total_frames

    # Run piece detector & tracker at 10 fps (every 6th frame of 60 fps), score at 2 Hz (every 30th)
    step = max(1, int(round(vid_fps / 10.0)))
    score_every = 5  # 10 fps / 5 = 2 Hz

    stats = {
        "vis_isolated": {"tp": 0, "fp": 0, "fn": 0, "errs": []},
        "vis_all": {"tp": 0, "fp": 0, "fn": 0, "errs": []},
        "all_floor": {"tp": 0, "fp": 0, "fn": 0, "errs": []},
    }
    diag_times = [2.0, 50.0, 135.0]
    saved = set()

    fi = 0
    tick = 0
    n_scored = 0
    while fi < max_frame:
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
        vframes = {
            v.name: full[v.crop[1]:v.crop[1] + v.crop[3], v.crop[0]:v.crop[0] + v.crop[2]]
            for v in views
        }
        gt = truth.sample(int(hrec["frame"]))
        rboxes = ffb.project_oracle_robot_boxes(gt["robots"], views)
        rpos = [(float(r[0]), float(r[1])) for r in gt["robots"]]

        dets, obs_cell = det.detect(vframes, robot_boxes=rboxes, robot_positions_m=rpos)
        pieces = tracker.update(t_match, dets, obs_grid=obs_cell, obs_cell_m=fuel_cfg.cell_m)
        tick += 1

        if tick % score_every == 0 and tick >= piece_cfg.min_hits:
            n_scored += 1
            gt_xy = gt["floor"][:, :2] if len(gt["floor"]) else np.zeros((0, 2))
            pr_xy = np.array([[p.x, p.y] for p in pieces], float) if pieces else np.zeros((0, 2))

            # 1) All floor balls
            m_all, fn_all, fp_all = match_points(gt_xy, pr_xy, gate_m=gate_m)
            stats["all_floor"]["tp"] += len(m_all)
            stats["all_floor"]["fn"] += len(fn_all)
            stats["all_floor"]["fp"] += len(fp_all)
            stats["all_floor"]["errs"].extend(d for _, _, d in m_all)

            # 2) Visible floor balls (both GT and pred inside obs_cell)
            gt_vis_m = _is_visible_cell(gt_xy, obs_cell, fuel_cfg.cell_m)
            pr_vis_m = _is_visible_cell(pr_xy, obs_cell, fuel_cfg.cell_m)
            gt_vis = gt_xy[gt_vis_m]
            pr_vis = pr_xy[pr_vis_m]
            m_vis, fn_vis, fp_vis = match_points(gt_vis, pr_vis, gate_m=gate_m)
            stats["vis_all"]["tp"] += len(m_vis)
            stats["vis_all"]["fn"] += len(fn_vis)
            stats["vis_all"]["fp"] += len(fp_vis)
            stats["vis_all"]["errs"].extend(d for _, _, d in m_vis)

            # 3) Isolated / spread-out visible balls (NN >= 0.35 m: the 2027 regime!)
            iso_gt_m = isolated_mask(gt_xy, 0.35) & gt_vis_m
            gt_iso = gt_xy[iso_gt_m]
            # For precision on isolated regime, exclude predictions near dense GT piles (< 0.35 m to any non-isolated GT)
            non_iso_gt = gt_xy[~isolated_mask(gt_xy, 0.35)]
            if len(pr_vis) and len(non_iso_gt):
                d_to_pile = np.hypot(
                    pr_vis[:, 0:1] - non_iso_gt[None, :, 0],
                    pr_vis[:, 1:2] - non_iso_gt[None, :, 1],
                ).min(axis=1)
                pr_iso = pr_vis[d_to_pile >= 0.35]
            else:
                pr_iso = pr_vis
            m_iso, fn_iso, fp_iso = match_points(gt_iso, pr_iso, gate_m=gate_m)
            stats["vis_isolated"]["tp"] += len(m_iso)
            stats["vis_isolated"]["fn"] += len(fn_iso)
            stats["vis_isolated"]["fp"] += len(fp_iso)
            stats["vis_isolated"]["errs"].extend(d for _, _, d in m_iso)

            for dt_t in diag_times:
                if dt_t not in saved and t_match >= dt_t:
                    saved.add(dt_t)
                    render_sim_diag(
                        out_dir / f"sim_pieces_t{int(round(dt_t)):03d}s.png",
                        vframes["main"], fm, gt_xy, pieces, obs_cell,
                        m_all, fn_all, fp_all, gt["robots"], t_match,
                    )
        fi += 1

    cap.release()
    elapsed = time.perf_counter() - t0
    summary = {
        "n_scored": n_scored,
        "elapsed_s": round(elapsed, 2),
        "ms_per_step": round(1000.0 * elapsed / max(tick, 1), 1),
        "config": piece_cfg.to_dict(),
    }
    for k, v in stats.items():
        tp, fp, fn = v["tp"], v["fp"], v["fn"]
        p = tp / max(tp + fp, 1)
        r = tp / max(tp + fn, 1)
        f1 = 2 * p * r / max(p + r, 1e-9)
        summary[k] = {
            "tp": tp, "fp": fp, "fn": fn,
            "precision": round(p, 4),
            "recall": round(r, 4),
            "f1": round(f1, 4),
            "median_err_cm": round(float(np.median(v["errs"])) * 100.0, 1) if v["errs"] else None,
        }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "sim_pieces_report.json").write_text(json.dumps(summary, indent=2))
    return summary


def render_real_comparison(replay_id: str, out_dir: Path,
                           target_times: tuple = (2.2, 50.3, 135.2),
                           peak_thresh: float = 0.28) -> list[str]:
    """Render side-by-side (Individual Balls Only vs Individual + Density Heatmap)
    on real 2026cur_qm8 at target timestamps (decodes only short 1 s windows!)."""
    replay_dir = REPO / "web" / "replays" / replay_id
    meta = json.loads((replay_dir / "meta.json").read_text())
    video_path = ffr._resolve_video(replay_id, REPO / "frc_scorer.db", None)
    views = ffr._load_replay_views(meta, main_only=False)
    draw_by_fn = ffr._load_draw_by_frame(replay_dir / "draw.jsonl.gz")
    meta_by_fn = {int(f["frame_num"]): f for f in meta["frames"] if "frame_num" in f}
    meta_fns = sorted(meta_by_fn)

    from web.scouting.clock import MatchClock
    clock = MatchClock(meta["summary"]["periods"])
    fm = FieldModel.load("2026-rebuilt-welded")
    prisms = hub_prisms(fm)
    fuel_cfg = FloorFuelConfig()
    piece_cfg = PieceTrackerConfig(peak_thresh=peak_thresh)
    det = BEVPieceDetector((fm.length_m, fm.width_m), views, fuel_cfg=fuel_cfg,
                           piece_cfg=piece_cfg, prisms=prisms)
    radar = Radar(fm.length_m, fm.width_m, px_per_m=52, field_model=fm)

    # Load saved density grids from real_qm8_v3 so hybrid comparison is instant
    density_doc = load_floor_fuel(REPO / "data/eval/floor_fuel/real_qm8_v3/floor_fuel.json.gz")
    dg = density_doc["grid"]
    dens_frames = [x for x in density_doc["frames"] if x.get("t_match") is not None]

    from ultralytics import YOLO
    person_model = YOLO(str(REPO / "yolo26n.pt"))

    cap = cv2.VideoCapture(str(video_path))
    vid_fps = cap.get(cv2.CAP_PROP_FPS) or 60.0
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []

    for target in target_times:
        # Find meta frame closest to target t_match, warm up tracker over 6 preceding meta frames (~0.6 s)
        best_fn = min(
            (fn for fn in meta_fns if clock.at(fn) is not None),
            key=lambda fn: abs(clock.at(fn)[1] - target),
        )
        idx = meta_fns.index(best_fn)
        win_fns = meta_fns[max(0, idx - 6):idx + 1]
        tracker = FieldPieceTracker((fm.length_m, fm.width_m), cfg=piece_cfg)

        cap.set(cv2.CAP_PROP_POS_FRAMES, win_fns[0])
        fi = win_fns[0]
        last_main = None
        last_pieces = []
        win_set = set(win_fns)
        while fi <= win_fns[-1]:
            if fi not in win_set:
                if not cap.grab():
                    break
                fi += 1
                continue
            ok, full = cap.read()
            if not ok:
                break
            vframes = {
                v.name: full[v.crop[1]:v.crop[1] + v.crop[3], v.crop[0]:v.crop[0] + v.crop[2]]
                for v in views
            }
            drec = draw_by_fn.get(fi) or {}
            rboxes = {v.name: [] for v in views}
            for e in drec.get("main") or ():
                if e.get("box") and not e.get("ghost"):
                    rboxes["main"].append(e["box"])
            for cname, entries in (drec.get("corners") or {}).items():
                if cname in rboxes:
                    for e in entries or ():
                        if e.get("box"):
                            rboxes[cname].append(e["box"])
            res = person_model(vframes["main"], classes=[0], conf=0.30, verbose=False)
            pboxes = {"main": res[0].boxes.xyxy.cpu().numpy().tolist() if res and res[0].boxes is not None else []}
            mrec = meta_by_fn.get(fi) or {}
            rpos = [r["field_pos"] for r in (mrec.get("robots") or ())
                    if r.get("field_pos") and r.get("state") == "visible"]

            dets, obs_cell = det.detect(vframes, robot_boxes=rboxes, person_boxes=pboxes, robot_positions_m=rpos)
            last_pieces = tracker.update(fi / vid_fps, dets, obs_grid=obs_cell, obs_cell_m=fuel_cfg.cell_m)
            last_main = vframes["main"]
            fi += 1

        mrec = meta_by_fn[best_fn]
        rtracks = [
            RadarTrack(pos=tuple(r["field_pos"]), alliance=r.get("alliance"),
                       team=str(r["team_number"]) if r.get("team_number") else None,
                       state=r.get("state", "visible"))
            for r in (mrec.get("robots") or ()) if r.get("field_pos")
        ]
        # Nearest density frame + fresh v4 clusters
        dfr = min(dens_frames, key=lambda x: abs(x["t_match"] - target))
        dens_grid, conf_grid = decode_grid(dfr, dg["nx"], dg["ny"])
        tmp_tr = FloorFuelTracker((fm.length_m, fm.width_m), [], config=fuel_cfg, prisms=prisms)
        tmp_tr.density = dens_grid
        tmp_tr.last_observed = conf_grid > 0.5
        clusters = tmp_tr.extract_clusters()

        # Left: Individual balls ONLY (2027 discrete game-piece style)
        p_ind = radar.render(rtracks, pieces=last_pieces)
        cv2.putText(p_ind, f"INDIVIDUAL BALLS ONLY  t={target:.1f}s  tracked={len(last_pieces)}",
                    (8, p_ind.shape[0] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1, cv2.LINE_AA)

        # Right: Hybrid (Individual balls + Density Heatmap + Clusters)
        p_hyb = radar.render(rtracks, floor_fuel={"density": dens_grid, "clusters": clusters}, pieces=last_pieces)
        cv2.putText(p_hyb, f"HYBRID: INDIVIDUAL BALLS + DENSITY/CLUSTERS",
                    (8, p_hyb.shape[0] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1, cv2.LINE_AA)

        bot = np.hstack([p_ind, p_hyb])
        top_h = int(round(last_main.shape[0] * bot.shape[1] / last_main.shape[1]))
        top = cv2.resize(last_main, (bot.shape[1], top_h), interpolation=cv2.INTER_AREA)
        out_path = out_dir / f"real_compare_t{int(round(target)):03d}s.png"
        cv2.imwrite(str(out_path), np.vstack([top, bot]))
        written.append(str(out_path))

    cap.release()
    return written


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(REPO / "data/eval/floor_fuel/pieces_v1"))
    ap.add_argument("--max-s", type=float, default=0.0)
    ap.add_argument("--peak-thresh", type=float, default=0.28)
    ap.add_argument("--replay", default="36bb5d6d-215c-4b5f-ae70-21bfb824ea61")
    args = ap.parse_args()

    out_dir = Path(args.out)
    rep = run_sim_benchmark(out_dir, max_s=args.max_s, peak_thresh=args.peak_thresh)
    print(json.dumps(rep, indent=2))
    real_imgs = render_real_comparison(args.replay, out_dir, peak_thresh=args.peak_thresh)
    print("real comparisons:", real_imgs)


if __name__ == "__main__":
    main()
