#!/usr/bin/env python3
"""Benchmark FuelLaunchDetector (shooting & passing) on:
  1. Blender full_sim.mp4 against exact 3-D .glb launch ground truth
     (398 shooting + 150 passing robot-seconds across 6 robots)
  2. Real hand-labelled matches (2026cur_qm22 & 2026cur_qm84 in
     data/eval/fuel/firing_gt/) against Nick's firing & passing labels!

Reports Average Precision (AP), AUROC, best-F1 (P/R) for BOTH shooting and
passing separately, and saves diagnostic PNGs showing detected upward tracklets
and shooting/passing states.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from scripts import floor_fuel_bench as ffb
from scripts import floor_fuel_run as ffr
from web.field.field_model import FieldModel
from web.field.fuel_launch import FuelLaunchConfig, FuelLaunchDetector, extract_volleys
from web.field.occlusion import hub_prisms
from web.scouting import field_rules


def _ap_and_f1(y_true: np.ndarray, y_score: np.ndarray,
               fixed_thresh: float = 0.45) -> dict:
    """Average precision, AUROC, F1 at fixed_thresh, and best F1."""
    n_pos = int(y_true.sum())
    n_neg = int(len(y_true) - n_pos)
    if n_pos == 0 or n_neg == 0:
        return {"n_pos": n_pos, "n_neg": n_neg, "ap": None, "auroc": None}
    order = np.argsort(-y_score)
    yt = y_true[order]
    tp = np.cumsum(yt)
    fp = np.cumsum(1 - yt)
    prec = tp / np.maximum(tp + fp, 1)
    rec = tp / float(n_pos)
    # Standard step AP
    ap = float(np.sum(prec * yt) / n_pos)
    # AUROC via rank
    tpr = tp / float(n_pos)
    fpr = fp / float(n_neg)
    auroc = float(np.trapezoid(tpr, fpr))
    # F1 at fixed threshold
    pred = y_score >= fixed_thresh
    ft_tp = int((pred & (y_true == 1)).sum())
    ft_fp = int((pred & (y_true == 0)).sum())
    ft_fn = int(((~pred) & (y_true == 1)).sum())
    p_fix = ft_tp / max(ft_tp + ft_fp, 1)
    r_fix = ft_tp / max(ft_tp + ft_fn, 1)
    f1_fix = 2 * p_fix * r_fix / max(p_fix + r_fix, 1e-9)
    # Best F1 across thresholds
    f1s = 2 * prec * rec / np.maximum(prec + rec, 1e-9)
    bi = int(np.argmax(f1s))
    return {
        "n_pos": n_pos, "n_neg": n_neg,
        "ap": round(ap, 4),
        "auroc": round(auroc, 4),
        "f1_at_thresh": round(f1_fix, 4),
        "p_at_thresh": round(p_fix, 4),
        "r_at_thresh": round(r_fix, 4),
        "best_f1": round(float(f1s[bi]), 4),
        "best_thresh": round(float(y_score[order[bi]]), 3),
    }


def build_sim_launch_gt(truth: ffb.GLBMatchTruth, az_x: float, margin_m: float = 0.65):
    """Return ``(shot_rsecs, pass_rsecs)`` sets of ``(robot_name, sec_int)``."""
    prev_st = {}
    shots = defaultdict(int)
    passes = defaultdict(int)
    L, W = truth.L, truth.W
    for f in range(0, 4980, 3):
        t = f / 30.0
        halfL, halfW = L * 0.5, W * 0.5
        robots = []
        for r in truth.robots:
            X, Y, Z = truth._sample_vec(*r["translation"], t)
            robots.append((r["name"], float(X + halfL), float(-Z + halfW), float(Y)))
        for bi, fl in enumerate(truth.fuel):
            vis = truth._sample_vec(*fl["scale"], t)[0] >= 0.5 if "scale" in fl else True
            X, Y, Z = truth._sample_vec(*fl["translation"], t)
            x, y, z = float(X + halfL), float(-Z + halfW), float(Y)
            if not vis:
                st = ("hidden", x, y, z, None)
            elif not (0 <= x <= L and 0 <= y <= W):
                st = ("chute", x, y, z, None)
            elif z <= 0.22:
                st = ("floor", x, y, z, None)
            else:
                dists = [(np.hypot(rx - x, ry - y), rn) for rn, rx, ry, rz in robots]
                md, rn = min(dists) if dists else (99.0, None)
                st = ("held", x, y, z, rn) if (md <= 0.58 and z <= 1.25) else ("air", x, y, z, None)
            ps = prev_st.get(bi)
            if ps is not None and ps[0] == "held" and st[0] == "air":
                rn = ps[4]
                is_blue = "blue" in rn
                ax = ps[1] if is_blue else (L - ps[1])
                sec = int(t)
                if ax <= az_x + margin_m:
                    shots[(rn, sec)] += 1
                else:
                    passes[(rn, sec)] += 1
            prev_st[bi] = st
    return set(shots.keys()), set(passes.keys())


def run_sim(out_dir: Path, max_s: float = 0.0) -> dict:
    t0 = time.perf_counter()
    fm = FieldModel.load("2026-rebuilt-welded")
    prisms = hub_prisms(fm)
    az = field_rules.auto_rules(2026).alliance_zone_x
    truth = ffb.GLBMatchTruth(ffb.DEFAULT_GLB, ffb.DEFAULT_SIDECAR)
    hud_map = ffb.load_hud_map(ffb.DEFAULT_HUD_JSONL)
    views = ffb.load_sim_views(ffb.DEFAULT_CAMERAS, use_corners=True)

    shot_gt, pass_gt = build_sim_launch_gt(truth, az)
    cfg = FuelLaunchConfig()
    det = FuelLaunchDetector((truth.L, truth.W), views, cfg=cfg, prisms=prisms, alliance_zone_x=az)

    cap = cv2.VideoCapture(str(ffb.DEFAULT_VIDEO))
    vid_fps = cap.get(cv2.CAP_PROP_FPS) or 60.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    max_frame = min(total_frames, int(max_s * vid_fps)) if max_s > 0 else total_frames
    step = max(1, int(round(vid_fps / 10.0)))  # 10 Hz sampling

    # Per (robot, sec) accumulate scores
    sec_shoot = defaultdict(list)
    sec_pass = defaultdict(list)
    timeline = []
    diag_saved = set()
    diag_times = [28.0, 50.0, 95.0]
    robot_names = [r["name"] for r in truth.robots]

    fi = 0
    n_steps = 0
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
        rboxes_map = ffb.project_oracle_robot_boxes(gt["robots"], views)

        # Build robots_by_view matching projected boxes to each named robot
        robots_by_view = {v.name: [] for v in views}
        all_rboxes = {v.name: [] for v in views}
        for ri, rn in enumerate(robot_names):
            rx, ry, rz = gt["robots"][ri]
            alliance = "blue" if "blue" in rn else "red"
            for v in views:
                one_box = ffb.project_oracle_robot_boxes(gt["robots"][ri:ri + 1], [v])[v.name]
                if one_box:
                    all_rboxes[v.name].append(one_box[0])
                    robots_by_view[v.name].append({
                        "key": rn, "alliance": alliance, "x": float(rx), "y": float(ry),
                        "box": one_box[0],
                    })

        states = det.update(t_match, vframes, robots_by_view, all_robot_boxes=all_rboxes)
        timeline.append((t_match, states))
        for rn in robot_names:
            st = states.get(rn)
            lag = float(st.get("t_lag_s", 0.0)) if st else 0.0
            sec = int(max(0.0, t_match - lag))
            sec_shoot[(rn, sec)].append(st["shoot_score"] if st else 0.0)
            sec_pass[(rn, sec)].append(st["pass_score"] if st else 0.0)

        for dt_t in diag_times:
            if dt_t not in diag_saved and t_match >= dt_t:
                diag_saved.add(dt_t)
                vis = vframes["main"].copy()
                for u0, v0, du, dv in det._last_tracklets.get("main", ()):
                    p0 = (int(u0), int(v0))
                    p1 = (int(u0 + du * 2.5), int(v0 + dv * 2.5))
                    cv2.arrowedLine(vis, p0, p1, (0, 255, 255), 2, tipLength=0.35)
                for r in robots_by_view["main"]:
                    b = r["box"]
                    st = states.get(r["key"], {})
                    act = st.get("action", "idle")
                    col = (0, 140, 255) if act == "shooting" else ((255, 220, 0) if act == "passing" else (160, 160, 160))
                    cv2.rectangle(vis, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), col, 2)
                    gt_tag = "GT:S" if (r["key"], sec) in shot_gt else ("GT:P" if (r["key"], sec) in pass_gt else "")
                    lbl = f"{r['key'].split('_')[-1]} {act} s={st.get('shoot_score',0):.2f} p={st.get('pass_score',0):.2f} {gt_tag}"
                    cv2.putText(vis, lbl, (int(b[0]), max(16, int(b[1]) - 6)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1, cv2.LINE_AA)
                out_dir.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(out_dir / f"sim_launch_t{int(round(dt_t)):03d}s.png"), vis)
        n_steps += 1
        fi += 1

    cap.release()
    elapsed = time.perf_counter() - t0

    all_keys = sorted(sec_shoot.keys())
    y_shot = np.array([1 if k in shot_gt else 0 for k in all_keys], int)
    s_shot = np.array([float(np.mean(sec_shoot[k])) for k in all_keys], float)
    y_pass = np.array([1 if k in pass_gt else 0 for k in all_keys], int)
    s_pass = np.array([float(np.mean(sec_pass[k])) for k in all_keys], float)
    y_any = np.maximum(y_shot, y_pass)
    s_any = np.maximum(s_shot, s_pass)

    volleys = extract_volleys(timeline)
    s_thr = cfg.net_shoot_thresh if det._net_model is not None else cfg.shoot_thresh
    p_thr = cfg.net_pass_thresh if det._net_model is not None else cfg.pass_thresh
    return {
        "match": "sim_qm8",
        "elapsed_s": round(elapsed, 2),
        "ms_per_step": round(1000.0 * elapsed / max(n_steps, 1), 1),
        "n_robot_seconds": len(all_keys),
        "n_volleys": len(volleys),
        "using_net": det._net_model is not None,
        "shooting": _ap_and_f1(y_shot, s_shot, s_thr),
        "passing": _ap_and_f1(y_pass, s_pass, p_thr),
        "any_launch": _ap_and_f1(y_any, s_any, s_thr),
    }


def run_real_gt(gt_path: Path, out_dir: Path, person_model=None) -> dict:
    """Benchmark against Nick's hand-labelled firing/passing GT (2026cur_qm22 / qm84)."""
    t0 = time.perf_counter()
    gt_doc = json.loads(gt_path.read_text())
    replay_id = gt_doc["replay_id"]
    match_key = gt_doc["match_key"]
    fps_gt = float(gt_doc["fps"])

    replay_dir = REPO / "web" / "replays" / replay_id
    meta = json.loads((replay_dir / "meta.json").read_text())
    video_path = ffr._resolve_video(replay_id, REPO / "frc_scorer.db", None)
    roster_al = ffr._load_roster_alliance(replay_id, REPO / "frc_scorer.db")
    views = ffr._load_replay_views(meta, main_only=False)
    draw_by_fn = ffr._load_draw_by_frame(replay_dir / "draw.jsonl.gz")
    meta_by_fn = {int(f["frame_num"]): f for f in meta["frames"] if "frame_num" in f}

    fm = FieldModel.load("2026-rebuilt-welded")
    prisms = hub_prisms(fm)
    az = field_rules.auto_rules(2026).alliance_zone_x
    cfg = FuelLaunchConfig()
    det = FuelLaunchDetector((fm.length_m, fm.width_m), views, cfg=cfg, prisms=prisms, alliance_zone_x=az)

    # Build per-(team, video_sec) GT states from intervals
    gt_sec_state: dict[tuple[str, int], str] = {}
    for team, ivs in gt_doc["robots"].items():
        for f0, f1, state in ivs:
            s0 = int(f0 / fps_gt)
            s1 = int(f1 / fps_gt)
            for s in range(s0, s1 + 1):
                # Overlap fraction with [s*fps, (s+1)*fps]
                ov = max(0.0, min(f1, (s + 1) * fps_gt) - max(f0, s * fps_gt)) / fps_gt
                if ov >= 0.5:
                    gt_sec_state[(str(team), s)] = state

    # Decode replay frames (meta.json is already ~5-10 fps)
    meta_fns = sorted(meta_by_fn)
    cap = cv2.VideoCapture(str(video_path))
    vid_fps = cap.get(cv2.CAP_PROP_FPS) or fps_gt
    cap.set(cv2.CAP_PROP_POS_FRAMES, meta_fns[0])

    sec_shoot = defaultdict(list)
    sec_pass = defaultdict(list)
    fi = meta_fns[0]
    needed = set(meta_fns)
    last_fn = meta_fns[-1]
    n_steps = 0
    cached_pboxes: dict[str, list] = {}
    last_p_t = -1e9
    diag_saved = set()
    diag_fis = [3060, 6120] if match_key == "2026cur_qm84" else []

    while fi <= last_fn:
        if fi not in needed:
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
        t_s = fi / vid_fps
        if person_model is not None and (t_s - last_p_t) >= 0.45:
            vnames = list(vframes.keys())
            res_list = person_model([vframes[n] for n in vnames], classes=[0], conf=0.30, verbose=False)
            cached_pboxes = {
                n: (r.boxes.xyxy.cpu().numpy().tolist() if r is not None and r.boxes is not None else [])
                for n, r in zip(vnames, res_list or ())
            }
            last_p_t = t_s

        mrec = meta_by_fn[fi]
        drec = draw_by_fn.get(fi) or {}

        # Map slot -> (team, alliance, x, y) using authoritative roster alliance
        from web import hud_labels
        slot_info = {}
        team_info = {}
        for r in mrec.get("robots") or ():
            if r.get("slot") and r.get("team_number") and r.get("field_pos"):
                tn = hud_labels.norm_team(r["team_number"]) or str(r["team_number"])
                al = roster_al.get(tn) or str(r.get("alliance") or "blue")
                info = (tn, al, float(r["field_pos"][0]), float(r["field_pos"][1]))
                slot_info[r["slot"]] = info
                team_info[tn] = info

        robots_by_view = {v.name: [] for v in views}
        all_rboxes = {v.name: [] for v in views}
        seen_main = set()
        for e in drec.get("main") or ():
            box = e.get("box")
            if not box:
                continue
            if not e.get("ghost"):
                all_rboxes["main"].append(box)
                info = slot_info.get(e.get("slot"))
                if info:
                    seen_main.add(info[0])
                    robots_by_view["main"].append({
                        "key": info[0], "alliance": info[1], "x": info[2], "y": info[3], "box": box,
                    })
        # Include occluded/ghosted robots with box=None so FuelLaunchDetector projects fallback boxes
        for tn, (_tn, al, rx, ry) in team_info.items():
            if tn not in seen_main:
                robots_by_view["main"].append({
                    "key": tn, "alliance": al, "x": rx, "y": ry, "box": None,
                })
        for cname, entries in (drec.get("corners") or {}).items():
            if cname not in robots_by_view:
                continue
            for e in entries or ():
                box = e.get("box")
                if not box:
                    continue
                all_rboxes[cname].append(box)
                info = slot_info.get(e.get("slot"))
                if info:
                    robots_by_view[cname].append({
                        "key": info[0], "alliance": info[1], "x": info[2], "y": info[3], "box": box,
                    })

        states = det.update(t_s, vframes, robots_by_view,
                            person_boxes=cached_pboxes, all_robot_boxes=all_rboxes)
        for team, st in states.items():
            lag = float(st.get("t_lag_s", 0.0))
            sec = int(max(0.0, t_s - lag))
            sec_shoot[(team, sec)].append(st["shoot_score"])
            sec_pass[(team, sec)].append(st["pass_score"])

        for dfi in diag_fis:
            if dfi not in diag_saved and fi >= dfi:
                diag_saved.add(dfi)
                vis = vframes["main"].copy()
                for u0, v0, du, dv in det._last_tracklets.get("main", ()):
                    cv2.arrowedLine(vis, (int(u0), int(v0)), (int(u0 + du * 2.5), int(v0 + dv * 2.5)),
                                    (0, 255, 255), 2, tipLength=0.35)
                for b in cached_pboxes.get("main", ()):
                    cv2.rectangle(vis, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), (255, 0, 255), 1)
                for r in robots_by_view["main"]:
                    b = r["box"]
                    st = states.get(r["key"], {})
                    act = st.get("action", "idle")
                    g = gt_sec_state.get((r["key"], sec), "idle")
                    col = (0, 140, 255) if act == "shooting" else ((255, 220, 0) if act == "passing" else (175, 175, 175))
                    cv2.rectangle(vis, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), col, 2)
                    cv2.putText(vis, f"{r['key']} {act[:4]} s={st.get('shoot_score',0):.2f} p={st.get('pass_score',0):.2f} GT:{g[:4]}",
                                (int(b[0]), max(16, int(b[1]) - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1, cv2.LINE_AA)
                out_dir.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(out_dir / f"{match_key}_f{fi}.png"), vis)
        n_steps += 1
        fi += 1

    cap.release()
    elapsed = time.perf_counter() - t0

    # Evaluate over all scored robot-seconds for teams in GT (excluding 'unknown')
    gt_teams = set(gt_doc["robots"].keys())
    scored_keys = [
        k for k in sorted(sec_shoot.keys())
        if k[0] in gt_teams and gt_sec_state.get(k) != "unknown"
    ]
    # Shooting benchmark (matches Nov 18 spec: excludes 'passing' & 'unknown')
    sh_keys = [k for k in scored_keys if gt_sec_state.get(k) != "passing"]
    y_sh = np.array([1 if gt_sec_state.get(k) == "firing" else 0 for k in sh_keys], int)
    s_sh = np.array([float(np.mean(sec_shoot[k])) for k in sh_keys], float)

    # Passing benchmark (where match has passing labels)
    pa_keys = [k for k in scored_keys if gt_sec_state.get(k) != "firing"]
    y_pa = np.array([1 if gt_sec_state.get(k) == "passing" else 0 for k in pa_keys], int)
    s_pa = np.array([float(np.mean(sec_pass[k])) for k in pa_keys], float)

    # Combined launch benchmark
    y_any = np.array([1 if gt_sec_state.get(k) in ("firing", "passing") else 0 for k in scored_keys], int)
    s_any = np.array([max(float(np.mean(sec_shoot[k])), float(np.mean(sec_pass[k]))) for k in scored_keys], float)

    s_thr = cfg.net_shoot_thresh if det._net_model is not None else cfg.shoot_thresh
    p_thr = cfg.net_pass_thresh if det._net_model is not None else cfg.pass_thresh
    return {
        "match": match_key,
        "elapsed_s": round(elapsed, 2),
        "ms_per_step": round(1000.0 * elapsed / max(n_steps, 1), 1),
        "scored_robot_seconds": len(scored_keys),
        "using_net": det._net_model is not None,
        "shooting": _ap_and_f1(y_sh, s_sh, s_thr),
        "passing": _ap_and_f1(y_pa, s_pa, p_thr),
        "any_launch": _ap_and_f1(y_any, s_any, s_thr),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(REPO / "data/eval/fuel_launch/v1"))
    ap.add_argument("--max-s", type=float, default=0.0)
    ap.add_argument("--skip-sim", action="store_true")
    ap.add_argument("--skip-real", action="store_true")
    ap.add_argument("--no-persons", action="store_true", help="Disable yolo26n.pt person masking on real matches")
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    results = {}
    if not args.skip_sim:
        results["sim_qm8"] = run_sim(out_dir, max_s=args.max_s)
    if not args.skip_real:
        person_model = None
        if not args.no_persons:
            from ultralytics import YOLO
            person_model = YOLO(str(REPO / "yolo26n.pt"))
        for gt_file in sorted((REPO / "data/eval/fuel/firing_gt").glob("*.json")):
            results[gt_file.stem] = run_real_gt(gt_file, out_dir, person_model=person_model)
    (out_dir / "report.json").write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
