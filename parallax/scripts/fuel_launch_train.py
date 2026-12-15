#!/usr/bin/env python3
"""Extract canonical 18x96x96 spatiotemporal launch clips & train/eval LaunchNet.

Strict 3-way validation (zero data leakage):
  1. Zero-shot Sim -> Real:  train on Blender sim_qm8 ONLY -> eval on real qm22 & qm84
  2. LOMO CV (qm84 held out): train on sim_qm8 + qm22 -> eval on real qm84 (shooting + ZERO-SHOT passing!)
  3. LOMO CV (qm22 held out): train on sim_qm8 + qm84 -> eval on real qm22 (shooting)

Also trains a final production checkpoint on sim_qm8 + qm22 + qm84 if --save-final is passed.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from scripts import floor_fuel_bench as ffb
from scripts import floor_fuel_run as ffr
from scripts.fuel_launch_bench import _ap_and_f1, build_sim_launch_gt
from web.field.field_model import FieldModel
from web.field.fuel_launch import FuelLaunchConfig, FuelLaunchDetector
from web.field.fuel_launch_net import (
    CLIP_SIZE,
    CLIP_T,
    SCALAR_DIM,
    build_launch_clip,
    make_launch_net,
)
from web.field.occlusion import hub_prisms
from web.hud_render import backfill_box
from web.scouting import field_rules


def _target_for_robot(L: float, W: float, az: float, margin: float, alliance: str, x: float, y: float):
    ax = x if alliance == "blue" else (L - x)
    is_own = ax <= az + margin
    if is_own:
        tx = 4.62 if alliance == "blue" else (L - 4.62)
        return "shooting", (tx, W * 0.5, 1.85), ax, is_own
    tx = az * 0.55 if alliance == "blue" else (L - az * 0.55)
    return "passing", (tx, y, 1.10), ax, is_own


def _extract_sim_clips(cfg: FuelLaunchConfig, az: float, prisms) -> list[dict]:
    """Extract 1 clip per (robot, sec) from Blender full_sim.mp4 at 5 Hz."""
    truth = ffb.GLBMatchTruth(ffb.DEFAULT_GLB, ffb.DEFAULT_SIDECAR)
    hud_map = ffb.load_hud_map(ffb.DEFAULT_HUD_JSONL)
    views = ffb.load_sim_views(ffb.DEFAULT_CAMERAS, use_corners=False)  # main view
    v_main = views[0]
    w, h = v_main.cal.image_size
    shot_gt, pass_gt = build_sim_launch_gt(truth, az, margin_m=cfg.shoot_zone_margin_m)
    det = FuelLaunchDetector((truth.L, truth.W), views, cfg=cfg, prisms=prisms, alliance_zone_x=az)

    cap = cv2.VideoCapture(str(ffb.DEFAULT_VIDEO))
    vid_fps = cap.get(cv2.CAP_PROP_FPS) or 60.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    step = max(1, int(round(vid_fps / 5.0)))  # 5 Hz -> 5 frames per second!

    robot_names = [r["name"] for r in truth.robots]
    # Keep rolling buffer of last 5 frames & metadata per sec
    by_sec: dict[int, list[dict]] = defaultdict(list)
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
        if hrec is None:
            fi += 1
            continue
        t_match = float(hrec["t"])
        main_bgr = full[v_main.crop[1]:v_main.crop[1] + v_main.crop[3], v_main.crop[0]:v_main.crop[0] + v_main.crop[2]]
        gt = truth.sample(int(hrec["frame"]))

        rlist = []
        rboxes = []
        by_r = {}
        for ri, rn in enumerate(robot_names):
            rx, ry, _rz = gt["robots"][ri]
            al = "blue" if "blue" in rn else "red"
            ob = ffb.project_oracle_robot_boxes(gt["robots"][ri:ri + 1], [v_main])[v_main.name]
            if ob:
                rboxes.append(ob[0])
                rec = {"key": rn, "alliance": al, "x": float(rx), "y": float(ry), "box": ob[0]}
                rlist.append(rec)
                by_r[rn] = rec

        states = det.update(t_match, {"main": main_bgr}, {"main": rlist}, all_robot_boxes={"main": rboxes})
        sec = int(t_match)
        by_sec[sec].append({
            "bgr": main_bgr, "by_r": by_r, "all_boxes": rboxes, "states": states,
        })
        fi += 1
    cap.release()

    samples = []
    static_masks = list(getattr(v_main.cal, "masks", ()) or ()) + list(v_main.masks or ())
    for sec in sorted(by_sec):
        fbuf = by_sec[sec]
        if len(fbuf) < 2:
            continue
        for rn in robot_names:
            frs, rbs, obs = [], [], []
            cl_s, cl_p = [], []
            xs, ys, als = [], [], []
            for item in fbuf:
                r = item["by_r"].get(rn)
                if r is None:
                    continue
                frs.append(item["bgr"])
                rbs.append(r["box"])
                obs.append([b for b in item["all_boxes"] if b != r["box"]])
                st = item["states"].get(rn) or {}
                cl_s.append(float(st.get("shoot_score", 0.0)))
                cl_p.append(float(st.get("pass_score", 0.0)))
                xs.append(r["x"]); ys.append(r["y"]); als.append(r["alliance"])
            if len(frs) < 2:
                continue
            mid = len(frs) // 2
            rx, ry, al = float(np.mean(xs)), float(np.mean(ys)), als[mid]
            kind, tgt3, ax, is_own = _target_for_robot(truth.L, truth.W, az, cfg.shoot_zone_margin_m, al, rx, ry)
            tgt_uv = v_main.cal.field_to_image_visible(tgt3, margin_px=600.0, image_size=(w, h))
            rcx = 0.5 * (rbs[mid][0] + rbs[mid][2])
            bh = max(16.0, rbs[mid][3] - rbs[mid][1])
            dx_tgt = (tgt_uv[0] - rcx) if tgt_uv is not None else (-100.0 if al == "blue" else 100.0)
            clip = build_launch_clip(frs, rbs, dx_tgt, other_boxes_per_frame=obs, static_masks=static_masks, cfg=cfg)
            sc = np.array([
                ax / truth.L, ry / truth.W, float(is_own),
                math.tanh(dx_tgt / 300.0), min(bh / 300.0, 1.0), 1.0,
                min(float(np.mean(cl_s)), 3.0) / 3.0,
                min(float(np.mean(cl_p)), 3.0) / 3.0,
            ], np.float32)
            gt_st = "firing" if (rn, sec) in shot_gt else ("passing" if (rn, sec) in pass_gt else "idle")
            samples.append({
                "match": "sim_qm8", "robot": rn, "sec": sec, "gt": gt_st,
                "pred_kind": kind, "has_real_box": True,
                "cl_shoot": float(np.mean(cl_s)), "cl_pass": float(np.mean(cl_p)),
                "clip": clip, "scalars": sc,
            })
    return samples


def _extract_real_clips(gt_path: Path, cfg: FuelLaunchConfig, az: float, prisms, person_model) -> list[dict]:
    gt_doc = json.loads(gt_path.read_text())
    rid = gt_doc["replay_id"]
    match_key = gt_doc["match_key"]
    fps_gt = float(gt_doc["fps"])
    replay_dir = REPO / "web" / "replays" / rid
    meta = json.loads((replay_dir / "meta.json").read_text())
    vpath = ffr._resolve_video(rid, REPO / "frc_scorer.db", None)
    views = ffr._load_replay_views(meta, main_only=False)
    v_main = views[0]
    w, h = v_main.cal.image_size
    draw_by_fn = ffr._load_draw_by_frame(replay_dir / "draw.jsonl.gz")
    meta_by_fn = {int(f["frame_num"]): f for f in meta["frames"] if "frame_num" in f}
    fm = FieldModel.load("2026-rebuilt-welded")
    det = FuelLaunchDetector((fm.length_m, fm.width_m), views, cfg=cfg, prisms=prisms, alliance_zone_x=az)

    # Team -> canonical alliance from meta summary / majority vote (fixes transient slot-alliance swaps!)
    team_al_counts = defaultdict(lambda: defaultdict(int))
    for mrec in meta_by_fn.values():
        for r in mrec.get("robots") or ():
            if r.get("team_number") and r.get("alliance"):
                team_al_counts[str(r["team_number"])][str(r["alliance"])] += 1
    team_alliance = {
        t: max(cnts.items(), key=lambda kv: kv[1])[0]
        for t, cnts in team_al_counts.items()
    }

    gt_sec_state: dict[tuple[str, int], str] = {}
    for team, ivs in gt_doc["robots"].items():
        for f0, f1, state in ivs:
            for s in range(int(f0 / fps_gt), int(f1 / fps_gt) + 1):
                ov = max(0.0, min(f1, (s + 1) * fps_gt) - max(f0, s * fps_gt)) / fps_gt
                if ov >= 0.5:
                    gt_sec_state[(str(team), s)] = state

    gt_teams = set(gt_doc["robots"].keys())
    meta_fns = sorted(meta_by_fn)
    cap = cv2.VideoCapture(str(vpath))
    vid_fps = cap.get(cv2.CAP_PROP_FPS) or fps_gt
    cap.set(cv2.CAP_PROP_POS_FRAMES, meta_fns[0])
    needed = set(meta_fns)
    last_fn = meta_fns[-1]
    fi = meta_fns[0]

    cached_pboxes: dict[str, list] = {}
    last_p_t = -1e9
    by_sec: dict[int, list[dict]] = defaultdict(list)

    while fi <= last_fn:
        if fi not in needed:
            if not cap.grab():
                break
            fi += 1
            continue
        ok, full = cap.read()
        if not ok:
            break
        vframes = {v.name: full[v.crop[1]:v.crop[1] + v.crop[3], v.crop[0]:v.crop[0] + v.crop[2]] for v in views}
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
        slot_info = {}
        team_pos = {}
        for r in mrec.get("robots") or ():
            if r.get("team_number") and r.get("field_pos"):
                tk = str(r["team_number"])
                al = team_alliance.get(tk, str(r.get("alliance") or "blue"))
                pos = (float(r["field_pos"][0]), float(r["field_pos"][1]))
                team_pos[tk] = (al, pos[0], pos[1])
                if r.get("slot"):
                    slot_info[r["slot"]] = (tk, al, pos[0], pos[1])

        rbv = {v.name: [] for v in views}
        arb = {v.name: [] for v in views}
        main_by_team = {}
        for e in drec.get("main") or ():
            box = e.get("box")
            if not box:
                continue
            if not e.get("ghost"):
                arb["main"].append(box)
                info = slot_info.get(e.get("slot"))
                if info:
                    rec = {"key": info[0], "alliance": info[1], "x": info[2], "y": info[3], "box": box, "real": True}
                    rbv["main"].append(rec)
                    main_by_team[info[0]] = rec
        # Backfill projected 3-D box for occluded/ghost teams so behind-hub shooters are STILL classified!
        for tk, (al, rx, ry) in team_pos.items():
            if tk not in main_by_team and tk in gt_teams:
                pbox = backfill_box(v_main.cal, (rx, ry), 0.0)
                if pbox is not None and pbox[2] > 0 and pbox[3] > 0 and pbox[0] < w and pbox[1] < h:
                    main_by_team[tk] = {"key": tk, "alliance": al, "x": rx, "y": ry, "box": pbox, "real": False}

        for cname, entries in (drec.get("corners") or {}).items():
            if cname not in rbv:
                continue
            for e in entries or ():
                if e.get("box"):
                    arb[cname].append(e["box"])
                    info = slot_info.get(e.get("slot"))
                    if info:
                        rbv[cname].append({"key": info[0], "alliance": info[1], "x": info[2], "y": info[3], "box": e["box"]})

        states = det.update(t_s, vframes, rbv, person_boxes=cached_pboxes, all_robot_boxes=arb)
        sec = int(fi / fps_gt)
        other_all_main = list(arb["main"]) + list(cached_pboxes.get("main") or ())
        by_sec[sec].append({
            "bgr": vframes["main"], "by_r": main_by_team, "other_all": other_all_main, "states": states,
        })
        fi += 1
    cap.release()

    samples = []
    static_masks = list(getattr(v_main.cal, "masks", ()) or ()) + list(v_main.masks or ())
    for sec in sorted(by_sec):
        fbuf = by_sec[sec]
        if len(fbuf) < 2:
            continue
        for tk in sorted(gt_teams):
            gt_st = gt_sec_state.get((tk, sec), "idle")
            if gt_st == "unknown":
                continue
            frs, rbs, obs, reals = [], [], [], []
            cl_s, cl_p, xs, ys, als = [], [], [], [], []
            for item in fbuf:
                r = item["by_r"].get(tk)
                if r is None:
                    continue
                frs.append(item["bgr"])
                rbs.append(r["box"])
                reals.append(bool(r["real"]))
                obs.append([b for b in item["other_all"] if b != r["box"]])
                st = item["states"].get(tk) or {}
                cl_s.append(float(st.get("shoot_score", 0.0)))
                cl_p.append(float(st.get("pass_score", 0.0)))
                xs.append(r["x"]); ys.append(r["y"]); als.append(r["alliance"])
            if len(frs) < 2:
                continue
            mid = len(frs) // 2
            rx, ry, al = float(np.mean(xs)), float(np.mean(ys)), als[mid]
            kind, tgt3, ax, is_own = _target_for_robot(fm.length_m, fm.width_m, az, cfg.shoot_zone_margin_m, al, rx, ry)
            tgt_uv = v_main.cal.field_to_image_visible(tgt3, margin_px=600.0, image_size=(w, h))
            rcx = 0.5 * (rbs[mid][0] + rbs[mid][2])
            bh = max(16.0, rbs[mid][3] - rbs[mid][1])
            dx_tgt = (tgt_uv[0] - rcx) if tgt_uv is not None else (-100.0 if al == "blue" else 100.0)
            clip = build_launch_clip(frs, rbs, dx_tgt, other_boxes_per_frame=obs, static_masks=static_masks, cfg=cfg)
            has_real = any(reals)
            sc = np.array([
                ax / fm.length_m, ry / fm.width_m, float(is_own),
                math.tanh(dx_tgt / 300.0), min(bh / 300.0, 1.0), float(has_real),
                min(float(np.mean(cl_s)), 3.0) / 3.0,
                min(float(np.mean(cl_p)), 3.0) / 3.0,
            ], np.float32)
            samples.append({
                "match": match_key, "robot": tk, "sec": sec, "gt": gt_st,
                "pred_kind": kind, "has_real_box": has_real,
                "cl_shoot": float(np.mean(cl_s)), "cl_pass": float(np.mean(cl_p)),
                "clip": clip, "scalars": sc,
            })
    return samples


class ClipDataset(Dataset):
    def __init__(self, clips: np.ndarray, scalars: np.ndarray, labels: np.ndarray, augment: bool = False):
        self.clips = clips
        self.scalars = scalars
        self.labels = labels
        self.augment = augment

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        x = self.clips[idx].astype(np.float32) / 255.0
        s = self.scalars[idx].copy()
        y = float(self.labels[idx])
        if self.augment:
            # Random small spatial shift (±6 px) & gain jitter on motion channels
            dx = random.randint(-6, 6)
            dy = random.randint(-6, 6)
            if dx != 0 or dy != 0:
                x = np.roll(x, shift=(dy, dx), axis=(1, 2))
            # Gain jitter on yellow/gray motion channels (domain invariance across lighting/exposure)
            gain_y = random.uniform(0.70, 1.35)
            gain_g = random.uniform(0.70, 1.35)
            x[:10] = np.clip(x[:10] * gain_y, 0.0, 1.0)
            x[10:15] = np.clip(x[10:15] * gain_g, 0.0, 1.0)
            # Random single-frame dropout (simulates 4 Hz / dropped frames)
            if random.random() < 0.30:
                drop_t = random.randint(0, CLIP_T - 1)
                x[drop_t] = 0.0
                x[CLIP_T + drop_t] = 0.0
                x[2 * CLIP_T + drop_t] = 0.0
            # Light noise on classical scalar features so CNN relies primarily on visual arcs
            s[6] = np.clip(s[6] * random.uniform(0.75, 1.25), 0.0, 1.0)
            s[7] = np.clip(s[7] * random.uniform(0.75, 1.25), 0.0, 1.0)
        return torch.from_numpy(x), torch.from_numpy(s), torch.tensor(y, dtype=torch.float32)


def train_and_eval_fold(
    data: dict,
    train_matches: set[str],
    eval_matches: list[str],
    epochs: int = 28,
    lr: float = 1.5e-3,
    seed: int = 42,
    save_path: Path | None = None,
) -> dict:
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    matches = data["match"]
    gts = data["gt"]
    tr_idx = np.array([i for i, m in enumerate(matches) if m in train_matches], int)
    y_all = np.array([1.0 if g in ("firing", "passing") else 0.0 for g in gts], np.float32)

    ds_tr = ClipDataset(data["clip"][tr_idx], data["scalars"][tr_idx], y_all[tr_idx], augment=True)
    dl_tr = DataLoader(ds_tr, batch_size=64, shuffle=True, num_workers=2, pin_memory=True)

    model = make_launch_net().to(device)
    n_pos = float(y_all[tr_idx].sum())
    n_neg = float(len(tr_idx) - n_pos)
    pos_w = torch.tensor([min(3.0, max(1.0, n_neg / max(n_pos, 1.0)))], device=device)
    crit = nn.BCEWithLogitsLoss(pos_weight=pos_w)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    for _ep in range(epochs):
        model.train()
        for xb, sb, yb in dl_tr:
            xb, sb, yb = xb.to(device), sb.to(device), yb.to(device)
            opt.zero_grad(set_to_none=True)
            loss = crit(model(xb, sb), yb)
            loss.backward()
            opt.step()
        sched.step()

    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"state_dict": model.state_dict(), "clip_size": CLIP_SIZE, "clip_t": CLIP_T, "scalar_dim": SCALAR_DIM}, save_path)

    model.eval()
    results = {}
    for em in eval_matches:
        ev_idx = np.array([i for i, m in enumerate(matches) if m == em], int)
        if len(ev_idx) == 0:
            continue
        with torch.no_grad():
            probs_list = []
            for s0 in range(0, len(ev_idx), 128):
                sl = ev_idx[s0:s0 + 128]
                xb = torch.from_numpy(data["clip"][sl].astype(np.float32) / 255.0).to(device)
                sb = torch.from_numpy(data["scalars"][sl]).to(device)
                probs_list.append(torch.sigmoid(model(xb, sb)).cpu().numpy())
            probs = np.concatenate(probs_list)

        # Temporal 3-second gentle smoothing per robot (0.25, 0.50, 0.25)
        prob_by_rs = {}
        for k, idx in enumerate(ev_idx):
            prob_by_rs[(str(data["robot"][idx]), int(data["sec"][idx]))] = float(probs[k])
        probs_sm = np.array([
            0.60 * prob_by_rs[(str(data["robot"][idx]), int(data["sec"][idx]))]
            + 0.20 * prob_by_rs.get((str(data["robot"][idx]), int(data["sec"][idx]) - 1),
                                    prob_by_rs[(str(data["robot"][idx]), int(data["sec"][idx]))])
            + 0.20 * prob_by_rs.get((str(data["robot"][idx]), int(data["sec"][idx]) + 1),
                                    prob_by_rs[(str(data["robot"][idx]), int(data["sec"][idx]))])
            for idx in ev_idx
        ], float)

        for subset_name, mask_fn in [
            ("all_tracked", lambda idx: True),
            ("real_box_only", lambda idx: bool(data["has_real_box"][idx])),
        ]:
            sub_k = [k for k, idx in enumerate(ev_idx) if mask_fn(idx)]
            if not sub_k:
                continue
            sub_idx = ev_idx[sub_k]
            sub_p = probs_sm[sub_k]
            sub_gt = [str(gts[i]) for i in sub_idx]
            sub_kind = [str(data["pred_kind"][i]) for i in sub_idx]
            # Shooting score = launch prob when in own zone (else suppressed)
            p_shoot = np.array([sub_p[k] if sub_kind[k] == "shooting" else 0.0 for k in range(len(sub_k))], float)
            p_pass = np.array([sub_p[k] if sub_kind[k] == "passing" else 0.0 for k in range(len(sub_k))], float)
            cl_s = np.array([float(data["cl_shoot"][i]) for i in sub_idx], float)
            cl_p = np.array([float(data["cl_pass"][i]) for i in sub_idx], float)

            # Shooting (exclude passing GT, matching firing_bench contract)
            sh_sel = [k for k, g in enumerate(sub_gt) if g != "passing"]
            y_sh = np.array([1 if sub_gt[k] == "firing" else 0 for k in sh_sel], int)
            # Passing (exclude firing GT)
            pa_sel = [k for k, g in enumerate(sub_gt) if g != "firing"]
            y_pa = np.array([1 if sub_gt[k] == "passing" else 0 for k in pa_sel], int)
            # Any launch
            y_any = np.array([1 if g in ("firing", "passing") else 0 for g in sub_gt], int)

            results[f"{em}:{subset_name}"] = {
                "n": len(sub_k),
                "net_shooting": _ap_and_f1(y_sh, p_shoot[sh_sel], fixed_thresh=0.50),
                "cl_shooting": _ap_and_f1(y_sh, cl_s[sh_sel], fixed_thresh=0.22),
                "net_passing": _ap_and_f1(y_pa, p_pass[pa_sel], fixed_thresh=0.50),
                "cl_passing": _ap_and_f1(y_pa, cl_p[pa_sel], fixed_thresh=0.25),
                "net_any": _ap_and_f1(y_any, sub_p, fixed_thresh=0.50),
                "cl_any": _ap_and_f1(y_any, np.maximum(cl_s, cl_p), fixed_thresh=0.22),
            }
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default=str(REPO / "data/eval/fuel_launch/clips_v1.npz"))
    ap.add_argument("--rebuild", action="store_true")
    ap.add_argument("--epochs", type=int, default=28)
    ap.add_argument("--out", default=str(REPO / "data/eval/fuel_launch/net_cv_v1.json"))
    ap.add_argument("--save-final", default=None)
    args = ap.parse_args()

    cache_path = Path(args.cache)
    if args.rebuild or not cache_path.is_file():
        t0 = time.perf_counter()
        fm = FieldModel.load("2026-rebuilt-welded")
        prisms = hub_prisms(fm)
        az = field_rules.auto_rules(2026).alliance_zone_x
        cfg = FuelLaunchConfig()
        print("Extracting Blender sim_qm8 clips...", flush=True)
        all_samples = _extract_sim_clips(cfg, az, prisms)
        print(f"  sim_qm8: {len(all_samples)} clips ({time.perf_counter() - t0:.1f}s)", flush=True)

        from ultralytics import YOLO
        person_model = YOLO(str(REPO / "yolo26n.pt"))
        for gt_file in sorted((REPO / "data/eval/fuel/firing_gt").glob("*.json")):
            t1 = time.perf_counter()
            rs = _extract_real_clips(gt_file, cfg, az, prisms, person_model)
            all_samples.extend(rs)
            print(f"  {gt_file.stem}: {len(rs)} clips ({time.perf_counter() - t1:.1f}s)", flush=True)

        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            cache_path,
            match=np.array([s["match"] for s in all_samples]),
            robot=np.array([s["robot"] for s in all_samples]),
            sec=np.array([s["sec"] for s in all_samples], np.int32),
            gt=np.array([s["gt"] for s in all_samples]),
            pred_kind=np.array([s["pred_kind"] for s in all_samples]),
            has_real_box=np.array([s["has_real_box"] for s in all_samples], bool),
            cl_shoot=np.array([s["cl_shoot"] for s in all_samples], np.float32),
            cl_pass=np.array([s["cl_pass"] for s in all_samples], np.float32),
            clip=np.stack([s["clip"] for s in all_samples], axis=0),
            scalars=np.stack([s["scalars"] for s in all_samples], axis=0),
        )
        print(f"Saved {len(all_samples)} clips -> {cache_path} ({cache_path.stat().st_size / 1e6:.1f} MB)", flush=True)

    npz = np.load(cache_path, allow_pickle=False)
    data = {k: npz[k].copy() for k in npz.files}
    # Strictly zone-free scalars so passing and shooting share the exact same visual boundary
    cl_max = np.maximum(data["scalars"][:, 6], data["scalars"][:, 7])
    data["scalars"][:, 0:4] = 0.0
    data["scalars"][:, 6] = cl_max
    data["scalars"][:, 7] = 0.0
    print(f"Loaded {len(data['gt'])} clips from {cache_path}", flush=True)

    report = {}
    t_tr = time.perf_counter()
    print("Fold 1: Zero-shot Sim -> Real (qm22, qm84)...", flush=True)
    report["zero_shot_sim_to_real"] = train_and_eval_fold(
        data, {"sim_qm8"}, ["2026cur_qm22", "2026cur_qm84"], epochs=args.epochs,
    )
    print("Fold 2: LOMO CV (train sim + qm22 -> eval qm84)...", flush=True)
    report["lomo_eval_qm84"] = train_and_eval_fold(
        data, {"sim_qm8", "2026cur_qm22"}, ["2026cur_qm84"], epochs=args.epochs,
    )
    print("Fold 3: LOMO CV (train sim + qm84 -> eval qm22)...", flush=True)
    report["lomo_eval_qm22"] = train_and_eval_fold(
        data, {"sim_qm8", "2026cur_qm84"}, ["2026cur_qm22"], epochs=args.epochs,
    )
    if args.save_final:
        print(f"Training final checkpoint -> {args.save_final}...", flush=True)
        train_and_eval_fold(
            data, {"sim_qm8", "2026cur_qm22", "2026cur_qm84"}, [],
            epochs=args.epochs, save_path=Path(args.save_final),
        )
    report["train_elapsed_s"] = round(time.perf_counter() - t_tr, 1)
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
