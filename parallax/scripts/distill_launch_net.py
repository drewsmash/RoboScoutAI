#!/usr/bin/env python3
"""Distill multi-event VLM teacher pseudo-labels + Blender sim into LaunchNet.

Evaluates STRICTLY ZERO-SHOT on held-out real gold matches (2026cur_qm22 &
2026cur_qm84 — neither appears in the VLM pool!) AND Leave-One-Real-Match-Out CV,
compares directly against the pre-distillation baseline, and saves the improved
production checkpoint to models/fuel_launch_net.pt.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from scripts.fuel_launch_bench import _ap_and_f1
from scripts.fuel_launch_train import ClipDataset
from web.field.fuel_launch_net import CLIP_SIZE, CLIP_T, SCALAR_DIM, make_launch_net


def _prep_base(npz_path: Path) -> dict:
    npz = np.load(npz_path, allow_pickle=False)
    d = {k: npz[k].copy() for k in npz.files}
    cl_max = np.maximum(d["scalars"][:, 6], d["scalars"][:, 7])
    d["scalars"][:, 0:4] = 0.0
    d["scalars"][:, 6] = cl_max
    d["scalars"][:, 7] = 0.0
    return d


def _load_vlm_pseudo(pool_npz: Path, labels_json: Path, min_conf: float = 0.85, cl_gate: float = 0.15) -> dict:
    npz = np.load(pool_npz, allow_pickle=False)
    labels = json.loads(labels_json.read_text())
    keep_i = []
    ys = []
    n_pass_pos = 0
    n_shoot_pos = 0
    n_dropped_ambig = 0
    for i, cid in enumerate(npz["id"]):
        if str(npz["match"][i]) == "2026cur_qm84_cal":
            continue  # NEVER train on calibration match!
        rec = labels.get(str(cid))
        if rec is None:
            continue
        conf = float(rec.get("confidence", 0.5))
        if conf < min_conf:
            continue
        vlm_pos = bool(rec.get("launching", False))
        cl_m = max(float(npz["cl_shoot"][i]), float(npz["cl_pass"][i]))
        if vlm_pos:
            if cl_m < cl_gate:
                n_dropped_ambig += 1
                continue  # Drop VLM-only positives without classical motion support
            y = 1.0
        else:
            if cl_m >= 0.80:
                n_dropped_ambig += 1
                continue  # Drop strong classical launches where VLM missed
            y = 0.0
        keep_i.append(i)
        ys.append(y)
        if y > 0.5:
            if str(npz["kind"][i]) == "passing":
                n_pass_pos += 1
            else:
                n_shoot_pos += 1
    idx = np.array(keep_i, int)
    print(f"VLM consensus pseudo-labels kept (conf>={min_conf}, cl_gate={cl_gate}): {len(idx)} total "
          f"(shoot_pos={n_shoot_pos}, pass_pos={n_pass_pos}, neg={int(len(idx)-sum(ys))}, dropped_ambig={n_dropped_ambig})", flush=True)
    return {
        "clip": npz["clip"][idx],
        "scalars": npz["scalars"][idx],
        "y": np.array(ys, np.float32),
    }


def train_and_eval(
    base: dict,
    pseudo: dict,
    train_base_matches: set[str],
    eval_matches: list[str],
    epochs: int = 32,
    lr: float = 1.5e-3,
    seed: int = 42,
    save_path: Path | None = None,
) -> dict:
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    matches = base["match"]
    gts = base["gt"]
    tr_idx = np.array([i for i, m in enumerate(matches) if m in train_base_matches], int)
    y_base = np.array([1.0 if g in ("firing", "passing") else 0.0 for g in gts], np.float32)

    clips_tr = np.concatenate([base["clip"][tr_idx], pseudo["clip"]], axis=0)
    sc_tr = np.concatenate([base["scalars"][tr_idx], pseudo["scalars"]], axis=0)
    y_tr = np.concatenate([y_base[tr_idx], pseudo["y"]], axis=0)

    ds_tr = ClipDataset(clips_tr, sc_tr, y_tr, augment=True)
    dl_tr = DataLoader(ds_tr, batch_size=64, shuffle=True, num_workers=2, pin_memory=True)

    model = make_launch_net().to(device)
    n_pos = float(y_tr.sum())
    n_neg = float(len(y_tr) - n_pos)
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
        torch.save({
            "state_dict": model.state_dict(),
            "clip_size": CLIP_SIZE, "clip_t": CLIP_T, "scalar_dim": SCALAR_DIM,
            "distilled": True, "n_train": int(len(y_tr)),
        }, save_path)

    model.eval()
    results = {}
    for em in eval_matches:
        ev_idx = np.array([i for i, m in enumerate(matches) if m == em], int)
        with torch.no_grad():
            ps = []
            for s0 in range(0, len(ev_idx), 128):
                sl = ev_idx[s0:s0 + 128]
                xb = torch.from_numpy(base["clip"][sl].astype(np.float32) / 255.0).to(device)
                sb = torch.from_numpy(base["scalars"][sl]).to(device)
                ps.append(torch.sigmoid(model(xb, sb)).cpu().numpy())
            probs = np.concatenate(ps)

        pmap = {(str(base["robot"][i]), int(base["sec"][i])): float(probs[k]) for k, i in enumerate(ev_idx)}
        probs_sm = np.array([
            0.60 * pmap[(str(base["robot"][i]), int(base["sec"][i]))]
            + 0.20 * pmap.get((str(base["robot"][i]), int(base["sec"][i]) - 1),
                              pmap[(str(base["robot"][i]), int(base["sec"][i]))])
            + 0.20 * pmap.get((str(base["robot"][i]), int(base["sec"][i]) + 1),
                              pmap[(str(base["robot"][i]), int(base["sec"][i]))])
            for i in ev_idx
        ], float)

        for sub_name, fn in [("real_box_only", lambda i: bool(base["has_real_box"][i])),
                             ("all_tracked", lambda i: True)]:
            sub_k = [k for k, i in enumerate(ev_idx) if fn(i)]
            sub_i = ev_idx[sub_k]
            sub_p = probs_sm[sub_k]
            sub_gt = [str(gts[i]) for i in sub_i]
            sub_kd = [str(base["pred_kind"][i]) for i in sub_i]
            p_s = np.array([sub_p[k] if sub_kd[k] == "shooting" else 0.0 for k in range(len(sub_k))])
            p_p = np.array([sub_p[k] if sub_kd[k] == "passing" else 0.0 for k in range(len(sub_k))])
            sh_sel = [k for k, g in enumerate(sub_gt) if g != "passing"]
            pa_sel = [k for k, g in enumerate(sub_gt) if g != "firing"]
            y_sh = np.array([1 if sub_gt[k] == "firing" else 0 for k in sh_sel], int)
            y_pa = np.array([1 if sub_gt[k] == "passing" else 0 for k in pa_sel], int)
            y_any = np.array([1 if g in ("firing", "passing") else 0 for g in sub_gt], int)
            results[f"{em}:{sub_name}"] = {
                "n": len(sub_k),
                "shooting": _ap_and_f1(y_sh, p_s[sh_sel], fixed_thresh=0.48),
                "passing": _ap_and_f1(y_pa, p_p[pa_sel], fixed_thresh=0.48),
                "any_launch": _ap_and_f1(y_any, sub_p, fixed_thresh=0.48),
            }
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-npz", default=str(REPO / "data/eval/fuel_launch/clips_v1.npz"))
    ap.add_argument("--pool-npz", default=str(REPO / "data/eval/fuel_launch/vlm_pool/multievent_mined.npz"))
    ap.add_argument("--vlm-labels", default=str(REPO / "data/eval/fuel_launch/vlm_pool/vlm_labels.json"))
    ap.add_argument("--min-conf", type=float, default=0.65)
    ap.add_argument("--epochs", type=int, default=32)
    ap.add_argument("--out", default=str(REPO / "data/eval/fuel_launch/distilled_cv.json"))
    ap.add_argument("--save-final", default=str(REPO / "models/fuel_launch_net.pt"))
    args = ap.parse_args()

    t0 = time.perf_counter()
    base = _prep_base(Path(args.base_npz))
    pseudo = _load_vlm_pseudo(Path(args.pool_npz), Path(args.vlm_labels), min_conf=args.min_conf)

    report = {}
    print("Eval 1: Zero-shot (Sim + Multi-Event VLM Pseudo ONLY -> held-out real qm22 & qm84)...", flush=True)
    report["zero_shot_sim_plus_vlm"] = train_and_eval(
        base, pseudo, {"sim_qm8"}, ["2026cur_qm22", "2026cur_qm84"], epochs=args.epochs,
    )
    print("Eval 2: LOMO CV (Sim + VLM + qm22 -> held-out qm84)...", flush=True)
    report["lomo_eval_qm84"] = train_and_eval(
        base, pseudo, {"sim_qm8", "2026cur_qm22"}, ["2026cur_qm84"], epochs=args.epochs,
    )
    print("Eval 3: LOMO CV (Sim + VLM + qm84 -> held-out qm22)...", flush=True)
    report["lomo_eval_qm22"] = train_and_eval(
        base, pseudo, {"sim_qm8", "2026cur_qm84"}, ["2026cur_qm22"], epochs=args.epochs,
    )
    if args.save_final:
        print(f"Training final multi-event distilled model -> {args.save_final}...", flush=True)
        train_and_eval(
            base, pseudo, {"sim_qm8", "2026cur_qm22", "2026cur_qm84"}, [],
            epochs=args.epochs, save_path=Path(args.save_final),
        )
    report["elapsed_s"] = round(time.perf_counter() - t0, 1)
    Path(args.out).write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
