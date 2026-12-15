#!/usr/bin/env python3
"""Train FieldKeypointNet (ConvNeXt-S + FPN + DSNT) for zero-click 2026 auto-calibration.

Trains on synthetic Blender views (with aggressive broadcast sim-to-real augmentations:
HUD scoreboard overlays, interlacing, JPEG compression, blur, color/WB jitter, random
crop/scale/shift, cutout occluders) and evaluates EVERY epoch on the real 9-venue
calibration benchmark (both keypoint pixel error and actual RANSAC-PnP 3D ground-plane
accuracy in metres!).

Usage:
    python scripts/calib_kp/train_keypoints.py \
      --synth-dir /workspace/synth_data \
      --real-manifest /workspace/real_val/manifest.json \
      --out /workspace/calib_kp_runs/v1 \
      --epochs 30 --batch 24
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from web.field.calibration import CameraCalibration  # noqa: E402
from web.field.keypoint_calib import (  # noqa: E402
    evaluate_calibration_ground_error,
    solve_calibration_from_keypoints,
)
from web.field.keypoints_2026 import NUM_KEYPOINTS_2026  # noqa: E402
from web.students.field_keypoints import (  # noqa: E402
    DEFAULT_INPUT_HW,
    IMAGENET_MEAN,
    IMAGENET_STD,
    FieldKeypointNet,
    letterbox_image,
)


def paste_random_hud(img: np.ndarray, rng: random.Random) -> Tuple[np.ndarray, List[Tuple[int, int, int, int]]]:
    """Simulate FRC broadcast HUD/scoreboards/banners; returns (img, occluded_rects xyxy)."""
    h, w = img.shape[:2]
    rects = []
    # Top scoreboard bar (very common on main broadcast cameras)
    if rng.random() < 0.65:
        bh = int(h * rng.uniform(0.06, 0.16))
        bw = int(w * rng.uniform(0.35, 0.85))
        x1 = (w - bw) // 2 + int(rng.uniform(-0.08, 0.08) * w)
        x1 = max(0, min(w - bw, x1))
        y1 = int(h * rng.uniform(0.0, 0.03))
        color = rng.choice([(18, 20, 24), (22, 58, 160), (160, 18, 28), (235, 235, 235)])
        img[y1:y1 + bh, x1:x1 + bw] = color
        rects.append((x1, y1, x1 + bw, y1 + bh))
    # Bottom event banner / lower-third (common on corner & main views)
    if rng.random() < 0.55:
        bh = int(h * rng.uniform(0.07, 0.18))
        bw = int(w * rng.uniform(0.45, 1.0))
        x1 = rng.randint(0, max(0, w - bw))
        y1 = h - bh
        color = rng.choice([(12, 12, 14), (30, 34, 42), (18, 65, 155), (170, 22, 32)])
        img[y1:h, x1:x1 + bw] = color
        rects.append((x1, y1, x1 + bw, h))
    # Random cutout rectangles simulating referees / robot occluders
    for _ in range(rng.randint(0, 3)):
        rw = int(w * rng.uniform(0.04, 0.14))
        rh = int(h * rng.uniform(0.08, 0.28))
        x1 = rng.randint(0, max(0, w - rw))
        y1 = rng.randint(0, max(0, h - rh))
        val = rng.randint(15, 220)
        img[y1:y1 + rh, x1:x1 + rw] = (val, val, val)
        rects.append((x1, y1, x1 + rw, y1 + rh))
    return img, rects


def apply_broadcast_aug(img: np.ndarray, rng: random.Random) -> np.ndarray:
    """Apply broadcast video degradations: color/WB/gamma, blur, interlacing, JPEG, noise."""
    out = img.astype(np.float32)
    # Channel-wise white balance + exposure + contrast jitter
    if rng.random() < 0.85:
        gain = np.array([rng.uniform(0.80, 1.22), rng.uniform(0.85, 1.15), rng.uniform(0.80, 1.22)], dtype=np.float32)
        alpha = rng.uniform(0.75, 1.28)
        beta = rng.uniform(-22.0, 22.0)
        out = out * gain[None, None, :] * alpha + beta
    # Gamma jitter
    if rng.random() < 0.5:
        gamma = rng.uniform(0.72, 1.38)
        out = np.power(np.clip(out, 0, 255) / 255.0, gamma) * 255.0
    out = np.clip(out, 0, 255).astype(np.uint8)

    # Interlaced field-drop / line-double (huge in real FRC streams!)
    if rng.random() < 0.35:
        even = out[0::2]
        out = cv2.resize(even, (out.shape[1], out.shape[0]), interpolation=cv2.INTER_LINEAR)

    # Blur or downscale-upscale (480p / 720p stream softness)
    if rng.random() < 0.45:
        s = rng.uniform(0.45, 0.85)
        h, w = out.shape[:2]
        small = cv2.resize(out, (max(32, int(w * s)), max(32, int(h * s))), interpolation=cv2.INTER_AREA)
        out = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
    elif rng.random() < 0.25:
        k = rng.choice([3, 5])
        out = cv2.GaussianBlur(out, (k, k), 0)

    # Gaussian noise
    if rng.random() < 0.35:
        sigma = rng.uniform(2.0, 10.0)
        noise = np.random.normal(0, sigma, out.shape).astype(np.float32)
        out = np.clip(out.astype(np.float32) + noise, 0, 255).astype(np.uint8)

    # JPEG / H.264 compression artifacts
    if rng.random() < 0.55:
        q = rng.randint(45, 90)
        ok, buf = cv2.imencode(".jpg", out, [int(cv2.IMWRITE_JPEG_QUALITY), q])
        if ok:
            dec = cv2.imdecode(buf, cv2.IMREAD_COLOR)
            if dec is not None:
                out = dec
    return out


class KeypointDataset(Dataset):
    def __init__(
        self,
        records: List[dict],
        root_dir: Path,
        input_hw: Tuple[int, int] = DEFAULT_INPUT_HW,
        augment: bool = True,
    ):
        self.records = records
        self.root_dir = Path(root_dir)
        self.input_hw = input_hw
        self.augment = augment
        self.mean = np.array(IMAGENET_MEAN, dtype=np.float32).reshape(3, 1, 1)
        self.std = np.array(IMAGENET_STD, dtype=np.float32).reshape(3, 1, 1)

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> dict:
        rec = self.records[idx]
        img = cv2.imread(str(self.root_dir / rec["image"]))
        if img is None:
            raise FileNotFoundError(self.root_dir / rec["image"])
        oh, ow = img.shape[:2]
        uv = np.array(rec["uv"], dtype=np.float32).copy()
        vis = np.array(rec["visible"], dtype=np.float32).copy()

        rng = random.Random()
        if self.augment:
            # Random scale/crop (preserves straight lines & exact projective geometry!)
            if rng.random() < 0.70:
                crop_frac_w = rng.uniform(0.82, 1.0)
                crop_frac_h = rng.uniform(0.82, 1.0)
                cw, ch = int(round(ow * crop_frac_w)), int(round(oh * crop_frac_h))
                x0 = rng.randint(0, max(0, ow - cw))
                y0 = rng.randint(0, max(0, oh - ch))
                img = img[y0:y0 + ch, x0:x0 + cw].copy()
                uv[:, 0] -= x0
                uv[:, 1] -= y0
                ow, oh = cw, ch
                in_b = (uv[:, 0] >= 2) & (uv[:, 0] <= ow - 3) & (uv[:, 1] >= 2) & (uv[:, 1] <= oh - 3)
                vis = vis * in_b.astype(np.float32)

            # Broadcast HUD / cutout occluders (mark covered keypoints invisible!)
            img, rects = paste_random_hud(img, rng)
            for x1, y1, x2, y2 in rects:
                hit = (uv[:, 0] >= x1) & (uv[:, 0] <= x2) & (uv[:, 1] >= y1) & (uv[:, 1] <= y2)
                vis[hit] = 0.0

            img = apply_broadcast_aug(img, rng)

        # Aspect-preserving letterbox into input_hw (H, W)
        th, tw = self.input_hw
        canvas, scale, (px, py) = letterbox_image(img, self.input_hw)
        u_in = (uv[:, 0] * scale + px) / tw
        v_in = (uv[:, 1] * scale + py) / th
        coords_norm = np.stack([u_in, v_in], axis=-1).astype(np.float32)
        coords_norm = np.clip(coords_norm, 0.0, 1.0)

        x = canvas.transpose(2, 0, 1).astype(np.float32) / 255.0
        x = (x - self.mean) / self.std
        return {
            "image": torch.from_numpy(x),
            "coords": torch.from_numpy(coords_norm),
            "vis": torch.from_numpy(vis),
        }


def gaussian_heatmap_targets(coords_norm: torch.Tensor, h4: int, w4: int, sigma: float = 2.0) -> torch.Tensor:
    """Build normalized 2D Gaussian probability maps (B, K, H4, W4) centered on coords_norm."""
    b, k, _ = coords_norm.shape
    xs = (torch.arange(w4, device=coords_norm.device, dtype=coords_norm.dtype) + 0.5) / w4
    ys = (torch.arange(h4, device=coords_norm.device, dtype=coords_norm.dtype) + 0.5) / h4
    gx = (coords_norm[:, :, 0:1].unsqueeze(-1) - xs.view(1, 1, 1, w4)) * w4
    gy = (coords_norm[:, :, 1:2].unsqueeze(-1) - ys.view(1, 1, h4, 1)) * h4
    dist2 = gx * gx + gy * gy
    g = torch.exp(-0.5 * dist2 / (sigma * sigma))
    g = g / g.sum(dim=(2, 3), keepdim=True).clamp_min(1e-8)
    return g


def compute_loss(out: dict, coords_gt: torch.Tensor, vis_gt: torch.Tensor) -> Tuple[torch.Tensor, dict]:
    coords_pred = out["coords_norm"]
    vis_logits = out["vis_logits"]
    hm_logits = out["hm_logits"]
    b, k, h4, w4 = hm_logits.shape

    # 1. Sub-pixel coordinate SmoothL1 loss on visible keypoints (scaled to ~pixel units)
    mask = vis_gt > 0.5
    n_vis = mask.float().sum().clamp_min(1.0)
    # Weight x by 2.0 to match 2:1 aspect ratio (1024x512)
    diff = (coords_pred - coords_gt) * torch.tensor([1024.0, 512.0], device=coords_gt.device)
    coord_err = F.smooth_l1_loss(diff, torch.zeros_like(diff), beta=4.0, reduction="none").sum(dim=-1)
    loss_coord = (coord_err * mask.float()).sum() / n_vis

    # 2. Spatial KL divergence against tight 2D Gaussian heatmap (sharp unimodal peaks)
    target_hm = gaussian_heatmap_targets(coords_gt, h4, w4, sigma=1.8)
    log_probs = F.log_softmax(hm_logits.flatten(2), dim=-1).view(b, k, h4, w4)
    kl = -(target_hm * log_probs).sum(dim=(2, 3))  # cross-entropy (differs from KL by const)
    loss_hm = (kl * mask.float()).sum() / n_vis

    # 3. Visibility classification loss
    loss_vis = F.binary_cross_entropy_with_logits(vis_logits, vis_gt)

    total = 0.25 * loss_coord + 1.0 * loss_hm + 1.5 * loss_vis
    return total, {
        "total": float(total.detach()),
        "coord_px": float(loss_coord.detach()),
        "hm": float(loss_hm.detach()),
        "vis": float(loss_vis.detach()),
    }


@torch.inference_mode()
def evaluate_real_benchmark(
    model: nn.Module,
    real_records: List[dict],
    real_root: Path,
    device: torch.device,
    input_hw: Tuple[int, int],
    *,
    splits: Tuple[str, ...] = ("val",),
    only_medians: bool = True,
) -> dict:
    """Evaluate model directly on real FRC venues: pixel error + RANSAC-PnP 3D ground error."""
    model.eval()
    mean = torch.tensor(IMAGENET_MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=device).view(1, 3, 1, 1)
    th, tw = input_hw

    kp_errs_px: List[float] = []
    vis_tp = vis_fp = vis_fn = 0
    pnp_total = pnp_solved = pnp_pass_05m = 0
    ground_meds: List[float] = []
    cam_errs: List[float] = []
    per_cam_rows = []

    for rec in real_records:
        if rec["split"] not in splits:
            continue
        if only_medians and not rec.get("is_median", False):
            continue
        bgr = cv2.imread(str(real_root / rec["image"]))
        if bgr is None:
            continue
        canvas, scale, (px, py) = letterbox_image(bgr, input_hw)
        x = torch.from_numpy(canvas).to(device).permute(2, 0, 1).float().div_(255.0).unsqueeze(0)
        x = (x - mean) / std
        with torch.amp.autocast("cuda", enabled=device.type == "cuda", dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16):
            out = model(x)
        cn = out["coords_norm"][0].float().cpu().numpy()
        vp = torch.sigmoid(out["vis_logits"][0].float()).cpu().numpy()

        u = (cn[:, 0] * tw - px) / scale
        v = (cn[:, 1] * th - py) / scale
        uv_pred = np.stack([u, v], axis=-1)

        uv_gt = np.array(rec["uv"], dtype=np.float64)
        vis_gt = np.array(rec["visible"], dtype=bool)
        vis_pred = vp >= 0.5

        vis_tp += int((vis_pred & vis_gt).sum())
        vis_fp += int((vis_pred & ~vis_gt).sum())
        vis_fn += int((~vis_pred & vis_gt).sum())
        if vis_gt.any():
            errs = np.linalg.norm(uv_pred[vis_gt] - uv_gt[vis_gt], axis=1)
            kp_errs_px.extend(errs.tolist())

        # Solve full camera calibration from predicted keypoints ONLY (zero AprilTag decodes!)
        pnp_total += 1
        w, h = int(rec["width"]), int(rec["height"])
        res = solve_calibration_from_keypoints(uv_pred, vp, (w, h))
        gt_cal = CameraCalibration(
            K=np.array(rec["K"], float),
            D=np.array(rec["D"], float).reshape(-1),
            rvec=np.array(rec["rvec"], float).reshape(3, 1),
            tvec=np.array(rec["tvec"], float).reshape(3, 1),
            image_size=(w, h),
            rms_error=float(rec.get("rms_error", 0.0)),
            field_season="2026-rebuilt-welded",
            mode="pinhole",
        )
        row = {"event": rec["event"], "camera": rec["camera"], "match": rec["match_key"], "solved": False}
        if res.calibration is not None:
            pnp_solved += 1
            ge = evaluate_calibration_ground_error(res.calibration, gt_cal)
            if np.isfinite(ge["median_m"]):
                ground_meds.append(ge["median_m"])
                cam_errs.append(ge["cam_err_m"])
                if ge["median_m"] <= 0.50:
                    pnp_pass_05m += 1
            row.update(solved=True, model=res.model, inliers=res.n_inliers,
                       rms_px=round(res.rms_px, 2), gnd_med_m=round(ge["median_m"], 3),
                       gnd_p90_m=round(ge["p90_m"], 3), cam_err_m=round(ge["cam_err_m"], 3))
        per_cam_rows.append(row)

    prec = vis_tp / max(vis_tp + vis_fp, 1)
    rec_v = vis_tp / max(vis_tp + vis_fn, 1)
    f1 = 2 * prec * rec_v / max(prec + rec_v, 1e-9)
    return {
        "n_frames": pnp_total,
        "kp_med_px": round(float(np.median(kp_errs_px)), 2) if kp_errs_px else 999.0,
        "kp_p90_px": round(float(np.percentile(kp_errs_px, 90)), 2) if kp_errs_px else 999.0,
        "vis_f1": round(f1, 4),
        "pnp_solved": pnp_solved,
        "pnp_pass_05m": pnp_pass_05m,
        "gnd_med_m": round(float(np.median(ground_meds)), 3) if ground_meds else 999.0,
        "gnd_mean_m": round(float(np.mean(ground_meds)), 3) if ground_meds else 999.0,
        "cam_err_med_m": round(float(np.median(cam_errs)), 3) if cam_errs else 999.0,
        "rows": per_cam_rows,
    }


def load_synth_records(synth_dir: Path) -> List[dict]:
    recs = []
    for p in sorted(synth_dir.glob("manifest*.jsonl")):
        for line in p.read_text().splitlines():
            if line.strip():
                recs.append(json.loads(line))
    return recs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--synth-dir", required=True)
    ap.add_argument("--real-manifest", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--season", default="2026-rebuilt-welded",
                    help="WPILib field layout stem (e.g. 2026-rebuilt-welded, 2027-<game>-welded)")
    ap.add_argument("--backbone", default="convnext_small.fb_in22k_ft_in1k_384")
    ap.add_argument("--fpn-dim", type=int, default=192)
    ap.add_argument("--epochs", type=int, default=28)
    ap.add_argument("--batch", type=int, default=24)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--backbone-lr-mult", type=float, default=0.25)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--ema-decay", type=float, default=0.995)
    ap.add_argument("--mix-real-val", action="store_true",
                    help="Optional Stage-2 sim-to-real fine-tune adding the 4 real VAL venues (never touching the 5 TEST venues)")
    ap.add_argument("--init-ckpt", default=None)
    a = ap.parse_args()

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    synth_dir = Path(a.synth_dir)
    synth_recs = load_synth_records(synth_dir)
    if not synth_recs:
        raise SystemExit(f"No synthetic manifest records found in {synth_dir}")

    real_manifest_path = Path(a.real_manifest)
    real_root = real_manifest_path.parent
    real_data = json.loads(real_manifest_path.read_text())
    real_recs = real_data["records"]

    # Hold out 5% of synthetic for synth-val sanity check
    rng = random.Random(42)
    rng.shuffle(synth_recs)
    n_sval = max(200, int(0.04 * len(synth_recs)))
    train_recs = synth_recs[n_sval:]
    sval_recs = synth_recs[:n_sval]

    print(f"Loaded {len(train_recs)} synth train, {len(sval_recs)} synth val, {len(real_recs)} real benchmark frames", flush=True)

    train_ds = KeypointDataset(train_recs, synth_dir, DEFAULT_INPUT_HW, augment=True)
    if a.mix_real_val:
        real_val_only = [r for r in real_recs if r["split"] == "val"]
        # Oversample the 4 real VAL venues modestly (never touching TEST!)
        from torch.utils.data import ConcatDataset
        real_ds = KeypointDataset(real_val_only * 20, real_root, DEFAULT_INPUT_HW, augment=True)
        train_ds = ConcatDataset([train_ds, real_ds])
        print(f"Mixed {len(real_val_only)} real VAL frames (x20) — 5 TEST venues remain strictly untouched", flush=True)

    loader = DataLoader(
        train_ds, batch_size=a.batch, shuffle=True,
        num_workers=a.workers, pin_memory=True, drop_last=True, persistent_workers=a.workers > 0,
    )

    from web.field.keypoints_2026 import keypoints_for_season
    season_kps = keypoints_for_season(a.season)
    num_kps = len(season_kps)
    model = FieldKeypointNet(
        num_keypoints=num_kps,
        backbone_name=a.backbone,
        fpn_dim=a.fpn_dim,
        pretrained=(a.init_ckpt is None),
    ).to(device)
    if a.init_ckpt:
        ck = torch.load(a.init_ckpt, map_location="cpu", weights_only=False)
        src_sd = ck.get("ema_state_dict") or ck["state_dict"]
        cur_sd = model.state_dict()
        # Allow cross-season warm-start (e.g. 2026 K=55 -> 2027 K=N) by skipping only shape-mismatched head weights
        compat = {k: v for k, v in src_sd.items() if k in cur_sd and cur_sd[k].shape == v.shape}
        skipped = sorted(set(cur_sd) - set(compat))
        model.load_state_dict(compat, strict=False)
        print(f"Initialized {len(compat)}/{len(cur_sd)} tensors from {a.init_ckpt} (skipped shape-mismatched: {skipped})", flush=True)

    ema_model = copy.deepcopy(model).eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)

    # Differential LR (backbone slower than FPN/heads) + no WD on 1D/norm/bias
    bb_decay, bb_no, hd_decay, hd_no = [], [], [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        is_bb = name.startswith("backbone.")
        no_wd = (p.ndim <= 1) or name.endswith(".bias")
        if is_bb:
            (bb_no if no_wd else bb_decay).append(p)
        else:
            (hd_no if no_wd else hd_decay).append(p)
    opt = torch.optim.AdamW([
        {"params": bb_decay, "lr": a.lr * a.backbone_lr_mult, "weight_decay": 1e-2},
        {"params": bb_no, "lr": a.lr * a.backbone_lr_mult, "weight_decay": 0.0},
        {"params": hd_decay, "lr": a.lr, "weight_decay": 1e-2},
        {"params": hd_no, "lr": a.lr, "weight_decay": 0.0},
    ])
    total_steps = a.epochs * len(loader)
    warmup_steps = min(400, max(50, total_steps // 15))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.02 + 0.98 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda" and not use_bf16))

    best_score = -1e9
    step = 0
    history = []

    for ep in range(1, a.epochs + 1):
        model.train()
        t0 = time.time()
        acc = {"total": 0.0, "coord_px": 0.0, "hm": 0.0, "vis": 0.0}
        for batch in loader:
            img = batch["image"].to(device, non_blocking=True)
            coords = batch["coords"].to(device, non_blocking=True)
            vis = batch["vis"].to(device, non_blocking=True)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=device.type == "cuda", dtype=torch.bfloat16 if use_bf16 else torch.float16):
                out_pred = model(img)
                loss, stats = compute_loss(out_pred, coords, vis)

            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            step += 1

            # EMA update
            with torch.no_grad():
                d = min(a.ema_decay, (1 + step) / (10 + step))
                for pe, pm in zip(ema_model.parameters(), model.parameters()):
                    pe.mul_(d).add_(pm, alpha=1.0 - d)
                for be, bm in zip(ema_model.buffers(), model.buffers()):
                    be.copy_(bm)

            for k, v in stats.items():
                acc[k] += v

        nb = max(len(loader), 1)
        tr = {k: round(v / nb, 4) for k, v in acc.items()}

        # Evaluate on real VAL venues every epoch (strictly never selecting on TEST!)
        eval_splits = ("val",)
        rv = evaluate_real_benchmark(ema_model, real_recs, real_root, device, DEFAULT_INPUT_HW, splits=eval_splits, only_medians=True)
        # Selection score: prioritize PnP pass rate (<0.5m), then low ground error & px error
        sel = rv["pnp_pass_05m"] * 20.0 + rv["pnp_solved"] * 5.0 - min(rv["gnd_med_m"], 5.0) * 10.0 - min(rv["kp_med_px"], 100.0) * 0.25

        dt = time.time() - t0
        print(
            f"ep {ep:02d}/{a.epochs} ({dt:.0f}s) | tr_loss={tr['total']:.3f} px={tr['coord_px']:.1f} vis={tr['vis']:.3f} | "
            f"REAL_VAL({rv['n_frames']}): kp_med={rv['kp_med_px']:.1f}px p90={rv['kp_p90_px']:.1f}px visF1={rv['vis_f1']:.3f} "
            f"PnP={rv['pnp_solved']}/{rv['n_frames']} pass<0.5m={rv['pnp_pass_05m']} gnd_med={rv['gnd_med_m']:.3f}m",
            flush=True,
        )
        history.append({"epoch": ep, "train": tr, "real_val": {k: v for k, v in rv.items() if k != "rows"}})

        ckpt = {
            "epoch": ep,
            "config": {
                "season": a.season,
                "num_keypoints": num_kps,
                "keypoint_names": [kp.name for kp in season_kps],
                "backbone": a.backbone,
                "fpn_dim": a.fpn_dim,
                "input_hw": list(DEFAULT_INPUT_HW),
            },
            "state_dict": model.state_dict(),
            "ema_state_dict": ema_model.state_dict(),
            "real_val": rv,
        }
        torch.save(ckpt, out / "last.pt")
        if sel > best_score:
            best_score = sel
            torch.save(ckpt, out / "best.pt")

    # Final one-shot evaluation on BOTH real VAL and strictly held-out real TEST venues
    best = torch.load(out / "best.pt", map_location="cpu", weights_only=False)
    ema_model.load_state_dict(best["ema_state_dict"], strict=True)
    res_val = evaluate_real_benchmark(ema_model, real_recs, real_root, device, DEFAULT_INPUT_HW, splits=("val",), only_medians=True)
    res_test = evaluate_real_benchmark(ema_model, real_recs, real_root, device, DEFAULT_INPUT_HW, splits=("test",), only_medians=True)
    res_test_live = evaluate_real_benchmark(ema_model, real_recs, real_root, device, DEFAULT_INPUT_HW, splits=("test",), only_medians=False)
    report = {"best_epoch": best["epoch"], "real_val_medians": res_val, "real_test_medians": res_test, "real_test_all": res_test_live, "history": history}
    (out / "report.json").write_text(json.dumps(report, indent=2))
    print("\n=== FINAL HELD-OUT REAL TEST (5 UNSEEN VENUES, ZERO TAG DECODES) ===")
    print(json.dumps({k: v for k, v in res_test.items() if k != "rows"}, indent=2), flush=True)
    for r in res_test["rows"]:
        print(" ", r, flush=True)


if __name__ == "__main__":
    main()
