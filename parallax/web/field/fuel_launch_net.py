"""Canonical-flipped spatiotemporal CNN for shooting & passing launch detection.

Architecture:
  - Input image tensor: ``(18, 96, 96)`` float32 in ``[0, 1]`` extracted over a
    ``T = 5`` frame temporal window (~0.8 s) centered on a robot, horizontally
    flipped whenever the robot's 3-D target (own hub for shooting, own alliance
    zone for passing) lies to the left so EVERY launch arc rises canonically
    from bottom-left toward top-right (+x, -y):
      * ch  0..4 : moving yellow in f0 (t0)         — 5 frames
      * ch  5..9 : moving yellow in f1 (t0 + 1/60s) — 5 frames
      * ch 10..14: normalized |gray(f1) - gray(f0)| — 5 frames (catches washed-out blur)
      * ch 15    : query robot bounding-box mask    — exact anchor inside crop
      * ch 16    : other robots + persons box mask  — prevents stealing neighbor arcs
      * ch 17    : static yellow context (floor/hopper balls in center frame)
  - Input scalar vector: ``(8,)`` float32:
      ``[ax/L, ay/W, is_own_zone, tanh(dx_tgt/300), min(bh/300, 1),
         has_real_box, min(classical_shoot, 3)/3, min(classical_pass, 3)/3]``
  - Output: 1 logit ``P(robot is actively launching fuel toward its target)``.
    Shooting vs. passing is resolved by 2026 rules (``ax <= az + margin`` ->
    shooting, else passing), so all shooting + passing clips train ONE shared
    canonical launch detector (critical because real passing is rare).

Import-light at top level: ``torch`` is only imported when constructing or
running ``LaunchNet`` so non-torch callers (e.g. ``hud_render.py``) stay clean.
"""
from __future__ import annotations

import math
from typing import Optional, Sequence

import cv2
import numpy as np

from web.field.fuel_launch import FuelLaunchConfig, _air_fuel_cfg
from web.field.floor_fuel import score_yellow_fuel

CLIP_T = 5
CLIP_SIZE = 96
CLIP_CHANNELS = CLIP_T * 3 + 3  # 18
SCALAR_DIM = 8


def canonical_crop_rect(
    box: Sequence[float],
    dx_tgt: float,
    img_wh: tuple[int, int],
) -> tuple[float, float, float, float, bool]:
    """Return ``(cx1, cy1, cx2, cy2, flip_x)`` in full-frame pixel coords."""
    x1, y1, x2, y2 = float(box[0]), float(box[1]), float(box[2]), float(box[3])
    bw = max(16.0, x2 - x1)
    bh = max(16.0, y2 - y1)
    flip = dx_tgt < 0.0
    if not flip:
        cx1 = x1 - 0.65 * bw
        cx2 = x2 + 2.25 * bw
    else:
        cx1 = x1 - 2.25 * bw
        cx2 = x2 + 0.65 * bw
    cy1 = y1 - 2.60 * bh
    cy2 = y2 + 0.20 * bh
    return cx1, cy1, cx2, cy2, flip


def _extract_crop_padded(img: np.ndarray, cx1: float, cy1: float, cx2: float, cy2: float) -> np.ndarray:
    """Crop ``[cx1:cx2, cy1:cy2]`` with black border padding when out of bounds."""
    h, w = img.shape[:2]
    ix1, iy1 = int(math.floor(cx1)), int(math.floor(cy1))
    ix2, iy2 = int(math.ceil(cx2)), int(math.ceil(cy2))
    # Ensure even vertical alignment so even/odd interlaced field parity is preserved!
    if iy1 % 2 != 0:
        iy1 -= 1
    if (iy2 - iy1) % 2 != 0:
        iy2 += 1
    cw = max(8, ix2 - ix1)
    ch = max(8, iy2 - iy1)
    out = np.zeros((ch, cw, 3), dtype=img.dtype)
    sx1, sy1 = max(0, ix1), max(0, iy1)
    sx2, sy2 = min(w, ix2), min(h, iy2)
    if sx2 > sx1 and sy2 > sy1:
        out[sy1 - iy1:sy2 - iy1, sx1 - ix1:sx2 - ix1] = img[sy1:sy2, sx1:sx2]
    return out


def _box_to_mask_rect(
    box: Sequence[float],
    cx1: float, cy1: float, cx2: float, cy2: float,
    flip: bool, size: int = CLIP_SIZE,
) -> Optional[tuple[int, int, int, int]]:
    cw = max(1.0, cx2 - cx1)
    ch = max(1.0, cy2 - cy1)
    bx1 = (float(box[0]) - cx1) / cw
    bx2 = (float(box[2]) - cx1) / cw
    by1 = (float(box[1]) - cy1) / ch
    by2 = (float(box[3]) - cy1) / ch
    if flip:
        bx1, bx2 = 1.0 - bx2, 1.0 - bx1
    px1 = max(0, min(size, int(round(bx1 * size))))
    px2 = max(0, min(size, int(round(bx2 * size))))
    py1 = max(0, min(size, int(round(by1 * size))))
    py2 = max(0, min(size, int(round(by2 * size))))
    if px2 <= px1 or py2 <= py1:
        return None
    return px1, py1, px2, py2


def build_launch_clip(
    frames_bgr: Sequence[np.ndarray],
    robot_boxes: Sequence[Sequence[float]],
    dx_tgt: float,
    other_boxes_per_frame: Optional[Sequence[Sequence[Sequence[float]]]] = None,
    static_masks: Sequence[Sequence[float]] = (),
    cfg: Optional[FuelLaunchConfig] = None,
    size: int = CLIP_SIZE,
    prev_frames_bgr: Optional[Sequence[Optional[np.ndarray]]] = None,
) -> np.ndarray:
    """Build a ``(18, size, size)`` uint8 (0..255) domain-invariant motion clip.

    ``frames_bgr`` and ``robot_boxes`` should have length ``CLIP_T`` (5); if
    shorter, the closest edge frame is repeated. When ``prev_frames_bgr[i]`` is
    provided (for progressive 60p videos where scanlines are not interlaced),
    compares ``(prev_frames_bgr[i], frames_bgr[i])`` directly.
    """
    cfg = cfg or FuelLaunchConfig()
    air_cfg = _air_fuel_cfg(cfg)
    n_in = len(frames_bgr)
    if n_in == 0:
        return np.zeros((CLIP_CHANNELS, size, size), np.uint8)

    # Pad/resample to exactly CLIP_T frames
    if n_in == CLIP_T:
        idxs = list(range(CLIP_T))
    else:
        idxs = [int(round(i * (n_in - 1) / max(CLIP_T - 1, 1))) for i in range(CLIP_T)]

    mid_i = idxs[CLIP_T // 2]
    h0, w0 = frames_bgr[mid_i].shape[:2]
    # Anchor crop window on the center frame's box so ball trajectories stay in one frame of reference
    cx1, cy1, cx2, cy2, flip = canonical_crop_rect(robot_boxes[mid_i], dx_tgt, (w0, h0))

    # Build static scoreboard/overlay allow mask in crop coords
    allow_u8 = np.full((size, size), 255, np.uint8)
    for m in static_masks or ():
        r = _box_to_mask_rect((m[0], m[1], m[0] + m[2], m[1] + m[3]), cx1, cy1, cx2, cy2, flip, size)
        if r is not None:
            allow_u8[r[1]:r[3], r[0]:r[2]] = 0
    allow_f = (allow_u8 > 0).astype(np.float32)

    out = np.zeros((CLIP_CHANNELS, size, size), np.uint8)
    self_mask = np.zeros((size, size), np.uint8)
    other_mask = np.zeros((size, size), np.uint8)
    static_y_mid = np.zeros((size, size), np.float32)

    for ti, fi in enumerate(idxs):
        bgr = frames_bgr[fi]
        pbgr = prev_frames_bgr[fi] if (prev_frames_bgr is not None and fi < len(prev_frames_bgr)) else None
        if pbgr is not None:
            # Progressive 60p frame pair (exact 1/60 s apart!)
            f0 = _extract_crop_padded(pbgr, cx1, cy1, cx2, cy2)
            f1 = _extract_crop_padded(bgr, cx1, cy1, cx2, cy2)
        else:
            crop = _extract_crop_padded(bgr, cx1, cy1, cx2, cy2)
            even = crop[0::2]
            odd = crop[1::2]
            nh = min(len(even) - 1, len(odd))
            if nh >= 2:
                f0 = cv2.addWeighted(even[:nh], 0.5, even[1:nh + 1], 0.5, 0.0)
                f1 = odd[:nh]
            else:
                f0 = f1 = crop

        f0_rs = cv2.resize(f0, (size, size), interpolation=cv2.INTER_AREA)
        f1_rs = cv2.resize(f1, (size, size), interpolation=cv2.INTER_AREA)
        if flip:
            f0_rs = f0_rs[:, ::-1].copy()
            f1_rs = f1_rs[:, ::-1].copy()

        diff_rgb = cv2.absdiff(f0_rs, f1_rs).max(axis=2).astype(np.float32)
        mov = (diff_rgb >= 20.0).astype(np.float32) * allow_f
        y0 = score_yellow_fuel(f0_rs, air_cfg)
        y1 = score_yellow_fuel(f1_rs, air_cfg)

        # Exclusive moving yellow: ball present in f0 & gone in f1, and vice versa
        ya = np.clip(y0 * (1.0 - y1) * mov * 1.4, 0.0, 1.0)
        yb = np.clip(y1 * (1.0 - y0) * mov * 1.4, 0.0, 1.0)
        g0 = cv2.cvtColor(f0_rs, cv2.COLOR_BGR2GRAY).astype(np.float32)
        g1 = cv2.cvtColor(f1_rs, cv2.COLOR_BGR2GRAY).astype(np.float32)
        gdiff = np.clip(np.abs(g1 - g0) / 75.0, 0.0, 1.0) * allow_f

        out[ti] = np.clip(ya * 255.0, 0, 255).astype(np.uint8)
        out[CLIP_T + ti] = np.clip(yb * 255.0, 0, 255).astype(np.uint8)
        out[2 * CLIP_T + ti] = np.clip(gdiff * 255.0, 0, 255).astype(np.uint8)

        if ti == CLIP_T // 2:
            static_y_mid = np.clip(np.minimum(y0, y1) * allow_f, 0.0, 1.0)
            r_self = _box_to_mask_rect(robot_boxes[fi], cx1, cy1, cx2, cy2, flip, size)
            if r_self is not None:
                self_mask[r_self[1]:r_self[3], r_self[0]:r_self[2]] = 255
            if other_boxes_per_frame is not None:
                for ob in other_boxes_per_frame[fi] or ():
                    r_o = _box_to_mask_rect(ob, cx1, cy1, cx2, cy2, flip, size)
                    if r_o is not None:
                        other_mask[r_o[1]:r_o[3], r_o[0]:r_o[2]] = 255

    out[3 * CLIP_T] = self_mask
    out[3 * CLIP_T + 1] = other_mask
    out[3 * CLIP_T + 2] = np.clip(static_y_mid * 255.0, 0, 255).astype(np.uint8)
    return out


def make_launch_net(in_ch: int = CLIP_CHANNELS, scalar_dim: int = SCALAR_DIM, base: int = 32):
    """Build compact residual CNN + scalar fusion (~1.2M params, <1 ms/clip on GPU)."""
    import torch
    import torch.nn as nn

    class ResBlock(nn.Module):
        def __init__(self, c_in: int, c_out: int, stride: int = 1):
            super().__init__()
            self.conv1 = nn.Conv2d(c_in, c_out, 3, stride=stride, padding=1, bias=False)
            self.bn1 = nn.BatchNorm2d(c_out)
            self.conv2 = nn.Conv2d(c_out, c_out, 3, stride=1, padding=1, bias=False)
            self.bn2 = nn.BatchNorm2d(c_out)
            self.act = nn.SiLU(inplace=True)
            self.short = (
                nn.Sequential(nn.Conv2d(c_in, c_out, 1, stride=stride, bias=False), nn.BatchNorm2d(c_out))
                if (stride != 1 or c_in != c_out) else nn.Identity()
            )

        def forward(self, x):
            h = self.act(self.bn1(self.conv1(x)))
            h = self.bn2(self.conv2(h))
            return self.act(h + self.short(x))

    class LaunchNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.stem = nn.Sequential(
                nn.Conv2d(in_ch, base, 3, stride=2, padding=1, bias=False),  # 96 -> 48
                nn.BatchNorm2d(base),
                nn.SiLU(inplace=True),
            )
            self.stage1 = nn.Sequential(ResBlock(base, base), ResBlock(base, base))                  # 48
            self.stage2 = nn.Sequential(ResBlock(base, base * 2, stride=2), ResBlock(base * 2, base * 2))  # 24
            self.stage3 = nn.Sequential(ResBlock(base * 2, base * 4, stride=2), ResBlock(base * 4, base * 4))  # 12
            self.stage4 = nn.Sequential(ResBlock(base * 4, base * 6, stride=2), ResBlock(base * 6, base * 6))  # 6
            feat_dim = base * 6 * 2  # avg + max pooling
            self.scalar_mlp = nn.Sequential(
                nn.Linear(scalar_dim, 32),
                nn.LayerNorm(32),
                nn.SiLU(inplace=True),
            )
            self.head = nn.Sequential(
                nn.Dropout(0.30),
                nn.Linear(feat_dim + 32, 96),
                nn.SiLU(inplace=True),
                nn.Dropout(0.20),
                nn.Linear(96, 1),
            )

        def forward(self, img: torch.Tensor, scalars: torch.Tensor) -> torch.Tensor:
            x = self.stem(img)
            x = self.stage1(x)
            x = self.stage2(x)
            x = self.stage3(x)
            x = self.stage4(x)
            f_avg = x.mean(dim=(2, 3))
            f_max = x.amax(dim=(2, 3))
            s = self.scalar_mlp(scalars)
            return self.head(torch.cat([f_avg, f_max, s], dim=1)).squeeze(-1)

    return LaunchNet()
