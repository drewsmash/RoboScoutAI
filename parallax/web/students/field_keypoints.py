"""Field Keypoint Detector (ConvNeXt-S + FPN + DSNT) for zero-click FRC auto-calibration.

Predicts the 2D image coordinates and visibility probabilities of the 55 canonical
3D 2026 REBUILT field keypoints (32 AprilTag centers + 7 carpet landmarks + 16 hub
corners) from a single camera view (temporal median or live match frame).

Architecture:
  - Backbone: timm ``convnext_small.fb_in22k_ft_in1k_384`` (features_only=True,
    pyramid strides 4, 8, 16, 32).
  - Decoder: lightweight top-down FPN fusing all 4 scales to stride-4 (H/4 x W/4),
    e.g. 128 x 256 heatmaps for a 512 x 1024 wide broadcast input.
  - Heads:
      1. Spatial heatmap logits (B, K, H/4, W/4) decoded via spatial softmax +
         Differentiable Spatial-to-Numerical Transform (DSNT) for sub-pixel (u, v).
      2. Visibility logits (B, K) pooled from both global context and heatmap-attended
         stride-4 features, predicting whether each landmark is visible in frame.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from web.field.keypoints_2026 import NUM_KEYPOINTS_2026

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
DEFAULT_INPUT_HW = (512, 1024)  # (H, W) — matches wide 1920x705 and 937x330 FRC panels


class ConvBNAct(nn.Module):
    def __init__(self, c_in: int, c_out: int, k: int = 3, p: int = 1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(c_in, c_out, k, padding=p, bias=False),
            nn.BatchNorm2d(c_out),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class FieldKeypointNet(nn.Module):
    """Multi-scale ConvNeXt-FPN heatmap + visibility keypoint detector."""

    def __init__(
        self,
        num_keypoints: int = NUM_KEYPOINTS_2026,
        backbone_name: str = "convnext_small.fb_in22k_ft_in1k_384",
        fpn_dim: int = 192,
        pretrained: bool = True,
        drop_path_rate: float = 0.15,
    ):
        super().__init__()
        import timm

        self.num_keypoints = int(num_keypoints)
        self.backbone_name = str(backbone_name)
        self.fpn_dim = int(fpn_dim)

        self.backbone = timm.create_model(
            backbone_name,
            pretrained=pretrained,
            features_only=True,
            out_indices=(0, 1, 2, 3),
            drop_path_rate=drop_path_rate,
        )
        chs = self.backbone.feature_info.channels()  # e.g. [96, 192, 384, 768]

        self.lat = nn.ModuleList([nn.Conv2d(c, fpn_dim, 1, bias=False) for c in chs])
        self.smooth = nn.ModuleList([ConvBNAct(fpn_dim, fpn_dim, 3, 1) for _ in chs])

        # Multi-scale fuse head (concat all 4 pyramid levels upsampled to stride 4)
        self.fuse = nn.Sequential(
            ConvBNAct(fpn_dim * 4, fpn_dim * 2, 3, 1),
            ConvBNAct(fpn_dim * 2, fpn_dim, 3, 1),
        )
        self.hm_head = nn.Conv2d(fpn_dim, self.num_keypoints, 1)

        # Visibility head: combines heatmap-attended local features + global pooled context
        self.vis_global = nn.Linear(fpn_dim, fpn_dim)
        self.vis_local = nn.Linear(fpn_dim, fpn_dim)
        self.vis_cls = nn.Sequential(
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(fpn_dim, 1),
        )
        # Learnable spatial softmax temperature (starts crisp)
        self.log_temp = nn.Parameter(torch.zeros(1))

    @staticmethod
    def dsnt_coords(hm_logits: torch.Tensor, temp: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute spatial softmax probabilities and normalized [0, 1] (x, y) coords."""
        b, k, h, w = hm_logits.shape
        scale = torch.exp(temp.clamp(-2.0, 2.0))
        probs = F.softmax((hm_logits * scale).flatten(2), dim=-1).view(b, k, h, w)
        xs = (torch.arange(w, device=hm_logits.device, dtype=hm_logits.dtype) + 0.5) / w
        ys = (torch.arange(h, device=hm_logits.device, dtype=hm_logits.dtype) + 0.5) / h
        pred_x = (probs.sum(dim=2) * xs.view(1, 1, w)).sum(dim=-1)
        pred_y = (probs.sum(dim=3) * ys.view(1, 1, h)).sum(dim=-1)
        return torch.stack([pred_x, pred_y], dim=-1), probs

    def forward(self, x: torch.Tensor) -> dict:
        feats = self.backbone(x)  # 4 feature maps at strides 4, 8, 16, 32
        p = [lat(f) for lat, f in zip(self.lat, feats)]
        for i in range(len(p) - 2, -1, -1):
            p[i] = p[i] + F.interpolate(p[i + 1], size=p[i].shape[-2:], mode="bilinear", align_corners=False)
        p = [sm(pi) for sm, pi in zip(self.smooth, p)]

        h4, w4 = p[0].shape[-2:]
        up = [p[0]] + [F.interpolate(pi, size=(h4, w4), mode="bilinear", align_corners=False) for pi in p[1:]]
        fused = self.fuse(torch.cat(up, dim=1))          # (B, D, H/4, W/4)
        hm_logits = self.hm_head(fused)                  # (B, K, H/4, W/4)
        coords_norm, probs = self.dsnt_coords(hm_logits, self.log_temp)

        # Heatmap-attended per-keypoint features: (B, K, D)
        b, d, _, _ = fused.shape
        k = self.num_keypoints
        local_f = torch.bmm(probs.view(b, k, h4 * w4), fused.view(b, d, h4 * w4).transpose(1, 2))
        glob_f = fused.mean(dim=(2, 3)).unsqueeze(1)     # (B, 1, D)
        vis_logits = self.vis_cls(self.vis_local(local_f) + self.vis_global(glob_f)).squeeze(-1)  # (B, K)

        # Peak concentration score (useful confidence proxy alongside vis_prob)
        peak_prob = probs.flatten(2).max(dim=-1).values
        return {
            "coords_norm": coords_norm,   # (B, K, 2) in [0, 1] x [0, 1]
            "vis_logits": vis_logits,     # (B, K)
            "hm_logits": hm_logits,       # (B, K, H/4, W/4)
            "probs": probs,               # (B, K, H/4, W/4)
            "peak_prob": peak_prob,       # (B, K)
        }


def letterbox_image(
    bgr: np.ndarray,
    target_hw: Tuple[int, int] = DEFAULT_INPUT_HW,
    pad_val: int = 114,
) -> Tuple[np.ndarray, float, Tuple[int, int]]:
    """Aspect-preserving resize + center-pad to target_hw (H, W).

    Returns (padded_rgb, scale, (pad_x, pad_y)).
    To map normalized coords (xn, yn) back to original image pixels:
        u = (xn * target_w - pad_x) / scale
        v = (yn * target_h - pad_y) / scale
    """
    th, tw = int(target_hw[0]), int(target_hw[1])
    oh, ow = bgr.shape[:2]
    scale = min(tw / max(ow, 1), th / max(oh, 1))
    nw, nh = max(1, int(round(ow * scale))), max(1, int(round(oh * scale)))
    resized = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
    canvas = np.full((th, tw, 3), pad_val, dtype=np.uint8)
    px = (tw - nw) // 2
    py = (th - nh) // 2
    canvas[py:py + nh, px:px + nw] = rgb
    return canvas, float(scale), (int(px), int(py))


@dataclass
class KeypointPrediction:
    uv: np.ndarray            # (K, 2) pixel coordinates in original image frame
    vis_prob: np.ndarray      # (K,) sigmoid visibility probability in [0, 1]
    peak_prob: np.ndarray     # (K,) heatmap spatial peak concentration


class FieldKeypointDetector:
    """Production inference wrapper for FieldKeypointNet."""

    def __init__(
        self,
        ckpt_path: str | Path,
        device: Optional[str] = None,
        half: bool = True,
    ):
        self.ckpt_path = Path(ckpt_path)
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.half = bool(half and self.device.type == "cuda")

        ckpt = torch.load(self.ckpt_path, map_location="cpu", weights_only=False)
        cfg = ckpt.get("config", {})
        self.input_hw = tuple(cfg.get("input_hw", DEFAULT_INPUT_HW))
        self.num_keypoints = int(cfg.get("num_keypoints", NUM_KEYPOINTS_2026))
        self.model = FieldKeypointNet(
            num_keypoints=self.num_keypoints,
            backbone_name=cfg.get("backbone", "convnext_small.fb_in22k_ft_in1k_384"),
            fpn_dim=int(cfg.get("fpn_dim", 192)),
            pretrained=False,
            drop_path_rate=0.0,
        )
        state = ckpt.get("ema_state_dict") or ckpt.get("state_dict") or ckpt
        self.model.load_state_dict(state, strict=True)
        self.model.to(self.device).eval()

        self._mean = torch.tensor(IMAGENET_MEAN, device=self.device).view(1, 3, 1, 1)
        self._std = torch.tensor(IMAGENET_STD, device=self.device).view(1, 3, 1, 1)

    @torch.inference_mode()
    def predict(self, bgr: np.ndarray, *, tta_scale: bool = False) -> KeypointPrediction:
        th, tw = self.input_hw
        canvas, scale, (px, py) = letterbox_image(bgr, self.input_hw)
        x = torch.from_numpy(canvas).to(self.device, non_blocking=True).permute(2, 0, 1).float().div_(255.0).unsqueeze(0)
        x = (x - self._mean) / self._std

        with torch.amp.autocast("cuda", enabled=self.half, dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16):
            out = self.model(x)
        coords_norm = out["coords_norm"][0].float().cpu().numpy()
        vis_prob = torch.sigmoid(out["vis_logits"][0].float()).cpu().numpy()
        peak_prob = out["peak_prob"][0].float().cpu().numpy()

        # Map back to original image coordinates
        u = (coords_norm[:, 0] * tw - px) / scale
        v = (coords_norm[:, 1] * th - py) / scale
        uv = np.stack([u, v], axis=-1).astype(np.float64)
        return KeypointPrediction(uv=uv, vis_prob=vis_prob.astype(np.float64), peak_prob=peak_prob.astype(np.float64))
