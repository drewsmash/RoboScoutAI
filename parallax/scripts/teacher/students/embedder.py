#!/usr/bin/env python3
"""S4 same-robot embedder (teacher-distillation design §5 S4, results §13).

Fine-tunes DINOv3 ViT-S/16 (``timm/vit_small_patch16_dinov3.lvd1689m``, the production
re-ID backbone) with a supervised-contrastive loss so that crops of the same robot at one
event embed close together across matches, while co-occurring robots stay apart.

* Identity key = (event, team): robots change between events and completely between seasons.
* Labels: bumper tracklets with a Jev ``team`` decision (labels_jev.jsonl, propagated to every
  crop of the tracklet) and per-crop robot labels (labels_robot.jsonl, time-local bumper rule).
  ``off_alliance`` labels are dropped.
* Model: explicit CLS (``forward_features(x)[:, 0]`` -- timm's pooled output is an avg over
  patch tokens, a known regression here) -> MLP -> 128-d L2-normalised embedding. Only the
  last ``train_blocks`` transformer blocks + final norm + projection are trained.
* Input: the harvester crop (robot box padded 10%, ``predict.pad_crop``) letterboxed to 224
  (features.preprocess), the same input the frozen-feature cache uses.
* Sampler: batches are built match-first: pick a match, add its labelled identities (so
  same-match same-alliance robots -- guaranteed different -- are in-batch negatives), repeat
  until P identities; each identity gets K crops spread round-robin over its matches.

Splits: TEST_EVENTS never touched until ``eval --split test``; GT_EXCLUDE never used;
``VAL_EVENTS`` (two whole training events) are held out for model selection -- the standard
10% val matches of an event share its teams with the train matches, so they cannot measure
cross-match generalisation to unseen robots. Training uses split_of(mk) == "train" matches of
the remaining events.

Usage:
  .venv/bin/python -m scripts.teacher.students.embedder train --name s4_robot --detectors robot
  .venv/bin/python -m scripts.teacher.students.embedder eval --ckpt data/teacher/models/s4_robot.pt --split val
  .venv/bin/python -m scripts.teacher.students.embedder baseline --split val

Inference:
  from scripts.teacher.students.embedder import S4Embedder
  emb = S4Embedder()                       # data/teacher/models/s4_embedder.pt
  vecs = emb.embed_crops(crops_bgr)        # [N, 128] float32, L2-normalised
  vecs = emb.embed_boxes(frame_bgr, boxes) # cuts robot boxes like the harvester (10% pad)
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[3]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from scripts.teacher.events import GT_EXCLUDE, TEST_EVENTS, split_of  # noqa: E402
from scripts.teacher.students import features as F  # noqa: E402
# runtime inference pieces (moved to web/ so the pipeline never imports scripts.*)
from web.students.s4_embedder import (  # noqa: E402,F401
    HEADS, NATIVE_SIZE, POOLS, S4Embedder, S4RobotEmbedder, build_net, letterbox, load_net, model_tag,
)

MODELS = F.MAIN / "data/teacher/models"
DEFAULT_CKPT = MODELS / "s4_embedder.pt"
VAL_EVENTS = ("2026bcvi", "2024mimil")
EMB_DIM = 128
ROBOT_PAD = 0.10
MEAN_BGR = (104, 116, 124)  # ImageNet mean in BGR uint8 (matches letterbox padding)


# ----------------------------------------------------------------------------- data

def record_split(match_key: str, include_train_val: bool = True) -> str:
    """'test' | 'val' (VAL_EVENTS) | 'train' | 'excluded' (GT matches, or standard val matches
    when ``include_train_val=False``).

    S4 validates on two whole held-out events (``VAL_EVENTS``), so the standard 10% val matches
    of training events are safe to include in training (adds ~21 matches / ~13k crops and more
    cross-match / cross-alliance pairs per robot).
    """
    s = split_of(match_key)
    if s in ("test", "excluded"):
        return s
    if match_key.split("_", 1)[0] in VAL_EVENTS:
        return "val"
    return "train" if (s == "train" or include_train_val) else "excluded"


def team_alliance(roster: Optional[dict], team: str) -> Optional[str]:
    for col in ("red", "blue"):
        if roster and team in (roster.get(col) or []):
            return col
    return None


def load_match_records(mdir: Path) -> List[dict]:
    """Labelled crops of one harvested match (manifest order)."""
    jev = {}
    jp = mdir / "labels_jev.jsonl"
    if jp.exists():
        for line in jp.open():
            if line.strip():
                d = json.loads(line)
                if d.get("decision") == "team" and d.get("team") and not d.get("off_alliance"):
                    jev[d["tracklet_id"]] = str(d["team"])
    rob = {}
    rp = mdir / "labels_robot.jsonl"
    if rp.exists():
        for line in rp.open():
            if line.strip():
                d = json.loads(line)
                if d.get("team") and not d.get("off_alliance"):
                    rob[d["path"]] = str(d["team"])
    out = []
    for line in (mdir / "manifest.jsonl").open():
        if not line.strip():
            continue
        r = json.loads(line)
        team = jev.get(r["tracklet_id"]) if r["detector"] == "bumper" else rob.get(r["path"])
        if not team:
            continue
        out.append({
            "path": r["path"], "event": r["event"], "match_key": r["match_key"],
            "detector": r["detector"], "team": team, "t_sec": float(r["t_sec"]),
            "tracklet_id": r["tracklet_id"], "roster": r.get("roster"), "box": r.get("box"),
            "alliance": team_alliance(r.get("roster"), team),
        })
    return out


def load_records(split: str, root: Path = F.DEFAULT_ROOT,
                 detectors: Sequence[str] = ("robot", "bumper"),
                 include_train_val: bool = True) -> List[dict]:
    recs = []
    for ev in sorted(p.name for p in root.iterdir() if p.is_dir()):
        for mdir in sorted((root / ev).iterdir()):
            if not (mdir / "manifest.jsonl").exists() or not (mdir / "summary.json").exists():
                continue
            if record_split(mdir.name, include_train_val=include_train_val) != split:
                continue
            recs.extend(r for r in load_match_records(mdir) if r["detector"] in detectors)
    return recs


def ident(r: dict) -> Tuple[str, str]:
    return (r["event"], r["team"])


# ----------------------------------------------------------------------------- sampler

class IdentityBatchSampler:
    """Yields lists of record indices: ``p`` identities x ``k`` crops.

    Match-first & event-grouped: picks an event first (then fills from same-year events if
    needed), adding co-occurring matches so in-batch negatives share venue/lighting/season and
    same-match same-alliance robots land together as hard negatives. An identity's ``k`` crops
    are drawn without replacement where possible, spread round-robin over its matches, and
    preferring both red & blue alliance matches when available.
    """

    def __init__(self, recs: Sequence[dict], p: int = 48, k: int = 4, steps: int = 1000,
                 bumper_frac: float = 0.0, seed: int = 0, min_crops: int = 2,
                 min_matches: int = 1, event_grouped: bool = True):
        self.p, self.k, self.steps, self.bumper_frac = p, k, steps, bumper_frac
        self.event_grouped = bool(event_grouped)
        self.rng = random.Random(seed)
        by = defaultdict(lambda: defaultdict(lambda: {"robot": [], "bumper": []}))
        match_alliance: Dict[Tuple[Tuple[str, str], str], Optional[str]] = {}
        for i, r in enumerate(recs):
            idk = ident(r)
            by[idk][r["match_key"]][r["detector"]].append(i)
            if r.get("alliance"):
                match_alliance[(idk, r["match_key"])] = r["alliance"]
        self.ids = {
            idk: dict(ms) for idk, ms in by.items()
            if len(ms) >= min_matches
            and sum(len(v["robot"]) + len(v["bumper"]) for v in ms.values()) >= min_crops
        }
        self.match_alliance = match_alliance
        self.match_ids = defaultdict(list)
        self.event_matches = defaultdict(list)
        for idk, ms in self.ids.items():
            for m in ms:
                self.match_ids[m].append(idk)
        self.matches = sorted(self.match_ids)
        for m in self.matches:
            ev = m.split("_", 1)[0]
            self.event_matches[ev].append(m)
        self.events = sorted(self.event_matches)
        self.event_weights = [len(self.event_matches[ev]) for ev in self.events]
        if not self.matches:
            raise ValueError("no identities with enough crops")

    def __len__(self) -> int:
        return self.steps

    def _ordered_matches(self, idk) -> List[Tuple[str, dict]]:
        """Shuffle matches for ``idk``, alternating red/blue matches first when both exist so
        cross-alliance positives land in the same batch."""
        ms = list(self.ids[idk].items())
        self.rng.shuffle(ms)
        reds = [x for x in ms if self.match_alliance.get((idk, x[0])) == "red"]
        blues = [x for x in ms if self.match_alliance.get((idk, x[0])) == "blue"]
        if not reds or not blues:
            return ms
        other = [x for x in ms if self.match_alliance.get((idk, x[0])) not in ("red", "blue")]
        out = []
        if self.rng.random() < 0.5:
            reds, blues = blues, reds
        for i in range(max(len(reds), len(blues))):
            if i < len(reds):
                out.append(reds[i])
            if i < len(blues):
                out.append(blues[i])
        out.extend(other)
        return out

    def _crops(self, idk) -> List[int]:
        ms = self._ordered_matches(idk)
        n_b = sum(1 for _ in range(self.k) if self.rng.random() < self.bumper_frac)
        want = ["bumper"] * n_b + ["robot"] * (self.k - n_b)
        out: List[int] = []
        used: set[int] = set()
        for j, det in enumerate(want):
            # round-robin over matches, preferring unused indices (without replacement)
            picked = None
            for allow_dup in (False, True):
                for step in range(len(ms)):
                    _, v = ms[(j + step) % len(ms)]
                    pool = v[det] or v["robot" if det == "bumper" else "bumper"]
                    if not pool:
                        continue
                    cands = pool if allow_dup else [idx for idx in pool if idx not in used]
                    if cands:
                        picked = self.rng.choice(cands)
                        break
                if picked is not None:
                    break
            if picked is not None:
                used.add(picked)
                out.append(picked)
        return out

    def _add_match(self, m: str, chosen: List, seen: set) -> None:
        cand = [i for i in self.match_ids[m] if i not in seen]
        self.rng.shuffle(cand)
        for idk in cand[: self.p - len(chosen)]:
            seen.add(idk)
            chosen.append(idk)

    def batch(self) -> List[int]:
        chosen, seen = [], set()
        if self.event_grouped and self.events:
            start_ev = self.rng.choices(self.events, weights=self.event_weights, k=1)[0]
            start_yr = start_ev[:4]
            same_yr = [e for e in self.events if e != start_ev and e[:4] == start_yr]
            diff_yr = [e for e in self.events if e[:4] != start_yr]
            self.rng.shuffle(same_yr)
            self.rng.shuffle(diff_yr)
            for ev in [start_ev] + same_yr + diff_yr:
                ms = list(self.event_matches[ev])
                self.rng.shuffle(ms)
                for m in ms:
                    self._add_match(m, chosen, seen)
                    if len(chosen) >= self.p:
                        break
                if len(chosen) >= self.p:
                    break
        else:
            tries = 0
            while len(chosen) < self.p and tries < 50 * self.p:
                tries += 1
                self._add_match(self.rng.choice(self.matches), chosen, seen)
        out = []
        for idk in chosen:
            out.extend(self._crops(idk))
        return out

    def __iter__(self):
        for _ in range(self.steps):
            yield self.batch()


# ----------------------------------------------------------------------------- augmentation

def mask_bottom(img: np.ndarray, frac: float = 0.45, fill: Sequence[int] = MEAN_BGR) -> np.ndarray:
    """Erase the lower ``frac`` of a crop (bumper region) for body-only training or eval."""
    if frac <= 0.0 or img is None or img.size == 0:
        return img
    out = img.copy()
    h = out.shape[0]
    y_cut = max(1, int(round(h * (1.0 - frac))))
    out[y_cut:, :] = fill
    return out


def augment(img: np.ndarray, rng: np.random.Generator, *,
            bumper_erase_p: float = 0.0, erase_p: float = 0.0,
            bumper_swap_rb_p: float = 0.0, hflip_p: float = 0.5,
            rot_deg: float = 0.0) -> np.ndarray:
    """Train-time augmentation on a BGR crop (before letterbox).

    v2 additions (off when called with default kwargs for backward compatibility):
      * ``rot_deg``: mild viewpoint rotation (main <-> corner camera tilt)
      * ``bumper_swap_rb_p``: swap R<->B channels on the lower bumper band (simulates red<->blue
        alliance switches while preserving upper robot superstructure colours)
      * ``bumper_erase_p``: mask out the lower 35-48% bumper band so the embedder MUST learn
        superstructure/chassis identity instead of shortcutting on bumper digits
      * ``erase_p``: Re-ID Random Erasing (5-25% patch occlusion for traffic/field clutter)
    """
    h, w = img.shape[:2]
    if rot_deg > 0.0 and h >= 8 and w >= 8 and rng.random() < 0.35:
        ang = float(rng.uniform(-rot_deg, rot_deg))
        M = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), ang, 1.0)
        img = cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR,
                             borderMode=cv2.BORDER_CONSTANT, borderValue=MEAN_BGR)
    if h >= 8 and w >= 8:
        s = rng.uniform(0.65, 1.0)
        ar = math.exp(rng.uniform(math.log(0.8), math.log(1.25)))
        ch = int(round(min(h, h * math.sqrt(s / ar))))
        cw = int(round(min(w, w * math.sqrt(s * ar))))
        ch, cw = max(4, ch), max(4, cw)
        y0 = int(rng.integers(0, h - ch + 1))
        x0 = int(rng.integers(0, w - cw + 1))
        img = img[y0:y0 + ch, x0:x0 + cw]
    if hflip_p > 0.0 and rng.random() < hflip_p:
        img = img[:, ::-1]
    img = np.ascontiguousarray(img)
    hh, ww = img.shape[:2]
    if bumper_swap_rb_p > 0.0 and hh >= 8 and rng.random() < bumper_swap_rb_p:
        # Swap red <-> blue only in the lower bumper region so upper-body colours stay intact
        y_start = int(round(hh * float(rng.uniform(0.45, 0.58))))
        img = img.copy()
        img[y_start:, :, :] = img[y_start:, :, [2, 1, 0]]
    if bumper_erase_p > 0.0 and hh >= 8 and rng.random() < bumper_erase_p:
        frac = float(rng.uniform(0.35, 0.48))
        mode = int(rng.integers(0, 3))
        if mode == 0:
            fill = MEAN_BGR
        elif mode == 1:
            fill = tuple(int(v) for v in rng.integers(30, 225, size=3))
        else:
            img = img.copy()
            y_cut = max(1, int(round(hh * (1.0 - frac))))
            img[y_cut:, :] = rng.integers(0, 256, size=img[y_cut:, :].shape, dtype=np.uint8)
            fill = None
        if fill is not None:
            img = mask_bottom(img, frac=frac, fill=fill)
    if erase_p > 0.0 and hh >= 8 and ww >= 8 and rng.random() < erase_p:
        area = hh * ww
        for _ in range(5):
            target_area = float(rng.uniform(0.05, 0.25)) * area
            er_ar = math.exp(float(rng.uniform(math.log(0.4), math.log(2.5))))
            eh = int(round(math.sqrt(target_area / er_ar)))
            ew = int(round(math.sqrt(target_area * er_ar)))
            if 2 <= eh < hh and 2 <= ew < ww:
                ey = int(rng.integers(0, hh - eh + 1))
                ex = int(rng.integers(0, ww - ew + 1))
                img = img.copy()
                img[ey:ey + eh, ex:ex + ew] = (
                    MEAN_BGR if rng.random() < 0.5
                    else tuple(int(v) for v in rng.integers(20, 235, size=3))
                )
                break
    if rng.random() < 0.3:  # simulate far / small robots
        f = rng.uniform(0.35, 0.75)
        small = cv2.resize(img, (max(4, int(ww * f)), max(4, int(hh * f))), interpolation=cv2.INTER_AREA)
        img = cv2.resize(small, (ww, hh), interpolation=cv2.INTER_LINEAR)
    if rng.random() < 0.15:
        img = cv2.GaussianBlur(img, (0, 0), rng.uniform(0.5, 1.2))
    if rng.random() < 0.8:
        a = rng.uniform(0.75, 1.25)
        b = rng.uniform(-20, 20)
        img = np.clip(img.astype(np.float32) * a + b, 0, 255).astype(np.uint8)
    return np.ascontiguousarray(img)


class CropDataset:
    def __init__(self, recs: Sequence[dict], root: Path = F.DEFAULT_ROOT, train: bool = False,
                 seed: int = 0, inset: bool = False, size: int = F.DEFAULT_SIZE,
                 aug_cfg: Optional[dict] = None, mask_bottom_frac: float = 0.0):
        self.recs, self.root, self.train, self.seed = recs, root, train, seed
        self.inset = inset  # cut the production region (box inset 8%) out of the padded crop
        self.size = int(size)
        self.aug_cfg = dict(aug_cfg or {})
        self.mask_bottom_frac = float(mask_bottom_frac)
        self._rng = None

    def __len__(self) -> int:
        return len(self.recs)

    def __getitem__(self, i: int):
        img = cv2.imread(str(self.root / self.recs[i]["path"]))
        if img is None:
            img = np.zeros((32, 32, 3), np.uint8)
        elif self.inset and self.recs[i].get("box"):
            img = prod_crop(img, self.recs[i]["box"])
        if self.mask_bottom_frac > 0.0:
            img = mask_bottom(img, self.mask_bottom_frac)
        if self.train:
            if self._rng is None:
                import torch
                self._rng = np.random.default_rng(self.seed + int(torch.initial_seed() % 100000))
            img = augment(img, self._rng, **self.aug_cfg)
        return F.preprocess(img, "letterbox", self.size), i


# ----------------------------------------------------------------------------- model + loss

# build_net lives in web.students.s4_embedder (runtime inference); re-exported above.


def supcon_loss(z, labels, tau: float = 0.1):
    """Supervised contrastive loss (Khosla et al., L_out) on L2-normalised ``z`` [N, d]."""
    import torch
    n = z.shape[0]
    sim = (z @ z.T) / tau
    eye = torch.eye(n, dtype=torch.bool, device=z.device)
    sim = sim.masked_fill(eye, -1e9)
    logp = sim - torch.logsumexp(sim, dim=1, keepdim=True)
    pos = (labels[:, None] == labels[None, :]) & ~eye
    npos = pos.sum(1)
    keep = npos > 0
    if not keep.any():
        return z.sum() * 0.0
    loss = -(logp * pos).sum(1)[keep] / npos[keep]
    return loss.mean()


def koleo_loss(z, labels=None, eps: float = 1e-6):
    """KoLeo uniformity regularizer (Sablayrolles et al. / DINOv2) over distinct identities.

    Pushes each embedding away from its nearest DIFFERENT-identity neighbour on the unit
    hypersphere, preventing dimensional collapse without fighting same-identity attraction.
    """
    import torch
    n = z.shape[0]
    if n < 2:
        return z.sum() * 0.0
    # Pairwise Euclidean distance on unit sphere: sqrt(max(2 - 2*cos, eps^2))
    sim = (z @ z.T).clamp(-1.0, 1.0)
    dist = torch.sqrt((2.0 - 2.0 * sim).clamp(min=eps * eps))
    if labels is not None:
        mask = labels[:, None] == labels[None, :]
    else:
        mask = torch.eye(n, dtype=torch.bool, device=z.device)
    dist = dist.masked_fill(mask, float("inf"))
    min_d = dist.min(dim=1).values
    valid = torch.isfinite(min_d)
    if not valid.any():
        return z.sum() * 0.0
    return -torch.log(min_d[valid].clamp(min=eps)).mean()


def ms_loss(z, labels, alpha: float = 2.0, beta: float = 50.0, base: float = 0.5, eps: float = 0.1):
    """Multi-Similarity loss (Wang et al., CVPR 2019) with hard positive/negative mining."""
    import torch
    n = z.shape[0]
    sim = z @ z.T
    eye = torch.eye(n, dtype=torch.bool, device=z.device)
    pos_mask = (labels[:, None] == labels[None, :]) & ~eye
    neg_mask = (labels[:, None] != labels[None, :])
    losses = []
    for i in range(n):
        pos = sim[i][pos_mask[i]]
        neg = sim[i][neg_mask[i]]
        if pos.numel() == 0 or neg.numel() == 0:
            continue
        hard_neg = neg[neg + eps > pos.min()]
        hard_pos = pos[pos - eps < neg.max()]
        if hard_neg.numel() == 0 or hard_pos.numel() == 0:
            continue
        p_term = (1.0 / alpha) * torch.log1p(torch.exp(-alpha * (hard_pos - base)).sum())
        n_term = (1.0 / beta) * torch.log1p(torch.exp(beta * (hard_neg - base)).sum())
        losses.append(p_term + n_term)
    if not losses:
        return z.sum() * 0.0
    return torch.stack(losses).mean()


def build_subcenter_arcface(num_classes: int, dim: int, k_sub: int = 3, s: float = 30.0,
                            m: float = 0.35, label_smoothing: float = 0.05):
    """Sub-Center ArcFace head (Deng et al., ECCV 2020) — training-only, discarded at eval.

    ``k_sub`` sub-centers per (event, team) let each robot keep distinct prototypes for
    different viewpoints / red-vs-blue bumpers and tolerate residual label noise.
    """
    import torch
    import torch.nn as nn
    import torch.nn.functional as tF

    class SubCenterArcFace(nn.Module):
        def __init__(self):
            super().__init__()
            self.num_classes = int(num_classes)
            self.k_sub = int(k_sub)
            self.s = float(s)
            self.m = float(m)
            self.label_smoothing = float(label_smoothing)
            self.cos_m = math.cos(self.m)
            self.sin_m = math.sin(self.m)
            self.th = math.cos(math.pi - self.m)
            self.mm = math.sin(math.pi - self.m) * self.m
            self.weight = nn.Parameter(torch.empty(self.num_classes * self.k_sub, dim))
            nn.init.xavier_uniform_(self.weight)

        def forward(self, z, labels):
            w = tF.normalize(self.weight.float(), dim=1)
            cos_all = (z.float() @ w.T).view(-1, self.num_classes, self.k_sub)
            cos = cos_all.max(dim=2).values.clamp(-1.0 + 1e-6, 1.0 - 1e-6)
            sin = torch.sqrt((1.0 - cos * cos).clamp(min=1e-9))
            phi = cos * self.cos_m - sin * self.sin_m
            phi = torch.where(cos > self.th, phi, cos - self.mm)
            logits = cos.clone()
            idx = torch.arange(z.shape[0], device=z.device)
            logits[idx, labels] = phi[idx, labels]
            return tF.cross_entropy(logits * self.s, labels, label_smoothing=self.label_smoothing)

    return SubCenterArcFace()


# ----------------------------------------------------------------------------- ViT tuning helpers

def _is_no_decay(name: str, param) -> bool:
    if param.ndim <= 1:
        return True
    lname = name.lower()
    return lname.endswith(".bias") or "norm" in lname or "gamma" in lname or "pos_embed" in lname


def build_param_groups(net, lr_backbone: float, lr_head: float, weight_decay: float,
                       llrd: float = 0.75, extra_modules: Sequence = ()) -> List[dict]:
    """AdamW param groups with Layer-wise LR Decay (LLRD) across backbone blocks and
    zero weight decay on 1D / norm / bias / LayerScale parameters.

    Each group carries ``is_backbone: bool`` and ``base_lr: float`` so LP-FT head warmup
    and cosine schedules can scale backbone and head independently.
    """
    n_blocks = len(net.backbone.blocks)
    buckets: Dict[Tuple[float, float, bool], List] = defaultdict(list)

    def add(name: str, p, lr: float, is_bb: bool):
        if not p.requires_grad:
            return
        wd = 0.0 if _is_no_decay(name, p) else float(weight_decay)
        buckets[(float(lr), wd, is_bb)].append(p)

    for name, p in net.named_parameters():
        if not p.requires_grad:
            continue
        if name.startswith("backbone."):
            sub = name[len("backbone."):]
            if sub.startswith("blocks."):
                b_idx = int(sub.split(".")[1])
                depth_from_top = max(0, (n_blocks - 1) - b_idx)
                lr = lr_backbone * (llrd ** depth_from_top)
            elif sub.startswith("norm."):
                lr = lr_backbone
            else:
                lr = lr_backbone * (llrd ** n_blocks)
            add(name, p, lr, True)
        else:
            add(name, p, lr_head, False)

    for m_i, mod in enumerate(extra_modules):
        if mod is None:
            continue
        for name, p in mod.named_parameters():
            add(f"extra_{m_i}.{name}", p, lr_head, False)

    return [
        {"params": ps, "lr": lr, "base_lr": lr, "weight_decay": wd, "is_backbone": is_bb}
        for (lr, wd, is_bb), ps in buckets.items()
    ]


class ModelEMA:
    """Exponential moving average of model weights for stable ViT validation & saving."""

    def __init__(self, net, decay: float = 0.995):
        import copy
        self.decay = float(decay)
        self.ema = copy.deepcopy(net).eval()
        for p in self.ema.parameters():
            p.requires_grad_(False)
        self.updates = 0

    def update(self, net) -> None:
        import torch
        self.updates += 1
        # Warm up EMA decay on early steps so random init doesn't linger
        d = min(self.decay, (1.0 + self.updates) / (10.0 + self.updates))
        with torch.no_grad():
            msd = net.state_dict()
            for k, v in self.ema.state_dict().items():
                src = msd[k]
                if v.is_floating_point():
                    v.mul_(d).add_(src.detach().to(v.dtype), alpha=1.0 - d)
                else:
                    v.copy_(src)


def inject_lora(net, rank: int = 16, alpha: Optional[float] = None, train_blocks: int = 12) -> int:
    """Inject lightweight LoRA adapters onto ``attn.qkv``, ``attn.proj``, ``mlp.fc1``, ``mlp.fc2``
    of the last ``train_blocks`` backbone blocks (freezing base weights). Call ``merge_lora(net)``
    before saving so checkpoints stay 100% standard ``load_net`` compatible with zero runtime cost."""
    import torch
    import torch.nn as nn

    if rank <= 0:
        return 0
    scale = float(alpha if alpha is not None else 2 * rank) / float(rank)

    class _LoRALinear(nn.Module):
        def __init__(self, base: nn.Linear):
            super().__init__()
            self.base = base
            self.base.weight.requires_grad_(False)
            if self.base.bias is not None:
                self.base.bias.requires_grad_(False)
            self.lora_a = nn.Parameter(torch.empty(rank, base.in_features, device=base.weight.device))
            self.lora_b = nn.Parameter(torch.zeros(base.out_features, rank, device=base.weight.device))
            nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))
            self.scale = scale

        def forward(self, x):
            delta = (x @ self.lora_a.to(x.dtype).T) @ self.lora_b.to(x.dtype).T
            return self.base(x) + delta * self.scale

        def merge(self) -> nn.Linear:
            with torch.no_grad():
                self.base.weight.data += (self.lora_b @ self.lora_a).to(self.base.weight.dtype) * self.scale
            return self.base

    for p in net.backbone.parameters():
        p.requires_grad_(False)
    n = len(net.backbone.blocks)
    wrapped = 0
    for blk in net.backbone.blocks[max(0, n - train_blocks):]:
        for parent_name, attr in (("attn", "qkv"), ("attn", "proj"), ("mlp", "fc1"), ("mlp", "fc2")):
            parent = getattr(blk, parent_name, None)
            if parent is None:
                continue
            lin = getattr(parent, attr, None)
            if isinstance(lin, nn.Linear):
                setattr(parent, attr, _LoRALinear(lin))
                wrapped += 1
    for p in net.backbone.norm.parameters():
        p.requires_grad_(True)
    return wrapped


def merge_lora(net) -> int:
    """Fold any ``_LoRALinear`` adapters back into standard ``nn.Linear`` layers in place."""
    merged = 0
    for blk in net.backbone.blocks:
        for parent_name, attr in (("attn", "qkv"), ("attn", "proj"), ("mlp", "fc1"), ("mlp", "fc2")):
            parent = getattr(blk, parent_name, None)
            if parent is None:
                continue
            mod = getattr(parent, attr, None)
            if mod is not None and hasattr(mod, "merge"):
                setattr(parent, attr, mod.merge())
                merged += 1
    return merged


# ----------------------------------------------------------------------------- metrics

def auc_fast(score: np.ndarray, y: np.ndarray) -> float:
    """ROC AUC via average ranks (ties handled)."""
    from scipy.stats import rankdata
    y = np.asarray(y).astype(bool)
    npos, nneg = int(y.sum()), int((~y).sum())
    if not npos or not nneg:
        return float("nan")
    r = rankdata(score)
    return float((r[y].sum() - npos * (npos + 1) / 2) / (npos * nneg))


def _norm(E: np.ndarray) -> np.ndarray:
    E = np.asarray(E, np.float32)
    return E / np.maximum(np.linalg.norm(E, axis=1, keepdims=True), 1e-8)


def pair_aucs(E: np.ndarray, recs: Sequence[dict], max_pairs_per_event: int = 3_000_000,
              seed: int = 0) -> dict:
    """Within-match (all pairs, and same-alliance pairs) and cross-match same-event AUCs."""
    E = _norm(E)
    rng = np.random.default_rng(seed)
    codes = lambda key: np.unique([str(key(r)) for r in recs], return_inverse=True)[1]  # noqa: E731
    ev = codes(lambda r: r["event"])
    mk = codes(lambda r: r["match_key"])
    tm = codes(lambda r: (r["event"], r["team"]))
    al = codes(lambda r: (r["match_key"], r.get("alliance") or ""))
    tk = codes(lambda r: (r["match_key"], r["detector"], r["tracklet_id"]))
    w_s, w_y, wa_s, wa_y, wx_s, wx_y, x_s, x_y = [], [], [], [], [], [], [], []
    for e in np.unique(ev):
        idx = np.where(ev == e)[0]
        S = E[idx] @ E[idx].T
        iu, ju = np.triu_indices(len(idx), 1)
        same_m = mk[idx][iu] == mk[idx][ju]
        same_t = tm[idx][iu] == tm[idx][ju]
        same_a = al[idx][iu] == al[idx][ju]  # alliance code includes the match
        s = S[iu, ju]
        w_s.append(s[same_m]); w_y.append(same_t[same_m])
        sel = same_m & same_a
        wa_s.append(s[sel]); wa_y.append(same_t[sel])
        sel = same_m & (tk[idx][iu] != tk[idx][ju])  # relink-like: different tracklets
        wx_s.append(s[sel]); wx_y.append(same_t[sel])
        xm = np.where(~same_m)[0]
        if len(xm) > max_pairs_per_event:
            xm = rng.choice(xm, max_pairs_per_event, replace=False)
        x_s.append(s[xm]); x_y.append(same_t[xm])
    cat = lambda a: np.concatenate(a) if a else np.zeros(0)  # noqa: E731
    out = {
        "within_match_auc": auc_fast(cat(w_s), cat(w_y)),
        "within_match_same_alliance_auc": auc_fast(cat(wa_s), cat(wa_y)),
        "within_match_cross_tracklet_auc": auc_fast(cat(wx_s), cat(wx_y)),
        "cross_match_auc": auc_fast(cat(x_s), cat(x_y)),
        "n_within_pairs": int(sum(len(a) for a in w_s)),
        "n_cross_pairs": int(sum(len(a) for a in x_s)),
        "n_cross_pos": int(sum(a.sum() for a in x_y)),
    }
    return out


def lineup_top1(E: np.ndarray, recs: Sequence[dict]) -> dict:
    """For every crop: nearest roster identity, gallery = mean embedding of that team's crops
    in OTHER matches of the same event. 6-way (whole roster) and 3-way (alliance known),
    per crop and per tracklet (mean embedding over the tracklet's crops)."""
    E = _norm(E)
    by_ev_team_match = defaultdict(lambda: defaultdict(list))
    for i, r in enumerate(recs):
        by_ev_team_match[(r["event"], r["team"])][r["match_key"]].append(i)
    # per (event, team): sum + count per match, so "all but this match" is a subtraction
    sums = {}
    for key, ms in by_ev_team_match.items():
        sums[key] = {m: (E[ix].sum(0), len(ix)) for m, ix in ms.items()}

    def gallery(event, team, excl_match):
        d = sums.get((event, team))
        if not d:
            return None
        tot = sum(v[0] for m, v in d.items() if m != excl_match) if any(m != excl_match for m in d) else None
        if tot is None:
            return None
        n = np.linalg.norm(tot)
        return tot / n if n > 0 else None

    res = {"crop6": [0, 0], "crop3": [0, 0], "trk6": [0, 0], "trk3": [0, 0]}
    ncand = []
    trk = defaultdict(list)
    for i, r in enumerate(recs):
        trk[(r["match_key"], r["detector"], r["tracklet_id"], r["team"])].append(i)
    gcache = {}

    def cands(r, alliance_only):
        roster = r.get("roster") or {}
        cols = [r["alliance"]] if alliance_only and r.get("alliance") else ["red", "blue"]
        teams = [t for c in cols for t in (roster.get(c) or [])]
        out = []
        for t in teams:
            k = (r["event"], t, r["match_key"])
            if k not in gcache:
                gcache[k] = gallery(r["event"], t, r["match_key"])
            if gcache[k] is not None:
                out.append((t, gcache[k]))
        return out

    def score(v, r, alliance_only, key):
        c = cands(r, alliance_only)
        if r["team"] not in [t for t, _ in c]:
            return
        if not alliance_only:
            ncand.append(len(c))
        sims = [float(v @ g) for _, g in c]
        res[key][1] += 1
        res[key][0] += int(c[int(np.argmax(sims))][0] == r["team"])

    for i, r in enumerate(recs):
        score(E[i], r, False, "crop6")
        score(E[i], r, True, "crop3")
    for (_, _, _, _), ix in trk.items():
        v = E[ix].mean(0)
        v = v / max(np.linalg.norm(v), 1e-8)
        r = recs[ix[0]]
        score(v, r, False, "trk6")
        score(v, r, True, "trk3")
    out = {f"lineup_{k}_top1": (a / n if n else float("nan")) for k, (a, n) in res.items()}
    out.update({f"lineup_{k}_n": n for k, (_, n) in res.items()})
    out["lineup_mean_candidates6"] = float(np.mean(ncand)) if ncand else float("nan")
    return out


def color_flip_aucs(E: np.ndarray, recs: Sequence[dict], max_pairs_per_event: int = 500_000,
                    seed: int = 0) -> dict:
    """Cross-match AUCs split by bumper-colour agreement, plus the HARD alliance-flip test:
    positives = same robot on OPPOSITE alliance (red vs blue match);
    negatives = different robots on the SAME alliance colour."""
    E = _norm(E)
    rng = np.random.default_rng(seed)
    codes = lambda key: np.unique([str(key(r)) for r in recs], return_inverse=True)[1]  # noqa: E731
    ev = codes(lambda r: r["event"])
    mk = codes(lambda r: r["match_key"])
    tm = codes(lambda r: (r["event"], r["team"]))
    al_str = np.array([r.get("alliance") or "" for r in recs])
    xs_same, xy_same, xs_diff, xy_diff, xs_hard, xy_hard = [], [], [], [], [], []
    for e in np.unique(ev):
        idx = np.where(ev == e)[0]
        S = E[idx] @ E[idx].T
        iu, ju = np.triu_indices(len(idx), 1)
        xm = mk[idx][iu] != mk[idx][ju]
        same_t = tm[idx][iu] == tm[idx][ju]
        ai, aj = al_str[idx][iu], al_str[idx][ju]
        known = (ai != "") & (aj != "")
        same_col = known & (ai == aj)
        diff_col = known & (ai != aj)
        s = S[iu, ju]
        for mask, xs, xy in ((xm & same_col, xs_same, xy_same), (xm & diff_col, xs_diff, xy_diff)):
            w = np.where(mask)[0]
            if len(w) > max_pairs_per_event:
                w = rng.choice(w, max_pairs_per_event, replace=False)
            if len(w):
                xs.append(s[w]); xy.append(same_t[w])
        pos_s = s[xm & same_t & diff_col]
        neg_s = s[xm & (~same_t) & same_col]
        if len(neg_s) > max_pairs_per_event:
            neg_s = rng.choice(neg_s, max_pairs_per_event, replace=False)
        if len(pos_s) and len(neg_s):
            xs_hard.append(np.concatenate([pos_s, neg_s]))
            xy_hard.append(np.concatenate([np.ones(len(pos_s), bool), np.zeros(len(neg_s), bool)]))
    cat = lambda a: np.concatenate(a) if a else np.zeros(0)  # noqa: E731
    return {
        "xmatch_same_color_auc": auc_fast(cat(xs_same), cat(xy_same)),
        "xmatch_diff_color_auc": auc_fast(cat(xs_diff), cat(xy_diff)),
        "xmatch_color_flip_hard_auc": auc_fast(cat(xs_hard), cat(xy_hard)),
    }


def effective_rank(E: np.ndarray) -> dict:
    """Effective rank (exp entropy of explained variance) & top-10 variance share to catch
    dimensional collapse on the hypersphere."""
    E = _norm(E)
    if len(E) < 2:
        return {"eff_rank": float("nan"), "top10_var": float("nan")}
    Ec = E - E.mean(0, keepdims=True)
    _, s, _ = np.linalg.svd(Ec, full_matrices=False)
    p = s ** 2
    tot = float(p.sum())
    if tot <= 0:
        return {"eff_rank": 0.0, "top10_var": 1.0}
    p = p / tot
    er = float(np.exp(-np.sum(p * np.log(np.maximum(p, 1e-12)))))
    return {"eff_rank": er, "top10_var": float(p[:10].sum())}


def evaluate(E: np.ndarray, recs: Sequence[dict], per_event: bool = True,
             max_pairs_per_event: int = 3_000_000) -> dict:
    cf_max = min(max_pairs_per_event, 500_000)
    out = {"all": {**pair_aucs(E, recs, max_pairs_per_event=max_pairs_per_event),
                   **color_flip_aucs(E, recs, max_pairs_per_event=cf_max),
                   **lineup_top1(E, recs), **effective_rank(E), "n_crops": len(recs)}}
    if per_event:
        evs = sorted({r["event"] for r in recs})
        for e in evs:
            ix = [i for i, r in enumerate(recs) if r["event"] == e]
            sub = [recs[i] for i in ix]
            out[e] = {**pair_aucs(E[ix], sub, max_pairs_per_event=max_pairs_per_event),
                      **color_flip_aucs(E[ix], sub, max_pairs_per_event=cf_max),
                      **lineup_top1(E[ix], sub), **effective_rank(E[ix]), "n_crops": len(sub)}
    return out


# ----------------------------------------------------------------------------- embedding

@dataclass
class TrainCfg:
    name: str = "s4_embedder_v2"
    detectors: Tuple[str, ...] = ("robot",)
    bumper_frac: float = 0.0
    include_train_val: bool = True
    event_grouped: bool = True
    min_matches: int = 1
    p: int = 48
    k: int = 4
    steps: int = 1500
    size: int = NATIVE_SIZE
    pool: str = "cls_parts"
    head: str = "bnneck"
    hidden: int = 512
    train_blocks: int = 12
    lora_rank: int = 0
    drop_path: float = 0.1
    head_dropout: float = 0.1
    lr_backbone: float = 3e-5
    lr_head: float = 1e-3
    llrd: float = 0.75
    weight_decay: float = 0.05
    head_warmup: int = 100
    warmup: int = 100
    ema_decay: float = 0.995
    tau: float = 0.07
    w_supcon: float = 1.0
    w_arcface: float = 0.5
    arcface_k: int = 3
    arcface_s: float = 30.0
    arcface_m: float = 0.35
    w_ms: float = 0.0
    w_koleo: float = 0.05
    bumper_erase_p: float = 0.35
    erase_p: float = 0.30
    bumper_swap_rb_p: float = 0.25
    hflip_p: float = 0.5
    rot_deg: float = 8.0
    select_metric: str = "balanced"
    eval_every: int = 100
    workers: int = 6
    seed: int = 0
    dim: int = EMB_DIM
    inset: bool = False
    extra: dict = field(default_factory=dict)


def embed_records(net, recs: Sequence[dict], root: Path = F.DEFAULT_ROOT, batch: int = 128,
                  workers: int = 6, device: str = "cuda", which: str = "proj",
                  inset: bool = False, size: int = F.DEFAULT_SIZE,
                  mask_bottom_frac: float = 0.0) -> np.ndarray:
    import torch
    ds = CropDataset(recs, root, inset=inset, size=size, mask_bottom_frac=mask_bottom_frac)
    dl = torch.utils.data.DataLoader(ds, batch_size=batch, num_workers=workers, shuffle=False)
    out = []
    net.eval()
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.startswith("cuda")):
        for x, _ in dl:
            x = x.to(device, non_blocking=True)
            if which == "proj":
                v = net(x)
            elif which == "pooled" and hasattr(net, "pooled"):
                v = torch.nn.functional.normalize(net.pooled(x).float(), dim=1)
            else:
                v = net.cls(x)
            out.append(v.float().cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, EMB_DIM), np.float32)


def frozen_cache_feats(recs: Sequence[dict]) -> np.ndarray:
    """Frozen DINOv3-S CLS (letterbox 224) from the features cache, aligned with ``recs``."""
    events = sorted({r["event"] for r in recs})
    pmap, X = F.load_cache(F.DEFAULT_OUT, events)
    missing = [r["path"] for r in recs if r["path"] not in pmap]
    if missing:
        raise KeyError(f"{len(missing)} crops not in the feature cache, e.g. {missing[0]}")
    return X[[pmap[r["path"]] for r in recs]]


def prod_crop(img: np.ndarray, box: Sequence[float], pad: float = ROBOT_PAD) -> np.ndarray:
    """From a harvester crop (box padded by ``pad``) cut the production embedder's input
    region: the box inset by web.embedder.BOX_INSET per side."""
    from web.embedder import BOX_INSET
    bw, bh = box[2] - box[0], box[3] - box[1]
    ox = int(max(0, np.floor(box[0] - pad * bw)))
    oy = int(max(0, np.floor(box[1] - pad * bh)))
    x0, y0 = int(box[0] + BOX_INSET * bw) - ox, int(box[1] + BOX_INSET * bh) - oy
    x1, y1 = int(box[2] - BOX_INSET * bw) - ox, int(box[3] - BOX_INSET * bh) - oy
    h, w = img.shape[:2]
    x0, y0, x1, y1 = max(0, x0), max(0, y0), min(w, x1), min(h, y1)
    return img[y0:y1, x0:x1] if x1 - x0 >= 4 and y1 - y0 >= 4 else img


def frozen_prod_feats(recs: Sequence[dict], batch: int = 128) -> np.ndarray:
    """Frozen DINOv3-S CLS with the production transform (web/embedder.py: inset box, timm
    eval transform = shorter side 256 bicubic + centre crop 256)."""
    import timm
    import torch
    from PIL import Image
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    m = timm.create_model(F.MODEL_NAME, pretrained=True, num_classes=0).to(dev).eval()
    tf = timm.data.create_transform(**timm.data.resolve_model_data_config(m), is_training=False)
    out = []
    for i in range(0, len(recs), batch):
        xs = []
        for r in recs[i:i + batch]:
            img = cv2.imread(str(F.DEFAULT_ROOT / r["path"]))
            xs.append(tf(Image.fromarray(cv2.cvtColor(prod_crop(img, r["box"]), cv2.COLOR_BGR2RGB))))
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16, enabled=dev == "cuda"):
            out.append(m.forward_features(torch.stack(xs).to(dev))[:, 0].float().cpu().numpy())
    return np.concatenate(out)


def _save_ckpt(net, cfg: TrainCfg, path: Path, extra: dict) -> None:
    import copy
    import torch
    # Fold LoRA adapters into a temporary copy before saving so training can continue cleanly
    # and the saved checkpoint loads via standard load_net with zero runtime overhead.
    save_net = net
    if cfg.lora_rank > 0:
        save_net = copy.deepcopy(net)
        merge_lora(save_net)
    sd = {k: (v.half() if v.is_floating_point() else v) for k, v in save_net.state_dict().items()}
    torch.save({
        "state_dict": sd, "cfg": asdict(cfg), "model": F.MODEL_NAME, "dim": cfg.dim,
        "input": {"pad": ROBOT_PAD, "inset": cfg.inset, "mode": "letterbox", "size": cfg.size,
                  "pool": cfg.pool, "head": cfg.head, "cls": "forward_features[:,0]"},
        **extra,
    }, path)


# load_net / S4Embedder live in web.students.s4_embedder (runtime inference); re-exported above.


# ----------------------------------------------------------------------------- commands

def _summ(name: str, m: dict) -> str:
    a = m["all"]
    s = (f"{name:28s} within {a['within_match_auc']:.4f} (x-trk {a['within_match_cross_tracklet_auc']:.4f}"
         f" same-all {a['within_match_same_alliance_auc']:.4f})"
         f"  cross {a['cross_match_auc']:.4f}  lineup6 crop {a['lineup_crop6_top1']:.3f} trk {a['lineup_trk6_top1']:.3f}"
         f"  lineup3 crop {a['lineup_crop3_top1']:.3f} trk {a['lineup_trk3_top1']:.3f}")
    extras = []
    if "xmatch_color_flip_hard_auc" in a and not math.isnan(a["xmatch_color_flip_hard_auc"]):
        extras.append(f"flip {a['xmatch_color_flip_hard_auc']:.4f}")
    if "nobump_cross_auc" in a and not math.isnan(a["nobump_cross_auc"]):
        extras.append(f"nobump {a['nobump_cross_auc']:.4f}/{a.get('nobump_lineup6_top1', float('nan')):.3f}")
    if "eff_rank" in a and not math.isnan(a["eff_rank"]):
        extras.append(f"rank {a['eff_rank']:.1f}")
    return f"{s}  | {' '.join(extras)}" if extras else s


def _selection_score(m: dict, metric: str) -> float:
    if metric == "cross":
        return float(m["cross_match_auc"])
    if metric == "nobump":
        return float(m.get("nobump_cross_auc", m["cross_match_auc"]))
    # balanced: rewards full-crop cross-match AND occluded-bumper body matching AND alliance-flip invariance
    cross = float(m["cross_match_auc"])
    nb = float(m.get("nobump_cross_auc", cross))
    flip = float(m.get("xmatch_color_flip_hard_auc", cross))
    if math.isnan(nb):
        nb = cross
    if math.isnan(flip):
        flip = cross
    return 0.50 * cross + 0.30 * nb + 0.20 * flip


def _eval_with_nobump(net, recs: Sequence[dict], workers: int = 6, inset: bool = False,
                      size: int = F.DEFAULT_SIZE, which: str = "proj", per_event: bool = False,
                      max_pairs_per_event: int = 3_000_000) -> dict:
    E = embed_records(net, recs, workers=workers, inset=inset, size=size, which=which)
    res = evaluate(E, recs, per_event=per_event, max_pairs_per_event=max_pairs_per_event)
    E_nb = embed_records(net, recs, workers=workers, inset=inset, size=size, which=which,
                         mask_bottom_frac=0.45)
    m_nb = evaluate(E_nb, recs, per_event=False, max_pairs_per_event=max_pairs_per_event)["all"]
    res["all"]["nobump_within_auc"] = m_nb["within_match_auc"]
    res["all"]["nobump_same_alliance_auc"] = m_nb["within_match_same_alliance_auc"]
    res["all"]["nobump_cross_auc"] = m_nb["cross_match_auc"]
    res["all"]["nobump_lineup6_top1"] = m_nb["lineup_crop6_top1"]
    res["all"]["nobump_flip_hard_auc"] = m_nb["xmatch_color_flip_hard_auc"]
    res["all"]["orig_vs_nobump_cos"] = float((_norm(E) * _norm(E_nb)).sum(1).mean()) if len(E) else float("nan")
    return res


def cmd_train(a) -> None:
    import torch
    cfg = TrainCfg(
        name=a.name, detectors=tuple(a.detectors.split(",")), bumper_frac=a.bumper_frac,
        include_train_val=a.include_train_val, event_grouped=a.event_grouped, min_matches=a.min_matches,
        p=a.p, k=a.k, steps=a.steps, size=a.size, pool=a.pool, head=a.head, hidden=a.hidden,
        train_blocks=a.train_blocks, lora_rank=a.lora_rank, drop_path=a.drop_path,
        head_dropout=a.head_dropout, lr_backbone=a.lr_backbone, lr_head=a.lr_head, llrd=a.llrd,
        weight_decay=a.weight_decay, head_warmup=a.head_warmup, warmup=a.warmup,
        ema_decay=a.ema_decay, tau=a.tau, w_supcon=a.w_supcon, w_arcface=a.w_arcface,
        arcface_k=a.arcface_k, arcface_s=a.arcface_s, arcface_m=a.arcface_m,
        w_ms=a.w_ms, w_koleo=a.w_koleo, bumper_erase_p=a.bumper_erase_p, erase_p=a.erase_p,
        bumper_swap_rb_p=a.bumper_swap_rb_p, hflip_p=a.hflip_p, rot_deg=a.rot_deg,
        select_metric=a.select_metric, eval_every=a.eval_every, workers=a.workers,
        seed=a.seed, dim=a.dim, inset=a.inset,
    )
    torch.manual_seed(cfg.seed)
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tr = load_records("train", detectors=cfg.detectors, include_train_val=cfg.include_train_val)
    va = [r for r in load_records("val", detectors=("robot",))]
    tr_ids = sorted({ident(r) for r in tr})
    print(f"train crops {len(tr)} ({sum(r['detector'] == 'robot' for r in tr)} robot), "
          f"identities {len(tr_ids)}; val robot crops {len(va)}; size={cfg.size} "
          f"pool={cfg.pool} head={cfg.head} blocks={cfg.train_blocks} lora={cfg.lora_rank}",
          flush=True)
    sampler = IdentityBatchSampler(
        tr, p=cfg.p, k=cfg.k, steps=cfg.steps, bumper_frac=cfg.bumper_frac,
        seed=cfg.seed, min_matches=cfg.min_matches, event_grouped=cfg.event_grouped,
    )
    aug_cfg = {
        "bumper_erase_p": cfg.bumper_erase_p, "erase_p": cfg.erase_p,
        "bumper_swap_rb_p": cfg.bumper_swap_rb_p, "hflip_p": cfg.hflip_p, "rot_deg": cfg.rot_deg,
    }
    ds = CropDataset(tr, train=True, seed=cfg.seed, inset=cfg.inset, size=cfg.size, aug_cfg=aug_cfg)
    dl = torch.utils.data.DataLoader(ds, batch_sampler=sampler, num_workers=cfg.workers,
                                     pin_memory=dev.startswith("cuda"),
                                     prefetch_factor=4 if cfg.workers > 0 else None)
    id_index = {k: i for i, k in enumerate(tr_ids)}
    net = build_net(
        True, train_blocks=cfg.train_blocks, dim=cfg.dim, hidden=cfg.hidden,
        pool=cfg.pool, head=cfg.head, head_dropout=cfg.head_dropout, drop_path_rate=cfg.drop_path,
    ).to(dev)
    if cfg.lora_rank > 0:
        n_lora = inject_lora(net, rank=cfg.lora_rank, train_blocks=cfg.train_blocks)
        print(f"injected LoRA rank={cfg.lora_rank} into {n_lora} layers", flush=True)
    arc_head = (
        build_subcenter_arcface(len(tr_ids), cfg.dim, k_sub=cfg.arcface_k,
                                s=cfg.arcface_s, m=cfg.arcface_m).to(dev)
        if cfg.w_arcface > 0.0 else None
    )
    param_groups = build_param_groups(
        net, lr_backbone=cfg.lr_backbone, lr_head=cfg.lr_head,
        weight_decay=cfg.weight_decay, llrd=cfg.llrd, extra_modules=(arc_head,),
    )
    opt = torch.optim.AdamW(param_groups)
    all_trainable = [p for g in param_groups for p in g["params"]]
    ema = ModelEMA(net, decay=cfg.ema_decay) if cfg.ema_decay > 0.0 else None

    def set_lr(step: int):
        for g in opt.param_groups:
            b0 = g["base_lr"]
            if g["is_backbone"]:
                if step < cfg.head_warmup:
                    f = 0.0
                else:
                    s_bb = step - cfg.head_warmup
                    tot_bb = max(1, cfg.steps - cfg.head_warmup)
                    if s_bb < cfg.warmup:
                        f = (s_bb + 1) / max(1, cfg.warmup)
                    else:
                        f = 0.5 * (1.0 + math.cos(math.pi * (s_bb - cfg.warmup) / max(1, tot_bb - cfg.warmup)))
                        f = 0.05 + 0.95 * f
            else:
                if step < cfg.warmup:
                    f = (step + 1) / max(1, cfg.warmup)
                else:
                    f = 0.5 * (1.0 + math.cos(math.pi * (step - cfg.warmup) / max(1, cfg.steps - cfg.warmup)))
                    f = 0.05 + 0.95 * f
            g["lr"] = b0 * f

    if dev.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()
    MODELS.mkdir(parents=True, exist_ok=True)
    out_path = MODELS / f"{cfg.name}.pt"
    log = {"cfg": asdict(cfg), "evals": []}
    best = -1.0
    t0 = time.time()
    run_loss = 0.0
    for step, (x, idx) in enumerate(dl):
        labels = torch.tensor([id_index[ident(tr[int(i)])] for i in idx], device=dev)
        set_lr(step)
        net.train()
        if arc_head is not None:
            arc_head.train()
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.startswith("cuda")):
            z = net(x.to(dev, non_blocking=True))
        zf = z.float()
        loss = zf.sum() * 0.0
        if cfg.w_supcon > 0.0:
            loss = loss + cfg.w_supcon * supcon_loss(zf, labels, cfg.tau)
        if arc_head is not None and cfg.w_arcface > 0.0:
            loss = loss + cfg.w_arcface * arc_head(zf, labels)
        if cfg.w_ms > 0.0:
            loss = loss + cfg.w_ms * ms_loss(zf, labels)
        if cfg.w_koleo > 0.0:
            loss = loss + cfg.w_koleo * koleo_loss(zf, labels)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(all_trainable, 1.0)
        opt.step()
        if ema is not None:
            ema.update(net)
        run_loss += float(loss.detach())
        if (step + 1) % 50 == 0:
            peak_gb = (torch.cuda.max_memory_allocated() / 2**30) if dev.startswith("cuda") else 0.0
            print(f"step {step + 1}/{cfg.steps} loss {run_loss / 50:.4f} "
                  f"{(time.time() - t0) / (step + 1):.2f}s/step peak {peak_gb:.1f}GB", flush=True)
            run_loss = 0.0
        if (step + 1) % cfg.eval_every == 0 or step + 1 == cfg.steps:
            eval_net = ema.ema if ema is not None else net
            # Fast subsampled pair budget during training (600k cross pairs -> SE < 0.0005, ~10x faster);
            # final `eval` / `report` still uses the full 3M pairs/event.
            m = _eval_with_nobump(eval_net, va, workers=cfg.workers, inset=cfg.inset, size=cfg.size,
                                  max_pairs_per_event=250_000)["all"]
            m["step"] = step + 1
            m["select_score"] = _selection_score(m, cfg.select_metric)
            log["evals"].append(m)
            print(_summ(f"val@{step + 1}", {"all": m}), f"sel={m['select_score']:.4f}", flush=True)
            if m["select_score"] > best:
                best = m["select_score"]
                _save_ckpt(eval_net, cfg, out_path, {"val": m, "step": step + 1})
    log["train_s"] = time.time() - t0
    log["peak_vram_gb"] = (torch.cuda.max_memory_allocated() / 2**30) if dev.startswith("cuda") else 0.0
    log["best_select_score"] = best
    log["best_val_cross_auc"] = max((e["cross_match_auc"] for e in log["evals"]), default=-1.0)
    log["best_val_nobump_cross_auc"] = max((e.get("nobump_cross_auc", -1.0) for e in log["evals"]), default=-1.0)
    (MODELS / f"{cfg.name}.log.json").write_text(json.dumps(log, indent=1))
    print(f"done in {log['train_s'] / 60:.1f} min, peak VRAM {log['peak_vram_gb']:.1f} GB, "
          f"best {cfg.select_metric}={best:.4f} (cross={log['best_val_cross_auc']:.4f}, "
          f"nobump={log['best_val_nobump_cross_auc']:.4f}) -> {out_path}")


def _eval_recs(split: str) -> List[dict]:
    if split == "test":
        recs = load_records("test", detectors=("robot",))
        assert {r["event"] for r in recs} <= set(TEST_EVENTS)
        return recs
    recs = load_records(split, detectors=("robot",))
    assert not any(r["match_key"] in GT_EXCLUDE for r in recs)
    return recs


def cmd_baseline(a) -> None:
    recs = _eval_recs(a.split)
    E = frozen_prod_feats(recs) if a.prod else frozen_cache_feats(recs)
    m = evaluate(E, recs)
    print(_summ(f"frozen-cls{'-prod' if a.prod else ''} {a.split}", m))
    for e in sorted(k for k in m if k != "all"):
        print(_summ(f"  {e}", {"all": m[e]}))
    if a.out:
        Path(a.out).write_text(json.dumps(m, indent=1))


def cmd_eval(a) -> None:
    recs = _eval_recs(a.split)
    net, ck = load_net(Path(a.ckpt))
    size = int(a.size or (ck.get("input") or {}).get("size", F.DEFAULT_SIZE))
    inset = bool((ck.get("cfg") or {}).get("inset"))
    res = {}
    for which in a.which.split(","):
        m = _eval_with_nobump(net, recs, which=which, inset=inset, size=size, per_event=True)
        res[which] = m
        print(_summ(f"{Path(a.ckpt).stem}[{which}@{size}] {a.split}", m))
        for e in sorted(k for k in m if k != "all"):
            print(_summ(f"  {e}", {"all": m[e]}))
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1))


def bench_latency(ckpt: Path, batch: int = 64, n_iter: int = 30) -> dict:
    import torch
    emb = S4Embedder(ckpt)
    x = torch.randn(batch, 3, emb.size, emb.size, device=emb.device,
                    dtype=torch.float16 if emb.half else torch.float32)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    with torch.inference_mode():
        for _ in range(5):
            emb.net(x)
        torch.cuda.synchronize()
        t0 = time.time()
        for _ in range(n_iter):
            emb.net(x)
        torch.cuda.synchronize()
    dt = (time.time() - t0) / n_iter
    crops = [np.random.randint(0, 255, (110, 130, 3), np.uint8) for _ in range(batch)]
    t1 = time.time()
    for _ in range(5):
        emb.embed_crops(crops, batch=batch)
    dt_e2e = (time.time() - t1) / 5
    return {"batch": batch, "size": emb.size, "gpu_ms_per_crop": 1000 * dt / batch,
            "end_to_end_ms_per_crop": 1000 * dt_e2e / batch,
            "peak_vram_gb_inference": torch.cuda.max_memory_allocated() / 2**30}


def _by_year(recs: Sequence[dict], E: np.ndarray) -> dict:
    out = {}
    for y in sorted({r["event"][:4] for r in recs}):
        ix = [i for i, r in enumerate(recs) if r["event"].startswith(y)]
        sub = [recs[i] for i in ix]
        out[y] = {**pair_aucs(E[ix], sub), **color_flip_aucs(E[ix], sub),
                  **lineup_top1(E[ix], sub), **effective_rank(E[ix]), "n_crops": len(sub)}
    return out


def cmd_report(a) -> None:
    """Final report: frozen baselines (cache letterbox + production transform) vs S4 on val
    events and, once, on the TEST events; latency + VRAM. Writes s4_report.json."""
    import torch
    ck_path = Path(a.ckpt)
    net, ck = load_net(ck_path)
    size = int((ck.get("input") or {}).get("size", F.DEFAULT_SIZE))
    inset = bool((ck.get("cfg") or {}).get("inset"))
    rep = {"ckpt": str(ck_path), "cfg": ck["cfg"], "input": ck.get("input"),
           "val_events": list(VAL_EVENTS), "test_events": sorted(TEST_EVENTS),
           "selected_step": ck.get("step"),
           "eval_crops": "robot-detector crops with a time-local per-crop team label (labels_robot.jsonl)",
           "splits": {}}
    log = MODELS / f"{ck_path.stem}.log.json"
    if log.exists():
        lj = json.loads(log.read_text())
        rep["train"] = {k: lj.get(k) for k in ("train_s", "peak_vram_gb", "best_val_cross_auc",
                                                "best_val_nobump_cross_auc", "best_select_score")}
    for split in ("val", "test"):
        recs = _eval_recs(split)
        ent = {"n_crops": len(recs), "n_matches": len({r["match_key"] for r in recs}),
               "n_identities": len({ident(r) for r in recs})}
        for name, E in (("frozen_cls_cache", frozen_cache_feats(recs)),
                        ("frozen_cls_prod", frozen_prod_feats(recs)),
                        ("s4", embed_records(net, recs, inset=inset, size=size)),
                        ("s4_nobump", embed_records(net, recs, inset=inset, size=size, mask_bottom_frac=0.45))):
            m = evaluate(E, recs)
            m["by_year"] = _by_year(recs, E)
            ent[name] = m
            print(_summ(f"{name} {split}", m), flush=True)
        rep["splits"][split] = ent
    del net
    torch.cuda.empty_cache()
    rep["latency"] = bench_latency(ck_path)
    rep["train_peak_vram_gb"] = rep.get("train", {}).get("peak_vram_gb")
    out = Path(a.out)
    out.write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep["latency"]), "->", out)


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--name", default="s4_embedder_v2")
    t.add_argument("--detectors", default="robot")
    t.add_argument("--bumper-frac", type=float, default=0.0)
    t.add_argument("--include-train-val", action=argparse.BooleanOptionalAction, default=True)
    t.add_argument("--event-grouped", action=argparse.BooleanOptionalAction, default=True)
    t.add_argument("--min-matches", type=int, default=1)
    t.add_argument("--p", type=int, default=48)
    t.add_argument("--k", type=int, default=4)
    t.add_argument("--steps", type=int, default=1500)
    t.add_argument("--size", type=int, default=NATIVE_SIZE)
    t.add_argument("--pool", default="cls_parts", choices=list(POOLS))
    t.add_argument("--head", default="bnneck", choices=list(HEADS))
    t.add_argument("--hidden", type=int, default=512)
    t.add_argument("--dim", type=int, default=EMB_DIM)
    t.add_argument("--train-blocks", type=int, default=12)
    t.add_argument("--lora-rank", type=int, default=0)
    t.add_argument("--drop-path", type=float, default=0.1)
    t.add_argument("--head-dropout", type=float, default=0.1)
    t.add_argument("--lr-backbone", type=float, default=3e-5)
    t.add_argument("--lr-head", type=float, default=1e-3)
    t.add_argument("--llrd", type=float, default=0.75)
    t.add_argument("--weight-decay", type=float, default=0.05)
    t.add_argument("--head-warmup", type=int, default=100)
    t.add_argument("--warmup", type=int, default=100)
    t.add_argument("--ema-decay", type=float, default=0.995)
    t.add_argument("--tau", type=float, default=0.07)
    t.add_argument("--w-supcon", type=float, default=1.0)
    t.add_argument("--w-arcface", type=float, default=0.5)
    t.add_argument("--arcface-k", type=int, default=3)
    t.add_argument("--arcface-s", type=float, default=30.0)
    t.add_argument("--arcface-m", type=float, default=0.35)
    t.add_argument("--w-ms", type=float, default=0.0)
    t.add_argument("--w-koleo", type=float, default=0.05)
    t.add_argument("--bumper-erase-p", type=float, default=0.35)
    t.add_argument("--erase-p", type=float, default=0.30)
    t.add_argument("--bumper-swap-rb-p", type=float, default=0.25)
    t.add_argument("--hflip-p", type=float, default=0.5)
    t.add_argument("--rot-deg", type=float, default=8.0)
    t.add_argument("--select-metric", default="balanced", choices=["balanced", "cross", "nobump"])
    t.add_argument("--eval-every", type=int, default=100)
    t.add_argument("--workers", type=int, default=6)
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--inset", action="store_true", help="train on the production region (box inset 8%%)")
    b = sub.add_parser("baseline")
    b.add_argument("--split", default="val", choices=["val", "test"])
    b.add_argument("--out", default=None)
    b.add_argument("--prod", action="store_true", help="production transform instead of the cache")
    e = sub.add_parser("eval")
    e.add_argument("--ckpt", default=str(DEFAULT_CKPT))
    e.add_argument("--split", default="val", choices=["val", "test"])
    e.add_argument("--which", default="proj", help="proj, pooled and/or cls (comma list)")
    e.add_argument("--size", type=int, default=0, help="override eval size (0 = checkpoint's input.size)")
    e.add_argument("--out", default=None)
    rp = sub.add_parser("report")
    rp.add_argument("--ckpt", default=str(DEFAULT_CKPT))
    rp.add_argument("--out", default=str(MODELS / "s4_report.json"))
    lt = sub.add_parser("latency")
    lt.add_argument("--ckpt", default=str(DEFAULT_CKPT))
    a = ap.parse_args()
    if a.cmd == "train":
        cmd_train(a)
    elif a.cmd == "baseline":
        cmd_baseline(a)
    elif a.cmd == "eval":
        cmd_eval(a)
    elif a.cmd == "report":
        cmd_report(a)
    elif a.cmd == "latency":
        print(json.dumps(bench_latency(Path(a.ckpt)), indent=1))


if __name__ == "__main__":
    main()
