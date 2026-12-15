#!/usr/bin/env python3
"""2025 REEFSCAPE back-face occlusion atlas from TBA ground truth + match video.

Scans TBA match results (data/prior_years/<event>/reef_gt.json) to find clean
combinations of final and end-of-AUTO REEF states for every back-face slot on
every calibrated camera (corner_left, corner_right, main):

  * Front-coral + reef-structure pairs (e.g. G3 -> B2, F4 -> D4, H3 -> A2):
      (0, 0) neither scored           - clean reef-structure baseline
      (0, 1) back scored, front empty - reef structure alone obscuring the back coral
      (1, 0) front scored, back empty - real footprint/lean of the front coral
      (1, 1) both scored              - what still peeks out behind the front coral

  * Reef-structure-only back slots (e.g. AL3, BL3, DL2, KL2, LL3):
      (0) empty                       - reef structure baseline
      (1) back scored                 - back coral seen through the reef pipes/frame

Grabs aligned end-of-AUTO and end-of-match panels (warping narrowed endgame
corner panels back onto the canonical calibration frame via register_panel),
renders per-slot visual contact sheets with empirical difference heatmaps
(0,1)-(0,0) and (1,1)-(1,0), writes an interactive index.html, and computes a
minimal greedy set-cover list of extra matches to download for full coverage.

Usage:
  .venv/bin/python scripts/reef_occlusion_atlas.py plan --target 3
  .venv/bin/python scripts/reef_occlusion_atlas.py build --all-local
  .venv/bin/python scripts/reef_occlusion_atlas.py build --cameras corner_left corner_right main
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import pytesseract

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import reef_events as E  # noqa: E402
from web.field import reef_geometry as rgeo  # noqa: E402
from web.field import reef_reader as rr  # noqa: E402

EVENT = "2025hop"
PRIOR_DIR = ROOT / "data" / "prior_years" / EVENT
TEST_DIR = ROOT / "data" / "test_footage"
ATLAS_DIR = PRIOR_DIR / "occlusion_atlas"
SNAP_DIR = ATLAS_DIR / "snapshots"
CARD_DIR = ATLAS_DIR / "cards"

# Match clock ROI in 1920x1080 broadcast frame (matches web/app.py for 1920x723 overhead).
CLOCK_ROI = (905, 68, 118, 56)
CLOCK_OCR_CFG = "--psm 7 -c tessedit_char_whitelist=0123456789:"

REF_FRAMES = {
    "main": ROOT / "web/uploads/calibration_auto_2025hop_main_frame.jpg",
    "corner_left": ROOT / "web/uploads/calibration_auto_2025hop_corner_left_frame.jpg",
    "corner_right": ROOT / "web/uploads/calibration_auto_2025hop_corner_right_frame.jpg",
}

MIN_BLOCKER_FRAC = 0.08   # nearer slot must cover >= 8% of back slot to count as a blocker
MAX_EXAMPLES_PER_CELL = 3
CROP_PAD_PX = 24
UPSCALE = 3


# ---------------------------------------------------------------- slot & blocker map


@dataclass
class BackSlotSpec:
    cam: str
    slot_idx: int
    key: str                  # e.g. blue_BL2
    alliance: str
    branch: str
    level: str
    facing: float
    area_px: int
    poly: np.ndarray          # (K, 2) calibration-frame pixels
    primary_blockers: List[Tuple[int, str, float]]    # [(slot_idx, key, frac), ...] sorted desc
    secondary_overlaps: List[Tuple[int, str, float]]  # other overlapping slots (nearer or farther)
    bbox: Tuple[int, int, int, int]                   # (x0, y0, x1, y1) tight crop around slot + primary


def build_back_specs(cameras: Sequence[str] = E.CAMERAS) -> Tuple[list, dict, List[BackSlotSpec]]:
    views = E.base_views()
    slots, _, _ = E.slots_and_faces()
    offsets = E.load_offsets("2025hop_qm2", "all")
    specs: List[BackSlotSpec] = []
    for cam in cameras:
        v = views[cam]
        W, H = v.size
        L = rr.build_layers(v, slots, offsets=offsets)
        polys_all = {i: rr.silhouette(v, s, offsets=offsets) for i, s in enumerate(slots)}
        for j, si in enumerate(L.slot_idx):
            s = slots[si]
            if v.reef_cam_for and s.alliance != v.reef_cam_for:
                continue
            if not L.back[j]:
                continue
            slot_px = max(1, int(L.area[j]))
            nearer_list, other_list = [], []
            for oi in range(len(slots)):
                if oi == si:
                    continue
                gids = np.nonzero((L.group_of == j) & L.cover[:, oi])[0]
                if not len(gids):
                    continue
                cov_px = int(np.isin(L.gid, gids).sum())
                frac = cov_px / slot_px
                if frac < 0.03:
                    continue
                if L.nearer[j, oi] and frac >= MIN_BLOCKER_FRAC:
                    nearer_list.append((oi, slots[oi].key, frac))
                else:
                    other_list.append((oi, slots[oi].key, frac))
            nearer_list.sort(key=lambda r: -r[2])
            other_list.sort(key=lambda r: -r[2])
            # Crop bbox encloses back slot + primary blocker (if any), with padding.
            pts = [L.geoms[j].poly]
            if nearer_list and polys_all.get(nearer_list[0][0]) is not None:
                pts.append(polys_all[nearer_list[0][0]])
            all_p = np.vstack(pts)
            x0 = max(0, int(np.floor(all_p[:, 0].min())) - CROP_PAD_PX)
            y0 = max(0, int(np.floor(all_p[:, 1].min())) - CROP_PAD_PX)
            x1 = min(W, int(np.ceil(all_p[:, 0].max())) + CROP_PAD_PX + 1)
            y1 = min(H, int(np.ceil(all_p[:, 1].max())) + CROP_PAD_PX + 1)
            specs.append(BackSlotSpec(
                cam=cam, slot_idx=int(si), key=s.key, alliance=s.alliance,
                branch=s.branch, level=s.level, facing=float(L.facing[j]),
                area_px=slot_px, poly=L.geoms[j].poly,
                primary_blockers=nearer_list, secondary_overlaps=other_list,
                bbox=(x0, y0, x1, y1),
            ))
    return slots, offsets, specs


# ---------------------------------------------------------------- TBA helpers


def load_gt_all() -> dict:
    return json.loads((PRIOR_DIR / "reef_gt.json").read_text())


def local_video_map() -> Dict[str, Path]:
    out = {}
    for d in (PRIOR_DIR, TEST_DIR):
        if not d.exists():
            continue
        for p in sorted(d.glob(f"{EVENT}_*.mp4")):
            if p.stat().st_size > 1_000_000:
                out.setdefault(p.stem, p)
    return out


def slot_filled(gt_match: dict, snap: str, slot_key: str) -> bool:
    al, rest = slot_key.split("_")
    branch, level = rest[0], rest[1:]
    return branch in gt_match["reef"][al][snap]["branches"][level]


def state_cells_for_spec(spec: BackSlotSpec) -> List[Tuple[str, str]]:
    """Return [(state_code, human_label), ...] for a back slot."""
    if spec.primary_blockers:
        p_short = short_slot(spec.primary_blockers[0][1])
        b_short = short_slot(spec.key)
        return [
            ("00", f"{p_short}=0, {b_short}=0 (empty)"),
            ("01", f"{p_short}=0, {b_short}=1 (structure only)"),
            ("10", f"{p_short}=1, {b_short}=0 (front only)"),
            ("11", f"{p_short}=1, {b_short}=1 (front + back)"),
        ]
    b_short = short_slot(spec.key)
    return [
        ("0", f"{b_short}=0 (empty)"),
        ("1", f"{b_short}=1 (through structure)"),
    ]


def short_slot(key: str) -> str:
    _, rest = key.split("_")
    return f"{rest[0]}{rest[2:]}"  # e.g. blue_BL2 -> B2


def spec_state(spec: BackSlotSpec, gt_match: dict, snap: str) -> str:
    b = int(slot_filled(gt_match, snap, spec.key))
    if spec.primary_blockers:
        f = int(slot_filled(gt_match, snap, spec.primary_blockers[0][1]))
        return f"{f}{b}"
    return f"{b}"


def confounder_count(spec: BackSlotSpec, gt_match: dict, snap: str) -> Tuple[int, int]:
    """(overlapping_confounders_full, total_same_alliance_full).
    Overlapping confounders = secondary blockers (other than primary_blockers[0])
    + other overlapping slots that are full in this snapshot."""
    others = [k for _, k, _ in spec.primary_blockers[1:]] + [k for _, k, _ in spec.secondary_overlaps]
    n_ov = sum(1 for k in others if slot_filled(gt_match, snap, k))
    br = gt_match["reef"][spec.alliance][snap]["branches"]
    n_all = sum(len(br[lv]) for lv in ("L2", "L3", "L4"))
    return n_ov, n_all


def greedy_download_plan(gt_all: dict, specs: List[BackSlotSpec], local_keys: set,
                         target_per_cell: int = 3, max_confounders: int = 1) -> dict:
    """Compute minimal additional matches to download to get >= target_per_cell
    clean examples per (spec, state) cell across all specs."""
    # Track current counts from local videos.
    need: Dict[Tuple[str, str, str], int] = {}
    all_counts: Dict[Tuple[str, str, str], int] = {}
    local_counts: Dict[Tuple[str, str, str], int] = {}

    # Precompute which (cam, slot, state) each match cleanly provides.
    match_provides: Dict[str, set] = {}
    for mk, gm in gt_all.items():
        if not gm.get("reef") or not gm.get("youtube"):
            continue
        if not (gm["reef"]["blue"]["coral_points_consistent"]
                and gm["reef"]["red"]["coral_points_consistent"]):
            continue
        prov = set()
        for sp in specs:
            for snap in ("auto", "final"):
                n_ov, _ = confounder_count(sp, gm, snap)
                if n_ov > max_confounders:
                    continue
                st = spec_state(sp, gm, snap)
                cell = (sp.cam, sp.key, st)
                prov.add(cell)
        match_provides[mk] = prov

    for sp in specs:
        for st, _ in state_cells_for_spec(sp):
            cell = (sp.cam, sp.key, st)
            all_counts[cell] = sum(1 for mk, p in match_provides.items() if cell in p)
            local_counts[cell] = sum(1 for mk in local_keys if cell in match_provides.get(mk, ()))
            goal = min(target_per_cell, all_counts[cell])
            rem = max(0, goal - local_counts[cell])
            if rem > 0:
                need[cell] = rem

    chosen = []
    remaining_matches = {mk for mk in match_provides if mk not in local_keys}
    while need and remaining_matches:
        best_mk = max(
            remaining_matches,
            key=lambda mk: (
                sum(1 for c in match_provides[mk] if c in need),
                sum(1.0 / max(1, all_counts[c]) for c in match_provides[mk] if c in need),
            ),
        )
        gain = [c for c in match_provides[best_mk] if c in need]
        if not gain:
            break
        remaining_matches.remove(best_mk)
        chosen.append({
            "match": best_mk,
            "youtube": gt_all[best_mk]["youtube"],
            "cells_helped": len(gain),
            "sample_cells": [f"{c[0]}:{c[1]}={c[2]}" for c in sorted(gain)[:8]],
        })
        for c in gain:
            need[c] -= 1
            if need[c] <= 0:
                del need[c]

    return {
        "target_per_cell": target_per_cell,
        "max_confounders": max_confounders,
        "local_videos": len(local_keys),
        "total_cells": len(all_counts),
        "cells_met_locally": sum(1 for c, tot in all_counts.items()
                                 if local_counts[c] >= min(target_per_cell, tot)),
        "cells_zero_locally": [f"{c[0]}:{c[1]}={c[2]}" for c in sorted(all_counts)
                               if local_counts[c] == 0 and all_counts[c] > 0],
        "extra_matches_needed": len(chosen),
        "recommended_downloads": chosen,
        "unmet_cells": {f"{c[0]}:{c[1]}={c[2]}": v for c, v in sorted(need.items())},
    }


# ---------------------------------------------------------------- fast clock & snapshot extraction


def _parse_clock(text: str) -> Optional[int]:
    cleaned = re.sub(r"\s+", "", text or "")
    m = re.fullmatch(r"(\d{1,2}):(\d{2})", cleaned)
    if m:
        mm, ss = map(int, m.groups())
        if ss >= 60:
            return None
        val = mm * 60 + ss
    elif re.fullmatch(r"\d{1,3}", cleaned):
        val = int(cleaned)
    else:
        return None
    return val if 0 <= val <= 180 else None


def read_clock(frame: np.ndarray) -> Optional[int]:
    x, y, w, h = CLOCK_ROI
    roi = cv2.resize(frame[y:y + h, x:x + w], None, fx=4, fy=4, interpolation=cv2.INTER_CUBIC)
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    _, th = cv2.threshold(gray, 150, 255, cv2.THRESH_BINARY)
    txt = pytesseract.image_to_string(th, config=CLOCK_OCR_CFG).strip()
    return _parse_clock(txt)


def _grab(cap: cv2.VideoCapture, frame_idx: int) -> Optional[np.ndarray]:
    cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, int(frame_idx)))
    ok, im = cap.read()
    return im if ok else None


def find_snapshot_times(cap: cv2.VideoCapture, fps: float, n_frames: int,
                        match: str) -> dict:
    """Fast targeted search for end-of-AUTO (+1.5 s) and end-of-match (+2.0 s).
    Uses cached clock_scan if available, otherwise does a sparse ~15-frame OCR probe."""
    if match in E.CLOCK_CACHE and E.CLOCK_CACHE[match].exists():
        per = E.periods_from_clock(json.loads(E.CLOCK_CACHE[match].read_text()), fps)
        return {
            "auto_end_s": per["auto"]["end_frame"] / fps,
            "match_end_s": per["teleop"]["end_frame"] / fps,
            "source": "clock_cache",
        }

    dur = n_frames / fps

    # 1. Probe AUTO (t = 6..38s every 2s) to find any AUTO countdown 2..15.
    auto_end_est = None
    auto_hits = []
    for sec in range(6, min(40, int(dur) - 1), 2):
        im = _grab(cap, int(sec * fps))
        if im is None:
            continue
        v = read_clock(im)
        if v is not None and 1 <= v <= 15:
            auto_hits.append((sec, v))
            if len(auto_hits) >= 2 and auto_hits[-1][1] < auto_hits[-2][1]:
                auto_end_est = sec + v
                break
        elif v is not None and 130 <= v <= 135:
            # Already in teleop wait (2:15), back up 3s for end of AUTO.
            auto_end_est = sec - 3.0
            break
    if auto_end_est is None and auto_hits:
        auto_end_est = auto_hits[-1][0] + auto_hits[-1][1]

    # Refine auto_end: find last reading in 1..15 before 2:15 / 0:00.
    auto_end_s = None
    if auto_end_est is not None:
        lo = max(2, int(auto_end_est) - 5)
        hi = min(int(dur) - 2, int(auto_end_est) + 6)
        last_pos = None
        first_zero = None
        for sec in range(lo, hi + 1):
            im = _grab(cap, int(sec * fps))
            if im is None:
                continue
            v = read_clock(im)
            if v is not None and 1 <= v <= 15:
                last_pos = (sec, v)
            elif v == 0 and first_zero is None:
                first_zero = sec
                break
            elif v is not None and v >= 130:
                break
        if first_zero is not None:
            auto_end_s = float(first_zero)
        elif last_pos is not None:
            auto_end_s = float(last_pos[0] + last_pos[1])

    # 2. Probe end of match around (auto_end + 139s) or t = 135..dur-4s.
    match_end_est = None
    start_probe = max(120, int((auto_end_s or 24) + 125))
    tele_hits = []
    for sec in range(start_probe, min(int(dur) - 2, start_probe + 50), 4):
        im = _grab(cap, int(sec * fps))
        if im is None:
            continue
        v = read_clock(im)
        if v is not None and 1 <= v <= 30:
            tele_hits.append((sec, v))
            match_end_est = sec + v
            if v <= 12:
                break
        elif v == 0 and tele_hits:
            match_end_est = float(sec)
            break
    if match_end_est is None:
        # Fallback wider scan from dur - 35s to dur - 3s
        for sec in range(max(100, int(dur) - 40), int(dur) - 2, 3):
            im = _grab(cap, int(sec * fps))
            if im is None:
                continue
            v = read_clock(im)
            if v is not None and 0 <= v <= 30:
                match_end_est = float(sec + v)
                break

    match_end_s = None
    if match_end_est is not None:
        lo = max(100, int(match_end_est) - 6)
        hi = min(int(dur) - 2, int(match_end_est) + 6)
        last_pos = None
        first_zero = None
        for sec in range(lo, hi + 1):
            im = _grab(cap, int(sec * fps))
            if im is None:
                continue
            v = read_clock(im)
            if v is not None and 1 <= v <= 20:
                last_pos = (sec, v)
            elif v == 0 and last_pos is not None:
                first_zero = sec
                break
        if first_zero is not None:
            match_end_s = float(first_zero)
        elif last_pos is not None:
            match_end_s = float(last_pos[0] + last_pos[1])

    return {"auto_end_s": auto_end_s, "match_end_s": match_end_s, "source": "ocr_probe"}


def _extract_aligned_panels(im: np.ndarray, views: dict, seam_x: float,
                            refs: Dict[str, np.ndarray]) -> Tuple[str, Dict[str, Tuple[np.ndarray, dict]]]:
    """Extract and register each camera panel onto its canonical calibration reference."""
    lay = rr.detect_layout(im, seam_x)
    ltype = lay["layout"]
    if ltype == "other":
        return ltype, {}
    out = {}
    for cam in E.CAMERAS:
        v = views[cam]
        W, H = v.size
        if cam == "main" or ltype == "standard":
            raw = v.crop(im)
            scale_lo, scale_hi = 0.96, 1.04
        else:
            key = "left_panel" if cam == "corner_left" else "right_panel"
            x0, x1 = lay[key]
            y0, h = v.origin[1], v.size[1]
            raw = im[y0:y0 + h, x0:x1]
            scale_lo, scale_hi = 1.02, 1.30
        ref = refs[cam]
        reg = rr.register_panel(ref, raw, v.mask_image())
        if (reg is not None and reg["inliers"] >= 60
                and scale_lo <= reg["scale"] <= scale_hi and reg["rms_px"] <= 2.5):
            aligned = cv2.warpAffine(raw, reg["M"], (W, H), flags=cv2.INTER_LINEAR,
                                     borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
            meta = {"layout": ltype, "registered": True, "inliers": reg["inliers"],
                    "scale": round(reg["scale"], 4), "rms_px": round(reg["rms_px"], 2)}
            out[cam] = (aligned, meta)
        elif ltype == "standard":
            # Standard layout fallback without warp if registration had too few inliers
            out[cam] = (raw, {"layout": ltype, "registered": False, "inliers": 0 if reg is None else reg["inliers"]})
    return ltype, out


def extract_match_snapshots(args_tuple) -> Tuple[str, dict]:
    match, vpath_str, force = args_tuple
    vpath = Path(vpath_str)
    meta_path = SNAP_DIR / f"{match}.json"
    if meta_path.exists() and not force:
        return match, json.loads(meta_path.read_text())

    cv2.setNumThreads(2)
    views = E.base_views()
    seam_x = E.standard_seam_x(views)
    refs = {c: cv2.imread(str(p)) for c, p in REF_FRAMES.items()}
    cap = cv2.VideoCapture(str(vpath))
    fps = cap.get(cv2.CAP_PROP_FPS) or E.FPS
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    times = find_snapshot_times(cap, fps, n_frames, match)
    SNAP_DIR.mkdir(parents=True, exist_ok=True)
    rec = {"match": match, "video": str(vpath), "fps": round(fps, 3), "times": times, "snaps": {}}

    targets = [
        ("auto", times["auto_end_s"], (1.5, 1.0, 2.0, 0.5)),
        ("final", times["match_end_s"], (2.0, 1.5, 1.0, 2.5, 0.5)),
    ]
    for snap_name, t_base, offsets_s in targets:
        if t_base is None:
            continue
        saved = None
        for dt in offsets_s:
            t_pick = t_base + dt
            fi = int(round(t_pick * fps))
            if fi >= n_frames - 2:
                continue
            im = _grab(cap, fi)
            if im is None:
                continue
            ltype, panels = _extract_aligned_panels(im, views, seam_x, refs)
            if ltype == "other" or not panels:
                continue
            cam_meta = {}
            for cam, (panel_img, pmeta) in panels.items():
                out_jpg = SNAP_DIR / f"{match}__{snap_name}__{cam}.jpg"
                cv2.imwrite(str(out_jpg), panel_img, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
                cam_meta[cam] = {**pmeta, "file": out_jpg.name}
            saved = {"t_s": round(t_pick, 2), "frame": fi, "layout": ltype, "cams": cam_meta}
            break
        if saved:
            rec["snaps"][snap_name] = saved
    cap.release()
    meta_path.write_text(json.dumps(rec, indent=1))
    return match, rec


# ---------------------------------------------------------------- rendering & empirical stats


def _crop_algae_frac(crop_bgr: np.ndarray, local_mask: np.ndarray) -> float:
    _, algae = rr.colour_maps(crop_bgr, purple=False)
    sel = algae[local_mask]
    return float(sel.mean()) if sel.size else 0.0


def _local_poly_mask(poly: np.ndarray, bbox: Tuple[int, int, int, int],
                     dilate_px: int = 0) -> np.ndarray:
    x0, y0, x1, y1 = bbox
    m = np.zeros((y1 - y0, x1 - x0), np.uint8)
    pts = np.round((poly - [x0, y0]) * 16).astype(np.int32)
    cv2.fillPoly(m, [pts], 1, lineType=cv2.LINE_8, shift=4)
    if dilate_px > 0:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * dilate_px + 1,) * 2)
        m = cv2.dilate(m, k)
    return m > 0


def _draw_overlay(crop_bgr: np.ndarray, spec: BackSlotSpec, polys_all: dict,
                  show_purple_mask: bool = False) -> np.ndarray:
    x0, y0, x1, y1 = spec.bbox
    im = cv2.resize(crop_bgr, None, fx=UPSCALE, fy=UPSCALE, interpolation=cv2.INTER_CUBIC)
    if show_purple_mask:
        _, _, pipe, _ = rr.colour_maps(crop_bgr, purple=True)
        pipe_up = cv2.resize(pipe.astype(np.uint8), (im.shape[1], im.shape[0]),
                             interpolation=cv2.INTER_NEAREST) > 0
        # Tint HSV-detected purple pipe pixels slightly magenta on the overlay
        im[pipe_up] = (0.65 * im[pipe_up] + 0.35 * np.array([255, 0, 220])).astype(np.uint8)

    # Secondary overlaps in faint yellow
    for oi, _, _ in spec.secondary_overlaps:
        p = polys_all.get(oi)
        if p is not None:
            pts = np.round((p - [x0, y0]) * UPSCALE).astype(np.int32)
            cv2.polylines(im, [pts], True, (110, 210, 210), 1, cv2.LINE_AA)

    # Primary blocker(s) in orange (solid) + dilated cover boundary (thin)
    for bi, (_, bkey, _) in enumerate(spec.primary_blockers):
        oi = spec.primary_blockers[bi][0]
        p = polys_all.get(oi)
        if p is not None:
            pts = np.round((p - [x0, y0]) * UPSCALE).astype(np.int32)
            col = (0, 140, 255) if bi == 0 else (0, 80, 220)
            cv2.polylines(im, [pts], True, col, 2 if bi == 0 else 1, cv2.LINE_AA)
            c = pts.mean(axis=0).astype(int)
            cv2.putText(im, short_slot(bkey), (int(c[0]) - 10, max(12, int(c[1]) - 4)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42, col, 1, cv2.LINE_AA)

    # Back slot in bright cyan
    pts_b = np.round((spec.poly - [x0, y0]) * UPSCALE).astype(np.int32)
    cv2.polylines(im, [pts_b], True, (255, 255, 0), 2, cv2.LINE_AA)
    return im


def _diff_heatmap(img_on: Optional[np.ndarray], img_off: Optional[np.ndarray],
                  spec: BackSlotSpec, polys_all: dict, title: str) -> Tuple[np.ndarray, dict]:
    """Render signed brightness delta (img_on - img_off) heatmap + empirical pixel stats."""
    x0, y0, x1, y1 = spec.bbox
    cw, ch = (x1 - x0) * UPSCALE, (y1 - y0) * UPSCALE
    if img_on is None or img_off is None:
        blank = np.full((ch, cw, 3), 28, np.uint8)
        cv2.putText(blank, "missing state", (8, ch // 2), cv2.FONT_HERSHEY_SIMPLEX,
                    0.45, (140, 140, 140), 1, cv2.LINE_AA)
        return blank, {}

    v_on = cv2.cvtColor(img_on, cv2.COLOR_BGR2HSV)[..., 2].astype(np.float32)
    v_off = cv2.cvtColor(img_off, cv2.COLOR_BGR2HSV)[..., 2].astype(np.float32)
    dv = v_on - v_off   # positive = brighter when back coral is present

    # Strict white map delta
    _, _, _, w_on = rr.colour_maps(img_on, purple=True)
    _, _, _, w_off = rr.colour_maps(img_off, purple=True)
    dw = w_on.astype(np.float32) - w_off.astype(np.float32)

    back_m = _local_poly_mask(spec.poly, spec.bbox)
    cover_m = np.zeros_like(back_m)
    for oi, _, _ in spec.primary_blockers:
        p = polys_all.get(oi)
        if p is not None:
            cover_m |= _local_poly_mask(p, spec.bbox, dilate_px=rr.COVER_DILATE_PX)
    unblocked_m = back_m & ~cover_m
    blocked_m = back_m & cover_m
    outside_m = ~back_m & _local_poly_mask(spec.poly, spec.bbox, dilate_px=8)

    bright_px = dv >= 25.0
    stats = {
        "px_in_back": int((bright_px & back_m).sum()),
        "px_unblocked": int((bright_px & unblocked_m).sum()),
        "px_blocked": int((bright_px & blocked_m).sum()),
        "px_outside_ring": int((bright_px & outside_m).sum()),
        "mean_dv_unblocked": round(float(dv[unblocked_m].mean()), 1) if unblocked_m.any() else None,
        "mean_dv_blocked": round(float(dv[blocked_m].mean()), 1) if blocked_m.any() else None,
        "white_gain_unblocked": round(float(dw[unblocked_m].mean()), 3) if unblocked_m.any() else None,
        "white_gain_blocked": round(float(dw[blocked_m].mean()), 3) if blocked_m.any() else None,
        "max_dv_back": round(float(dv[back_m].max()), 1) if back_m.any() else 0.0,
    }

    # Diverging heatmap: positive dv -> bright green/yellow/red; negative -> blue
    norm = np.clip((dv + 80.0) / 160.0 * 255.0, 0, 255).astype(np.uint8)
    heat = cv2.applyColorMap(norm, cv2.COLORMAP_TURBO)
    # Dim pixels where |dv| < 12 so true signal pops clearly
    fade = np.clip(np.abs(dv) / 35.0, 0.18, 1.0)[..., None]
    heat = (heat.astype(np.float32) * fade).astype(np.uint8)
    up = cv2.resize(heat, (cw, ch), interpolation=cv2.INTER_NEAREST)

    # Overlay contours of back slot (cyan) and primary blocker (orange)
    for bi, (oi, _, _) in enumerate(spec.primary_blockers[:1]):
        p = polys_all.get(oi)
        if p is not None:
            pts = np.round((p - [x0, y0]) * UPSCALE).astype(np.int32)
            cv2.polylines(up, [pts], True, (0, 140, 255), 1, cv2.LINE_AA)
    pts_b = np.round((spec.poly - [x0, y0]) * UPSCALE).astype(np.int32)
    cv2.polylines(up, [pts_b], True, (255, 255, 0), 2, cv2.LINE_AA)
    return up, stats


def _label_tile(img: np.ndarray, line1: str, line2: str = "", bar_h: int = 34) -> np.ndarray:
    h, w = img.shape[:2]
    out = np.full((h + bar_h, w, 3), 20, np.uint8)
    out[bar_h:] = img
    cv2.putText(out, line1, (5, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.39, (235, 235, 235), 1, cv2.LINE_AA)
    if line2:
        cv2.putText(out, line2, (5, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (165, 195, 225), 1, cv2.LINE_AA)
    return out


def render_slot_card(spec: BackSlotSpec, gt_all: dict, snap_records: dict,
                     polys_all: dict) -> dict:
    """Build the visual contact sheet + empirical metrics for one back slot."""
    x0, y0, x1, y1 = spec.bbox
    cw, ch = (x1 - x0) * UPSCALE, (y1 - y0) * UPSCALE
    back_mask = _local_poly_mask(spec.poly, spec.bbox)

    cells = state_cells_for_spec(spec)
    # Gather candidate crops per state from all extracted snapshots.
    cands: Dict[str, List[dict]] = {st: [] for st, _ in cells}
    tba_total_counts: Dict[str, int] = {st: 0 for st, _ in cells}
    for mk, gm in gt_all.items():
        if not gm.get("reef"):
            continue
        for snap in ("auto", "final"):
            n_ov, _ = confounder_count(spec, gm, snap)
            if n_ov <= 1:
                tba_total_counts[spec_state(spec, gm, snap)] += 1

    for mk, rec in sorted(snap_records.items()):
        gm = gt_all.get(mk)
        if not gm or not gm.get("reef"):
            continue
        for snap_name, sinfo in (rec.get("snaps") or {}).items():
            cmeta = (sinfo.get("cams") or {}).get(spec.cam)
            if not cmeta:
                continue
            img_path = SNAP_DIR / cmeta["file"]
            if not img_path.exists():
                continue
            st = spec_state(spec, gm, snap_name)
            n_ov, n_all = confounder_count(spec, gm, snap_name)
            cands[st].append({
                "match": mk,
                "snap": snap_name,
                "layout": cmeta.get("layout", "?"),
                "registered": bool(cmeta.get("registered", False)),
                "n_ov": n_ov,
                "n_all": n_all,
                "file": img_path,
            })

    # Load crops, measure algae clutter, and rank cleanest first.
    loaded: Dict[str, List[Tuple[dict, np.ndarray]]] = {st: [] for st, _ in cells}
    medians: Dict[str, Optional[np.ndarray]] = {}
    for st, _ in cells:
        scored = []
        for item in cands[st]:
            full = cv2.imread(str(item["file"]))
            if full is None:
                continue
            crop = full[y0:y1, x0:x1]
            if crop.shape[:2] != (y1 - y0, x1 - x0):
                continue
            # Reject dark/clipped edge from endgame warp if >15% black inside back slot
            black_frac = float(((crop.sum(axis=2) < 6) & back_mask).sum()) / max(1, int(back_mask.sum()))
            if black_frac > 0.15:
                continue
            alg = _crop_algae_frac(crop, back_mask)
            item = {**item, "algae": round(alg, 3)}
            # Sort key: prefer 0 confounders, low algae, standard layout, registered, less clutter
            rank = (item["n_ov"], int(alg > 0.12), 0 if item["layout"] == "standard" else 1,
                    0 if item["registered"] else 1, item["n_all"], alg)
            scored.append((rank, item, crop))
        scored.sort(key=lambda r: r[0])
        loaded[st] = [(it, cr) for _, it, cr in scored]
        # Per-pixel median over cleanest subset (all with min n_ov and algae <= 0.15, up to 12)
        if scored:
            min_ov = scored[0][1]["n_ov"]
            clean = [cr for _, it, cr in scored if it["n_ov"] <= min_ov + 1 and it["algae"] <= 0.15][:12]
            if not clean:
                clean = [cr for _, _, cr in scored[:8]]
            medians[st] = np.median(np.stack(clean, axis=0), axis=0).astype(np.uint8)
        else:
            medians[st] = None

    # Build grid columns (one column per state)
    pad = 8
    n_rows = 2 + MAX_EXAMPLES_PER_CELL
    cols = []
    for st, label in cells:
        col_tiles = []
        med = medians[st]
        n_avail = len(loaded[st])
        n_clean = sum(1 for it, _ in loaded[st] if it["n_ov"] == 0)
        # Row 0: clean median
        if med is not None:
            t0 = cv2.resize(med, (cw, ch), interpolation=cv2.INTER_CUBIC)
        else:
            t0 = np.full((ch, cw, 3), 28, np.uint8)
            cv2.putText(t0, "no local match", (6, ch // 2), cv2.FONT_HERSHEY_SIMPLEX,
                        0.42, (120, 120, 210), 1, cv2.LINE_AA)
        col_tiles.append(_label_tile(
            t0, label, f"median | local {n_avail} (0-conf:{n_clean}) | TBA {tba_total_counts[st]}"))

        # Row 1: median + model overlay
        if med is not None:
            t1 = _draw_overlay(med, spec, polys_all, show_purple_mask=not spec.primary_blockers)
        else:
            t1 = np.full((ch, cw, 3), 28, np.uint8)
        ov_note = "cyan=back  orange=blocker" if spec.primary_blockers else "cyan=back  magenta=purple-mask"
        col_tiles.append(_label_tile(t1, "model overlay", ov_note))

        # Rows 2..: individual cleanest examples
        for k in range(MAX_EXAMPLES_PER_CELL):
            if k < len(loaded[st]):
                it, cr = loaded[st][k]
                tk = cv2.resize(cr, (cw, ch), interpolation=cv2.INTER_CUBIC)
                short_m = it["match"].replace(f"{EVENT}_", "")
                l1 = f"{short_m} {it['snap'].upper()} ({'std' if it['layout'] == 'standard' else 'eg'})"
                l2 = f"conf={it['n_ov']} alg={it['algae']:.2f} total={it['n_all']}"
                col_tiles.append(_label_tile(tk, l1, l2))
            else:
                blank = np.full((ch, cw, 3), 24, np.uint8)
                col_tiles.append(_label_tile(blank, "-", ""))

        col_img = np.vstack([np.pad(t, ((0, pad), (0, 0), (0, 0)), constant_values=14) for t in col_tiles])
        cols.append(col_img)

    # Right-hand empirical difference column
    diff_tiles = []
    if spec.primary_blockers:
        h_struct, st_struct = _diff_heatmap(medians["01"], medians["00"], spec, polys_all, "structure")
        h_occ, st_occ = _diff_heatmap(medians["11"], medians["10"], spec, polys_all, "occluded")
        s1 = (f"in={st_struct.get('px_in_back', '?')}px "
              f"dV={st_struct.get('mean_dv_unblocked', '?')}/{st_struct.get('mean_dv_blocked', '?')}"
              if st_struct else "missing 01 or 00")
        s2 = (f"unblk={st_occ.get('px_unblocked', '?')} blk={st_occ.get('px_blocked', '?')} "
              f"out={st_occ.get('px_outside_ring', '?')}"
              if st_occ else "missing 11 or 10")
        diff_tiles.append(_label_tile(h_struct, "DIFF (0,1)-(0,0) structure only", s1))
        diff_tiles.append(_label_tile(h_occ, "DIFF (1,1)-(1,0) front blocking", s2))
        # Also show front blocker's empirical footprint: (1,0) - (0,0)
        h_front, st_front = _diff_heatmap(medians["10"], medians["00"], spec, polys_all, "front")
        sf = f"in_back={st_front.get('px_in_back', '?')}px" if st_front else "missing 10 or 00"
        diff_tiles.append(_label_tile(h_front, "DIFF (1,0)-(0,0) front footprint", sf))
        metrics = {"structure_only": st_struct, "front_occluded": st_occ, "front_footprint": st_front}
    else:
        h_struct, st_struct = _diff_heatmap(medians["1"], medians["0"], spec, polys_all, "structure")
        s1 = (f"bright={st_struct.get('px_in_back', '?')}px "
              f"out={st_struct.get('px_outside_ring', '?')} "
              f"dV={st_struct.get('mean_dv_unblocked', '?')}"
              if st_struct else "missing 1 or 0")
        diff_tiles.append(_label_tile(h_struct, "DIFF (1)-(0) through structure", s1))
        metrics = {"structure_only": st_struct}

    while len(diff_tiles) < n_rows:
        diff_tiles.append(_label_tile(np.full((ch, cw, 3), 18, np.uint8), "", ""))
    diff_col = np.vstack([np.pad(t, ((0, pad), (0, 0), (0, 0)), constant_values=14) for t in diff_tiles])
    cols.append(diff_col)

    grid = np.hstack([np.pad(c, ((0, 0), (0, pad), (0, 0)), constant_values=14) for c in cols])

    # Top header banner
    hdr_h = 54
    canvas = np.full((grid.shape[0] + hdr_h, grid.shape[1], 3), 14, np.uint8)
    canvas[hdr_h:] = grid
    blockers_str = (", ".join(f"{short_slot(k)} ({frac:.0%})" for _, k, frac in spec.primary_blockers)
                    if spec.primary_blockers else "NONE (reef structure only)")
    title = f"{spec.cam}  |  {spec.key}  (facing={spec.facing:+.2f}, area={spec.area_px}px)  |  blockers: {blockers_str}"
    cv2.putText(canvas, title, (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (255, 255, 255), 1, cv2.LINE_AA)
    sec_str = ", ".join(f"{short_slot(k)}({frac:.0%})" for _, k, frac in spec.secondary_overlaps[:5]) or "none"
    sub = f"secondary overlaps: {sec_str}  |  heatmap: bright green/yellow/red = brighter when back coral is present"
    cv2.putText(canvas, sub, (10, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (175, 195, 215), 1, cv2.LINE_AA)

    CARD_DIR.mkdir(parents=True, exist_ok=True)
    card_file = f"{spec.cam}__{spec.key}.png"
    cv2.imwrite(str(CARD_DIR / card_file), canvas)

    return {
        "cam": spec.cam,
        "slot": spec.key,
        "alliance": spec.alliance,
        "branch": spec.branch,
        "level": spec.level,
        "facing": round(spec.facing, 3),
        "area_px": spec.area_px,
        "has_front_blocker": bool(spec.primary_blockers),
        "primary_blockers": [{"slot": k, "short": short_slot(k), "frac": round(f, 3)}
                             for _, k, f in spec.primary_blockers],
        "local_counts": {st: len(loaded[st]) for st, _ in cells},
        "tba_clean_counts": tba_total_counts,
        "metrics": metrics,
        "card": f"cards/{card_file}",
    }


def write_html_index(summaries: List[dict], plan: dict) -> Path:
    rows_html = []
    cards_html = []
    for s in summaries:
        cat = "front" if s["has_front_blocker"] else "struct"
        blk = ", ".join(f"{b['short']} ({b['frac']:.0%})" for b in s["primary_blockers"]) or "structure only"
        st_m = s["metrics"].get("structure_only") or {}
        occ_m = s["metrics"].get("front_occluded") or {}
        loc_str = " / ".join(f"{k}:{v}" for k, v in s["local_counts"].items())
        st_px = st_m.get("px_in_back", "-")
        occ_px = (f"unblk:{occ_m.get('px_unblocked', '-')} blk:{occ_m.get('px_blocked', '-')} "
                  f"out:{occ_m.get('px_outside_ring', '-')}" if occ_m else "-")
        card_id = f"{s['cam']}__{s['slot']}"
        rows_html.append(
            f"<tr data-cam='{s['cam']}' data-cat='{cat}'>"
            f"<td><a href='#{card_id}'>{s['cam']}</a></td>"
            f"<td><b><a href='#{card_id}'>{s['slot']}</a></b></td>"
            f"<td>{blk}</td>"
            f"<td>{loc_str}</td>"
            f"<td>{st_px}</td>"
            f"<td>{occ_px}</td>"
            f"</tr>"
        )
        cards_html.append(
            f"<section class='card' id='{card_id}' data-cam='{s['cam']}' data-cat='{cat}'>"
            f"<h3>{s['cam']} — {s['slot']} <span class='tag'>{blk}</span></h3>"
            f"<img loading='lazy' src='{s['card']}' alt='{card_id}'/>"
            f"</section>"
        )

    plan_items = "".join(
        f"<li><code>{r['match']}</code> (yt: <code>{r['youtube']}</code>) — helps {r['cells_helped']} cells: "
        f"{', '.join(r['sample_cells'])}</li>"
        for r in plan.get("recommended_downloads", [])
    )

    html = f"""<!doctype html>
<html><head><meta charset='utf-8'>
<title>2025hop REEF Back-Face Occlusion Atlas</title>
<style>
  body {{ font-family: system-ui, sans-serif; background: #111418; color: #e6edf3; margin: 20px; }}
  a {{ color: #58a6ff; text-decoration: none; }}
  .controls button {{ margin-right: 6px; padding: 6px 12px; background: #21262d; color: #e6edf3;
                      border: 1px solid #30363d; border-radius: 6px; cursor: pointer; }}
  .controls button.active {{ background: #1f6feb; border-color: #388bfd; }}
  table {{ border-collapse: collapse; margin: 16px 0; font-size: 13px; width: 100%; max-width: 1200px; }}
  th, td {{ border: 1px solid #30363d; padding: 5px 8px; text-align: left; }}
  th {{ background: #161b22; }}
  .card {{ margin: 24px 0; padding: 12px; background: #161b22; border: 1px solid #30363d; border-radius: 8px; }}
  .card img {{ max-width: 100%; height: auto; display: block; border-radius: 4px; }}
  .tag {{ font-weight: normal; font-size: 13px; color: #9ecbff; margin-left: 8px; }}
  details {{ background: #161b22; padding: 10px 14px; border: 1px solid #30363d; border-radius: 8px; max-width: 1200px; }}
</style></head><body>
<h1>2025hop REEF Back-Face Occlusion Atlas</h1>
<p>Local videos indexed: <b>{plan['local_videos']}</b> &middot;
   Cells met (&ge;{plan['target_per_cell']} clean): <b>{plan['cells_met_locally']}/{plan['total_cells']}</b> &middot;
   Extra matches needed for full coverage: <b>{plan['extra_matches_needed']}</b></p>
<div class='controls'>
  <button class='active' onclick="filt('all','all',this)">All ({len(summaries)})</button>
  <button onclick="filt('corner_left','all',this)">corner_left (Blue)</button>
  <button onclick="filt('corner_right','all',this)">corner_right (Red)</button>
  <button onclick="filt('main','all',this)">main</button>
  <button onclick="filt('all','front',this)">Front-coral + structure</button>
  <button onclick="filt('all','struct',this)">Reef structure only</button>
</div>
<details style='margin-top:12px'><summary>Minimal extra matches to download ({plan['extra_matches_needed']} matches)</summary>
<ol>{plan_items}</ol></details>
<table>
  <thead><tr><th>Camera</th><th>Back Slot</th><th>Blocker(s)</th><th>Local Counts</th>
  <th>Struct-Only Bright px</th><th>Front-Blocked Bright px</th></tr></thead>
  <tbody>{''.join(rows_html)}</tbody>
</table>
{''.join(cards_html)}
<script>
function filt(cam, cat, btn) {{
  document.querySelectorAll('.controls button').forEach(b => b.classList.remove('active'));
  btn.classList.add('active');
  document.querySelectorAll('[data-cam]').forEach(el => {{
    const okCam = cam === 'all' || el.dataset.cam === cam;
    const okCat = cat === 'all' || el.dataset.cat === cat;
    el.style.display = (okCam && okCat) ? '' : 'none';
  }});
}}
</script></body></html>"""
    out = ATLAS_DIR / "index.html"
    out.write_text(html)
    return out


# ---------------------------------------------------------------- CLI


def cmd_plan(args) -> None:
    gt_all = load_gt_all()
    local = local_video_map()
    _, _, specs = build_back_specs(args.cameras)
    plan = greedy_download_plan(gt_all, specs, set(local), target_per_cell=args.target,
                                max_confounders=args.max_confounders)
    ATLAS_DIR.mkdir(parents=True, exist_ok=True)
    (ATLAS_DIR / "download_plan.json").write_text(json.dumps(plan, indent=1))
    print(f"Specs: {len(specs)} back slots across {args.cameras}")
    print(f"Local videos: {plan['local_videos']} | Cells met (>={args.target} clean): "
          f"{plan['cells_met_locally']}/{plan['total_cells']}")
    if plan["cells_zero_locally"]:
        print(f"Cells with 0 clean local examples ({len(plan['cells_zero_locally'])}): "
              + ", ".join(plan["cells_zero_locally"][:15]))
    print(f"Minimal extra matches needed: {plan['extra_matches_needed']}")
    for r in plan["recommended_downloads"]:
        print(f"  {r['match']:14s} yt={r['youtube']}  helps={r['cells_helped']:2d}  "
              + ", ".join(r["sample_cells"][:5]))


def cmd_build(args) -> None:
    t0 = time.time()
    gt_all = load_gt_all()
    local = local_video_map()
    slots, offsets, specs = build_back_specs(args.cameras)
    views = E.base_views()

    matches = sorted(local) if not args.matches else [m for m in args.matches if m in local]
    print(f"Extracting aligned snapshots from {len(matches)} local videos...")
    jobs = [(m, str(local[m]), args.force_extract) for m in matches]
    snap_records = {}
    if len(jobs) > 1 and args.jobs > 1:
        with ProcessPoolExecutor(max_workers=min(args.jobs, len(jobs))) as ex:
            for mk, rec in ex.map(extract_match_snapshots, jobs):
                snap_records[mk] = rec
    else:
        for j in jobs:
            mk, rec = extract_match_snapshots(j)
            snap_records[mk] = rec

    n_auto = sum(1 for r in snap_records.values() if "auto" in r["snaps"])
    n_fin = sum(1 for r in snap_records.values() if "final" in r["snaps"])
    print(f"Snapshots ready in {time.time() - t0:.1f}s: {n_auto}/{len(matches)} AUTO, "
          f"{n_fin}/{len(matches)} FINAL")

    # Precompute projected polygons per camera
    polys_by_cam = {
        c: {i: rr.silhouette(views[c], s, offsets=offsets) for i, s in enumerate(slots)}
        for c in args.cameras
    }

    summaries = []
    for sp in specs:
        summaries.append(render_slot_card(sp, gt_all, snap_records, polys_by_cam[sp.cam]))

    plan = greedy_download_plan(gt_all, specs, set(local), target_per_cell=args.target,
                                max_confounders=args.max_confounders)
    ATLAS_DIR.mkdir(parents=True, exist_ok=True)
    (ATLAS_DIR / "summary.json").write_text(json.dumps(summaries, indent=1))
    (ATLAS_DIR / "download_plan.json").write_text(json.dumps(plan, indent=1))
    idx_path = write_html_index(summaries, plan)
    print(f"Rendered {len(summaries)} cards -> {idx_path} ({time.time() - t0:.1f}s total)")


def cmd_download(args) -> None:
    import os
    import yt_dlp
    from web.ytdlp_cookies import with_cookies

    deno = os.path.expanduser("~/.deno/bin")
    if os.path.isdir(deno) and deno not in os.environ.get("PATH", "").split(os.pathsep):
        os.environ["PATH"] = deno + os.pathsep + os.environ.get("PATH", "")

    gt_all = load_gt_all()
    local = local_video_map()
    if args.matches:
        todo = [(m, gt_all[m]["youtube"]) for m in args.matches if m in gt_all and gt_all[m].get("youtube")]
    else:
        _, _, specs = build_back_specs(args.cameras)
        plan = greedy_download_plan(gt_all, specs, set(local), target_per_cell=args.target,
                                    max_confounders=args.max_confounders)
        todo = [(r["match"], r["youtube"]) for r in plan["recommended_downloads"]]

    if not todo:
        print("All target cells are already covered locally; nothing to download.")
        return
    print(f"Downloading {len(todo)} matches into {PRIOR_DIR}...")
    PRIOR_DIR.mkdir(parents=True, exist_ok=True)
    ok_count = 0
    for i, (key, yt) in enumerate(todo, 1):
        out = PRIOR_DIR / f"{key}.mp4"
        if out.exists() and out.stat().st_size > 1_000_000:
            print(f"[{i}/{len(todo)}] {key} already on disk")
            ok_count += 1
            continue
        opts = with_cookies({
            "format": ("bestvideo[height<=1080]+bestaudio[ext=m4a]/"
                       "bestvideo[height<=1080]+bestaudio/best[height<=1080]/best"),
            "format_sort": ["res:1080", "vcodec:h264"],
            "merge_output_format": "mp4",
            "outtmpl": str(out),
            "quiet": True, "no_warnings": True, "noprogress": True,
        })
        for attempt in range(3):
            try:
                with yt_dlp.YoutubeDL(opts) as ydl:
                    ydl.download([f"https://www.youtube.com/watch?v={yt}"])
                print(f"[{i}/{len(todo)}] {key} <- {yt}", flush=True)
                ok_count += 1
                break
            except Exception as e:
                print(f"[{i}/{len(todo)}] {key} attempt {attempt + 1} failed: {e}", flush=True)
                if attempt < 2:
                    time.sleep(5 * (attempt + 1))
    print(f"Downloaded {ok_count}/{len(todo)} matches.")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("plan", "download", "build"):
        p = sub.add_parser(name)
        p.add_argument("--cameras", nargs="+", default=list(E.CAMERAS), choices=list(E.CAMERAS))
        p.add_argument("--target", type=int, default=3, help="clean examples desired per state cell")
        p.add_argument("--max-confounders", type=int, default=1)
        if name in ("download", "build"):
            p.add_argument("--matches", nargs="*", help="subset of match keys")
        if name == "build":
            p.add_argument("--force-extract", action="store_true")
            p.add_argument("--jobs", type=int, default=4)
    args = ap.parse_args()
    {"plan": cmd_plan, "download": cmd_download, "build": cmd_build}[args.cmd](args)


if __name__ == "__main__":
    main()
