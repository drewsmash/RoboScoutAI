#!/usr/bin/env python3
"""2025 REEFSCAPE CORAL scoring events from real broadcast footage (2025hop).

For every CORAL TBA says ended up on a REEF branch: WHEN it was placed (video
time and match clock) and WHICH robot placed it. Reads every slot at 10 Hz in
all three camera panels (web/field/reef_reader.py), solves one change point
per slot inside the window TBA allows (web/field/reef_timeline.py), and
attributes it to the robot in front of the face (our stored replay tracks).

  # 1. per-(camera, REEF, level) pixel offsets, fitted at the end-of-AUTO and
  #    end-of-match instants (leave-one-match-out sets for honest validation)
  .venv/bin/python scripts/reef_events.py fit-offsets
  # 2. reads (cached) + solve + attribution + validation, all four matches
  .venv/bin/python scripts/reef_events.py run --all
  # one match, re-reading the video
  .venv/bin/python scripts/reef_events.py run 2025hop_qm2 --reread

Writes data/prior_years/2025hop/reef_events/<match>.json (events + per-slot
diagnostics), reads cache in reef_events/cache/<match>.npz, and
reef_events/validation.json.

CPU only (OpenCV decode + NumPy).
"""
from __future__ import annotations

import argparse
from typing import Optional
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from web.field import reef_attribution as ra  # noqa: E402
from web.field import reef_geometry as rgeo  # noqa: E402
from web.field import reef_reader as rr  # noqa: E402
from web.field import reef_timeline as rt  # noqa: E402
from web.field.calibration import CameraCalibration  # noqa: E402
from web.field.field_model import FieldModel  # noqa: E402

EVENT = "2025hop"
SEASON = "2025-reefscape-welded"
U = ROOT / "web/uploads"
OUT = ROOT / f"data/prior_years/{EVENT}/reef_events"
CACHE = OUT / "cache"
OFFSETS = OUT / "offsets.json"
EMP_MASKS_LOO = OUT / "empirical_masks_loo.npz"
EMP_MASKS_ALL = OUT / "empirical_masks_all.npz"
SNAP_DIR = ROOT / f"data/prior_years/{EVENT}/occlusion_atlas/snapshots"
CALIBS = {
    "main": U / "calibration_2025hop_main__20261111-230036-747550.json",
    "corner_left": U / "calibration_2025hop_corner_left__20261112-002007-907170.json",
    "corner_right": U / "calibration_2025hop_corner_right__20261112-002007-908074.json",
}
REEF_CAMS = {"corner_left": "blue", "corner_right": "red"}
CAMERAS = ("main", "corner_left", "corner_right")
LAYOUT = U / "composite_layout_2025hop.json"
MATCHES = {
    "2025hop_qm1": None,
    "2025hop_qm2": "b170dc9e-4012-4076-b839-4a09eacda33f",
    "2025hop_qm3": "4ca89189-454b-463a-b0f5-a9ccfe64ac75",
    "2025hop_qm4": "568d7ea8-90f3-48f3-a30e-b1bcf78a8885",
}
CLOCK_CACHE = {   # web/uploads clock-scan cache (sample step 15, overhead 723)
    "2025hop_qm1": U / "clockscan_2fb44c6365aa636d01c8790c8a613705.json",
    "2025hop_qm2": U / "clockscan_eea39546220cd3665113b9a0aba15726.json",
    "2025hop_qm3": U / "clockscan_a534615452a858ac35e5e56206d171d2.json",
    "2025hop_qm4": U / "clockscan_0ca9fce78ea4f93d393f93cef36d0c74.json",
}
GT_DIR = ROOT / "data/eval/ground_truth"
FPS = 30000 / 1001
SAMPLE_STEP = 3                     # every 3rd source frame = 10 Hz
RING_GAIN = 0.5
# Back-face silhouettes are dilated by this many pixels in the overlap count.
# Main sees the REEF obliquely, so the next face's CORAL sticks out sideways
# right beside the front slots (qm3: B-L3 read as C-L3 for 40 s); the REEF
# cams look straight down the REEF, where back faces sit directly behind.
BACK_PAD = {"main": 5, "corner_left": 2, "corner_right": 2}


def geometry(view, slots, offsets, fit: bool = False) -> list:
    """build_geometry with this event's per-camera back-face padding (none
    when fitting the offsets: the fit aligns plain silhouettes)."""
    return rr.build_geometry(view, slots, offsets=offsets,
                             back_pad_px=0 if fit else BACK_PAD.get(view.camera, 0))
LAYOUT_CODE = {"standard": 0, "endgame": 1, "other": 2}
READS_VERSION = 6                    # 2: + layered reads; 3: strict white + algae growth; 4: tilted L4; 5: empirical Noisy-OR masks + per-slot algae mask; 6: CORAL rest pose fitted to the image + CAMERA_CORRECTIONS
# ALGAE balls look 2-3x larger in the REEF cams; their pale highlights and
# logo pass even the strict white test, so the ALGAE mask is grown there (for
# back L2/L3 slots only; L4 and front slots use raw algae).
LAYER_ALGAE_DILATE = {"main": 0, "corner_left": 15, "corner_right": 15}


def video_path(match: str) -> Path:
    return ROOT / f"data/test_footage/{match}.mp4"


# ---------------------------------------------------------------- setup


# Pose corrections to the 2025hop calibrations, for the REEF work only (the
# saved calibrations are untouched): rr.corrected_calibration arguments.
# Fitted jointly with the CORAL rest pose (reef_geometry) to where the white
# CORAL actually is in qm1-4 (segmented CORAL endpoints, all levels) and to
# the measured L4 pipe tops of the empty REEF. The REEF cams' calibrations
# were solved from distant field tags and put the nearby REEF 10-25 px too
# high, most on the faces nearest the camera: the fit raises the red REEF
# camera 0.28 m and turns both REEF cams down 2-3 degrees; main only needs a
# 1.6 % zoom. After it the L4 CORAL endpoints are within ~6 px in all three
# cameras and the L4 pipe tops within ~3 px in the REEF cams.
CAMERA_CORRECTIONS = {
    "main": {"rot_deg": (0.074, 0.0, -0.025), "focal_scale": 1.0157},
    "corner_left": {"rot_deg": (1.986, -0.367, 0.083), "centre_shift_m": (-0.313, -0.034, 0.045)},
    "corner_right": {"rot_deg": (3.279, -1.504, 0.045), "centre_shift_m": (-0.029, 0.097, 0.284)},
}


def load_calibs(corrected: bool = True) -> dict:
    out = {}
    for k, p in CALIBS.items():
        d = json.loads(p.read_text())
        c = CameraCalibration.from_json(d.get("calibration") or d)
        if corrected and k in CAMERA_CORRECTIONS:
            c = rr.corrected_calibration(c, **CAMERA_CORRECTIONS[k])
        out[k] = c
    return out


def base_views() -> dict:
    layout = json.loads(LAYOUT.read_text())
    return {v.name: v for v in rr.views_from_layout(layout, load_calibs(), REEF_CAMS)}


def standard_seam_x(views) -> float:
    v = views["corner_left"]
    return v.origin[0] + v.size[0] - 5


def slots_and_faces():
    field = FieldModel.load(SEASON)
    return rgeo.coral_slots(field), rgeo.reef_faces(field), rgeo.trough_zones(field)


def load_gt(match: str) -> dict:
    return json.loads((ROOT / f"data/prior_years/{EVENT}/reef_gt.json").read_text())[match]


def load_replay(match: str):
    rid = MATCHES.get(match)
    if not rid:
        return None
    return json.loads((ROOT / f"web/replays/{rid}/meta.json").read_text())


def periods_from_clock(samples, fps: float = FPS) -> dict:
    """AUTO / TELEOP frames from the cached scoreboard-clock OCR samples
    [(frame, seconds or None)], with the pipeline's conventions: start = the
    last sample still showing the first value before the countdown moves (true
    AUTO start backed off to 0:15), AUTO end = last "1" sample + 1 s, TELEOP
    end = first "0" sample."""
    s = [(f, v) for f, v in samples if v is not None]
    i = next(k for k, (f, v) in enumerate(s) if 12 <= v <= 15
             and any(v2 < v for _, v2 in s[k + 1:k + 4]))
    while i + 1 < len(s) and s[i + 1][1] == s[i][1]:
        i += 1
    auto_start_f, auto_start_v = s[i]
    j = i
    while j + 1 < len(s) and s[j + 1][1] <= s[j][1] and s[j + 1][1] <= 15:
        j += 1
    auto_end = s[j][0] + int(round(s[j][1] * fps))
    k = next(n for n in range(j + 1, len(s)) if s[n][1] >= 130)
    while k + 1 < len(s) and s[k + 1][1] == s[k][1]:
        k += 1
    tele_start_f, tele_start_v = s[k]
    e = next(n for n in range(k + 1, len(s)) if s[n][1] == 0)
    return {"auto": {"start_frame": auto_start_f, "start_seconds": auto_start_v,
                     "true_start_frame": auto_start_f - int(round((15 - auto_start_v) * fps)),
                     "end_frame": auto_end},
            "teleop": {"start_frame": tele_start_f, "start_seconds": tele_start_v,
                       "end_frame": s[e][0]},
            "source": "clock_cache"}


def match_periods(match: str, replay=None) -> tuple:
    """(rt.Periods, info dict). Replay periods when there is a replay, else
    the clock cache."""
    info = None
    if replay is not None:
        per = {p["label"]: p for p in replay["summary"]["periods"]}
        info = {"auto": per["auto"], "teleop": per["teleop"], "source": "replay"}
    else:
        info = periods_from_clock(json.loads(CLOCK_CACHE[match].read_text()))
    a, tp = info["auto"], info["teleop"]
    a_start = a.get("true_start_frame") or (a["start_frame"] - int(round((15 - a["start_seconds"]) * FPS)))
    t_start = tp["start_frame"] - int(round((135 - tp["start_seconds"]) * FPS))
    cmap = None
    if match in CLOCK_CACHE and CLOCK_CACHE[match].exists():
        cmap = rt.ClockMap(json.loads(CLOCK_CACHE[match].read_text()), FPS)
    p = rt.Periods(auto_start=a_start / FPS, auto_end=a["end_frame"] / FPS,
                   teleop_start=t_start / FPS, match_end=tp["end_frame"] / FPS, fps=FPS,
                   clock_map=cmap)
    return p, info


def load_offsets(match: str, mode: str = "loo") -> dict:
    if not OFFSETS.exists():
        return {}
    d = json.loads(OFFSETS.read_text())
    if mode == "loo" and match in d.get("loo", {}):
        return {k: tuple(v) for k, v in d["loo"][match].items() if not k.startswith("_")}
    return {k: tuple(v) for k, v in d.get("all", {}).items() if not k.startswith("_")}


def load_emp_masks(mode: str = "loo") -> Optional[dict]:
    """Load per-camera EmpiricalMasks for ``mode`` ('loo' = trained excluding
    MATCHES qm1..qm4, 'all' = all snapshots, 'none' = disabled)."""
    if mode == "none":
        return None
    p = EMP_MASKS_LOO if mode == "loo" else EMP_MASKS_ALL
    if not p.exists():
        return None
    return rr.load_empirical_masks(p)


def build_view_layers(view, slots, offsets: dict, emp_masks: Optional[dict]) -> rr.Layers:
    if emp_masks and view.camera in emp_masks:
        return rr.build_layers_empirical(view, slots, emp_masks[view.camera], offsets=offsets)
    return rr.build_layers(view, slots, offsets=offsets)


def _layer_dilate_px_mask(L: rr.Layers, view, slots) -> np.ndarray:
    """Bool (P,): pixels whose slot is a back-face L2/L3 slot (which need
    expanded ALGAE masking; L4 and front slots use raw ALGAE)."""
    if not len(L.pix):
        return np.zeros(0, bool)
    slot_is_back_l23 = np.array([is_back(view, slots[si]) for si in L.slot_idx], bool)
    return slot_is_back_l23[L.group_of[L.gid]]


def endgame_views(views: dict, reg: dict) -> dict:
    """Narrowed REEF-cam views from a saved registration
    {cam: {"panel": [x0, x1], "y": y0, "h": h, "M": 2x3}}."""
    out = {}
    for cam, r in (reg or {}).items():
        x0, x1 = r["panel"]
        out[cam] = views[cam].with_panel("@endgame", (x0, r["y"]), (x1 - x0, r["h"]),
                                         np.asarray(r["M"], float))
    return out


def register_endgame(views: dict, pre: np.ndarray, post: np.ndarray, lay: dict) -> dict:
    """Register both narrowed REEF-cam panels against the last standard frame.
    A camera whose fit looks wrong (few inliers, scale far from a pure re-crop)
    is dropped for the endgame stretch."""
    out = {}
    for cam, key in (("corner_left", "left_panel"), ("corner_right", "right_panel")):
        v = views[cam]
        x0, x1 = lay[key]
        y0, h = v.origin[1], v.size[1]
        reg = rr.register_panel(v.crop(pre), post[y0:y0 + h, x0:x1], v.mask_image())
        if reg is None or reg["inliers"] < 80 or not (1.0 < reg["scale"] < 1.3) or reg["rms_px"] > 2.5:
            print(f"  endgame registration for {cam} rejected: {reg and {k: reg[k] for k in ('inliers', 'scale', 'rms_px')}}")
            continue
        out[cam] = {"panel": [int(x0), int(x1)], "y": int(y0), "h": int(h),
                    "M": np.asarray(reg["M"]).tolist(),
                    **{k: reg[k] for k in ("inliers", "matches", "scale", "rot_deg", "rms_px")}}
    return out


# ---------------------------------------------------------------- trough geometry


def trough_geometry(view, zones, faces, slots, offsets) -> list:
    """SlotGeom-like reads of each visible face's L1 trough: the projected
    trough box minus every branch slot's silhouette and the banners."""
    W, H = view.size
    cam = view.cam_pos
    face_by_tag = {f.tag_id: f for f in faces}
    occupied = np.zeros((H, W), np.uint8)
    for s in slots:
        p = rr.silhouette(view, s, offsets=offsets)
        if p is not None:
            cv2.fillPoly(occupied, [np.round(p).astype(np.int32)], 1)
    occupied = cv2.dilate(occupied, np.ones((5, 5), np.uint8)) > 0
    banner = view.mask_image()
    out = []
    for zi, z in enumerate(zones):
        f = face_by_tag[z.tag_id]
        fac = rgeo.facing(f, cam)
        if fac < 0.3:
            continue
        off = (offsets or {}).get(f"{view.camera}/{z.alliance}/L2")
        uv, ok = view.project(z.corners, off)
        if not ok.all():
            continue
        if uv[:, 0].min() < 0 or uv[:, 1].min() < 0 or uv[:, 0].max() >= W or uv[:, 1].max() >= H:
            continue
        hull = cv2.convexHull(uv.astype(np.float32)).reshape(-1, 2).astype(np.float64)
        x0, y0 = (int(np.floor(v)) for v in hull.min(0))
        x1, y1 = (int(np.ceil(v)) + 1 for v in hull.max(0))
        x1, y1 = min(x1, W), min(y1, H)          # a hull on the last row/column
        m = np.zeros((y1 - y0, x1 - x0), np.uint8)
        cv2.fillPoly(m, [np.round(hull - [x0, y0]).astype(np.int32)], 1)
        keep = (m > 0) & ~occupied[y0:y1, x0:x1] & ~banner[y0:y1, x0:x1]
        if keep.sum() < 30:
            continue
        wgt = keep.astype(np.float32)
        out.append(rr.SlotGeom(
            idx=zi, key=f"{z.alliance}_{z.letters}_L1", view=view.name, facing=fac, depth=0.0,
            poly=hull, x0=x0, y0=y0, x1=x1, y1=y1, core=keep, weight=wgt,
            ring=np.zeros_like(keep), area=float(m.sum()), eff=float(keep.sum() / max(m.sum(), 1)),
            masked_frac=0.0, valid=min(1.0, fac), samples=np.zeros((0, 2))))
    return out


# ---------------------------------------------------------------- reads


def read_match(match: str, offsets: dict, step: int = SAMPLE_STEP,
               emp_masks: Optional[dict] = None, masks_mode: str = "none") -> dict:
    """Decode the whole video once; read every slot and trough in every
    panel at every ``step``-th frame."""
    cv2.setNumThreads(2)
    views = base_views()
    slots, faces, zones = slots_and_faces()
    N, Z = len(slots), len(zones)
    seam_x = standard_seam_x(views)
    geo_std = {n: geometry(v, slots, offsets) for n, v in views.items()}
    tro_std = {n: trough_geometry(v, zones, faces, slots, offsets) for n, v in views.items()}
    lay_std = {n: build_view_layers(v, slots, offsets, emp_masks) for n, v in views.items()}
    dil_px = {(n, "std"): _layer_dilate_px_mask(lay_std[n], views[n], slots) for n in CAMERAS}
    lay_eg = {}
    geo_eg, tro_eg, reg, egviews = {}, {}, None, {}
    tries, next_try = 0, 0
    cap = cv2.VideoCapture(str(video_path(match)))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    T = (total + step - 1) // step
    arr = {c: {"f_in": np.full((T, N), np.nan, np.float32),
               "f_ring": np.full((T, N), np.nan, np.float32),
               "algae": np.full((T, N), np.nan, np.float32),
               "valid": np.zeros((T, N), np.float32),
               "trough": np.full((T, Z), np.nan, np.float32)} for c in CAMERAS}
    # Layered reads (per pixel group): usable, white, and white that stays white.
    larr = {(c, "std"): {k: np.zeros((T, lay_std[c].n_groups), np.uint16) for k in ("u", "w", "p")}
            for c in CAMERAS}
    pbuf = {(c, "std"): rr.PersistBuffer(lay_std[c]) for c in CAMERAS}
    frames = np.zeros(T, np.int32)
    layout = np.full(T, 2, np.int8)
    last_std = None
    t0 = time.time()
    n = 0
    for fi in range(total):
        if not cap.grab():
            break
        if fi % step:
            continue
        ok, im = cap.retrieve()
        if not ok:
            continue
        lay = rr.detect_layout(im, seam_x)
        frames[n] = fi
        layout[n] = LAYOUT_CODE[lay["layout"]]
        active = {}
        if lay["layout"] == "standard":
            last_std = im
            active = {c: (views[c], geo_std[c], tro_std[c]) for c in CAMERAS}
        elif lay["layout"] == "endgame":
            # Register the narrowed panels against the last standard frame;
            # a failed try (e.g. a pre-match graphic that looks like the
            # endgame row) is retried 3 s later, up to 20 times.
            if (len(reg or {}) < 2 and last_std is not None and n >= next_try and tries < 20):
                tries += 1
                got = register_endgame(views, last_std, im, lay)
                if len(got) > len(reg or {}):
                    reg = got
                    egviews = endgame_views(views, reg)
                    geo_eg = {c: geometry(v, slots, offsets) for c, v in egviews.items()}
                    lay_eg = {c: build_view_layers(v, slots, offsets, emp_masks) for c, v in egviews.items()}
                    for c in lay_eg:
                        larr[(c, "eg")] = {k: np.zeros((T, lay_eg[c].n_groups), np.uint16)
                                           for k in ("u", "w", "p")}
                        pbuf[(c, "eg")] = rr.PersistBuffer(lay_eg[c])
                        dil_px[(c, "eg")] = _layer_dilate_px_mask(lay_eg[c], egviews[c], slots)
                    tro_eg = {c: trough_geometry(v, zones, faces, slots, offsets) for c, v in egviews.items()}
                    print(f"  {match}: endgame layout at frame {fi} ({fi / FPS:.1f} s); panels "
                          + ", ".join(f"{c} {r['panel']} scale {r['scale']:.3f} inl {r['inliers']}"
                                      for c, r in reg.items()))
                next_try = n + 30
            active = {"main": (views["main"], geo_std["main"], tro_std["main"])}
            for c in geo_eg:
                active[c] = (egviews[c], geo_eg[c], tro_eg[c])
        for c, (v, geoms, troughs) in active.items():
            white, algae, pipe, wstrict = rr.colour_maps(v.crop(im), purple=True)
            lk = (c, "std") if v.name == c else (c, "eg")
            L = lay_std[c] if lk[1] == "std" else lay_eg[c]
            ad = LAYER_ALGAE_DILATE.get(c, 0)
            lw, lu_dil = rr.layer_maps(wstrict, algae, pipe, ad)
            if ad > 0:
                _, lu_raw = rr.layer_maps(wstrict, algae, pipe, 0)
                wpx, upx_dil = rr.layer_pixels(L, lw, lu_dil)
                _, upx_raw = rr.layer_pixels(L, lw, lu_raw)
                upx = np.where(dil_px[lk], upx_dil, upx_raw)
            else:
                wpx, upx = rr.layer_pixels(L, lw, lu_dil)
            larr[lk]["u"][n], larr[lk]["w"][n] = rr.layer_counts(L, wpx, upx)
            for n0, pw in pbuf[lk].push(n, wpx, upx):
                larr[lk]["p"][n0] = pw
            f_in, f_ring = rr.read_white(white, geoms)
            idx = [g.idx for g in geoms]
            arr[c]["f_in"][n, idx] = f_in
            arr[c]["f_ring"][n, idx] = f_ring
            arr[c]["algae"][n, idx] = rr.read_fraction(algae, geoms)
            arr[c]["valid"][n, idx] = [g.valid for g in geoms]
            if troughs:
                tf, _ = rr.read_white(white, troughs)
                arr[c]["trough"][n, [g.idx for g in troughs]] = tf
        n += 1
        if n % 500 == 0:
            print(f"  {match}: {n}/{T} samples, {time.time() - t0:.0f} s")
    cap.release()
    for lk, b in pbuf.items():
        for n0, pw in b.flush():
            larr[lk]["p"][n0] = pw
    out = {"frames": frames[:n], "layout": layout[:n],
           "slot_keys": np.array([s.key for s in slots]),
           "trough_keys": np.array([f"{z.alliance}_{z.letters}" for z in zones]),
           "endgame_reg": json.dumps(reg or {}), "offsets": json.dumps(offsets),
           "masks_mode": np.array(masks_mode if emp_masks else "none")}
    for c in CAMERAS:
        for k, a in arr[c].items():
            out[f"{c}__{k}"] = a[:n]
    for (c, lay), d in larr.items():
        for k, a in d.items():
            out[f"{c}__lay_{lay}_{k}"] = a[:n]
    out["version"] = np.array(READS_VERSION)
    print(f"  {match}: {n} samples in {time.time() - t0:.0f} s")
    return out


def cached_reads(match: str, offsets: dict, reread: bool = False,
                 masks_mode: str = "loo") -> dict:
    CACHE.mkdir(parents=True, exist_ok=True)
    emp_masks = load_emp_masks(masks_mode)
    eff_mode = masks_mode if emp_masks else "none"
    p = CACHE / f"{match}.npz"
    if p.exists() and not reread:
        d = dict(np.load(p, allow_pickle=False))
        same_off = json.loads(str(d["offsets"])) == {k: list(v) for k, v in offsets.items()}
        same_masks = str(d.get("masks_mode", "none")) == eff_mode
        if same_off and same_masks and int(d.get("version", 0)) == READS_VERSION:
            return d
        print(f"  {match}: offsets/masks/reads version changed, re-reading")
    d = read_match(match, offsets, emp_masks=emp_masks, masks_mode=eff_mode)
    np.savez_compressed(p, **d)
    return dict(np.load(p, allow_pickle=False))


# ---------------------------------------------------------------- post-processing


PRE_MATCH_S = 10.0       # reads used before AUTO starts (an empty REEF)
POST_MATCH_S = 4.0       # and after the buzzer (then: replays, field reset crews)


def postprocess(reads: dict, tracks, offsets: dict, periods: "rt.Periods | None" = None) -> dict:
    """Scores, weights (occlusion + whole-face flags) and the fused series.
    With ``periods``, samples outside [AUTO start - PRE_MATCH_S, match end +
    POST_MATCH_S] get weight 0."""
    views = base_views()
    slots, faces, _ = slots_and_faces()
    reg = json.loads(str(reads["endgame_reg"]))
    egv = endgame_views(views, reg)
    geo = {("std", c): geometry(views[c], slots, offsets) for c in CAMERAS}
    for c, v in egv.items():
        geo[("eg", c)] = geometry(v, slots, offsets)
    frames = reads["frames"]
    layout = reads["layout"]
    T, N = len(frames), len(slots)
    face_of = []
    for s in slots:
        face_of.append(next(i for i, f in enumerate(faces) if f.alliance == s.alliance and s.branch in f.letters))
    scores, weights, occl, faceflag, algae_occ = {}, {}, {}, {}, {}
    for c in CAMERAS:
        f_in, f_ring, valid = reads[f"{c}__f_in"], reads[f"{c}__f_ring"], reads[f"{c}__valid"]
        s = rr.slot_score(f_in, f_ring, ring_gain=RING_GAIN)
        # An "empty" read through an ALGAE ball says nothing about the CORAL behind it.
        behind_algae = (np.nan_to_num(reads[f"{c}__algae"]) >= rr.ALGAE_OCCLUDE) & (np.nan_to_num(s) < rt.LLR_CENTER)
        pref = np.array([rr.camera_preference(views[c], sl) for sl in slots], np.float32)
        occ = np.zeros((T, N), bool)
        if tracks is not None:
            for t in range(T):
                if layout[t] == 2:
                    continue
                key = ("std", c) if layout[t] == 0 else ("eg", c)
                if key not in geo:
                    continue
                v = views[c] if key[0] == "std" else egv[c]
                robots = [xy for (_, _, _, xy) in tracks.at(float(frames[t]))]
                fl = rr.occlusion_flags(v, geo[key], robots)
                if fl.any():
                    occ[t, [g.idx for g, o in zip(geo[key], fl) if o]] = True
        ok = valid > 0
        jumps = rr.face_change_flags(np.nan_to_num(s), ok & ~occ, face_of)
        w = valid * pref * (~occ) * (~behind_algae) * np.where(jumps, rr.FACE_JUMP_WEIGHT, 1.0)
        w = np.where(ok, w, 0.0).astype(np.float32)
        if periods is not None:
            tt = frames / FPS
            live = (tt >= periods.auto_start - PRE_MATCH_S) & (tt <= periods.match_end + POST_MATCH_S)
            w[~live] = 0.0
        scores[c], weights[c], occl[c], faceflag[c], algae_occ[c] = s, w, occ, jumps, behind_algae
    fused, wsum = rr.fuse(scores, weights)
    # Per-slot view summary from the standard layout.
    std = layout == 0
    best_valid = np.zeros(N)
    cams = [[] for _ in range(N)]
    for c in CAMERAS:
        v = reads[f"{c}__valid"][std]
        med = np.median(v, axis=0) if len(v) else np.zeros(N)
        for n in range(N):
            if med[n] > 0:
                cams[n].append(c)
        best_valid = np.maximum(best_valid, med)
    return {"scores": scores, "weights": weights, "occluded": occl, "face_flags": faceflag,
            "behind_algae": algae_occ,
            "fused": fused, "fused_w": wsum, "best_valid": best_valid, "cams": cams,
            "face_of": face_of}


# ---------------------------------------------------------------- back faces (layered reads)


BACK_LEVELS = ("L2", "L3")
BACK_ITERATIONS = 2          # solve front -> back given states -> all -> again
BASELINE_MIN = 5             # samples needed for a slot's own empty-REEF baseline


def is_back(view, slot) -> bool:
    """L2/L3 on a face turned away from this camera (read through the REEF)."""
    return slot.level in BACK_LEVELS and rgeo.facing(slot, view.cam_pos) <= rr.FACING_MIN


def state_matrix(t: np.ndarray, sols, keys, periods: rt.Periods) -> np.ndarray:
    """(T, N) bool: slot n is (or may be) full at sample t, from solved slots.
    A timed slot is full from its fill time (until its removal); a slot TBA
    says filled but with no time is treated as possibly full from its window
    start (masked: its pixels are not trusted as evidence for others)."""
    def g(sol, name):
        return sol[name] if isinstance(sol, dict) else getattr(sol, name)

    full = np.zeros((len(t), len(keys)), bool)
    by = {g(sol, "key"): sol for sol in sols}
    for n, k in enumerate(keys):
        sol = by.get(k)
        if sol is None or g(sol, "case") == "empty":
            continue
        case, fill_t, remove_t = g(sol, "case"), g(sol, "fill_t"), g(sol, "remove_t")
        start = fill_t if fill_t is not None else g(sol, "window")[0]
        end = remove_t if (case == "knocked_off" and remove_t is not None) else np.inf
        if case == "knocked_off" and fill_t is None:
            end = periods.match_end
        full[:, n] = (t >= start) & (t < end)
    return full


def final_post(reads, tracks, offsets, periods, gt, sols) -> dict:
    """Front + back reads with the back-face masks taken from final solutions
    (SlotSolution objects or their JSON), as the renderer needs them."""
    slots, _, _ = slots_and_faces()
    t = reads["frames"] / FPS
    front = postprocess(reads, tracks, offsets, periods)
    full = state_matrix(t, sols, [sl.key for sl in slots], periods)
    emp_masks = load_emp_masks(str(reads.get("masks_mode", "none")))
    return combine(front, back_reads(reads, tracks, offsets, periods, full, gt, emp_masks=emp_masks))


def _layered_role(view, slot, geo_eff: dict, has_emp: bool) -> Optional[str]:
    """Which layered-read role ``slot`` plays in ``view``, or None to keep
    ``build_geometry``'s read:
      'back_l23' : back-face L2/L3 (read through the REEF; robot any_depth)
      'back_l4'  : back-face L4 when empirical masks are active (state-masked)
      'front_emp': front slot dropped by build_geometry or head-on hollow-bore
                   L2/L3 (where excluding purple pipe inside the bore helps)"""
    if is_back(view, slot):
        return "back_l23"
    if not has_emp:
        return None
    fac = rgeo.facing(slot, view.cam_pos)
    if slot.level == "L4" and fac <= rr.FACING_MIN:
        return "back_l4"
    if slot.key not in geo_eff:
        return "front_emp"
    if view.reef_cam_for and slot.level in BACK_LEVELS and fac >= 0.85:
        return "front_emp"
    return None


def back_reads(reads: dict, tracks, offsets: dict, periods: rt.Periods, full: np.ndarray,
               gt: dict, emp_masks: Optional[dict] = None) -> dict:
    """Per-camera (T, N) score and weight for state-masked layered slots:
    always back-face L2/L3, and when ``emp_masks`` is active also back-face L4
    plus dropped/overlapped/hollow-bore front slots. Score = share of usable
    pixels that turn white and stay white for 1 s, less the slot's own
    empty-REEF baseline (its median before its TBA window opens)."""
    views = base_views()
    slots, faces, _ = slots_and_faces()
    reg = json.loads(str(reads["endgame_reg"]))
    egv = endgame_views(views, reg)
    frames, layout = reads["frames"], reads["layout"]
    t = frames / FPS
    T, N = len(frames), len(slots)
    face_of = [next(i for i, f in enumerate(faces) if f.alliance == sl.alliance and sl.branch in f.letters)
               for sl in slots]
    live = (t >= periods.auto_start - PRE_MATCH_S) & (t <= periods.match_end + POST_MATCH_S)
    # Window start per slot (TBA): the slot is surely empty before it.
    win0 = np.full(N, periods.auto_end)
    for n, sl in enumerate(slots):
        if sl.branch in gt["reef"][sl.alliance]["auto"]["branches"][sl.level]:
            win0[n] = periods.auto_start
    out = {"scores": {}, "weights": {}, "usable": {}, "occluded": {}, "back_cols": {}, "layer_cols": {}}
    for c in CAMERAS:
        has_emp = bool(emp_masks and c in emp_masks)
        min_px = rr.EMP_MIN_USABLE if has_emp else rr.BACK_MIN_USABLE
        geo_eff = {g.key: g.eff for g in geometry(views[c], slots, offsets)}
        score = np.full((T, N), np.nan, np.float32)
        usable = np.zeros((T, N), np.float32)
        occ = np.zeros((T, N), bool)
        back_cols, layer_cols = set(), set()
        col_role = {}
        stretches = [("std", views[c], (layout != 2) if c == "main" else (layout == 0))]
        if c in egv and f"{c}__lay_eg_u" in reads:
            stretches.append(("eg", egv[c], layout == 1))
        for lay, v, sel in stretches:
            if not sel.any() or f"{c}__lay_{lay}_u" not in reads:
                continue
            L = build_view_layers(v, slots, offsets, emp_masks)
            jb, roles = [], []
            for j, si in enumerate(L.slot_idx):
                role = _layered_role(v, slots[si], geo_eff, has_emp)
                if role is not None:
                    jb.append(j)
                    roles.append(role)
            if not jb:
                continue
            sc, ue = rr.layer_scores(L, reads[f"{c}__lay_{lay}_u"][sel], reads[f"{c}__lay_{lay}_p"][sel],
                                     full[sel], min_px=min_px)
            idx = L.slot_idx[jb]
            rows = np.nonzero(sel)[0]
            score[np.ix_(rows, idx)] = sc[:, jb]
            usable[np.ix_(rows, idx)] = ue[:, jb]
            for si_v, role in zip(idx, roles):
                i_int = int(si_v)
                layer_cols.add(i_int)
                col_role[i_int] = role
                if role == "back_l23":
                    back_cols.add(i_int)
            if tracks is not None:
                # Back L2/L3 seen through the REEF: robot behind counts (any_depth=True);
                # L4 and front slots: only robot in front counts (any_depth=False).
                jb_any = [(j, int(L.slot_idx[j])) for j, r in zip(jb, roles) if r == "back_l23"]
                jb_frt = [(j, int(L.slot_idx[j])) for j, r in zip(jb, roles) if r != "back_l23"]
                for group, any_d in ((jb_any, True), (jb_frt, False)):
                    if not group:
                        continue
                    gb = [L.geoms[j] for j, _ in group]
                    gidx = np.array([si_v for _, si_v in group], np.int32)
                    for r in rows:
                        robots = [xy for (_, _, _, xy) in tracks.at(float(frames[r]))]
                        fl = rr.occlusion_flags(v, gb, robots, any_depth=any_d)
                        if fl.any():
                            occ[r, gidx[fl]] = True
        back_cols = sorted(back_cols)
        layer_cols = sorted(layer_cols)
        # The slot's own empty-REEF level: median before its window opens.
        for n in layer_cols:
            pre = live & (t < win0[n]) & np.isfinite(score[:, n]) & ~occ[:, n] & (usable[:, n] >= min_px)
            if pre.sum() >= BASELINE_MIN:
                score[:, n] -= max(0.0, float(np.median(score[pre, n])))
        w = np.zeros((T, N), np.float32)
        for n in layer_cols:
            role = col_role[n]
            if role == "back_l23":
                wn = rr.back_validity(usable[:, n], factor=rr.BACK_VALID, min_px=min_px)
            elif role == "back_l4":
                wn = rr.back_validity(usable[:, n], factor=0.7, min_px=min_px)
            else:
                pref = rr.camera_preference(views[c], slots[n])
                wn = rr.back_validity(usable[:, n], factor=1.0, full_px=200.0, min_px=min_px) * pref
            w[:, n] = wn * (~occ[:, n])
        ok = np.isfinite(score) & (w > 0)
        if layer_cols:
            sub = np.nan_to_num(score[:, layer_cols])
            jumps = rr.face_change_flags(sub, ok[:, layer_cols], [face_of[n] for n in layer_cols])
            w[:, layer_cols] = w[:, layer_cols] * np.where(jumps, rr.FACE_JUMP_WEIGHT, 1.0)
        w = np.where(ok & live[:, None], w, 0.0).astype(np.float32)
        out["scores"][c], out["weights"][c] = score, w
        out["usable"][c], out["occluded"][c] = usable, occ
        out["back_cols"][c], out["layer_cols"][c] = back_cols, layer_cols
    return out


BACK_AGREE_S = 1.5           # per-camera fill times this close to the fused one agree


def cap_back_single_camera(t, post, sols, keys, gt, periods) -> None:
    """A fill read only through the REEF (every camera's read of the slot is
    a back-face read) stays "high" only when two cameras each see the step on
    their own (solved separately, within BACK_AGREE_S of the fused time);
    otherwise its confidence is capped below high. In place."""
    back = post.get("back") or {}
    for n, sol in enumerate(sols):
        if sol.fill_t is None or sol.conf is None or sol.conf_level != "high":
            continue
        cams = [c for c in CAMERAS if n in back.get("back_cols", {}).get(c, ())]
        front_w = sum(float(post["weights"][c][:, n].sum()) for c in CAMERAS if c not in cams)
        if not cams or front_w > 0:
            continue                                     # some camera sees it head-on
        agree = []
        for c in cams:
            sc = rt.solve_slot(sol.key, t, post["scores"][c][:, n], post["weights"][c][:, n],
                               sol.in_auto, sol.in_final, periods)
            if (sc.fill_t is not None and sc.conf is not None and sc.conf >= rt.LOW_CONF
                    and abs(sc.fill_t - sol.fill_t) <= BACK_AGREE_S):
                agree.append(c)
        sol.note = (sol.note + "; " if sol.note else "") + f"back face, {len(agree)}/{len(cams)} cameras agree"
        if len(agree) < 2:
            sol.conf = min(sol.conf, rt.HIGH_CONF - 0.01)
            sol.conf_level = rt.conf_level(sol.conf)


def combine(front: dict, back: dict) -> dict:
    """Front-face reads plus state-masked layered reads (back L2/L3, and when
    empirical masks are active also back L4 and overlapped/hollow-bore front
    slots), fused again."""
    post = dict(front)
    scores, weights = {}, {}
    for c in CAMERAS:
        s = front["scores"][c].copy()
        w = front["weights"][c].copy()
        cols = back.get("layer_cols", back["back_cols"])[c]
        if cols:
            s[:, cols] = back["scores"][c][:, cols]
            w[:, cols] = back["weights"][c][:, cols]
        scores[c], weights[c] = s, w
    fused, wsum = rr.fuse(scores, weights)
    best_valid = front["best_valid"].copy()
    cams = [list(x) for x in front["cams"]]
    for c in CAMERAS:
        bset = set(back["back_cols"][c])
        for n in back.get("layer_cols", back["back_cols"])[c]:
            wv = back["weights"][c][:, n]
            wv = wv[wv > 0]
            if len(wv) >= 20:
                best_valid[n] = max(best_valid[n], float(np.median(wv)))
                tag = c + "(back)" if n in bset else c
                if tag not in cams[n]:
                    cams[n].append(tag)
    post.update({"scores": scores, "weights": weights, "fused": fused, "fused_w": wsum,
                 "best_valid": best_valid, "cams": cams, "back": back})
    return post


# ---------------------------------------------------------------- tracks


def replay_tracks(replay) -> "rt.RobotTracks | None":
    return rt.RobotTracks.from_replay(replay, fps=FPS) if replay else None


def gt_tracks(match: str):
    d = GT_DIR / match
    if not d.exists():
        return None
    docs = [json.loads(p.read_text()) for p in sorted(d.glob("*.json"))]
    return rt.RobotTracks.from_gt(docs, fps=FPS) if docs else None


def lineup_check(replay, gt_match: dict) -> dict:
    """Replay team labels vs the TBA lineup (wrong-alliance / unknown teams)."""
    lineup = {al: {t.replace("frc", "") for t in teams} for al, teams in gt_match["teams"].items()}
    bad, total = {}, 0
    for fr in replay["frames"]:
        for r in fr["robots"]:
            tm = r.get("team_number")
            if not tm:
                continue
            total += 1
            if str(tm) not in lineup.get(r.get("alliance"), set()):
                k = f"{r.get('alliance')}:{tm}"
                bad[k] = bad.get(k, 0) + 1
    teams_seen = sorted({str(r["team_number"]) for fr in replay["frames"] for r in fr["robots"]
                         if r.get("team_number")})
    return {"lineup": {k: sorted(v) for k, v in lineup.items()}, "teams_seen": teams_seen,
            "labelled_points": total, "mismatched": bad}


# ---------------------------------------------------------------- L1 trough


def _trough_steps(tt: np.ndarray, vv: np.ndarray, t_end: float, min_step: float = 0.06) -> list:
    """Persistent step-ups in one trough white-fraction series: median level
    1-5 s after minus 1-5 s before >= ``min_step``, and the level after stays
    up until ``t_end`` (L1 CORAL lies in the trough for the rest of the match)."""
    med = np.array([np.median(vv[max(0, i - 10):i + 11]) for i in range(len(vv))])
    found = []
    for i in range(len(tt)):
        b = med[(tt >= tt[i] - 5) & (tt < tt[i] - 1)]
        a = med[(tt > tt[i] + 1) & (tt <= tt[i] + 5)]
        if len(b) < 10 or len(a) < 10:
            continue
        d = float(np.median(a) - np.median(b))
        if d < min_step:
            continue
        rest = med[(tt > tt[i] + 1) & (tt <= t_end)]
        if len(rest) < 10 or float(np.median(rest)) - float(np.median(b)) < 0.6 * min_step:
            continue
        if found and tt[i] - found[-1][0] <= 4.0:
            if d > found[-1][1]:
                found[-1] = (float(tt[i]), d)
            continue
        found.append((float(tt[i]), d))
    return found


def trough_events(reads: dict, periods: rt.Periods, gt: dict, tracks) -> dict:
    """Per-face trough white-area steps; L1 events only when the per-period
    step counts match TBA's counts exactly for that alliance ("clean"),
    otherwise L1 is reported as TBA's count only.

    Each camera's series is used alone, the REEF cams only in the standard
    layout, and samples within 3 s of a layout change are dropped (the panel
    geometry jumps there). Detections of one face from two cameras within
    4 s are merged."""
    t = reads["frames"] / FPS
    keys = list(reads["trough_keys"])
    lay = reads["layout"]
    change = np.zeros(len(lay), bool)
    for i in np.nonzero(np.diff(lay.astype(int)) != 0)[0]:
        change |= np.abs(t - t[i + 1]) <= 3.0
    out = {"by_alliance": {}, "faces": {}}
    for al in ("blue", "red"):
        steps = []
        for zi, k in enumerate(keys):
            if not k.startswith(al):
                continue
            found = []
            for c in CAMERAS:
                v = reads[f"{c}__trough"][:, zi]
                ok = np.isfinite(v) & ~change & (lay == 0 if c != "main" else lay != 2)
                ok &= (t >= periods.auto_start - 8) & (t <= periods.match_end + 3)
                if ok.sum() < 100:
                    continue
                for ts, d in _trough_steps(t[ok], v[ok], periods.match_end + 2):
                    if not any(abs(ts - f[0]) <= 4.0 for f in found):
                        found.append((ts, d, c))
            found.sort()
            out["faces"][k] = [(round(a, 2), round(b, 3), c) for a, b, c in found]
            for ts, d, c in found:
                if periods.auto_start <= ts <= periods.match_end + 1:
                    steps.append({"t": ts, "face": k, "step": d, "cam": c, "period": periods.period_of(ts)})
        tba_auto = gt["reef"][al]["auto"]["trough"]
        tba_tele = gt["reef"][al]["final"]["trough"]
        n_auto = sum(1 for s in steps if s["period"] == "auto")
        n_tele = sum(1 for s in steps if s["period"] == "teleop")
        clean = n_auto == tba_auto and n_tele == tba_tele
        out["by_alliance"][al] = {"tba_auto": tba_auto, "tba_teleop": tba_tele,
                                  "steps_auto": n_auto, "steps_teleop": n_tele,
                                  "clean": clean, "steps": steps}
    return out


# ---------------------------------------------------------------- main run


def read_step(t: np.ndarray, fused: np.ndarray, fused_w: np.ndarray, idx: int, tf: float,
              side_s: float = 3.0, skip_s: float = 0.3) -> Optional[float]:
    """Size of the slot's read change at its fill time: weighted mean fused
    score in (tf, tf + 3 s] minus in [tf - 3 s, tf). A sharp step (~0.4+)
    times the placement well; a creeping one (~0.2) only says "filled by
    then" (the fill time can be seconds late)."""
    s = np.asarray(fused[:, idx], float)
    w = np.nan_to_num(np.asarray(fused_w[:, idx], float))
    ok = np.isfinite(s) & (w > 0)
    a = ok & (t > tf + skip_s) & (t <= tf + side_s)
    b = ok & (t >= tf - side_s) & (t < tf - skip_s)
    if not a.any() or not b.any():
        return None
    return round(float(np.average(s[a], weights=w[a]) - np.average(s[b], weights=w[b])), 3)


def attribute_jointly(events: list, tracks, gtr, gt: dict, faces, attr_min_conf: float) -> dict:
    """Robot-following scorer attribution (web/field/reef_attribution.py),
    in place. The near-the-face rule's answer moves to ``attr_old``. Per
    event: ``attr_guess`` (best robot, or None without usable evidence),
    ``attr_conf`` (its posterior), ``attr_status`` confident (>=
    ``attr_min_conf``) / guess / unknown, ``team`` (confident only),
    ``runner_up`` (+ ``runner_up_conf``), ``attr_posterior``, ``attr_tau``
    (placement time), ``attr_evidence`` per robot and ``attr_cycle``."""
    params = ra.Params(attr_min_conf=attr_min_conf)
    info = {"method": "reef_identity + reef_attribution joint (follow robots; cycles)", "attr_min_conf": attr_min_conf,
            "params": {k: v for k, v in params.__dict__.items()}}
    timed = [e for e in events if e["t"] is not None]
    for e in events:
        e["attr_old"] = {"team": e.get("team"), "conf": e.get("attr_conf"), "runner_up": e.get("runner_up"),
                         "track": e.get("attr_track"), "candidates": e.get("attr_candidates", []),
                         "team_gt_tracks": e.pop("team_gt_tracks", None),
                         "conf_gt_tracks": e.pop("attr_conf_gt_tracks", None)}
        e.pop("attr_candidates", None)
        e.update(team=None, attr_guess=None, attr_conf=None, attr_status="unknown", runner_up=None,
                 runner_up_conf=None, attr_track=None)
    if tracks is None or not timed:
        info["skipped"] = "no robot tracks"
        return info
    lineups = {al: [tm.replace("frc", "") for tm in gt["teams"][al]] for al in ("blue", "red")}
    slots, _, _ = slots_and_faces()
    back_keys = {sl.key for sl, b in zip(slots, back_masks(slots)["fused"]) if b}
    reefs = {al: ra.Reef.from_faces(faces, al, base_views()["main"].cam_pos) for al in ("blue", "red")}
    # Who is who first (re-linked tracklets, teams by labels + elimination).
    tt, ident = ra.team_tracks(tracks, lineups, identity=True)
    info["identity"] = {"metrics": ident.metrics(), "tracklets": [
        {"src": tk.src, "alliance": tk.alliance, "t0": round(tk.t0, 2), "t1": round(tk.t1, 2),
         "team": ident.map_team(tk.id)[0], "p": round(ident.map_team(tk.id)[1], 3),
         "posterior": {k: round(v, 3) for k, v in ident.post[tk.id].items() if v >= 0.01},
         "votes": {k: round(v, 2) for k, v in tk.votes.items()},
         "wrong_labels": {k: round(v, 2) for k, v in tk.wrong_labels.items()}}
        for tk in ident.tracklets]}
    tt_gt = ra.TeamTracks.from_robot_tracks(gtr, lineups) if gtr is not None else None
    for al in ("blue", "red"):
        sub = [e for e in timed if e["alliance"] == al]
        if not sub:
            continue
        inputs = [{"t": e["t"], "conf_level": e["conf_level"], "back": e["slot"] in back_keys,
                   "period": e["period"], "slot": e["slot"], "level": e["level"],
                   "branch": None if e["level"] == "L1" else e["branch"], "read_step": e.get("read_step"),
                   "face": e["branch"] if e["level"] == "L1" else reefs[al].face_of_branch(e["branch"])}
                  for e in sub]
        res = ra.solve_alliance(inputs, lineups[al], tt, reefs[al], params)
        for e, r in zip(sub, res):
            guess = r["best_guess"] if r["status"] != "unknown" else None
            e.update(team=r["team"] if r["status"] == "confident" else None, attr_guess=guess,
                     attr_conf=r["attr_conf"], attr_status=r["status"], runner_up=r["runner_up"],
                     runner_up_conf=r["runner_up_conf"], attr_posterior=r["posterior"], attr_tau=r["tau"],
                     attr_evidence=r["evidence"], attr_cycle=r["cycle"], attr_note=r.get("note"),
                     attr_cap=r.get("cap"),
                     attr_track=ra.track_at(tt, guess, r["tau"] or e["t"]) if guess else None)
        if tt_gt is not None:
            for e, r in zip(sub, ra.solve_alliance(inputs, lineups[al], tt_gt, reefs[al], params)):
                e["team_gt_tracks"] = r["best_guess"] if r["status"] != "unknown" else None
                e["attr_conf_gt_tracks"] = r["attr_conf"]
                e["attr_status_gt_tracks"] = r["status"]
    return info


ATTR_MIN_CONF = ra.Params().attr_min_conf


def run_match(match: str, reread: bool = False, offsets_mode: str = "loo",
              back_faces: bool = True, attr_min_conf: float = ATTR_MIN_CONF,
              masks_mode: str = "loo") -> dict:
    t_start = time.time()
    offsets = load_offsets(match, offsets_mode)
    emp_masks = load_emp_masks(masks_mode)
    replay = load_replay(match)
    periods, pinfo = match_periods(match, replay)
    gt = load_gt(match)
    tracks = replay_tracks(replay)
    reads = cached_reads(match, offsets, reread, masks_mode=masks_mode)
    front = postprocess(reads, tracks, offsets, periods)
    slots, faces, _ = slots_and_faces()
    t = reads["frames"] / FPS
    keys = [s.key for s in slots]
    post = front
    sols = rt.solve_match(t, post["fused"], post["fused_w"], keys, gt["reef"], periods,
                          best_valid=post["best_valid"], cams=post["cams"])
    # Back faces & empirical state-masked layers: solve -> mask -> solve again.
    if back_faces:
        for _ in range(BACK_ITERATIONS):
            full = state_matrix(t, sols, keys, periods)
            post = combine(front, back_reads(reads, tracks, offsets, periods, full, gt,
                                             emp_masks=emp_masks))
            sols = rt.solve_match(t, post["fused"], post["fused_w"], keys, gt["reef"], periods,
                                  best_valid=post["best_valid"], cams=post["cams"])
    if back_faces:
        cap_back_single_camera(t, post, sols, keys, gt, periods)
    face_of = {s.key: faces[post["face_of"][i]] for i, s in enumerate(slots)}
    gtr = gt_tracks(match)
    events = []
    for sol in sols:
        if sol.case == "empty":
            continue
        e = {"slot": sol.key, "alliance": sol.alliance, "branch": sol.branch, "level": sol.level,
             "case": sol.case, "t": None if sol.fill_t is None else round(sol.fill_t, 2),
             "frame": None if sol.fill_t is None else int(round(sol.fill_t * FPS)),
             "clock": None if sol.fill_t is None else periods.clock(sol.fill_t),
             "period": "auto" if sol.case in ("auto", "knocked_off") else "teleop",
             "conf": None if sol.conf is None else round(sol.conf, 3),
             "conf_level": sol.conf_level, "cams": sol.cams, "points": rt.points_for(sol),
             "note": sol.note}
        if sol.fill_t is not None:
            e["read_step"] = read_step(t, post["fused"], post["fused_w"], keys.index(sol.key), sol.fill_t)
            f = face_of[sol.key]
            lineup = [tm.replace("frc", "") for tm in gt["teams"][sol.alliance]]
            a = (rt.attribute(sol.fill_t, sol.alliance, f.center, f.normal, tracks, lineup=lineup)
                 if tracks else None)
            e["team"] = a["team"] if a else None
            e["attr_conf"] = a["conf"] if a else None
            e["runner_up"] = a["runner_up"] if a else None
            e["attr_track"] = a["track"] if a else None
            e["attr_candidates"] = a["candidates"] if a else []
            if gtr is not None:
                g = rt.attribute(sol.fill_t, sol.alliance, f.center, f.normal, gtr)
                e["team_gt_tracks"] = g["team"]
                e["attr_conf_gt_tracks"] = g["conf"]
        else:
            e["team"] = None
            e["attr_conf"] = None
        if sol.remove_t is not None:
            e["remove_t"] = round(sol.remove_t, 2)
            e["remove_clock"] = periods.clock(sol.remove_t)
        events.append(e)
    trough = trough_events(reads, periods, gt, tracks)
    faces_by_key = {f"{f.alliance}_{f.letters}": f for f in faces}
    for al, tr in trough["by_alliance"].items():
        if not tr["clean"]:
            continue
        lineup = [tm.replace("frc", "") for tm in gt["teams"][al]]
        for stp in tr["steps"]:
            f = faces_by_key[stp["face"]]
            auto = stp["period"] == "auto"
            e = {"slot": f"{stp['face']}_L1", "alliance": al, "branch": f.letters, "level": "L1",
                 "case": "auto" if auto else "teleop", "t": round(stp["t"], 2),
                 "frame": int(round(stp["t"] * FPS)), "clock": periods.clock(stp["t"]),
                 "period": "auto" if auto else "teleop", "conf": None, "conf_level": "low",
                 "cams": [stp["cam"]], "points": 3 if auto else 2,
                 "note": "L1 trough step (counts match TBA; face-level only)"}
            a = (rt.attribute(stp["t"], al, f.center, f.normal, tracks, lineup=lineup)
                 if tracks else None)
            e.update({"team": a["team"] if a else None, "attr_conf": a["conf"] if a else None,
                      "runner_up": a["runner_up"] if a else None,
                      "attr_track": a["track"] if a else None})
            events.append(e)
    events.sort(key=lambda e: (e["t"] is None, e["t"] or 0))
    attribution = attribute_jointly(events, tracks, gtr, gt, faces, attr_min_conf)
    validation = validate(match, reads, post, sols, events, periods, gt, replay)
    doc = {
        "match": match, "video": str(video_path(match).relative_to(ROOT)), "fps": FPS,
        "replay_id": MATCHES.get(match), "periods": {
            "auto_start_s": round(periods.auto_start, 2), "auto_end_s": round(periods.auto_end, 2),
            "teleop_start_s": round(periods.teleop_start, 2), "match_end_s": round(periods.match_end, 2),
            "source": pinfo["source"]},
        "endgame_layout": {"reef_cams": "registered (similarity re-crop of the same camera)",
                           "first_frame": int(reads["frames"][np.argmax(reads["layout"] == 1)])
                           if (reads["layout"] == 1).any() else None,
                           "registration": json.loads(str(reads["endgame_reg"]))},
        "offsets": {k: list(v) for k, v in offsets.items()}, "offsets_mode": offsets_mode,
        "tba": {"teams": gt["teams"]},
        "attribution": attribution,
        "events": events,
        "l1_trough": trough,
        "slots": [s.to_json() for s in sols],
        "validation": validation,
        "runtime_s": round(time.time() - t_start, 1),
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{match}.json").write_text(json.dumps(doc, indent=1, default=_json_default))
    return doc


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))


# ---------------------------------------------------------------- validation


def _auc(sc, tr):
    sc, tr = np.asarray(sc, float), np.asarray(tr, bool)
    pos, neg = sc[tr], sc[~tr]
    if not len(pos) or not len(neg):
        return None
    return float(((pos[:, None] > neg[None]) + 0.5 * (pos[:, None] == neg[None])).mean())


def back_masks(slots) -> dict:
    """Bool (N,) per series: which slots are back-face L2/L3 for it. A camera:
    faces turned away from it; "fused": slots no camera sees head-on (blue
    A/B/K/L, red A/B/C/D L2/L3 at 2025hop)."""
    views = base_views()
    out = {c: np.array([is_back(views[c], sl) for sl in slots]) for c in CAMERAS}
    out["fused"] = np.logical_and.reduce([out[c] | (np.array([sl.level for sl in slots]) == "L4")
                                         for c in CAMERAS]) & np.array([sl.level in BACK_LEVELS for sl in slots])
    return out


def _agree(med, truth, slots, sel) -> dict:
    ok = np.isfinite(med) & sel
    if not ok.any():
        return {"n": 0, "correct": 0, "acc": None, "auc": None, "errors": []}
    pred = med[ok] >= rt.LLR_CENTER
    a = _auc(med[ok], truth[ok])
    return {"n": int(ok.sum()), "correct": int((pred == truth[ok]).sum()),
            "acc": round(float((pred == truth[ok]).mean()), 3),
            "auc": None if a is None else round(a, 3), "n_full": int(truth[ok].sum()),
            "errors": [slots[i].key + ("(full)" if truth[i] else "(empty)")
                       for i in np.nonzero(ok)[0] if (med[i] >= rt.LLR_CENTER) != truth[i]]}


def end_state(reads, post, gt, t_lo, t_hi, snap, slots) -> dict:
    """Raw reads (no TBA for the slot itself) vs TBA at one instant: per camera
    and fused, median score over [t_lo, t_hi] thresholded at the LLR centre;
    split into back-face L2/L3 ("back") and the rest ("front": front faces
    and L4). Back reads use the solved states of the OTHER slots as masks."""
    t = reads["frames"] / FPS
    sel = (t >= t_lo) & (t <= t_hi)
    out = {}
    truth = np.array([s.branch in gt["reef"][s.alliance][snap]["branches"][s.level] for s in slots])
    bm = back_masks(slots)
    series = {c: (post["scores"][c], post["weights"][c]) for c in CAMERAS}
    series["fused"] = (post["fused"], post["fused_w"])
    for c, (s, w) in series.items():
        ss = np.where(w[sel] > 0, s[sel], np.nan)
        with np.errstate(all="ignore"):
            med = np.nanmedian(ss, axis=0)
        if not np.isfinite(med).any():
            continue
        r = _agree(med, truth, slots, ~bm[c])
        r["back"] = _agree(med, truth, slots, bm[c])
        out[c] = r
    return out


def validate(match, reads, post, sols, events, periods, gt, replay) -> dict:
    slots, _, _ = slots_and_faces()
    l1_events = [e for e in events if e["level"] == "L1"]
    events = [e for e in events if e["level"] != "L1"]
    v = {}
    v["l1_events"] = len(l1_events)
    v["end_of_auto"] = end_state(reads, post, gt, periods.auto_end + 0.5, periods.auto_end + 2.5,
                                 "auto", slots)
    v["end_of_match"] = end_state(reads, post, gt, periods.match_end + 1.0, periods.match_end + 3.0,
                                  "final", slots)
    timed = [e for e in events if e["t"] is not None]
    v["events"] = {
        "slots_to_time": len(events),
        "high": sum(e["conf_level"] == "high" for e in events),
        "low": sum(e["conf_level"] == "low" for e in events),
        "none": sum(e["conf_level"] == "none" for e in events),
        "untimed": sum(e["t"] is None for e in events),
        "outside_period": [e["slot"] for e in timed if not _in_window(e, periods)],
        "pinned_to_window_edge": [(e["slot"], e["t"], e["note"]) for e in timed if "pinned" in (e["note"] or "")],
        "attributed": sum(1 for e in timed if e.get("team")),
        "attributed_high_conf": sum(1 for e in timed if e.get("team") and e["conf_level"] == "high"),
        "fast_pairs": rt.fast_pairs(timed, 3.5),
    }
    v["attribution"] = {
        s: sum(e.get("attr_status") == s for e in timed) for s in ("confident", "guess", "unknown")}
    v["attribution"]["changed_vs_old"] = sum(
        1 for e in timed if e.get("attr_guess") and (e.get("attr_old") or {}).get("team") != e["attr_guess"])
    v["attribution"]["old_attributed"] = sum(1 for e in timed if (e.get("attr_old") or {}).get("team"))
    if any("team_gt_tracks" in e for e in timed):
        both = [e for e in timed if e.get("attr_guess") and e.get("team_gt_tracks")]
        agree = sum(e["attr_guess"] == e["team_gt_tracks"] for e in both)
        conf = [e for e in both if e.get("attr_status") == "confident" and e.get("attr_status_gt_tracks") == "confident"]
        hi = [e for e in both if e["conf_level"] == "high"]
        ob = [e for e in timed if (e.get("attr_old") or {}).get("team") and (e.get("attr_old") or {}).get("team_gt_tracks")]
        v["attribution_vs_gt_tracks"] = {
            "both_attributed": len(both), "agree": agree,
            "agree_pct": round(100 * agree / len(both), 1) if both else None,
            "both_confident": len(conf), "confident_agree": sum(e["attr_guess"] == e["team_gt_tracks"] for e in conf),
            "high_conf_both": len(hi), "high_conf_agree": sum(e["attr_guess"] == e["team_gt_tracks"] for e in hi),
            "only_tracker": sum(1 for e in timed if e.get("attr_guess") and not e.get("team_gt_tracks")),
            "only_gt": sum(1 for e in timed if e.get("team_gt_tracks") and not e.get("attr_guess")),
            "disagreements": [(e["slot"], e["t"], e["attr_guess"], e["attr_conf"], e["team_gt_tracks"])
                              for e in both if e["attr_guess"] != e["team_gt_tracks"]],
            "old_rule": {"both_attributed": len(ob),
                         "agree": sum(e["attr_old"]["team"] == e["attr_old"]["team_gt_tracks"] for e in ob)}}
    tracks = replay_tracks(replay)
    if tracks is not None:
        # Independent check: a real fill needs a robot of that alliance at the
        # face. Back-face L2/L3 (no camera sees them head-on), front L2/L3, L4;
        # each against the same events at random times in their own window.
        _, faces, _ = slots_and_faces()
        bm = back_masks(slots)["fused"]
        back_keys = {sl.key for sl, b in zip(slots, bm) if b}
        face_of = {sl.key: next(f for f in faces if f.alliance == sl.alliance and sl.branch in f.letters)
                   for sl in slots}
        windows = {so.key: so.window for so in sols if so.window}
        groups = {"back_L2L3": [e for e in timed if e["slot"] in back_keys],
                  "front_L2L3": [e for e in timed if e["slot"] not in back_keys and e["level"] != "L4"],
                  "L4": [e for e in timed if e["level"] == "L4"]}
        v["robot_presence"] = {}
        for g, evs in groups.items():
            v["robot_presence"][g] = rt.presence_rates(evs, face_of, tracks, windows)
            for lvl in ("high", "low", "none"):
                sub = [e for e in evs if e["conf_level"] == lvl]
                v["robot_presence"][g][lvl] = rt.presence_rates(sub, face_of, tracks, windows)
    empties = [s for s in sols if s.case == "empty" and s.false_full_frac is not None]
    v["empty_slots_false_full"] = sorted(
        [(s.key, round(s.false_full_frac, 3), round(s.false_full_run_s, 1)) for s in empties
         if s.false_full_run_s and s.false_full_run_s >= 3.0], key=lambda r: -r[2])
    if replay is not None:
        v["lineup_check"] = lineup_check(replay, gt)
    return v


def _in_window(e, p: rt.Periods) -> bool:
    eps = 0.01                       # event times are rounded to 0.01 s
    if e["case"] in ("auto", "knocked_off"):
        return p.auto_start - eps <= e["t"] <= p.auto_end + rt.AUTO_HOLD_S + eps
    return p.auto_end - eps <= e["t"] <= p.match_end + rt.MATCH_HOLD_S + eps


# ---------------------------------------------------------------- offsets fit


def labelled_samples(match: str, offsets=None, fit: bool = True) -> list:
    """(view, white, geoms, truth) at end of AUTO (+0.5/1.5/2.5 s) and end of
    match (+1/2/3 s); the endgame panels registered from this video."""
    views = base_views()
    slots, _, _ = slots_and_faces()
    replay = load_replay(match)
    periods, _ = match_periods(match, replay)
    gt = load_gt(match)
    cap = cv2.VideoCapture(str(video_path(match)))

    def grab(f):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(f))
        ok, im = cap.read()
        return im if ok else None

    seam_x = standard_seam_x(views)
    end_f = int(periods.match_end * FPS)
    prev, egv = None, {}
    for f in range(end_f - 900, end_f, 15):
        im = grab(f)
        lay = rr.detect_layout(im, seam_x)
        if lay["layout"] == "standard":
            prev = im
        elif lay["layout"] == "endgame" and prev is not None:
            egv = endgame_views(views, register_endgame(views, prev, im, lay))
            break
    geo = {n: geometry(v, slots, offsets, fit) for n, v in views.items()}
    geo_eg = {n: geometry(v, slots, offsets, fit) for n, v in egv.items()}
    out = []
    for snap, t0 in (("auto", periods.auto_end), ("final", periods.match_end)):
        truth = {s.key: s.branch in gt["reef"][s.alliance][snap]["branches"][s.level] for s in slots}
        for dt in ((0.5, 1.5, 2.5) if snap == "auto" else (1.0, 2.0, 3.0)):
            im = grab((t0 + dt) * FPS)
            if im is None:
                continue
            lay = rr.detect_layout(im, seam_x)["layout"]
            if lay == "other":
                continue
            for n, v in views.items():
                if n == "main" or lay == "standard":
                    out.append((v, rr.white_map(v.crop(im)), geo[n], truth))
                elif n in egv:
                    out.append((egv[n], rr.white_map(egv[n].crop(im)), geo_eg[n], truth))
    cap.release()
    return out


def cmd_fit_offsets(args) -> None:
    matches = list(MATCHES)
    samples = {}
    for m in matches:
        samples[m] = labelled_samples(m)
        print(f"{m}: {len(samples[m])} labelled view-frames")
    allfit = rr.fit_offsets([s for m in matches for s in samples[m]])
    loo = {}
    for m in matches:
        loo[m] = rr.fit_offsets([s for k in matches if k != m for s in samples[k]])
    doc = {"note": "per (camera/REEF/level) pixel offsets in calibration pixels; 'loo' = fitted "
                   "without that match (used when validating it); 'all' = all four matches",
           "all": allfit, "loo": loo}
    OUT.mkdir(parents=True, exist_ok=True)
    OFFSETS.write_text(json.dumps(doc, indent=1))
    print("all:", {k: v for k, v in allfit.items() if not k.startswith("_")})
    for m in matches:
        print(f"loo {m}:", {k: v for k, v in loo[m].items() if not k.startswith("_")})


def cmd_fit_masks(args) -> None:
    """Fit per-camera Noisy-OR empirical sensor & cover masks from the aligned
    TBA snapshots in occlusion_atlas/snapshots/. Writes both 'loo' (excluding
    MATCHES qm1..qm4 so validation stays strictly held-out) and 'all'."""
    t0 = time.time()
    gt_all = json.loads((ROOT / f"data/prior_years/{EVENT}/reef_gt.json").read_text())
    views = base_views()
    slots, _, _ = slots_and_faces()
    offsets = load_offsets("2025hop_qm2", "all")
    snap_jsons = sorted(SNAP_DIR.glob(f"{EVENT}_*.json"))
    if not snap_jsons:
        sys.exit(f"No snapshots found in {SNAP_DIR}. Run scripts/reef_occlusion_atlas.py build first.")

    # Preload per-camera samples keyed by match
    by_cam = {c: [] for c in CAMERAS}
    for jp in snap_jsons:
        rec = json.loads(jp.read_text())
        mk = rec["match"]
        gm = gt_all.get(mk)
        if not gm or not gm.get("reef"):
            continue
        for snap_name, sinfo in (rec.get("snaps") or {}).items():
            truth = np.array([s.branch in gm["reef"][s.alliance][snap_name]["branches"][s.level]
                              for s in slots], bool)
            for c in CAMERAS:
                cmeta = (sinfo.get("cams") or {}).get(c)
                if not cmeta:
                    continue
                im = cv2.imread(str(SNAP_DIR / cmeta["file"]))
                if im is None:
                    continue
                _, algae, _, wstrict = rr.colour_maps(im, purple=True)
                nonblack = im.sum(axis=2) >= 6
                by_cam[c].append((mk, wstrict, algae > 0, nonblack, truth))

    holdout = set(MATCHES)
    OUT.mkdir(parents=True, exist_ok=True)
    for tag, out_path, exclude in (("loo", EMP_MASKS_LOO, holdout), ("all", EMP_MASKS_ALL, set())):
        fitted = {}
        for c in CAMERAS:
            samps = [(ws, alg, nb, tr) for mk, ws, alg, nb, tr in by_cam[c] if mk not in exclude]
            em = rr.fit_empirical_masks(views[c], slots, samps, offsets=offsets,
                                        algae_dilate_px=LAYER_ALGAE_DILATE.get(c, 0))
            fitted[c] = em
            n_fit = int(em.fitted.sum())
            print(f"  [{tag}] {c:12s}: {em.n_samples:2d} snapshots -> {n_fit} fitted slots")
        rr.save_empirical_masks(out_path, fitted)
        print(f"Saved {out_path} ({out_path.stat().st_size / 1024:.1f} KB)")
    print(f"Done in {time.time() - t0:.1f}s")


def _run_one(args_tuple):
    m, reread, mode, amc, masks_mode = args_tuple
    doc = run_match(m, reread, mode, attr_min_conf=amc, masks_mode=masks_mode)
    return m, doc["validation"]


def cmd_run(args) -> None:
    matches = list(MATCHES) if args.all else args.matches
    jobs = [(m, args.reread, args.offsets, args.attr_min_conf, args.masks) for m in matches]
    if len(jobs) > 1 and args.jobs > 1:
        with ProcessPoolExecutor(max_workers=min(args.jobs, len(jobs))) as ex:
            results = list(ex.map(_run_one, jobs))
    else:
        results = [_run_one(j) for j in jobs]
    summary = {}
    vpath = OUT / "validation.json"
    if vpath.exists():
        summary = json.loads(vpath.read_text())
    for m, v in results:
        summary[m] = v
        print_validation(m, v)
    vpath.write_text(json.dumps(summary, indent=1, default=_json_default))


def print_validation(m: str, v: dict) -> None:
    print(f"\n=== {m}")
    for snap in ("end_of_auto", "end_of_match"):
        row, brow = [], []
        for c, r in v[snap].items():
            row.append(f"{c} {r['correct']}/{r['n']} auc {r['auc']}")
            b = r.get("back") or {}
            if b.get("n"):
                brow.append(f"{c} {b['correct']}/{b['n']} ({b['n_full']} full) auc {b['auc']}")
        print(f"  {snap:13} front/L4: " + " | ".join(row))
        if brow:
            print(f"  {'':13} back L2/L3: " + " | ".join(brow))
    e = v["events"]
    print(f"  events: {e['slots_to_time']} slots, high {e['high']} low {e['low']} none {e['none']} "
          f"(untimed {e['untimed']}); outside period {e['outside_period']}; attributed "
          f"{e['attributed']} ({e['attributed_high_conf']} on high-conf times); fast pairs {len(e['fast_pairs'])}")
    if "attribution" in v:
        a = v["attribution"]
        print(f"  attribution: confident {a['confident']} guess {a['guess']} unknown {a['unknown']}; "
              f"changed vs old rule {a['changed_vs_old']} (old named {a['old_attributed']})")
    if "attribution_vs_gt_tracks" in v:
        a = v["attribution_vs_gt_tracks"]
        print(f"  attribution vs hand GT tracks: {a['agree']}/{a['both_attributed']} ({a['agree_pct']}%), "
              f"both confident {a['confident_agree']}/{a['both_confident']}; old rule "
              f"{a['old_rule']['agree']}/{a['old_rule']['both_attributed']}")
    if v.get("robot_presence"):
        print("  robot at face +-1.5 s: " + " | ".join(
            f"{g} {r['present']}/{r['n']} = {r['rate']} (null {r['null_rate']}; high {r['high']['rate']}, "
            f"low {r['low']['rate']}, none {r['none']['rate']})" for g, r in v["robot_presence"].items()))
    if v.get("empty_slots_false_full"):
        print(f"  empty slots with >=3 s confident-full runs: {v['empty_slots_false_full'][:8]}")
    if "lineup_check" in v:
        lc = v["lineup_check"]
        print(f"  lineup check: mismatched labels {lc['mismatched']}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("fit-offsets")
    sub.add_parser("fit-masks")
    r = sub.add_parser("run")
    r.add_argument("matches", nargs="*")
    r.add_argument("--all", action="store_true")
    r.add_argument("--reread", action="store_true")
    r.add_argument("--offsets", choices=("loo", "all"), default="loo")
    r.add_argument("--masks", choices=("loo", "all", "none"), default="loo",
                   help="empirical Noisy-OR masks: loo (excludes qm1..4), all (all 30), none")
    r.add_argument("--jobs", type=int, default=4)
    r.add_argument("--attr-min-conf", type=float, default=ATTR_MIN_CONF,
                   help="scorer posterior needed for a confident attribution (below: a guess)")
    args = ap.parse_args()
    {"fit-offsets": cmd_fit_offsets, "fit-masks": cmd_fit_masks, "run": cmd_run}[args.cmd](args)


if __name__ == "__main__":
    main()
