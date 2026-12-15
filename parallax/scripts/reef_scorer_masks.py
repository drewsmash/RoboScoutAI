#!/usr/bin/env python3
"""SAM3 masks of the scoring robot around each attributed 2025 REEF fill.

For every event in data/prior_years/2025hop/reef_events/<match>.json with a
scorer (``attr_track``), the scorer's main-view box from the replay
(web/replays/<id>/draw.jsonl.gz, one record per sampled frame) is linearly
interpolated to every video frame in [fill - 0.2 s, fill + 1.0 s] and used as
a box prompt for the SAM3 image model (the same ``predict_inst`` path as
scripts/xray_layers.py). Frames shared by several events are encoded once.

A mask is kept only when it looks like one robot: area 12-110 % of the box,
its bounding box inside the (padded) prompt box, and its largest blob at
least 75 % of it; otherwise that frame has no mask (the overlay then skips
the flash for that frame; it never falls back to a box or ring).

Cached as polygons (main-crop pixels) in
data/prior_years/2025hop/reef_events/masks/<match>.json so re-renders never
re-run SAM. GPU (SAM3 image model, ~3.5 GB); frees it on exit.

  .venv/bin/python scripts/reef_scorer_masks.py --all
  .venv/bin/python scripts/reef_scorer_masks.py 2025hop_qm2 --force
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import reef_events as E  # noqa: E402

MASK_DIR = E.OUT / "masks"
BEFORE_S, AFTER_S = 0.2, 1.0
BOX_PAD = 0.06            # prompt box grown by this share of its size on each side
MAX_GAP_S = 1.0           # box samples further apart than this are not interpolated
AREA_MIN, AREA_MAX = 0.12, 1.10
BLOB_MIN = 0.75
SIMPLIFY_PX = 1.0


def event_key(e: dict) -> str:
    return f"{e['slot']}@{e['t']:.2f}"


def load_boxes(replay_id: str) -> dict:
    """slot -> (frames (K,), boxes (K, 4) x1 y1 x2 y2, ghost (K,)) in main-crop pixels."""
    by = {}
    with gzip.open(ROOT / f"web/replays/{replay_id}/draw.jsonl.gz", "rt") as f:
        for line in f:
            r = json.loads(line)
            for m in r.get("main") or ():
                b = m.get("box")
                if not b or m.get("slot") is None or m.get("ghost"):
                    continue                    # ghost = a predicted box for an unseen robot
                by.setdefault(m["slot"], []).append((r["frame_num"], b, bool(m.get("ghost"))))
    out = {}
    for slot, rows in by.items():
        rows.sort(key=lambda r: r[0])
        out[slot] = (np.array([r[0] for r in rows], float), np.array([r[1] for r in rows], float),
                     np.array([r[2] for r in rows], bool))
    return out


def box_at(track, frame: float, max_gap: float):
    """Interpolated box at ``frame`` or None (no samples close enough)."""
    f, b, _ = track
    j = int(np.searchsorted(f, frame))
    if j < len(f) and f[j] == frame:
        return b[j]
    if 0 < j < len(f) and f[j] - f[j - 1] <= max_gap:
        a = (frame - f[j - 1]) / (f[j] - f[j - 1])
        return b[j - 1] * (1 - a) + b[j] * a
    # Hold the nearest sample for up to half a gap at the ends.
    k = j - 1 if j == len(f) else j if j == 0 else (j if f[j] - frame < frame - f[j - 1] else j - 1)
    if 0 <= k < len(f) and abs(f[k] - frame) <= max_gap / 2:
        return b[k]
    return None


def pad_box(b, W: int, H: int, pad: float = BOX_PAD):
    x0, y0, x1, y1 = b
    dx, dy = pad * (x1 - x0), pad * (y1 - y0)
    return np.array([max(0, x0 - dx), max(0, y0 - dy), min(W - 1, x1 + dx), min(H - 1, y1 + dy)], np.float32)


def mask_polys(mask: np.ndarray, box) -> list | None:
    """Polygons of a clean single-robot mask, or None."""
    m = (mask > 0).astype(np.uint8)
    area = int(m.sum())
    x0, y0, x1, y1 = box
    barea = max(1.0, (x1 - x0) * (y1 - y0))
    if not (AREA_MIN * barea <= area <= AREA_MAX * barea):
        return None
    ys, xs = np.nonzero(m)
    mx, my = 0.15 * (x1 - x0) + 4, 0.15 * (y1 - y0) + 4
    if xs.min() < x0 - mx or xs.max() > x1 + mx or ys.min() < y0 - my or ys.max() > y1 + my:
        return None
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    if n <= 1:
        return None
    big = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    if stats[big, cv2.CC_STAT_AREA] < BLOB_MIN * area:
        return None
    keep = np.zeros_like(m)
    for k in range(1, n):
        if stats[k, cv2.CC_STAT_AREA] >= 0.05 * area:
            keep[lab == k] = 1
    cs, _ = cv2.findContours(keep, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = []
    for c in cs:
        if cv2.contourArea(c) < 0.05 * area:
            continue
        c = cv2.approxPolyDP(c, SIMPLIFY_PX, True).reshape(-1, 2)
        if len(c) >= 3:
            out.append(c.astype(int).tolist())
    return out or None


class Sam:
    def __init__(self):
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        import torch
        from sam3.model.sam3_image_processor import Sam3Processor
        from sam3.model_builder import build_sam3_image_model
        from web.field.sam3_tracker import build_on_fresh_thread
        self.torch = torch
        self.model = build_on_fresh_thread(build_sam3_image_model, enable_inst_interactivity=True,
                                           checkpoint_path=os.environ.get("SAM3_CHECKPOINT") or None)
        self.proc = Sam3Processor(self.model)

    def masks(self, rgb: np.ndarray, boxes: list) -> list:
        torch = self.torch
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            state = self.proc.set_image(Image.fromarray(rgb))
            m, _s, _ = self.model.predict_inst(state, box=np.asarray(boxes, np.float32),
                                               multimask_output=False)
        m = np.asarray(m.float().cpu() if hasattr(m, "cpu") else m)
        return list(m.reshape(-1, *m.shape[-2:]) > 0.5)

    def free(self):
        self.model = self.proc = None
        import gc
        gc.collect()
        self.torch.cuda.empty_cache()


def run_match(match: str, sam: Sam, force: bool = False) -> dict:
    out_p = MASK_DIR / f"{match}.json"
    doc = json.loads((E.OUT / f"{match}.json").read_text())
    rid = doc.get("replay_id")
    if not rid:
        return {"match": match, "skipped": "no replay (no robot tracks)"}
    events = [e for e in doc["events"] if e.get("attr_track") and e.get("t") is not None]
    cache = json.loads(out_p.read_text()) if out_p.exists() and not force else {"events": {}}
    # New events, and events whose scorer (track) changed since the cache was made.
    todo = [e for e in events if event_key(e) not in cache["events"]
            or cache["events"][event_key(e)].get("track") != e["attr_track"]]
    boxes = load_boxes(rid)
    max_gap = MAX_GAP_S * E.FPS
    oh = E.base_views()["main"].size[1]
    W = E.base_views()["main"].size[0]
    want = {}          # frame -> [(event key, box)]
    for e in todo:
        tr = boxes.get(e["attr_track"])
        cache["events"][event_key(e)] = {"slot": e["slot"], "team": e.get("attr_guess") or e.get("team"),
                                         "track": e["attr_track"],
                                         "alliance": e["alliance"], "t": e["t"], "frames": {}}
        if tr is None:
            continue
        for f in range(int(round((e["t"] - BEFORE_S) * E.FPS)), int(round((e["t"] + AFTER_S) * E.FPS)) + 1):
            b = box_at(tr, f, max_gap)
            if b is not None and b[2] - b[0] > 6 and b[3] - b[1] > 6:
                want.setdefault(f, []).append((event_key(e), pad_box(b, W, oh)))
    # Cached events kept: drop frames that only a ghost (predicted) box prompted.
    dropped = 0
    for e in events:
        k = event_key(e)
        if any(k == event_key(x) for x in todo) or k not in cache["events"]:
            continue
        tr = boxes.get(e["attr_track"])
        fr = cache["events"][k]["frames"]
        for f in list(fr):
            if tr is None or box_at(tr, int(f), max_gap) is None:
                del fr[f]
                dropped += 1
    cap = cv2.VideoCapture(str(E.video_path(match)))
    n_ok = n_try = 0
    t0 = time.time()
    pos = None
    for f in sorted(want):
        if pos is None or f < pos or f - pos > 60:
            cap.set(cv2.CAP_PROP_POS_FRAMES, f)
            pos = f
        while pos < f:
            cap.grab()
            pos += 1
        ok, im = cap.read()
        pos += 1
        if not ok:
            continue
        rgb = cv2.cvtColor(np.ascontiguousarray(im[:oh]), cv2.COLOR_BGR2RGB)
        items = want[f]
        ms = sam.masks(rgb, [b for _, b in items])
        for (k, b), m in zip(items, ms):
            n_try += 1
            polys = mask_polys(m, b)
            if polys:
                n_ok += 1
                cache["events"][k]["frames"][str(f)] = polys
    cap.release()
    cache.update({"match": match, "replay_id": rid, "model": "sam3 image, predict_inst(box)",
                  "window_s": [-BEFORE_S, AFTER_S], "coords": "main crop pixels (= broadcast frame)"})
    MASK_DIR.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(cache))
    n_ev = len(cache["events"])
    covered = sum(1 for v in cache["events"].values() if v["frames"])
    return {"match": match, "events": n_ev, "events_with_masks": covered, "new_frames": len(want),
            "ghost_frames_dropped": dropped,
            "masks_ok": n_ok, "masks_tried": n_try, "seconds": round(time.time() - t0, 1)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("matches", nargs="*")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    matches = list(E.MATCHES) if args.all else args.matches
    sam = Sam()
    try:
        for m in matches:
            print(run_match(m, sam, args.force), flush=True)
    finally:
        sam.free()


if __name__ == "__main__":
    main()
