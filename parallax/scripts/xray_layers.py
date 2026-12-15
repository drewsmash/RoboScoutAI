"""X-ray layers for the demo reel: every detector / segmenter the pipeline runs,
recomputed on a replay's source video and drawn on one match.

    PYTHONPATH=. .venv/bin/python scripts/xray_layers.py REPLAY_ID --start 0 --end 80 [--force]

Precompute (GPU, sequential, models loaded once and freed): for each layer
frame (``LAYER_FPS`` over the clip's replay-time range, mapped to source frames
with demo_reel.source_position) on the MAIN view (top ``overhead_height`` rows):

- hub/robot YOLO (fuel_ball / robot / hub_opening), bumper YOLO (blue/red),
  COCO person YOLO -- the pipeline's models and confidence threshold;
- AprilTags (web.field.apriltag_detect, every ``TAG_EVERY``-th layer frame,
  carried forward in between): ``tags`` = decoded; ``tags_located`` = tags the
  job's calibration predicts visible + facing that did NOT decode (too small /
  interlaced), found by the calibration tag locator's own appearance template
  match (web.field.tag_locator.match_group, pairs matched jointly) at the
  predicted quad -- the per-frame form of how the calibration located them;
- SAM 3 image model (instance interactivity, SAM-1-style box prompts): one mask
  per tracked (non-ghost, non-phantom) slot box of the interpolated draw-list
  line at that source frame, stored as a hud_draw.mask_poly polygon.

Cache: ``data/demo_reel/xray_cache/<replay>_<start>_<end>.jsonl.gz`` -- a
header line, then one line per layer frame::

    {"frame": n, "robots": [{"box", "conf"}], "bumpers": [{"box", "conf", "color"}],
     "fuel": [box], "hub_openings": [{"box", "conf"}], "persons": [{"box", "conf"}],
     "tags": [{"id", "corners"}], "tags_located": [{"id", "corners", "ncc"}],
     "masks": [{"slot", "alliance", "poly"}]}

Drawing helpers (draw_layers / draw_legend) and the pure lookups are used by
demo_reel's ``"xray": true`` match segments.
"""
from __future__ import annotations

import argparse
import bisect
import gzip
import hashlib
import importlib.util
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

CACHE_VERSION = 1
LAYER_FPS = 15.0
TAG_EVERY = 3                   # AprilTags at LAYER_FPS / 3 (slow at full res)
# Located-but-undecoded tags: bump when the locate logic changes (stale caches
# get a tags-only refresh, not a full SAM recompute).
TAG_LOCATE_VERSION = 1
LOCATE_NCC_MIN = 0.6            # tag_locator.LocatorConfig.ncc_min
LOCATE_MARGIN = 0.06            # tag_locator.LocatorConfig.ambiguity_margin
LOCATE_MIN_SIDE_PX = 4.0        # smaller predicted tags: no usable template
LOCATE_MAX_SIDE_PX = 40.0       # larger ones decode when visible; undecoded = occluded
DET_CONF = 0.35                 # web/app.py DET_CONF_THRESHOLD
CACHE_DIR = REPO / "data" / "demo_reel" / "xray_cache"
HUB_MODEL = REPO / "runs/train/hub_zone_yolo26s_2026cur_v2/weights/best.pt"
BUMPER_MODEL = REPO / "runs/train/frc_bumpers_equipment_hardneg/weights/best.pt"
PERSON_MODEL = REPO / "yolo26n.pt"

# BGR colours (also the legend swatches).
C_ROBOT = (255, 255, 255)
C_BUMPER = {"blue": (255, 195, 100), "red": (120, 120, 255)}   # lighter than the slot boxes
C_FUEL = (0, 255, 255)
C_PERSON = (255, 0, 255)
C_TAG = (60, 255, 60)
C_TAG_LOC = (0, 230, 255)       # yellow: located by shape, not decoded
C_HUB = (0, 165, 255)
C_ALLIANCE = {"blue": (255, 110, 30), "red": (40, 40, 240)}
FONT_PATH = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"


def _demo_reel():
    """scripts/demo_reel.py as a module (scripts/ is not a package)."""
    mod = sys.modules.get("demo_reel")
    if mod is None:
        main = sys.modules.get("__main__")
        if main is not None and Path(getattr(main, "__file__", "") or "").name == "demo_reel.py":
            return main
        spec = importlib.util.spec_from_file_location(
            "demo_reel", Path(__file__).resolve().parent / "demo_reel.py")
        mod = importlib.util.module_from_spec(spec)
        sys.modules["demo_reel"] = mod
        spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------- pure helpers

def cache_path(replay_id: str, start: float, end: float, cache_dir: Path = CACHE_DIR) -> Path:
    return Path(cache_dir) / f"{replay_id}_{float(start):g}_{float(end):g}.jsonl.gz"


def layer_source_frames(start: float, end: float, ts: list, fns: list,
                        layer_fps: float = LAYER_FPS) -> list:
    """Sorted unique source frames sampled at ``layer_fps`` over [start, end]
    (replay seconds)."""
    sp = _demo_reel().source_position
    n = int(math.floor((end - start) * layer_fps + 1e-6)) + 1
    return sorted({int(round(sp(start + k / layer_fps, ts, fns))) for k in range(n)})


def cache_digest(path: Path) -> Optional[str]:
    """Content hash of a cache file (written with gzip mtime 0, so a rebuild
    with the same layers gives the same digest); None when absent."""
    p = Path(path)
    if not p.is_file():
        return None
    return hashlib.sha256(p.read_bytes()).hexdigest()[:16]


class LayerIndex:
    """Layer frames by source frame; ``at(c)`` = the latest layer frame at or
    before source frame ``c`` (hold-last, never a future frame), None before
    the first."""

    def __init__(self, frames: list) -> None:
        self.frames = sorted(frames, key=lambda f: int(f["frame"]))
        self.keys = [int(f["frame"]) for f in self.frames]

    def at(self, c: int) -> Optional[dict]:
        k = bisect.bisect_right(self.keys, int(c)) - 1
        return self.frames[k] if k >= 0 else None

    def __len__(self) -> int:
        return len(self.frames)


LEGEND_ITEMS = (
    # (key, label, swatch)
    ("robots", "YOLO robots", C_ROBOT),
    ("bumpers", "bumpers", None),            # split blue|red swatch
    ("fuel", "fuel", C_FUEL),
    ("persons", "people", C_PERSON),
    ("tags", "tags read", C_TAG),
    ("tags_located", "tags found", C_TAG_LOC),
    ("hub_openings", "hubs", C_HUB),
    ("masks", "SAM masks", None),          # split alliance swatch
    ("tracked", "tracked", None),
)


def legend_counts(layer: Optional[dict], tracked: int) -> list:
    """[(key, label, count)] in legend order; a missing layer frame counts 0."""
    layer = layer or {}
    out = []
    for key, label, _ in LEGEND_ITEMS:
        n = int(tracked) if key == "tracked" else len(layer.get(key) or [])
        out.append((key, label, n))
    return out


def tracked_prompts(line: Optional[dict], rows_by_slot: dict, corr_by_label: dict,
                    view_wh) -> list:
    """[(slot, alliance, box)] of the line's main entries that render as a
    tracked robot (not ghost / phantom / live), boxes clipped to the view."""
    from web import hud_labels
    w, h = view_wh
    out = []
    for e in (line or {}).get("main") or []:
        kind, _ = hud_labels.entry_text(e, rows_by_slot, corr_by_label)
        if kind != "robot" or e.get("box") is None:
            continue
        x1, y1, x2, y2 = (float(v) for v in e["box"])
        x1, x2 = max(0.0, x1), min(float(w - 1), x2)
        y1, y2 = max(0.0, y1), min(float(h - 1), y2)
        if x2 - x1 < 4 or y2 - y1 < 4:
            continue
        out.append((e.get("slot"), e.get("alliance"), [x1, y1, x2, y2]))
    return out


# ---------------------------------------------------------------- cache io

def load_cache(path: Path) -> tuple:
    """(header, [layer frame]) or (None, []) when missing / unreadable."""
    p = Path(path)
    if not p.is_file():
        return None, []
    header, frames = None, []
    try:
        with gzip.open(p, "rt", encoding="utf-8") as fh:
            for raw in fh:
                raw = raw.strip()
                if not raw:
                    continue
                d = json.loads(raw)
                if "header" in d:
                    header = d["header"]
                else:
                    frames.append(d)
    except (OSError, EOFError, ValueError):
        return None, []
    return header, frames


def write_cache(path: Path, header: dict, frames: list) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".tmp")
    with open(tmp, "wb") as raw:
        with gzip.GzipFile(fileobj=raw, mode="wb", mtime=0) as gz:
            gz.write((json.dumps({"header": header}, sort_keys=True) + "\n").encode())
            for f in frames:
                gz.write((json.dumps(f, sort_keys=True, separators=(",", ":")) + "\n").encode())
    os.replace(tmp, p)


def cache_valid(header: Optional[dict], replay_id: str, layer_fps: float) -> bool:
    return bool(header) and header.get("version") == CACHE_VERSION \
        and header.get("replay_id") == replay_id \
        and abs(float(header.get("layer_fps", 0)) - float(layer_fps)) < 1e-6


def tags_current(header: Optional[dict]) -> bool:
    """The cache's tag layers come from the current locate logic."""
    return bool(header) and header.get("tag_locate") == TAG_LOCATE_VERSION


def predicted_tags(cal, fm) -> dict:
    """{tag_id: (centre (2,), corners (4,2), side_px)} for every field tag the
    calibration predicts visible and facing the camera (tag_locator.predict_tag)."""
    from web.field.tag_locator import predict_tag
    if cal is None or getattr(cal, "rvec", None) is None:
        return {}
    size = tuple(cal.image_size)
    out = {}
    for tid in sorted(fm.tags):
        p = predict_tag(cal, fm, tid, size)
        if p is not None:
            out[int(tid)] = p
    return out


def _search_half(side: float) -> int:
    return int(min(40, max(8, round(0.8 * side))))


def locate_undecoded_tags(img: np.ndarray, decoded: dict, predictions: dict,
                          pairs: dict) -> list:
    """[{id, corners, ncc}] for predicted tags that did not decode but whose
    printed-border appearance template matches near the prediction.

    Mirrors stage B step 2 of the calibration tag locator (no Jev judge): a
    pair whose partner decoded is searched anchored to the partner's measured
    offset; two undecoded partners are matched jointly (pair geometry fixes
    identity); a lone tag alone. Accepted at NCC >= LOCATE_NCC_MIN when the peak
    beats the next-best spot by LOCATE_MARGIN (ambiguous peaks are dropped -- an
    occluded tag shows nothing rather than a guess)."""
    from web.field.tag_locator import match_group
    out, done = [], set()
    for tid, (_ctr, pc, side) in sorted(predictions.items()):
        if tid in decoded or tid in done:
            continue
        if not (LOCATE_MIN_SIDE_PX <= side <= LOCATE_MAX_SIDE_PX):
            continue
        partner = pairs.get(tid)
        half = _search_half(side)
        group, anchor = [tid], None
        if partner is not None and partner in predictions:
            ppc = predictions[partner][1]
            if partner in decoded:
                d = np.asarray(decoded[partner], float).reshape(4, 2) - np.asarray(ppc, float)
                anchor = (float(d[:, 0].mean()), float(d[:, 1].mean()))
                if max(abs(anchor[0]), abs(anchor[1])) > half:
                    anchor = None
            elif LOCATE_MIN_SIDE_PX <= predictions[partner][2] <= LOCATE_MAX_SIDE_PX:
                group = [tid, partner]
        pcs = [predictions[t][1] for t in group]
        if anchor is not None:
            pcs = [pc, ppc]
        try:
            res = match_group(img, pcs, half, side=side, anchor_shift=anchor)
        except cv2.error:
            continue
        ncc, second = res["ncc"], res["second"]
        if ncc < LOCATE_NCC_MIN:
            continue
        if anchor is None and second is not None and ncc - second < LOCATE_MARGIN:
            continue
        for t, (dx, dy) in zip(group, res["shifts"]):
            q = np.asarray(predictions[t][1], float) + [dx, dy]
            out.append({"id": int(t), "corners": _r(q.ravel()), "ncc": round(float(ncc), 3)})
            done.add(t)
    return out


# ---------------------------------------------------------------- precompute

def _r(v, nd=1):
    return [round(float(x), nd) for x in v]


def _yolo_boxes(res) -> list:
    b = res.boxes
    if b is None or len(b) == 0:
        return []
    xyxy = b.xyxy.cpu().numpy()
    conf = b.conf.cpu().numpy()
    cls = b.cls.cpu().numpy().astype(int)
    return [(xyxy[k], float(conf[k]), int(cls[k])) for k in range(len(cls))]


class _Models:
    def __init__(self) -> None:
        import torch
        from ultralytics import YOLO
        from web.field.sam3_tracker import build_on_fresh_thread
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        self.torch = torch
        self.hub = YOLO(str(HUB_MODEL))
        self.bumper = YOLO(str(BUMPER_MODEL))
        self.person = YOLO(str(PERSON_MODEL))
        from sam3.model_builder import build_sam3_image_model
        from sam3.model.sam3_image_processor import Sam3Processor
        ckpt = os.environ.get("SAM3_CHECKPOINT") or None
        self.sam = build_on_fresh_thread(build_sam3_image_model,
                                         enable_inst_interactivity=True,
                                         checkpoint_path=ckpt)
        self.sam_proc = Sam3Processor(self.sam)
        self.hub_names = dict(self.hub.names)
        self.bumper_names = dict(self.bumper.names)

    def sam_masks(self, rgb: np.ndarray, boxes: list) -> list:
        torch = self.torch
        if not boxes:
            return []
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            state = self.sam_proc.set_image(Image.fromarray(rgb))
            masks, _scores, _ = self.sam.predict_inst(
                state, box=np.asarray(boxes, np.float32), multimask_output=False)
        m = np.asarray(masks)
        return list(m.reshape(-1, *m.shape[-2:]) > 0.5)

    def free(self) -> None:
        for name in ("hub", "bumper", "person", "sam", "sam_proc"):
            setattr(self, name, None)
        import gc
        gc.collect()
        try:
            self.torch.cuda.empty_cache()
        except Exception:
            pass


def _tag_predictions(rp) -> tuple:
    """(predicted_tags, tag_pairs) under the job's own main calibration."""
    from web import hud_render
    from web.field.tag_locator import tag_pairs
    static = rp.static or {}
    cal = hud_render._main_calibration(
        rp.row.get("event_key") or static.get("event_key"), static.get("camera") or "main",
        static.get("calibration_version") or rp.summary.get("calibration_version"),
        rp.row.get("match_key"), rp.warnings)
    fm = rp.ctx.field_model
    return predicted_tags(cal, fm), tag_pairs(fm)


def tag_layers(main: np.ndarray, preds: dict, pairs: dict, detect_fn) -> tuple:
    """(decoded [{id, corners}], located [{id, corners, ncc}]) for one frame."""
    dec = {int(t): c for t, c in detect_fn(main).items()}
    tags = [{"id": t, "corners": _r(np.asarray(c).ravel())} for t, c in sorted(dec.items())]
    return tags, locate_undecoded_tags(main, dec, preds, pairs)


def refresh_tags(replay_id: str, path: Path, header: dict, frames: list, db=None) -> Path:
    """Recompute only the tag layers of an existing cache (no YOLO / SAM)."""
    from web.field.apriltag_detect import detect_tags
    dr = _demo_reel()
    rp = dr.load_replay(replay_id, db)
    oh = int(header.get("overhead_height") or rp.ctx.overhead_height)
    preds, pairs = _tag_predictions(rp)
    every = int(header.get("tag_every") or TAG_EVERY)
    t0 = time.perf_counter()
    reader = dr.SourceReader(rp.src, int(frames[0]["frame"]))
    last = ([], [])
    n_loc = 0
    try:
        for k, f in enumerate(frames):
            if k % every == 0:
                main = np.ascontiguousarray(reader.get(int(f["frame"]))[:oh])
                last = tag_layers(main, preds, pairs, detect_tags)
                n_loc += len(last[1])
            f["tags"], f["tags_located"] = last
    finally:
        reader.release()
    header = dict(header, tag_locate=TAG_LOCATE_VERSION)
    write_cache(path, header, frames)
    print(f"[xray] tags refreshed in {time.perf_counter() - t0:.1f} s "
          f"({len(preds)} predicted, {n_loc} located over the tag frames)", flush=True)
    return path


def bumper_signature(main_bgr: np.ndarray, box) -> Optional[str]:
    """'teal' / 'navy' / None from the lower 40 % of ``box`` (HSV pixel shares;
    teal H 85-100 S>60 V>60, navy H 100-128 S>60 V 15-50, must beat royal blue
    and red and cover >= 8 % of the band)."""
    x0, y0, x1, y1 = (int(v) for v in box)
    band = main_bgr[int(y0 + 0.6 * (y1 - y0)):y1 + 3, max(0, x0):x1]
    if band.size == 0:
        return None
    h = cv2.cvtColor(np.ascontiguousarray(band), cv2.COLOR_BGR2HSV)
    H, S, V = (h[..., k].astype(np.int16) for k in range(3))
    sig = {
        "teal": float(((H >= 85) & (H <= 100) & (S > 60) & (V > 60)).mean()),
        "navy": float(((H > 100) & (H < 128) & (S > 60) & (V > 15) & (V <= 50)).mean()),
        "royal": float(((H > 100) & (H < 128) & (S > 110) & (V > 50)).mean()),
        "red": float((((H < 8) | (H > 170)) & (S > 110) & (V > 70)).mean()),
    }
    best = max(sig, key=sig.get)
    return best if best in ("teal", "navy") and sig[best] >= 0.08 else None


def focus_filter(prompts: list, rows_by_slot: dict, main_bgr: np.ndarray,
                 teams: set, colours: set) -> list:
    """Keep only prompts whose slot is labelled one of ``teams`` or whose
    bumper band reads as one of ``colours`` (label-free, so an unlabelled /
    wrong-alliance focus robot still gets its mask)."""
    keep = []
    for p in prompts:
        team = str((rows_by_slot.get(p[0]) or {}).get("team_number") or "")
        if team in teams or (colours and bumper_signature(main_bgr, p[2]) in colours):
            keep.append(p)
    return keep


def compute_layers(replay_id: str, start: Optional[float], end: Optional[float],
                   layer_fps: float = LAYER_FPS, db=None, force: bool = False,
                   cache_dir: Path = CACHE_DIR, tags_only: bool = False,
                   focus_teams: Optional[set] = None,
                   focus_colours: Optional[set] = None) -> Path:
    """Build (or reuse) the x-ray cache for ``replay_id`` over [start, end]."""
    from web import hud_draw
    from web.field.apriltag_detect import detect_tags
    dr = _demo_reel()
    rp = dr.load_replay(replay_id, db)
    if not rp.src or not Path(rp.src).is_file():
        raise dr.ReelError(f"source video missing: {rp.src}")
    ts = [float(f["t"]) for f in rp.frames]
    fns = [int(f["frame_num"]) for f in rp.frames]
    s, e = dr._clip_range({"start": start or 0.0, "end": end}, ts)
    path = cache_path(replay_id, s, e, cache_dir)
    header, frames = load_cache(path)
    if frames and cache_valid(header, replay_id, layer_fps):
        if tags_only or (not force and not tags_current(header)):
            return refresh_tags(replay_id, path, header, frames, db)
        if not force:
            print(f"[xray] cached {path.name} ({len(frames)} layer frames)", flush=True)
            return path
    targets = layer_source_frames(s, e, ts, fns, layer_fps)
    oh = rp.ctx.overhead_height
    print(f"[xray] {replay_id} t {s:g}-{e:g}: {len(targets)} layer frames "
          f"(source {targets[0]}-{targets[-1]}), main view {rp.vw}x{oh}", flush=True)
    t0 = time.perf_counter()
    models = _Models()
    print(f"[xray] models loaded in {time.perf_counter() - t0:.1f} s", flush=True)
    preds, pairs = _tag_predictions(rp)
    print(f"[xray] tag locate: {len(preds)} tags predicted visible+facing", flush=True)
    reader = dr.SourceReader(rp.src, targets[0])
    out, last_tags, last_located = [], [], []
    timing = {"yolo": 0.0, "sam": 0.0, "tags": 0.0, "decode": 0.0}
    t_run = time.perf_counter()
    try:
        for k, c in enumerate(targets):
            ta = time.perf_counter()
            img = reader.get(c)
            main = np.ascontiguousarray(img[:oh])
            timing["decode"] += time.perf_counter() - ta

            ta = time.perf_counter()
            robots, fuel, hubs, bumpers, persons = [], [], [], [], []
            for xyxy, conf, cls in _yolo_boxes(models.hub(main, conf=DET_CONF, verbose=False)[0]):
                name = models.hub_names.get(cls)
                if name == "robot":
                    robots.append({"box": _r(xyxy), "conf": round(conf, 3)})
                elif name == "fuel_ball":
                    fuel.append(_r(xyxy))
                elif name == "hub_opening":
                    hubs.append({"box": _r(xyxy), "conf": round(conf, 3)})
            for xyxy, conf, cls in _yolo_boxes(models.bumper(main, conf=DET_CONF,
                                                              verbose=False)[0]):
                name = models.bumper_names.get(cls, "")
                color = "blue" if "blue" in name else "red" if "red" in name else None
                bumpers.append({"box": _r(xyxy), "conf": round(conf, 3), "color": color})
            for xyxy, conf, _cls in _yolo_boxes(models.person(main, classes=[0], conf=DET_CONF,
                                                              verbose=False)[0]):
                persons.append({"box": _r(xyxy), "conf": round(conf, 3)})
            timing["yolo"] += time.perf_counter() - ta

            ta = time.perf_counter()
            if k % TAG_EVERY == 0:
                last_tags, last_located = tag_layers(main, preds, pairs, detect_tags)
            timing["tags"] += time.perf_counter() - ta

            ta = time.perf_counter()
            line, i = dr.line_for_source_frame(rp, fns, c)
            rows_by_slot = {r.get("slot"): r for r in rp.frames[i].get("robots") or []}
            prompts = tracked_prompts(line, rows_by_slot, rp.corr_by_label, (rp.vw, oh))
            if focus_teams or focus_colours:
                prompts = focus_filter(prompts, rows_by_slot, main,
                                       set(focus_teams or ()), set(focus_colours or ()))
            masks = []
            if prompts:
                rgb = cv2.cvtColor(main, cv2.COLOR_BGR2RGB)
                for (slot, alliance, _box), m in zip(prompts, models.sam_masks(
                        rgb, [p[2] for p in prompts])):
                    poly = hud_draw.mask_poly(m)
                    if poly:
                        masks.append({"slot": slot, "alliance": alliance, "poly": poly})
            timing["sam"] += time.perf_counter() - ta

            out.append({"frame": int(c), "robots": robots, "bumpers": bumpers, "fuel": fuel,
                        "hub_openings": hubs, "persons": persons, "tags": last_tags,
                        "tags_located": last_located, "masks": masks})
            if k % 50 == 0 or k == len(targets) - 1:
                el = time.perf_counter() - t_run
                eta = el / (k + 1) * (len(targets) - k - 1)
                print(f"[xray] {k + 1}/{len(targets)} frame {c}: robots {len(robots)} "
                      f"bumpers {len(bumpers)} fuel {len(fuel)} people {len(persons)} "
                      f"tags {len(last_tags)} masks {len(masks)}  "
                      f"({el:.0f} s, eta {eta:.0f} s)", flush=True)
    finally:
        reader.release()
        models.free()
    write_cache(path, {"version": CACHE_VERSION, "replay_id": replay_id,
                       "layer_fps": layer_fps, "range": [s, e], "overhead_height": oh,
                       "tag_every": TAG_EVERY, "det_conf": DET_CONF,
                       "tag_locate": TAG_LOCATE_VERSION,
                       "sam": "sam3 image model, inst-interactive box prompts = tracked slot boxes",
                       "sam_focus": ({"teams": sorted(focus_teams or ()),
                                      "colours": sorted(focus_colours or ())}
                                     if (focus_teams or focus_colours) else None)},
                out)
    print(f"[xray] wrote {path} in {time.perf_counter() - t0:.1f} s  "
          + "  ".join(f"{k} {v:.0f} s" for k, v in timing.items()), flush=True)
    return path


# ---------------------------------------------------------------- drawing

def _label(img, text, x, y, color, scale=0.42, below=False) -> None:
    """Small text on a black chip; (x, y) = the chip's top-left (or bottom-left
    when not ``below``)."""
    (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
    h, w = img.shape[:2]
    x = int(max(0, min(w - tw - 4, x)))
    y0 = int(y) if below else int(y) - th - base - 3
    y0 = max(0, min(h - th - base - 3, y0))
    cv2.rectangle(img, (x, y0), (x + tw + 4, y0 + th + base + 3), (0, 0, 0), -1)
    cv2.putText(img, text, (x + 2, y0 + th + 1), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1,
                cv2.LINE_AA)


def draw_masks(img: np.ndarray, layer: Optional[dict]) -> None:
    """SAM 3 masks: translucent alliance fill + outline."""
    masks = [m for m in (layer or {}).get("masks") or [] if m.get("poly")]
    if not masks:
        return
    overlay = img.copy()
    for m in masks:
        cv2.fillPoly(overlay, [np.asarray(m["poly"], np.int32)],
                     C_ALLIANCE.get(m.get("alliance"), (200, 200, 200)))
    cv2.addWeighted(overlay, 0.42, img, 0.58, 0, img)
    for m in masks:
        col = C_ALLIANCE.get(m.get("alliance"), (200, 200, 200))
        light = tuple(min(255, int(c * 0.5 + 128)) for c in col)
        cv2.polylines(img, [np.asarray(m["poly"], np.int32)], True, light, 2, cv2.LINE_AA)


def draw_detections(img: np.ndarray, layer: Optional[dict]) -> None:
    """Raw detector outputs: fuel rings, bumpers, persons, hub openings,
    AprilTag quads, YOLO robot boxes (thin white, ``robot 0.87`` below)."""
    layer = layer or {}
    for b in layer.get("fuel") or []:
        cx, cy = int((b[0] + b[2]) / 2), int((b[1] + b[3]) / 2)
        r = max(3, int(min(b[2] - b[0], b[3] - b[1]) / 2) + 1)
        cv2.circle(img, (cx, cy), r + 1, (0, 0, 0), 1, cv2.LINE_AA)
        cv2.circle(img, (cx, cy), r, C_FUEL, 1, cv2.LINE_AA)
    for d in layer.get("bumpers") or []:
        x1, y1, x2, y2 = map(int, d["box"])
        cv2.rectangle(img, (x1, y1), (x2, y2), C_BUMPER.get(d.get("color"), (200, 200, 200)), 2)
    for d in layer.get("hub_openings") or []:
        x1, y1, x2, y2 = map(int, d["box"])
        cv2.rectangle(img, (x1, y1), (x2, y2), C_HUB, 2)
        _label(img, f"hub opening {d['conf']:.2f}", x1 + 2, y1 + 2, C_HUB, below=True)
    for d in layer.get("persons") or []:
        x1, y1, x2, y2 = map(int, d["box"])
        cv2.rectangle(img, (x1, y1), (x2, y2), C_PERSON, 2)
        _label(img, "person", x1, y1, C_PERSON)
    tags = [(t["id"], np.asarray(t["corners"], np.float32).reshape(4, 2).astype(np.int32))
            for t in layer.get("tags") or []]
    if tags:
        overlay = img.copy()
        for _, q in tags:
            cv2.fillPoly(overlay, [q], C_TAG)
        cv2.addWeighted(overlay, 0.35, img, 0.65, 0, img)
    for tid, q in tags:
        cv2.polylines(img, [q], True, (0, 0, 0), 5, cv2.LINE_AA)
        cv2.polylines(img, [q], True, C_TAG, 3, cv2.LINE_AA)
        _label(img, f"tag {tid}", int(q[:, 0].min()), int(q[:, 1].max()) + 3, C_TAG,
               scale=0.45, below=True)
    located = [(t["id"], np.asarray(t["corners"], np.float32).reshape(4, 2).round().astype(np.int32))
               for t in layer.get("tags_located") or []]
    if located:
        overlay = img.copy()
        for _, q in located:
            cv2.fillPoly(overlay, [q], C_TAG_LOC)
        cv2.addWeighted(overlay, 0.35, img, 0.65, 0, img)
    for tid, q in located:
        cv2.polylines(img, [q], True, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.polylines(img, [q], True, C_TAG_LOC, 2, cv2.LINE_AA)
        _label(img, f"tag {tid}?", int(q[:, 0].min()), int(q[:, 1].max()) + 3, C_TAG_LOC,
               scale=0.4, below=True)
    for d in layer.get("robots") or []:
        x1, y1, x2, y2 = map(int, d["box"])
        cv2.rectangle(img, (x1, y1), (x2, y2), C_ROBOT, 1)
        _label(img, f"robot {d['conf']:.2f}", x1, y2 + 2, C_ROBOT, scale=0.4, below=True)


_FONTS: dict = {}


def _font(size: int):
    if size not in _FONTS:
        _FONTS[size] = ImageFont.truetype(FONT_PATH, size)
    return _FONTS[size]


def legend_image(counts: list, font_size: int = 17, height: int = 30) -> Image.Image:
    """RGBA strip: per item a colour swatch + "<label> <count>"."""
    font = _font(font_size)
    sw, gap, inner = 14, 14, 6
    items = []
    for key, label, n in counts:
        items.append((key, f"{label} {n}"))
    width = sum(sw + inner + int(math.ceil(font.getlength(t))) for _, t in items) \
        + gap * (len(items) - 1) + 16
    im = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    dr = ImageDraw.Draw(im)
    dr.rounded_rectangle([0, 0, width - 1, height - 1], radius=6, fill=(0, 0, 0, 170))
    x = 8
    asc, desc = font.getmetrics()
    ty = (height - asc - desc) // 2
    sy0, sy1 = (height - sw) // 2, (height + sw) // 2
    swatch = {k: c for k, _, c in LEGEND_ITEMS}

    def rgb(bgr):
        return (int(bgr[2]), int(bgr[1]), int(bgr[0]), 255)

    for key, text in items:
        if key == "bumpers":
            dr.rectangle([x, sy0, x + sw // 2 - 1, sy1], outline=rgb(C_BUMPER["blue"]), width=2)
            dr.rectangle([x + sw // 2, sy0, x + sw, sy1], outline=rgb(C_BUMPER["red"]), width=2)
        elif key == "masks":
            dr.rectangle([x, sy0, x + sw // 2 - 1, sy1], fill=rgb(C_ALLIANCE["blue"]))
            dr.rectangle([x + sw // 2, sy0, x + sw, sy1], fill=rgb(C_ALLIANCE["red"]))
        elif key == "tracked":
            dr.rectangle([x, sy0, x + sw // 2 - 1, sy1], outline=(20, 80, 255, 255), width=2)
            dr.rectangle([x + sw // 2, sy0, x + sw, sy1], outline=(255, 30, 30, 255), width=2)
        elif key == "fuel":
            dr.ellipse([x, sy0, x + sw, sy1], outline=rgb(swatch[key]), width=2)
        else:
            dr.rectangle([x, sy0, x + sw, sy1], outline=rgb(swatch[key]), width=2)
        x += sw + inner
        dr.text((x, ty), text, font=font, fill=(235, 235, 235, 255))
        x += int(math.ceil(font.getlength(text))) + gap
    return im


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Precompute demo-reel x-ray layers.")
    ap.add_argument("replay_id")
    ap.add_argument("--start", type=float, default=0.0)
    ap.add_argument("--end", type=float, default=None)
    ap.add_argument("--layer-fps", type=float, default=LAYER_FPS)
    ap.add_argument("--db", default=None)
    ap.add_argument("--force", action="store_true", help="recompute even when cached")
    ap.add_argument("--tags-only", action="store_true",
                    help="recompute only the AprilTag layers of an existing cache")
    ap.add_argument("--focus-teams", default="",
                    help="comma list: SAM masks only for slots labelled one of these teams "
                         "(plus --focus-colours); other layers unchanged")
    ap.add_argument("--focus-colours", default="",
                    help="comma list of bumper signatures (teal,navy) that also get masks")
    args = ap.parse_args(argv)
    ft = {t.strip() for t in args.focus_teams.split(",") if t.strip()}
    fc = {t.strip() for t in args.focus_colours.split(",") if t.strip()}
    path = compute_layers(args.replay_id, args.start, args.end, args.layer_fps,
                          args.db, args.force, tags_only=args.tags_only,
                          focus_teams=ft or None, focus_colours=fc or None)
    print(path, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
