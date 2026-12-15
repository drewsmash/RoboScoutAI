#!/usr/bin/env python3
"""Interactive explainer scenes for the Parallax showcase site, from the F1 reel's caches.

  .venv/bin/python scripts/showcase_explainer.py                       # build + publish
  .venv/bin/python scripts/showcase_explainer.py --dest local --dry-run
  .venv/bin/python scripts/showcase_explainer.py --only calibration,depth --height 482

The "How it works" page draws overlays live over clean clips. Everything here is
read from caches the demo reel already made for 2026cur_f1m1 (reel.json): the
x-ray layer cache (YOLO boxes, AprilTags, SAM 3 polygons at 15 Hz), the replay's
draw list (tracked slot boxes), the bumper-read cache, the floor-fuel document
and the depth render. No model is run, nothing touches the GPU: the only work is
decoding, two calibration solves (cv2), CPU drawing and libx264.

Writes (shapes: showcase/DATA.md, "Explainer scenes"):

  site/explainer/manifest.json        the scenes in page order
  site/explainer/<name>.json          layer data (one file shared by scenes on one clip)
  media/explainer/<file>              clips, posters, stills

Built into data/showcase_cache/explainer/ first; a clip is re-encoded only when
its inputs change (a key file beside it). Publishing skips unchanged objects the
same way scripts/publish_showcase.py does (JSON compared without generated_at,
binaries by MD5). ``--only`` rebuilds some scenes and keeps the rest of an
already-published manifest.

FRAME SYNC. Clips are the main view (top ``overhead_height`` rows) at 30 fps
from the 60 fps source: clip frame i = source frame ``source_frame0 + 2 i``.
The broadcast is 30p carried in 60p (frames come in identical pairs starting
on even numbers), so an even frame0 with step 2 gives one distinct picture per
clip frame. Source frames are decoded by ffmpeg ``select`` on the frame number
(no seeking), which numbers frames exactly as cv2 / the pipeline do; each clip
is checked after encoding (frame count, first and last frame against the
source).
"""
from __future__ import annotations

import argparse
import bisect
import gzip
import hashlib
import json
import math
import re
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Optional

import numpy as np

REPO = Path(__file__).resolve().parents[1]
for _p in (REPO, REPO / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

VERSION = 1
BUILD_VERSION = 1                      # bump to re-encode every cached clip
CACHE = REPO / "data" / "showcase_cache" / "explainer"
REEL_JSON = REPO / "data" / "demo_reel" / "f1_reel" / "reel.json"
SRC_FPS = 60.0
CLIP_FPS = 30.0
STEP = 2                               # source frames per clip frame
CRF = 23
GOP = 30                               # one keyframe a second: the page scrubs
STILL_Q = 88
POSTER_Q = 3                           # ffmpeg mjpeg qscale
MAX_DATA_BYTES = 3_000_000
SECTIONS = ("calibration", "detection", "masks", "depth", "identity", "fuel")
SCENE_ORDER = ("calibration", "calibration-corner-left", "calibration-corner-right",
               "detection", "masks", "identity", "depth", "fuel", "fuel-shots")
SCENE_SECTION = {"calibration": "calibration", "calibration-corner-left": "calibration",
                 "calibration-corner-right": "calibration", "detection": "detection",
                 "masks": "masks", "identity": "identity", "depth": "depth", "fuel": "fuel",
                 "fuel-shots": "fuel"}
LAYER_TYPES = ("boxes", "quads", "polys", "lines")
CONTROL_TYPES = ("opacity", "threshold", "blend")

# CSS colours (the reel's BGR palette, as RGB)
COL = {"robots": "#ffffff", "bumpers": "alliance", "fuel": "#ffe14d", "hub_openings": "#ffa500",
       "persons": "#ff4dff", "tags": "#3cff3c", "tags_located": "#ffe628",
       "wireframe": "#78ffff", "tracks": "alliance", "masks": "alliance", "reads": "alliance",
       "shots": "#ff9600"}

READ_LABEL_MIN_P = 0.80                # sizzle_reel.READ_MIN_P: a read the reel names on screen
SHOT_LABEL_S = 0.25                    # a ball's head carries its launcher label this long
SHOT_BOX_PX = 9.0                      # half-size of the box drawn on a ball's head
# The calibration scene's match: the reel was first cut on 2026cur qm8, where the
# decoder reads only 4 of the 18 visible tags and the camera solved from them is
# visibly off; f1m1 (the reel's match now) reads 5 of 12 and both solves agree.
CALIB_CANDIDATES = [{"label": "2026cur_qm8", "replay": "db5e219e-88c3-4cfa-89b7-c93fcfb2ecf8",
                     "xray": "data/demo_reel/xray_cache/db5e219e-88c3-4cfa-89b7-c93fcfb2ecf8_71_107.jsonl.gz",
                     "t0": 72.0}]
CALIB_MIN_ERR_PX = 5.0
FUEL_T0_VIDEO = 29.5                   # reel.json chapters.ch7.t0_video (the floor-fuel chapter)
FUEL_DUR_S = 10.0
CORNER_STILL_S = 8.0                   # f1_ch_calib.TagsWireframe._corner_cams: median of 8 s


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def log(msg: str) -> None:
    print(msg, flush=True)


# ================================================================= pure: numbers + items
def r1(v) -> Optional[float]:
    if v is None:
        return None
    f = float(v)
    return round(f, 1) if math.isfinite(f) else None


def r2(v) -> Optional[float]:
    if v is None:
        return None
    f = float(v)
    return round(f, 2) if math.isfinite(f) else None


def alliance_code(a) -> Optional[str]:
    """'red'/'r'/'R2' -> 'r', 'blue'/'b'/'B1' -> 'b', else None."""
    s = str(a or "").strip().lower()
    if s.startswith("r"):
        return "r"
    if s.startswith("b"):
        return "b"
    return None


def box_item(box, conf=None, colour=None, label=None) -> list:
    """Contract ``boxes`` item: [x0, y0, x1, y1, conf|null, colour|null, label|null]."""
    x0, y0, x1, y1 = (float(v) for v in list(box)[:4])
    return [r1(x0), r1(y0), r1(x1), r1(y1), r2(conf), colour, None if label is None else str(label)]


def quad_item(corners, label=None) -> list:
    """Contract ``quads`` item: 8 corner numbers in drawing order, then a label."""
    c = [float(v) for v in np.asarray(corners, float).ravel()[:8]]
    if len(c) != 8:
        raise ValueError("a quad needs 4 corners")
    return [r1(v) for v in c] + [None if label is None else str(label)]


def decimate_poly(poly, max_pts: int) -> list:
    """Every k-th vertex so at most ``max_pts`` remain (a closed polygon keeps >= 3)."""
    pts = [p for p in poly]
    if max_pts and len(pts) > max_pts:
        k = math.ceil(len(pts) / max_pts)
        pts = pts[::k]
    return pts


def poly_item(poly, alliance=None, label=None, max_pts: int = 0) -> Optional[dict]:
    """Contract ``polys`` item {"c", "label", "p": [x, y, ...]} (int pixels), None when
    fewer than 3 vertices."""
    pts = decimate_poly(poly, max_pts)
    if len(pts) < 3:
        return None
    flat = []
    for p in pts:
        flat += [int(round(float(p[0]))), int(round(float(p[1])))]
    return {"c": alliance_code(alliance), "label": None if label is None else str(label), "p": flat}


# ================================================================= pure: x-ray lines -> layers
XRAY_BOX_KEYS = ("robots", "bumpers", "fuel", "hub_openings", "persons")


def xray_boxes(frame: dict, key: str) -> list:
    """One x-ray layer frame's ``key`` boxes as contract items. ``fuel`` entries are
    bare boxes (no confidence); ``bumpers`` carry their colour."""
    out = []
    for d in frame.get(key) or []:
        if key == "fuel":
            out.append(box_item(d))
        elif key == "bumpers":
            out.append(box_item(d["box"], d.get("conf"), alliance_code(d.get("color"))))
        else:
            out.append(box_item(d["box"], d.get("conf")))
    return out


def xray_quads(frame: dict, key: str, labelled: bool) -> list:
    return [quad_item(t["corners"], t["id"] if labelled else None) for t in frame.get(key) or []]


def sample_at(frames: list, f: int) -> Optional[int]:
    """Index of the sample drawn at source frame ``f``: the last k with frames[k] <= f
    (hold, never a future sample), None before frames[0]."""
    k = bisect.bisect_right(frames, int(f)) - 1
    return k if k >= 0 else None


def clip_source_frames(frame0: int, step: float, n: int) -> list:
    """Source frame of each clip frame (the contract: frame0 + i * step)."""
    return [int(round(frame0 + i * step)) for i in range(int(n))]


def clip_n_frames(f_first: int, f_last: int, step: int = STEP) -> int:
    return (int(f_last) - int(f_first)) // int(step) + 1


def clip_size(height: int, coord_w: int = 1920, coord_h: int = 723) -> tuple:
    """(width, height), both even, keeping the main view's aspect."""
    h = int(height) - int(height) % 2
    w = int(round(coord_w * h / coord_h))
    return w + (w % 2), h


# ================================================================= pure: wireframe
def edge_samples(p0, p1, n: int) -> np.ndarray:
    """(n + 1, 3) evenly spaced field points from p0 to p1 (both ends included)."""
    a, b = np.asarray(p0, float), np.asarray(p1, float)
    if a.shape[0] == 2:
        a, b = np.append(a, 0.0), np.append(b, 0.0)
    t = np.arange(n + 1, dtype=float)[:, None] / n
    return a + (b - a) * t


def _flat(uv: np.ndarray) -> list:
    out = []
    for u, v in uv:
        out += [r1(u), r1(v)]
    return out


def wire_sets(edges: list, projectors: list) -> list:
    """Polylines of every field edge under each projector, with identical topology.

    ``edges`` = [(p0, p1, n)]; ``projectors`` = [fn(points (N,3)) -> (uv (N,2), ok (N,))].
    Each edge is sampled at the same n + 1 points for every projector; a sample is
    kept only where EVERY projector can draw it (so set A's polyline j has exactly
    the points of set B's polyline j); an edge breaks into runs at dropped samples.
    Returns one list of flat polylines [x, y, x, y, ...] per projector."""
    sets = [[] for _ in projectors]
    for p0, p1, n in edges:
        pts = edge_samples(p0, p1, int(n))
        res = [proj(pts) for proj in projectors]
        ok = np.ones(len(pts), bool)
        for uv, good in res:
            ok &= np.asarray(good, bool) & np.all(np.isfinite(uv), axis=1)
        j = 0
        while j < len(pts):
            if not ok[j]:
                j += 1
                continue
            e = j
            while e < len(pts) and ok[e]:
                e += 1
            if e - j >= 2:
                for s, (uv, _) in zip(sets, res):
                    s.append(_flat(np.asarray(uv)[j:e]))
            j = e
    return sets


def field_edges(fm) -> list:
    """[(p0, p1, n)]: what hud_draw.draw_field_wireframe draws, with its sample counts
    (perimeter + 2 m carpet grid at 24, 2026 hubs 12, bumps / towers / trenches 8; other
    seasons' GLB groups at hud_draw._WIRE_SAMPLE_M spacing)."""
    from web import hud_draw
    from web.field.season import is_2026, wireframe_for
    L, W = fm.length_m, fm.width_m
    out = [((a[0], a[1], 0.0), (b[0], b[1], 0.0), 24)
           for a, b in [((0, 0), (L, 0)), ((L, 0), (L, W)), ((L, W), (0, W)), ((0, W), (0, 0))]]
    x = 0.0
    while x <= L + 1e-6:
        out.append(((x, 0.0, 0.0), (x, W, 0.0), 24))
        x += 2.0
    y = 0.0
    while y <= W + 1e-6:
        out.append(((0.0, y, 0.0), (L, y, 0.0), 24))
        y += 2.0
    if is_2026(fm):
        prisms = hud_draw.hub_prisms(fm)
        out += [(a, b, 12) for a, b in hud_draw.hub_wireframe_edges(prisms)]
        out += [(a, b, 8) for a, b in hud_draw.bump_wireframe_edges(prisms, W)]
        out += [(a, b, 8) for a, b in hud_draw.tower_wireframe_edges(fm)]
        out += [(a, b, 8) for a, b in hud_draw.trench_wireframe_edges(fm)]
        return out
    for name, segs in (wireframe_for(fm) or {}).items():
        if name in hud_draw.WIREFRAME_SKIP_GROUPS or segs is None or len(segs) == 0:
            continue
        for s in np.asarray(segs, float).reshape(-1, 6):
            n = int(np.clip(np.ceil(np.linalg.norm(s[3:] - s[:3]) / hud_draw._WIRE_SAMPLE_M),
                            1, hud_draw._WIRE_MAX_SAMPLES))
            out.append((tuple(s[:3]), tuple(s[3:]), n))
    return out


def drawable_projector(cal, frame_wh: tuple):
    """fn(points) -> (uv, ok) with hud_draw's drawable rule (in front of the camera,
    inside the lens fold radius, finite, within the off-screen guard)."""
    from web import hud_draw

    def proj(pts):
        return hud_draw._project_drawable(cal, pts, frame_wh)
    return proj


# ================================================================= pure: reads + shots
def read_items(reads: list, label_min_p: float = READ_LABEL_MIN_P) -> list:
    """Bumper reads of one source frame -> boxes: the bumper box that was cropped and
    read, conf = the reader's probability for its top answer, label = the digits read
    when the reader named a team at ``label_min_p`` or above (the reel's on-screen
    rule), else null (the box is still drawn: the crop was read, no number won)."""
    out = []
    for b in reads or []:
        p = b.get("p")
        team = b.get("team")
        label = team if team and p is not None and float(p) >= label_min_p else None
        out.append(box_item(b["box"], p, alliance_code(b.get("colour")), label))
    return out


def ball_head(P: np.ndarray, c0: float, c1: float, c: float) -> Optional[tuple]:
    """Where a tracked ball is at source frame ``c``: its fitted path ``P`` (n, 2) walked
    by flight progress, None outside [c0, c1]."""
    if c < c0 or c > c1:
        return None
    n = len(P)
    prog = 0.0 if c1 <= c0 else (c - c0) / (c1 - c0)
    x = prog * (n - 1)
    i = min(n - 2, int(math.floor(x)))
    a = x - i
    return (float(P[i][0] + (P[i + 1][0] - P[i][0]) * a), float(P[i][1] + (P[i + 1][1] - P[i][1]) * a))


# ================================================================= pure: manifest checks
def _need(d: dict, keys: Iterable[str], where: str, errs: list) -> None:
    for k in keys:
        if k not in d:
            errs.append(f"{where}: missing {k}")


def validate_layers_doc(doc: dict) -> list:
    """Problems with a layer data file (empty list = fine)."""
    errs: list = []
    _need(doc, ("schema", "version", "coord_size", "frames", "layers"), "data", errs)
    if errs:
        return errs
    if doc["schema"] != "parallax.showcase.layers":
        errs.append("data: wrong schema")
    fr = doc["frames"]
    if any(b <= a for a, b in zip(fr, fr[1:])):
        errs.append("data: frames not strictly ascending")
    for key, lay in doc["layers"].items():
        t = lay.get("type")
        if t not in LAYER_TYPES:
            errs.append(f"layer {key}: bad type {t}")
            continue
        if t == "lines":
            sets = lay.get("sets") or []
            if not sets:
                errs.append(f"layer {key}: no sets")
            shape = None
            for s in sets:
                _need(s, ("id", "title", "note", "lines"), f"layer {key} set", errs)
                sh = [len(x) for x in s.get("lines") or []]
                if shape is None:
                    shape = sh
                elif sh != shape:
                    errs.append(f"layer {key}: set {s.get('id')} topology differs")
            continue
        sm = lay.get("samples")
        if not isinstance(sm, list) or len(sm) != len(fr):
            errs.append(f"layer {key}: {len(sm or [])} samples for {len(fr)} frames")
            continue
        for items in sm:
            for it in items:
                if t == "boxes" and (len(it) != 7 or it[5] not in ("r", "b", None)):
                    errs.append(f"layer {key}: bad box {it}")
                    break
                if t == "quads" and len(it) != 9:
                    errs.append(f"layer {key}: bad quad {it}")
                    break
                if t == "polys" and (not isinstance(it, dict) or len(it.get("p") or []) < 6
                                     or len(it["p"]) % 2 or it.get("c") not in ("r", "b", None)):
                    errs.append(f"layer {key}: bad poly")
                    break
    return errs


def validate_manifest(m: dict, data_docs: Optional[dict] = None) -> list:
    """Problems with the manifest against the contract's required fields; with
    ``data_docs`` ({data path: doc}) also checks every layer / control names a layer
    the data file has, blend sets exist, and video bases' sync fields."""
    errs: list = []
    _need(m, ("schema", "version", "generated_at", "match", "scenes"), "manifest", errs)
    if errs:
        return errs
    if m["schema"] != "parallax.showcase.explainer":
        errs.append("manifest: wrong schema")
    ids = [s.get("id") for s in m["scenes"]]
    if len(set(ids)) != len(ids):
        errs.append("manifest: duplicate scene ids")
    for s in m["scenes"]:
        w = f"scene {s.get('id')}"
        _need(s, ("id", "section", "title", "caption", "kind"), w, errs)
        if s.get("section") not in SECTIONS:
            errs.append(f"{w}: bad section {s.get('section')}")
        if s.get("kind") == "layers":
            _need(s, ("base", "data", "layers", "controls"), w, errs)
            b = s.get("base") or {}
            if b.get("type") == "video":
                _need(b, ("url", "poster", "width", "height", "fps", "n_frames",
                          "source_frame0", "source_step"), f"{w} base", errs)
            elif b.get("type") == "image":
                _need(b, ("url", "width", "height", "source_frame"), f"{w} base", errs)
            else:
                errs.append(f"{w}: bad base type")
            doc = (data_docs or {}).get(s.get("data"))
            keys = set((doc or {}).get("layers") or {})
            for lay in s.get("layers") or []:
                _need(lay, ("key", "title", "colour", "on"), f"{w} layer", errs)
                if doc is not None and lay.get("key") not in keys:
                    errs.append(f"{w}: layer {lay.get('key')} not in {s.get('data')}")
            shown = {lay.get("key") for lay in s.get("layers") or []}
            for c in s.get("controls") or []:
                if c.get("type") not in CONTROL_TYPES:
                    errs.append(f"{w}: bad control {c.get('type')}")
                    continue
                named = c.get("layers") if c["type"] == "threshold" else [c.get("layer")]
                for k in named or []:
                    if k not in shown:
                        errs.append(f"{w}: control on {k}, not a scene layer")
                if c["type"] == "blend" and doc is not None:
                    sets = {x["id"] for x in doc["layers"].get(c.get("layer"), {}).get("sets") or []}
                    if c.get("from") not in sets or c.get("to") not in sets:
                        errs.append(f"{w}: blend sets {c.get('from')}/{c.get('to')} missing")
        elif s.get("kind") == "compare":
            _need(s, ("mode", "labels", "media"), w, errs)
            if s.get("mode") not in ("wipe", "fade"):
                errs.append(f"{w}: bad mode")
            md = s.get("media") or {}
            if md.get("type") == "video":
                _need(md, ("url", "poster", "layout", "width", "height", "fps", "n_frames"),
                      f"{w} media", errs)
            elif md.get("type") == "image":
                _need(md, ("a", "b", "width", "height"), f"{w} media", errs)
            else:
                errs.append(f"{w}: bad media type")
        else:
            errs.append(f"{w}: bad kind {s.get('kind')}")
    return errs


def merge_scenes(old: Optional[list], new: list, rebuilt: set) -> list:
    """Scenes in page order: ``new`` ones, plus ``old`` ones whose id was not rebuilt
    (an id rebuilt but now skipped is dropped)."""
    by = {s["id"]: s for s in (old or []) if s.get("id") not in rebuilt}
    by.update({s["id"]: s for s in new})
    order = {k: i for i, k in enumerate(SCENE_ORDER)}
    return sorted(by.values(), key=lambda s: order.get(s["id"], 999))


MEDIA_REF_FIELDS = {"base": ("url", "poster"), "media": ("url", "poster", "a", "b")}


def version_manifest(manifest: dict, md5_of) -> dict:
    """Every media reference of the scenes (``base.url/poster``, ``media.url/
    poster/a/b``) as ``<path>?v=<content md5 prefix>`` (showcase/DATA.md
    "Media"), so a rebuilt clip or still under the same key gets a new URL.
    ``md5_of(path)`` -> md5 hex of the object at media/<path>, or None (left
    bare). ``data`` refs (under /data/, short cache + ETag) stay unversioned."""
    from showcase.storage import unversioned, versioned
    for s in manifest.get("scenes") or []:
        for block, fields in MEDIA_REF_FIELDS.items():
            b = s.get(block)
            if not isinstance(b, dict):
                continue
            for f in fields:
                if isinstance(b.get(f), str):
                    b[f] = versioned(b[f], md5_of(unversioned(b[f])))
    return manifest


def match_label_of(match_key: str) -> str:
    from scripts.publish_showcase import match_label
    m = re.fullmatch(r"(\d{4})[a-z0-9]+_(qm|ef|qf|sf|f)(\d+)(?:m(\d+))?", match_key)
    if not m:
        return match_key
    year, lvl, a, b = int(m.group(1)), m.group(2), int(m.group(3)), m.group(4)
    if lvl == "qm":
        return match_label(lvl, 1, a, year)
    return match_label(lvl, a, int(b or 1), year)


def dumps(obj) -> bytes:
    return json.dumps(obj, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


# ================================================================= media helpers
def stat_key(p) -> list:
    p = Path(p)
    if not p.is_file():
        return [str(p), None]
    st = p.stat()
    return [p.name, st.st_size, int(st.st_mtime)]


def file_hash(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()[:12]


def key_of(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()[:20]


def cached(out: Path, key: str) -> bool:
    k = out.with_name(out.name + ".key")
    return out.is_file() and k.is_file() and k.read_text().strip() == key


def mark(out: Path, key: str) -> None:
    out.with_name(out.name + ".key").write_text(key + "\n")


def source_frames(src, frames: list, crop_h: int, width: int = 1920, height: int = 1080):
    """Yield (frame number, BGR (crop_h, width)) for ``frames`` (ascending), decoded by
    ffmpeg's frame counter (n = the pipeline's / cv2's frame number), no seeking."""
    want = sorted(set(int(f) for f in frames))
    lo, hi = want[0], want[-1]
    if len(want) > 1 and all(b - a == want[1] - want[0] for a, b in zip(want, want[1:])):
        st = want[1] - want[0]
        expr = f"between(n\\,{lo}\\,{hi})*not(mod(n-{lo}\\,{st}))"
    else:
        expr = "+".join(f"eq(n\\,{f})" for f in want)
    cmd = ["ffmpeg", "-v", "error", "-nostdin", "-threads", "4", "-i", str(src), "-map", "0:v:0",
           "-vf", f"select={expr},format=bgr24,crop={width}:{crop_h}:0:0", "-fps_mode", "passthrough",
           "-f", "rawvideo", "-pix_fmt", "bgr24", "-"]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE)
    size = width * crop_h * 3
    try:
        for f in want:
            buf = proc.stdout.read(size)
            if len(buf) < size:
                raise RuntimeError(f"source decode ended before frame {f}")
            yield f, np.frombuffer(buf, np.uint8).reshape(crop_h, width, 3)
    finally:
        proc.stdout.close()
        proc.kill()
        proc.wait()


def video_frames(path, width: int, height: int):
    """Yield every frame of ``path`` as BGR (height, width)."""
    cmd = ["ffmpeg", "-v", "error", "-nostdin", "-i", str(path), "-map", "0:v:0",
           "-fps_mode", "passthrough", "-f", "rawvideo", "-pix_fmt", "bgr24", "-"]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE)
    size = width * height * 3
    try:
        while True:
            buf = proc.stdout.read(size)
            if len(buf) < size:
                return
            yield np.frombuffer(buf, np.uint8).reshape(height, width, 3)
    finally:
        proc.stdout.close()
        proc.kill()
        proc.wait()


class Encoder:
    """BGR frames -> H.264 high yuv420p, faststart, no audio, CPU libx264."""

    def __init__(self, out: Path, w: int, h: int, fps: float = CLIP_FPS):
        self.out = out
        self.part = out.with_suffix(".part.mp4")
        out.parent.mkdir(parents=True, exist_ok=True)
        cmd = ["ffmpeg", "-v", "error", "-nostdin", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24",
               "-s", f"{w}x{h}", "-r", f"{fps:g}", "-i", "-", "-an",
               "-c:v", "libx264", "-preset", "slow", "-crf", str(CRF), "-profile:v", "high",
               "-pix_fmt", "yuv420p", "-g", str(GOP), "-movflags", "+faststart", str(self.part)]
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        self.n = 0

    def write(self, img: np.ndarray) -> None:
        self.proc.stdin.write(np.ascontiguousarray(img).tobytes())
        self.n += 1

    def close(self) -> None:
        self.proc.stdin.close()
        if self.proc.wait() != 0:
            raise RuntimeError(f"ffmpeg failed on {self.out.name}")
        self.part.replace(self.out)

    def kill(self) -> None:
        self.proc.kill()
        self.part.unlink(missing_ok=True)


def probe(path) -> dict:
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_packets",
                          "-show_entries", "stream=avg_frame_rate,nb_read_packets,width,height,"
                          "codec_name,profile,pix_fmt", "-of", "json", str(path)],
                         capture_output=True, text=True, check=True).stdout
    st = json.loads(out)["streams"][0]
    n, d = st["avg_frame_rate"].split("/")
    return {"fps": float(n) / float(d), "n_frames": int(st["nb_read_packets"]),
            "width": st["width"], "height": st["height"], "codec": st["codec_name"],
            "profile": st.get("profile"), "pix_fmt": st.get("pix_fmt")}


def poster(mp4: Path, out: Path) -> None:
    subprocess.run(["ffmpeg", "-v", "error", "-nostdin", "-y", "-i", str(mp4), "-frames:v", "1",
                    "-q:v", str(POSTER_Q), str(out)], check=True)


def clip_frame(mp4: Path, i: int, w: int, h: int) -> np.ndarray:
    raw = subprocess.run(["ffmpeg", "-v", "error", "-nostdin", "-i", str(mp4), "-vf",
                          f"select=eq(n\\,{int(i)})", "-fps_mode", "passthrough", "-frames:v", "1",
                          "-f", "rawvideo", "-pix_fmt", "bgr24", "-"],
                         capture_output=True, check=True).stdout
    return np.frombuffer(raw[:w * h * 3], np.uint8).reshape(h, w, 3)


def mad(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.abs(a.astype(np.int16) - b.astype(np.int16)).mean())


def verify_clip(mp4: Path, src, frame0: int, n: int, w: int, h: int, main_h: int,
                stacked: bool = False) -> dict:
    """Frame count, codec, and clip frames 0 / n-1 against source frames frame0 /
    frame0 + (n-1) * STEP (top half for stacked clips): each must be closer to its own
    source frame than to the distinct picture one clip frame away."""
    import cv2
    p = probe(mp4)
    hh = h * 2 if stacked else h
    if p["n_frames"] != n or p["width"] != w or p["height"] != hh:
        raise RuntimeError(f"{mp4.name}: {p['n_frames']} frames {p['width']}x{p['height']}, "
                           f"expected {n} {w}x{hh}")
    last = frame0 + (n - 1) * STEP
    checks = [(0, frame0, frame0 + STEP), (n - 1, last, last - STEP)]
    src_imgs = dict(source_frames(src, [c for _, a, b in checks for c in (a, b)], main_h))
    out = {"n_frames": p["n_frames"], "profile": p["profile"], "pix_fmt": p["pix_fmt"], "ends": []}
    for i, own, other in checks:
        got = clip_frame(mp4, i, w, hh)[:h]
        a = cv2.resize(src_imgs[own], (w, h), interpolation=cv2.INTER_AREA)
        b = cv2.resize(src_imgs[other], (w, h), interpolation=cv2.INTER_AREA)
        d_own, d_other = mad(got, a), mad(got, b)
        out["ends"].append([i, own, round(d_own, 2), round(d_other, 2)])
        if not d_own < d_other:
            raise RuntimeError(f"{mp4.name}: clip frame {i} matches source {other} "
                               f"({d_other:.2f}) better than {own} ({d_own:.2f})")
    return out


# ================================================================= the build
class Explainer:
    def __init__(self, height: int, dry_run: bool):
        self.height, self.dry = height, dry_run
        self.w, self.h = clip_size(height)
        self.cfg = json.loads(REEL_JSON.read_text())
        self.files: list = []           # (storage key, kind, path | obj)
        self.notes: list = []
        self.data_docs: dict = {}
        self._ctx = None
        self._shared = None
        CACHE.mkdir(parents=True, exist_ok=True)

    # -- the loaded match (sizzle_reel.Ctx: replay, calibration, caches) ------------
    @property
    def ctx(self):
        if self._ctx is None:
            import sizzle_reel as sr
            cfg = self.cfg
            sr.REPLAY = cfg["replay"]
            sr.XRAY_CACHE = REPO / cfg["xray"]
            sr.FUEL_DOC, sr.READS = REPO / cfg["fuel_doc"], REPO / cfg["reads"]
            sr.OUT_DIR = REPO / cfg["work_dir"]
            sr.FPS = int(CLIP_FPS)
            t0 = time.time()
            self._ctx = sr.Ctx()
            self.sr = sr
            hdr, _ = self._ctx.xl.load_cache(sr.XRAY_CACHE)
            self.xray_header = hdr or {}
            log(f"loaded {cfg['match_key']} replay {cfg['replay'][:8]} ({time.time() - t0:.1f} s); "
                f"source {self._ctx.rp.src}")
        return self._ctx

    @property
    def src(self):
        return self.ctx.rp.src

    @property
    def main_h(self) -> int:
        return int(self.ctx.main_h)

    def add_json(self, name: str, doc: dict) -> str:
        errs = validate_layers_doc(doc)
        if errs:
            raise RuntimeError(f"{name}: " + "; ".join(errs[:5]))
        body = dumps(doc)
        path = CACHE / name
        path.write_bytes(body)
        gz = len(gzip.compress(body, 9))
        if len(body) > MAX_DATA_BYTES:
            self.notes.append(f"WARNING {name} is {len(body) / 1e6:.2f} MB raw")
        log(f"  data {name}: {len(body) / 1e6:.2f} MB raw, {gz / 1e6:.2f} MB gzipped")
        self.data_docs[f"explainer/{name}"] = doc
        self.files.append((f"site/explainer/{name}", "json", doc))
        return f"explainer/{name}"

    def add_media(self, name: str, path: Path, kind: str) -> str:
        self.files.append((f"media/explainer/{name}", kind, path))
        return f"explainer/{name}"

    # -- clips ------------------------------------------------------------------
    def encode_main_clip(self, name: str, frame0: int, n: int, extra_key=None) -> Optional[Path]:
        """Clean main-view clip: source frames frame0 + 2 i, cropped, scaled."""
        import cv2
        out = CACHE / name
        key = key_of(["main", BUILD_VERSION, stat_key(self.src), frame0, n, STEP, self.w, self.h,
                      self.main_h, CRF, GOP, extra_key])
        if cached(out, key):
            log(f"  clip {name}: cached")
            return out
        if self.dry:
            log(f"  clip {name}: would encode {n} frames (dry run)")
            return None
        t0 = time.time()
        enc = Encoder(out, self.w, self.h)
        try:
            for _, img in source_frames(self.src, clip_source_frames(frame0, STEP, n), self.main_h):
                enc.write(cv2.resize(img, (self.w, self.h), interpolation=cv2.INTER_AREA))
            enc.close()
        except BaseException:
            enc.kill()
            raise
        v = verify_clip(out, self.src, frame0, n, self.w, self.h, self.main_h)
        log(f"  clip {name}: {n} frames, {out.stat().st_size / 1e6:.1f} MB, {time.time() - t0:.0f} s; "
            f"check {v}")
        poster(out, out.with_suffix(".jpg"))
        mark(out, key)
        return out

    def video_base(self, name: str, frame0: int, n: int, path: Optional[Path]) -> dict:
        stem = Path(name).stem
        if path is not None:
            self.add_media(name, path, "mp4")
            self.add_media(f"{stem}.jpg", path.with_suffix(".jpg"), "jpg")
        return {"type": "video", "url": f"explainer/{name}", "poster": f"explainer/{stem}.jpg",
                "width": self.w, "height": self.h, "fps": CLIP_FPS, "n_frames": int(n),
                "source_frame0": int(frame0), "source_step": float(STEP)}

    # ======================================================= scenes: calibration
    def _match_ctx(self, replay: str, xray: Path):
        """A sizzle_reel.Ctx for another replay (the module's globals are swapped for
        the load and put back, so the f1m1 context is unaffected)."""
        sr = self.sr if hasattr(self, "sr") else None
        if sr is None:
            _ = self.ctx
            sr = self.sr
        saved = (sr.REPLAY, sr.XRAY_CACHE)
        try:
            sr.REPLAY, sr.XRAY_CACHE = replay, xray
            return sr.Ctx()
        finally:
            sr.REPLAY, sr.XRAY_CACHE = saved

    def scene_calibration(self) -> list:
        """The two-solve story on the match where the decoded tags alone give a visibly
        wrong camera (CALIB_CANDIDATES in order; the first whose decoded-only solve is
        off by CALIB_MIN_ERR_PX or more), else on the reel's own match."""
        import cv2
        import f1_chapters  # noqa: F401  (loads f1_ch_calib in the order it expects)
        import f1_ch_calib as fcc
        t0_f1 = float(((self.cfg.get("chapters") or {}).get("ch1") or {}).get("t0", 72.0))
        tries = [(c["label"], c["replay"], REPO / c["xray"], c["t0"]) for c in CALIB_CANDIDATES]
        tries.append((None, None, None, t0_f1))
        pick = None
        for label, replay, xray, t0 in tries:
            if replay is not None and not xray.is_file():
                log(f"  {label}: x-ray cache missing ({xray.name})")
                continue
            ctx = self.ctx if replay is None else self._match_ctx(replay, xray)
            tw = fcc.TagsWireframe(ctx, {"t0": t0, "corners": False})
            ok = tw.cal_a is not None
            log(f"  {label or self.cfg['match_key']}: decoded-only "
                f"{tw.err_a if ok else 'n/a'} px, all-tags {tw.err_b:.2f} px")
            if ok and (replay is None or tw.err_a >= CALIB_MIN_ERR_PX):
                pick = (label or self.cfg["match_key"], ctx, tw, t0)
                break
        if pick is None:
            return [("calibration", "the decoded-tags-only solve failed (or every tag decoded): "
                     "no two solves to blend")]
        mkey, ctx, tw, t0 = pick
        dr = self.sr.dr
        c = int(round(dr.source_position(t0, ctx.ts, ctx.fns)))
        c -= c % 2
        size = (int(tw.size[0]), int(tw.size[1]))
        img = next(source_frames(ctx.rp.src, [c], int(ctx.main_h)))[1]
        still = CACHE / "calibration.jpg"
        cv2.imwrite(str(still), img, [cv2.IMWRITE_JPEG_QUALITY, STILL_Q])
        edges = field_edges(ctx.fm)
        set_a, set_b = wire_sets(edges, [drawable_projector(tw.cal_a, size),
                                         drawable_projector(tw.cal_b, size)])
        n_dec, n_all, n_loc = len(tw.dec), len(tw.all), len(tw.loc)
        doc = {"schema": "parallax.showcase.layers", "version": VERSION,
               "coord_size": [int(img.shape[1]), int(img.shape[0])], "frames": [c],
               "layers": {
                   "tags": {"type": "quads", "samples": [
                       [quad_item(tw.dec[t], t) for t in tw.dec_order]]},
                   "tags_located": {"type": "quads", "samples": [
                       [quad_item(tw.loc[t]) for t in tw.loc_order]]},
                   "wireframe": {"type": "lines", "sets": [
                       {"id": f"read{n_dec}", "title": f"{n_dec} tags the detector decoded",
                        "note": f"{tw.err_a:.1f} px mean error", "lines": set_a},
                       {"id": f"all{n_all}",
                        "title": f"All {n_all} tags, {n_loc} located by template",
                        "note": f"{tw.err_b:.1f} px mean error", "lines": set_b}]}}}
        n_pts = sum(len(x) for x in set_a) // 2
        log(f"  wireframe: {len(set_a)} polylines, {n_pts} points per set; errors "
            f"{tw.err_a:.2f} / {tw.err_b:.2f} px")
        data = self.add_json("calibration.json", doc)
        url = self.add_media("calibration.jpg", still, "jpg")
        scene = {
            "id": "calibration", "section": "calibration", "kind": "layers",
            "title": "AprilTags pin the camera to the field",
            "caption": (f"In {match_label_of(mkey)} the detector decodes only {n_dec} AprilTags in the "
                        f"main view, and a camera solved from those alone misses the corners of all "
                        f"{n_all} tags by {tw.err_a:.1f} px on average. Template matching finds the "
                        f"other {n_loc}, and the solve from all {n_all} brings the mean error down "
                        f"to {tw.err_b:.1f} px."),
            "base": {"type": "image", "url": url, "width": int(img.shape[1]),
                     "height": int(img.shape[0]), "source_frame": c},
            "data": data,
            "layers": [{"key": "tags", "title": "Tags decoded", "colour": COL["tags"], "on": True},
                       {"key": "tags_located", "title": "Tags found by template",
                        "colour": COL["tags_located"], "on": True},
                       {"key": "wireframe", "title": "Field wireframe", "colour": COL["wireframe"],
                        "on": True}],
            "controls": [{"type": "blend", "layer": "wireframe", "label": "Tags used",
                          "from": f"read{n_dec}", "to": f"all{n_all}", "value": 0}]}
        log(f"  calibration from {mkey}, source frame {c}: {n_dec} decoded {sorted(tw.dec)}, "
            f"{n_loc} located {sorted(tw.loc)}")
        self.cal_info = {"match": mkey, "t0": t0, "frame": c, "n_dec": n_dec, "n_loc": n_loc,
                         "err_a": tw.err_a, "err_b": tw.err_b, "dec": tw.dec, "loc": tw.loc,
                         "cal_a": tw.cal_a, "cal_b": tw.cal_b}
        return [scene]

    def scene_corners(self) -> list:
        """One scene per calibrated corner camera: its tags (read + found on a median of
        8 s of footage, as the reel does) and its wireframe through the calibration the
        pipeline saved for it (one solve: no blend)."""
        import cv2
        import f1_chapters  # noqa: F401  (loads f1_ch_calib in the order it expects)
        import f1_ch_calib as fcc
        from web.field.apriltag_detect import detect_tags
        from web.field.tag_locator import tag_pairs
        ctx, fm = self.ctx, self.ctx.fm
        try:
            views = fcc.corner_cameras(ctx.rp)
        except Exception as e:                                   # noqa: BLE001
            return [(f"calibration-corner-{s}", f"corner cameras not loaded: {e}")
                    for s in ("left", "right")]
        by = {v.name: v for v in views}
        t0 = float(((self.cfg.get("chapters") or {}).get("ch1") or {}).get("t0", 72.0))
        dr = self.sr.dr
        c0 = int(round(dr.source_position(t0, ctx.ts, ctx.fns)))
        c0 -= c0 % 2
        stack_f = [c0 + int(SRC_FPS) * i for i in range(int(CORNER_STILL_S))]
        stack = dict(source_frames(self.src, stack_f, int(ctx.rp.vh)))
        med = np.median(np.stack([stack[f] for f in stack_f]), 0).astype(np.uint8)
        pairs = tag_pairs(fm)
        out = []
        for side in ("left", "right"):
            sid = f"calibration-corner-{side}"
            v = by.get(f"corner_{side}")
            if v is None:
                out.append((sid, f"no calibrated corner_{side} camera for this match"))
                continue
            x, y, w, h = (int(q) for q in v.crop)
            cal = v.calibration
            dec, loc = ctx.xl.tag_layers(v.extract(med), ctx.xl.predicted_tags(cal, fm), pairs,
                                         detect_tags)
            dq = {int(d["id"]): np.array(d["corners"], float).reshape(4, 2)
                  for d in dec if int(d["id"]) in fm.tags}
            lq = {int(d["id"]): np.array(d["corners"], float).reshape(4, 2)
                  for d in loc if int(d["id"]) in fm.tags and int(d["id"]) not in dq}
            allq = {**lq, **dq}
            if not allq:
                out.append((sid, f"no tags read or found in corner_{side}"))
                continue
            errs = []
            for tid, px in allq.items():
                uv, _ = cal.project_checked(fm.tag_corners_3d(tid), margin_px=None)
                errs += list(np.linalg.norm(uv - px, axis=1))
            err = float(np.mean(errs))
            size = (w, h)
            (lines,) = wire_sets(field_edges(fm), [drawable_projector(cal, size)])
            lines = self._mask_lines(lines, v.masks, max(0, self.main_h - y), size)
            img = stack[c0][y:y + h, x:x + w]
            name = f"calibration_corner_{side}"
            still = CACHE / f"{name}.jpg"
            cv2.imwrite(str(still), img, [cv2.IMWRITE_JPEG_QUALITY, STILL_Q])
            order = lambda d: sorted(d, key=lambda t: d[t][:, 0].mean())   # noqa: E731
            doc = {"schema": "parallax.showcase.layers", "version": VERSION, "coord_size": [w, h],
                   "frames": [c0],
                   "layers": {
                       "tags": {"type": "quads", "samples": [[quad_item(dq[t], t) for t in order(dq)]]},
                       "tags_located": {"type": "quads", "samples": [[quad_item(lq[t]) for t in order(lq)]]},
                       "wireframe": {"type": "lines", "sets": [
                           {"id": "saved", "title": "The calibration the pipeline saved for this camera",
                            "note": f"{err:.1f} px mean error", "lines": lines}]}}}
            data = self.add_json(f"{name}.json", doc)
            url = self.add_media(f"{name}.jpg", still, "jpg")
            log(f"  {sid}: {len(dq)} read {sorted(dq)}, {len(lq)} found {sorted(lq)}, "
                f"error {err:.2f} px, {len(lines)} polylines")
            out.append({
                "id": sid, "section": "calibration", "kind": "layers",
                "title": f"The {side} corner camera",
                "caption": (f"The {side} corner inset gets the same treatment: {len(dq)} tags "
                            f"decoded and {len(lq)} found by template. The wireframe is drawn "
                            f"through the calibration the pipeline saved for this camera, "
                            f"{err:.1f} px mean error over those {len(allq)} tags."),
                "base": {"type": "image", "url": url, "width": w, "height": h, "source_frame": c0},
                "data": data,
                "layers": [{"key": "tags", "title": "Tags decoded", "colour": COL["tags"], "on": True},
                           {"key": "tags_located", "title": "Tags found by template",
                            "colour": COL["tags_located"], "on": True},
                           {"key": "wireframe", "title": "Field wireframe",
                            "colour": COL["wireframe"], "on": True}],
                "controls": []})
        return out

    @staticmethod
    def _mask_lines(lines: list, masks, top_rows: int, size: tuple) -> list:
        """Break polylines where they cross the broadcast graphics masked out of a corner
        view, or the rows of it that belong to the main view (the reel blanks them)."""
        def bad(x, y):
            if y < top_rows:
                return True
            return any(mx <= x < mx + mw and my <= y < my + mh for mx, my, mw, mh in masks or ())
        out = []
        for ln in lines:
            run: list = []
            for i in range(0, len(ln), 2):
                if bad(ln[i], ln[i + 1]):
                    if len(run) >= 4:
                        out.append(run)
                    run = []
                else:
                    run += [ln[i], ln[i + 1]]
            if len(run) >= 4:
                out.append(run)
        return out

    # ======================================================= the shared detection clip
    def shared(self) -> dict:
        """The x-ray range clip + its layer data file (detection, masks, identity,
        fuel-shots all read it)."""
        if self._shared is not None:
            return self._shared
        ctx, sr = self.ctx, self.sr
        xl = ctx.xl
        frames = [int(f["frame"]) for f in ctx.xray.frames]
        f_first, f_last = frames[0], frames[-1]
        if f_first % 2:
            f_first += 1
        n = clip_n_frames(f_first, f_last)
        rng = self.xray_header.get("range") or [None, None]
        name = f"main_{rng[0]:g}_{rng[1]:g}"
        t0 = time.time()
        layers = {k: {"type": "boxes", "samples": []} for k in XRAY_BOX_KEYS}
        layers.update({"tracks": {"type": "boxes", "samples": []},
                       "masks": {"type": "polys", "samples": []},
                       "reads": {"type": "boxes", "samples": []},
                       "shots": {"type": "boxes", "samples": []}})
        stats = {k: [] for k in layers}
        named_slots, reads_named, reads_total, ball_ids = set(), 0, 0, set()
        shots_by = {}
        for f in ctx.xray.frames:
            c = int(f["frame"])
            for k in XRAY_BOX_KEYS:
                items = xray_boxes(f, k)
                layers[k]["samples"].append(items)
            line, rows = ctx.line_at(c)
            prompts = xl.tracked_prompts(line, rows, ctx.rp.corr_by_label, (ctx.rp.vw, self.main_h))
            tracks = []
            for slot, alliance, box in prompts:
                team = ctx.team_of(slot, rows)
                if team:
                    named_slots.add((c, slot))
                tracks.append(box_item(box, None, alliance_code(alliance or slot), team))
            layers["tracks"]["samples"].append(tracks)
            polys = []
            for m in f.get("masks") or []:
                it = poly_item(m["poly"], m.get("alliance") or m.get("slot"),
                               ctx.team_of(m.get("slot"), rows))
                if it is not None:
                    polys.append(it)
            layers["masks"]["samples"].append(polys)
            rd = read_items(ctx.reads.get(c) or [])
            reads_total += len(rd)
            reads_named += sum(1 for it in rd if it[6])
            layers["reads"]["samples"].append(rd)
            shots = []
            for b in sr.balls_between(ctx, c - 3 * SRC_FPS, c + 1):
                hd = ball_head(b["P"], b["c0"], b["c1"], c)
                if hd is None:
                    continue
                ball_ids.add(b["id"])
                word = "pass" if sr._ball_word(b) == "PASS" else "shot"
                who = None
                if b.get("robot") and not b.get("ambiguous"):
                    who = ctx.launcher_name({"robot": b["robot"], "alliance": b.get("alliance")}, rows)
                if b["id"] not in shots_by:
                    shots_by[b["id"]] = (word, who)
                label = f"{who} {word}" if who else word
                if c - b["c0"] > SHOT_LABEL_S * SRC_FPS:
                    label = None
                s = SHOT_BOX_PX
                shots.append(box_item((hd[0] - s, hd[1] - s, hd[0] + s, hd[1] + s), None,
                                      alliance_code(b.get("alliance")), label))
            layers["shots"]["samples"].append(shots)
            for k in stats:
                stats[k].append(len(layers[k]["samples"][-1]))
        doc = {"schema": "parallax.showcase.layers", "version": VERSION,
               "coord_size": [int(ctx.rp.vw), self.main_h], "frames": frames, "layers": layers}
        body = len(dumps(doc))
        if body > MAX_DATA_BYTES:                       # decimate polygons, never time
            for k in (24, 16, 12):
                for sm in layers["masks"]["samples"]:
                    for it in sm:
                        p = it["p"]
                        pts = decimate_poly(list(zip(p[::2], p[1::2])), k)
                        it["p"] = [v for xy in pts for v in xy]
                body = len(dumps(doc))
                self.notes.append(f"mask polygons decimated to <= {k} vertices")
                if body <= MAX_DATA_BYTES:
                    break
        data = self.add_json(f"f1m1_{name}.json", doc)
        log(f"  layers built in {time.time() - t0:.1f} s")
        path = self.encode_main_clip(f"{name}.mp4", f_first, n)
        base = self.video_base(f"{name}.mp4", f_first, n, path)
        mean = {k: float(np.mean(v)) for k, v in stats.items()}
        n_shot = sum(1 for w, _ in shots_by.values() if w == "shot")
        n_pass = sum(1 for w, _ in shots_by.values() if w == "pass")
        n_named_balls = sum(1 for _, who in shots_by.values() if who)
        self._shared = {"data": data, "base": base, "frames": frames, "mean": mean,
                        "duration": (f_last - f_first) / SRC_FPS, "n": n, "f0": f_first,
                        "reads_total": reads_total, "reads_named": reads_named,
                        "n_samples": len(frames), "n_shot": n_shot, "n_pass": n_pass,
                        "n_named_balls": n_named_balls, "named_track_frac":
                        (len(named_slots) / max(1, sum(stats["tracks"])))}
        return self._shared

    def scene_detection(self) -> list:
        sh = self.shared()
        det = float(self.xray_header.get("det_conf") or 0.35)
        m = sh["mean"]
        scene = {
            "id": "detection", "section": "detection", "kind": "layers",
            "title": "What the detectors see",
            "caption": (f"{sh['duration']:.0f} seconds of Final 1, with the detector output sampled "
                        f"{sh['n_samples']} times at 15 Hz. Above {det:.2f} confidence YOLO finds "
                        f"{m['robots']:.1f} robots, {m['bumpers']:.1f} bumpers and {m['fuel']:.1f} "
                        f"balls in flight per sample on average."),
            "base": sh["base"], "data": sh["data"],
            "layers": [{"key": "robots", "title": "Robots", "colour": COL["robots"], "on": True},
                       {"key": "bumpers", "title": "Bumpers", "colour": COL["bumpers"], "on": True},
                       {"key": "fuel", "title": "Fuel in flight", "colour": COL["fuel"], "on": True},
                       {"key": "hub_openings", "title": "Hub openings",
                        "colour": COL["hub_openings"], "on": False},
                       {"key": "persons", "title": "People", "colour": COL["persons"], "on": False}],
            "controls": [{"type": "threshold", "layers": ["robots", "bumpers", "hub_openings", "persons"],
                          "label": "Minimum confidence", "min": det, "max": 1.0, "step": 0.01,
                          "value": det}]}
        return [scene]

    def scene_masks(self) -> list:
        sh = self.shared()
        m = sh["mean"]
        return [{
            "id": "masks", "section": "masks", "kind": "layers",
            "title": "Box prompts to SAM 3 masks",
            "caption": (f"Each tracked robot's box is the prompt for a SAM 3 mask: {m['tracks']:.1f} "
                        f"tracked boxes and {m['masks']:.1f} masks per sample on average over the "
                        f"same {sh['duration']:.0f} seconds."),
            "base": sh["base"], "data": sh["data"],
            "layers": [{"key": "masks", "title": "SAM 3 masks", "colour": COL["masks"], "on": True},
                       {"key": "tracks", "title": "Tracked boxes (prompts)", "colour": COL["tracks"],
                        "on": True}],
            "controls": [{"type": "opacity", "layer": "masks", "label": "Mask opacity", "value": 0.55}]}]

    def scene_identity(self) -> list:
        sh = self.shared()
        if not sh["reads_total"]:
            return [("identity", "the bumper-read cache has no reads in the clip range")]
        pct = 100.0 * sh["reads_named"] / sh["reads_total"]
        return [{
            "id": "identity", "section": "identity", "kind": "layers",
            "title": "Reading bumper numbers",
            "caption": (f"Every bumper crop is read by a digit model: {sh['reads_total']:,} reads in "
                        f"the {sh['n_samples']} samples shown, {pct:.0f}% of them naming a team at "
                        f"{READ_LABEL_MIN_P:.2f} or higher. The track labels are the team each "
                        f"tracked robot ended up with."),
            "base": sh["base"], "data": sh["data"],
            "layers": [{"key": "tracks", "title": "Tracked robots", "colour": COL["tracks"], "on": True},
                       {"key": "reads", "title": "Bumper reads", "colour": COL["reads"], "on": True}],
            "controls": [{"type": "threshold", "layers": ["reads"], "label": "Minimum read confidence",
                          "min": 0.0, "max": 1.0, "step": 0.01, "value": 0.0}]}]

    def scene_fuel_shots(self) -> list:
        sh = self.shared()
        if not sh["n_shot"] + sh["n_pass"]:
            return [("fuel-shots", "no tracked balls in the clip range")]
        return [{
            "id": "fuel-shots", "section": "fuel", "kind": "layers",
            "title": "Shots, ball by ball",
            "caption": (f"The 60 Hz ball tracker follows {sh['n_shot']} balls shot and {sh['n_pass']} "
                        f"passed through these {sh['duration']:.0f} seconds; {sh['n_named_balls']} "
                        f"of them are traced back to the robot that launched them."),
            "base": sh["base"], "data": sh["data"],
            "layers": [{"key": "tracks", "title": "Tracked robots", "colour": COL["tracks"], "on": True},
                       {"key": "fuel", "title": "Fuel detections", "colour": COL["fuel"], "on": False},
                       {"key": "shots", "title": "Tracked balls", "colour": COL["shots"], "on": True}],
            "controls": []}]

    # ======================================================= compare scenes
    def _stacked(self, name: str, frame0: int, n: int, key_extra, bottom_fn) -> Optional[Path]:
        """Stacked clip: clean main view on top, bottom_fn(k, source frame, main BGR) below."""
        import cv2
        out = CACHE / name
        key = key_of(["stack", BUILD_VERSION, stat_key(self.src), frame0, n, STEP, self.w, self.h,
                      self.main_h, CRF, GOP, key_extra])
        if cached(out, key):
            log(f"  clip {name}: cached")
            return out
        if self.dry:
            log(f"  clip {name}: would encode {n} stacked frames (dry run)")
            return None
        t0 = time.time()
        enc = Encoder(out, self.w, self.h * 2)
        try:
            for k, (c, img) in enumerate(source_frames(self.src, clip_source_frames(frame0, STEP, n),
                                                       self.main_h)):
                top = cv2.resize(img, (self.w, self.h), interpolation=cv2.INTER_AREA)
                bot = bottom_fn(k, c, img)
                if bot.shape[:2] != (self.h, self.w):
                    bot = cv2.resize(bot, (self.w, self.h), interpolation=cv2.INTER_AREA)
                enc.write(np.vstack([top, bot]))
            enc.close()
        except BaseException:
            enc.kill()
            raise
        v = verify_clip(out, self.src, frame0, n, self.w, self.h, self.main_h, stacked=True)
        log(f"  clip {name}: {n} frames, {out.stat().st_size / 1e6:.1f} MB, {time.time() - t0:.0f} s; "
            f"check {v}")
        poster(out, out.with_suffix(".jpg"))
        mark(out, key)
        return out

    def compare_media(self, name: str, path: Optional[Path], n: int) -> dict:
        stem = Path(name).stem
        if path is not None:
            self.add_media(name, path, "mp4")
            self.add_media(f"{stem}.jpg", path.with_suffix(".jpg"), "jpg")
        return {"type": "video", "url": f"explainer/{name}", "poster": f"explainer/{stem}.jpg",
                "layout": "stacked", "width": self.w, "height": self.h, "fps": CLIP_FPS,
                "n_frames": int(n)}

    def scene_depth(self) -> list:
        import cv2
        ch2 = (self.cfg.get("chapters") or {}).get("ch2") or {}
        dv = REPO / ch2.get("depth_video", "")
        if not dv.is_file():
            return [("depth", f"depth render missing: {dv}")]
        meta_p = dv.parent / "depth" / "meta.json"
        meta = json.loads(meta_p.read_text()) if meta_p.is_file() else {}
        vt0 = float(ch2.get("depth_video_t0", meta.get("t0", 0.0)))
        p = probe(dv)
        if abs(p["fps"] - CLIP_FPS) > 1e-3:
            return [("depth", f"depth render is {p['fps']} fps, not {CLIP_FPS:g}")]
        frame0 = int(round(vt0 * SRC_FPS))
        n = p["n_frames"]
        if frame0 % 2:
            return [("depth", f"depth render starts on odd source frame {frame0}")]
        dw, dh = p["width"], p["height"]
        crop = (meta.get("cams") or {}).get("main", {}).get("crop") or [0, 0, dw, self.main_h]
        dgen = video_frames(dv, dw, dh)
        self.depth_check = self._depth_alignment(dv, frame0, n, dw, dh)
        log(f"  depth alignment (motion correlation by source-frame offset): {self.depth_check}")

        def bottom(k, c, img):
            d = next(dgen)
            return cv2.resize(d[:self.main_h], (self.w, self.h), interpolation=cv2.INTER_AREA)
        path = self._stacked("depth_stack.mp4", frame0, n, [stat_key(dv), vt0], bottom)
        media = self.compare_media("depth_stack.mp4", path, n)
        model = str(meta.get("model") or "").split("/")[-1]
        return [{
            "id": "depth", "section": "depth", "kind": "compare",
            "title": "Camera to depth",
            "caption": (f"A monocular depth model ({model}) estimates distance for every pixel of the "
                        f"main view, here over {n / CLIP_FPS:.0f} seconds of the match. "
                        f"Near is bright yellow, far is dark purple."
                        if model else
                        f"A monocular depth estimate for every pixel of the main view, over "
                        f"{n / CLIP_FPS:.0f} seconds of the match."),
            "mode": "wipe", "labels": ["Camera", "Depth"], "media": media}]

    def _depth_alignment(self, dv: Path, frame0: int, n: int, dw: int, dh: int) -> dict:
        """Which source-frame offset the depth render's motion matches best: per checked
        depth frame k, the correlation of |D(k+1) - D(k)| with |S(c+2+o) - S(c+o)| on the
        main view (downscaled), for o in -4..4. o = 0 (or +1: frames come in identical
        pairs) means depth frame k is source frame frame0 + 2 k."""
        import cv2
        ks = [k for k in (40, 150, 260) if k + 1 < n]
        dframes = {}
        for k, img in enumerate(video_frames(dv, dw, dh)):
            if k in ks or k - 1 in ks:
                dframes[k] = cv2.cvtColor(img[:self.main_h], cv2.COLOR_BGR2GRAY)
            if k > max(ks) + 1:
                break
        offs = range(-4, 5)
        need = sorted({frame0 + 2 * k + o + d for k in ks for o in offs for d in (0, 2)})
        src = {f: cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
               for f, img in source_frames(self.src, need, self.main_h)}
        small = lambda a: cv2.resize(a, (480, 180), interpolation=cv2.INTER_AREA).astype(np.float32)  # noqa: E731
        out = {}
        for k in ks:
            dm = np.abs(small(dframes[k + 1]) - small(dframes[k])).ravel()
            best = None
            scores = {}
            for o in offs:
                c = frame0 + 2 * k + o
                sm = np.abs(small(src[c + 2]) - small(src[c])).ravel()
                r = float(np.corrcoef(dm, sm)[0, 1])
                scores[o] = round(r, 3)
                if best is None or r > best[1]:
                    best = (o, r)
            out[k] = {"best_offset": best[0], "scores": scores}
        return out

    def scene_fuel(self) -> list:
        ctx, sr = self.ctx, self.sr
        if not getattr(ctx, "fuel_frames", None):
            return [("fuel", "no floor-fuel document")]
        t0v = float(((self.cfg.get("chapters") or {}).get("ch7") or {}).get("t0_video", FUEL_T0_VIDEO))
        frame0 = int(round(t0v * SRC_FPS))
        frame0 -= frame0 % 2
        n = int(round(FUEL_DUR_S * CLIP_FPS))
        f_last = frame0 + (n - 1) * STEP
        if frame0 < ctx.fuel_fns[0] or f_last > ctx.fuel_fns[-1]:
            return [("fuel", "the floor-fuel document does not cover the clip")]
        import cv2

        def bottom(k, c, img):
            main = img.copy()
            line, _ = ctx.line_at(c)
            sr.draw_fuel3d(ctx, main, c, line, 9.9)        # 9.9: fully revealed (the reel's hold value)
            return cv2.resize(main, (self.w, self.h), interpolation=cv2.INTER_AREA)
        extra = [stat_key(sr.FUEL_DOC), stat_key(sr.OUT_DIR / f"floor_map_{ctx.rp.vw}x{self.main_h}.npz"),
                 file_hash(Path(sr.__file__))]
        path = self._stacked("fuel_stack.mp4", frame0, n, extra, bottom)
        media = self.compare_media("fuel_stack.mp4", path, n)
        counts = [ctx.fuel_count(c) for c in (frame0, f_last)]
        cell = ctx.cell
        return [{
            "id": "fuel", "section": "fuel", "kind": "compare",
            "title": "Fuel on the floor",
            "caption": (f"Yellow carpet pixels, with robots and people cut out, are flattened onto "
                        f"the field and counted in {cell * 100:.0f} cm cells, then drawn back on "
                        f"the video as heat. The count goes from {counts[0]} to {counts[1]} pieces "
                        f"over these {n / CLIP_FPS:.0f} seconds."),
            "mode": "fade", "labels": ["Camera", "Floor fuel"], "media": media}]

    # ======================================================= run
    def build(self, only: Optional[set]) -> tuple:
        want = [s for s in SCENE_ORDER if not only or s in only]
        scenes, skipped = [], []
        groups = [("calibration", self.scene_calibration),
                  (("calibration-corner-left", "calibration-corner-right"), self.scene_corners),
                  ("detection", self.scene_detection), ("masks", self.scene_masks),
                  ("identity", self.scene_identity), ("depth", self.scene_depth),
                  ("fuel", self.scene_fuel), ("fuel-shots", self.scene_fuel_shots)]
        for ids, fn in groups:
            ids = (ids,) if isinstance(ids, str) else ids
            if not any(i in want for i in ids):
                continue
            log(f"scene {', '.join(ids)}")
            t0 = time.time()
            for res in fn():
                if isinstance(res, tuple):
                    if res[0] in want:
                        skipped.append(res)
                        log(f"  SKIPPED {res[0]}: {res[1]}")
                elif res["id"] in want:
                    scenes.append(res)
            log(f"  ({time.time() - t0:.0f} s)")
        return scenes, skipped, set(want)


def main(argv=None) -> int:
    from scripts.publish_showcase import Writer, load_env, read_json
    from showcase import config as sc_config
    from showcase.storage import from_settings, md5_file

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dest", choices=("local", "s3"), default=None,
                    help="default: s3 when a bucket is configured, else local")
    ap.add_argument("--dry-run", action="store_true",
                    help="build the layer data, encode nothing new, write nothing to storage")
    ap.add_argument("--only", default="", help=f"comma list of scene ids ({', '.join(SCENE_ORDER)})")
    ap.add_argument("--height", type=int, default=482, help="clip height (main view), default 482")
    args = ap.parse_args(argv)
    only = {s.strip() for s in args.only.split(",") if s.strip()}
    bad = only - set(SCENE_ORDER)
    if bad:
        ap.error(f"unknown scene {', '.join(sorted(bad))}; ids: {', '.join(SCENE_ORDER)}")

    load_env()
    try:
        storage = from_settings(sc_config.load(), args.dest)
    except ImportError:
        print("S3 storage needs boto3: .venv/bin/pip install boto3", file=sys.stderr)
        return 2
    except ValueError as e:
        print(str(e), file=sys.stderr)
        return 2
    print(f"explainer -> {storage.describe()}{' (dry run)' if args.dry_run else ''}")
    t0 = time.time()
    ex = Explainer(args.height, args.dry_run)
    scenes, skipped, rebuilt = ex.build(only)

    old = read_json(storage, "site/explainer/manifest.json")
    cfg = ex.cfg
    mk = cfg["match_key"]
    manifest = {"schema": "parallax.showcase.explainer", "version": VERSION, "generated_at": now_iso(),
                "match": {"event_key": mk.split("_")[0], "match_key": mk, "label": match_label_of(mk)},
                "scenes": merge_scenes((old or {}).get("scenes"), scenes, rebuilt)}
    kept = [s for s in manifest["scenes"] if s["id"] not in {x["id"] for x in scenes}]
    for s in kept:                     # a kept scene's data doc, for the checks below
        if s.get("data") and s["data"] not in ex.data_docs:
            d = read_json(storage, f"site/{s['data']}")
            if d is not None:
                ex.data_docs[s["data"]] = d
    built = {key[len("media/"):]: path for key, kind, path in ex.files
             if kind != "json" and isinstance(path, Path) and path.is_file()}

    def md5_of(ref):
        if ref in built:
            return md5_file(built[ref])
        h = storage.head(f"media/{ref}")          # a kept scene's media, already published
        return h.get("md5") if h else None
    version_manifest(manifest, md5_of)
    errs = validate_manifest(manifest, ex.data_docs)
    if errs:
        print("manifest invalid:\n  " + "\n  ".join(errs), file=sys.stderr)
        return 1

    writer = Writer(storage, args.dry_run)
    for key, kind, obj in ex.files:
        if kind == "json":
            writer.put_json(key, obj, "layer json")
        else:
            writer.put_file(key, obj, "video/mp4" if kind == "mp4" else "image/jpeg", kind)
    writer.put_json("site/explainer/manifest.json", manifest, "manifest")

    print(f"\n{'DRY RUN: nothing written. ' if args.dry_run else ''}summary ({time.time() - t0:.0f} s):")
    tw = tb = 0
    for kind, s in sorted(writer.stats.items()):
        print(f"  {kind:11s} {s['written']:4d} written ({s['bytes'] / 1e6:7.2f} MB), "
              f"{s['skipped']:4d} unchanged; {s['total_bytes'] / 1e6:7.2f} MB total")
        tw += s["written"]
        tb += s["bytes"]
    print(f"  {'all':11s} {tw:4d} written ({tb / 1e6:7.2f} MB)")
    print(f"  scenes in the manifest: {', '.join(s['id'] for s in manifest['scenes'])}")
    for sid, why in skipped:
        print(f"  skipped {sid}: {why}")
    for n in ex.notes:
        print(f"  note: {n}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
