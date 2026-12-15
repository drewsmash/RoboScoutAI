"""Render a YouTube demo reel from replay clips, title cards and captions.

    .venv/bin/python scripts/demo_reel.py spec.json [--only N] [--preview] [--jobs N]

Spec (JSON)::

    {"out": "data/demo_reel/reel.mp4", "fps": 30, "width": 1920, "height": 1080,
     "caption": {"font": ".../DejaVuSans-Bold.ttf", "size": 40, "y": 185, "max_width": 1150},
     "card_style": {"title_font": ..., "subtitle_font": ..., "title_size": 84, "subtitle_size": 40, "fade": 0.5},
     "segments": [
       {"type": "card", "title": "...", "subtitle": "...", "seconds": 6},
       {"type": "match", "replay_id": "...", "start": 0, "end": 60, "mode": "interp",
        "card": {"title": "...", "subtitle": "...", "seconds": 2.5},
        "captions": [{"start": 12.0, "end": 18.0, "text": "..."}]}]}

Times on a match segment (``start``/``end``/caption times) are replay seconds:
the ``t`` of meta.frames = the time in the replay's 5 fps hud.mp4. ``end``
omitted = the end of the replay. ``mode``: "interp" (default) renders a smooth
``fps`` clip from the 60 fps source video, the HUD overlays interpolated
between the 5 fps draw-list lines (interp_line); "hud" cuts the existing
hud.mp4 (each 5 fps frame repeated). The OCR debug rectangles are not drawn.

``"xray": true`` on an interp match segment draws every layer: all HudFlags,
the OCR rectangles, the field wireframe, ground planes + velocity arrows, and
the per-frame detector / SAM 3 layers of scripts/xray_layers.py (computed into
data/demo_reel/xray_cache/ before rendering when missing; the cache content and
the x-ray drawing code feed the part's cache key), with a live-count legend in
the dashboard title strip. A part already rendered under another segment index
(segments inserted) is reused by its key.

Each card / match clip is encoded to ``<out dir>/<out stem>_parts/`` (cache
key: the unit's JSON + the render settings + the replay files' size/mtime +
RENDER_VERSION), then the parts are concatenated (stream copy) with a silent
AAC track. Composition at 1920x1080; other spec sizes (and --preview) scale
the finished frame.

Reuses web.hud_render.draw_frame (and its setup helpers) read-only; never
imports web.app.
"""
from __future__ import annotations

import argparse
import bisect
import copy
import dataclasses
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from typing import Optional

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from web import hud_draw, hud_labels, hud_render  # noqa: E402

RENDER_VERSION = 2                  # bump to invalidate every cached part
BASE_W, BASE_H = 1920, 1080         # composition canvas
JUMP_FRAC = 0.25                    # box centre jump (of view width) = re-assignment
RADAR_JUMP_M = 2.5                  # radar dot jump in one 0.2 s line step = re-assignment
DUP_MEAN_DIFF = 0.8                 # 0-255 mean grey diff below which a frame repeats the last
CAPTION_FADE_S = 0.25
CARD_BG = (18, 16, 16)              # BGR, near-black (HUD dashboard is 16)
FONT_DIR = Path("/usr/share/fonts/truetype/dejavu")
DEFAULT_CAPTION = {"font": str(FONT_DIR / "DejaVuSans-Bold.ttf"), "size": 40, "y": 185,
                   "max_width": 1150, "stroke": 4}
DEFAULT_CARD = {"title_font": str(FONT_DIR / "DejaVuSans-Bold.ttf"),
                "subtitle_font": str(FONT_DIR / "DejaVuSans.ttf"),
                "title_size": 84, "subtitle_size": 40, "fade": 0.5}


class ReelError(Exception):
    pass


# ---------------------------------------------------------------- interpolation

def _centre(box):
    return (0.5 * (box[0] + box[2]), 0.5 * (box[1] + box[3]))


def _lerp_box(a, b, alpha):
    return [float(a[k]) + (float(b[k]) - float(a[k])) * alpha for k in range(4)]


def _map_poly(poly, src_box, dst_box):
    """Move a mask polygon with its box (affine: src box -> dst box)."""
    if not poly:
        return poly
    sw = max(1e-6, src_box[2] - src_box[0])
    sh = max(1e-6, src_box[3] - src_box[1])
    kx = (dst_box[2] - dst_box[0]) / sw
    ky = (dst_box[3] - dst_box[1]) / sh
    return [[int(round(dst_box[0] + (p[0] - src_box[0]) * kx)),
             int(round(dst_box[1] + (p[1] - src_box[1]) * ky))] for p in poly]


def _unique_by_slot(entries) -> dict:
    """{slot: entry} for slots that occur exactly once (None slots excluded)."""
    seen: dict = {}
    dup = set()
    for e in entries or []:
        s = e.get("slot")
        if s is None:
            continue
        if s in seen:
            dup.add(s)
        seen[s] = e
    return {s: e for s, e in seen.items() if s not in dup}


def _interp_boxes(entries_a, entries_b, alpha: float, view_w: float) -> list:
    """Box entries of line a moved ``alpha`` of the way to line b. An entry is
    interpolated only when its slot occurs once on both sides with the same
    alliance and ghost state and its centre moves <= JUMP_FRAC * view_w;
    everything else (no slot, phantom-only on one side, re-assignment) is held."""
    ua, ub = _unique_by_slot(entries_a), _unique_by_slot(entries_b)
    out = []
    for e in entries_a or []:
        s = e.get("slot")
        o = ub.get(s) if s in ua else None
        if (o is None or o.get("alliance") != e.get("alliance")
                or bool(o.get("ghost")) != bool(e.get("ghost"))
                or e.get("box") is None or o.get("box") is None):
            out.append(e)
            continue
        ca, cb = _centre(e["box"]), _centre(o["box"])
        if math.hypot(cb[0] - ca[0], cb[1] - ca[1]) > JUMP_FRAC * view_w:
            out.append(e)
            continue
        n = dict(e)
        n["box"] = _lerp_box(e["box"], o["box"], alpha)
        if e.get("mask_poly"):
            n["mask_poly"] = _map_poly(e["mask_poly"], e["box"], n["box"])
        out.append(n)
    return out


def _interp_radar(entries_a, entries_b, alpha: float) -> list:
    ua, ub = _unique_by_slot(entries_a), _unique_by_slot(entries_b)
    out = []
    for e in entries_a or []:
        s = e.get("slot")
        o = ub.get(s) if s in ua else None
        if (o is None or o.get("alliance") != e.get("alliance")
                or (o.get("state") or "visible") != (e.get("state") or "visible")
                or e.get("pos") is None or o.get("pos") is None):
            out.append(e)
            continue
        pa, pb = e["pos"], o["pos"]
        if math.hypot(pb[0] - pa[0], pb[1] - pa[1]) > RADAR_JUMP_M:
            out.append(e)
            continue
        n = dict(e)
        n["pos"] = [pa[0] + (pb[0] - pa[0]) * alpha, pa[1] + (pb[1] - pa[1]) * alpha]
        trail = list(e.get("trail") or [])
        if trail:
            n["trail"] = trail + [list(n["pos"])]
        out.append(n)
    return out


def interp_line(a: Optional[dict], b: Optional[dict], alpha: float,
                main_w: float = BASE_W, corner_w: Optional[dict] = None) -> Optional[dict]:
    """The draw-list line ``alpha`` (0..1) of the way from line ``a`` to line
    ``b``. Main/corner boxes and radar dots of slots present in both lines
    move linearly (mask polygons ride along with their box); everything else
    (phantoms, unslotted corner boxes, hubs, hub boxes, trails) is a's.
    ``corner_w``: {view name: view width} for the jump check (default main_w)."""
    if a is None:
        return None
    if b is None or alpha <= 0:
        return a
    alpha = min(1.0, float(alpha))
    out = dict(a)
    out["main"] = _interp_boxes(a.get("main"), b.get("main"), alpha, main_w)
    corners_b = b.get("corners") or {}
    out["corners"] = {name: _interp_boxes(ents, corners_b.get(name), alpha,
                                          (corner_w or {}).get(name, main_w))
                      for name, ents in (a.get("corners") or {}).items()}
    out["radar"] = _interp_radar(a.get("radar"), b.get("radar"), alpha)
    return out


# ---------------------------------------------------------------- text / cards

_FONTS: dict = {}


def _font(path: str, size: int):
    key = (path, int(size))
    if key not in _FONTS:
        _FONTS[key] = ImageFont.truetype(path, int(size))
    return _FONTS[key]


def wrap_text(text: str, font, max_width: float) -> list:
    """Greedy word wrap by rendered width (explicit newlines kept)."""
    lines = []
    for para in str(text).split("\n"):
        cur = ""
        for word in para.split():
            trial = f"{cur} {word}" if cur else word
            if cur and font.getlength(trial) > max_width:
                lines.append(cur)
                cur = word
            else:
                cur = trial
        lines.append(cur)
    return lines


def render_text_block(text: str, font, max_width: float, fill=(255, 255, 255),
                      stroke: int = 0, stroke_fill=(0, 0, 0), spacing: float = 1.22):
    """RGBA image of centred, wrapped text (with an optional outline)."""
    lines = wrap_text(text, font, max_width)
    asc, desc = font.getmetrics()
    lh = int(round((asc + desc) * spacing))
    widths = [font.getlength(ln) for ln in lines]
    w = int(math.ceil(max(widths or [1]))) + 2 * stroke + 4
    h = lh * (len(lines) - 1) + asc + desc + 2 * stroke + 4
    im = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    dr = ImageDraw.Draw(im)
    for k, ln in enumerate(lines):
        x = (w - widths[k]) / 2
        dr.text((x, stroke + 2 + k * lh), ln, font=font, fill=fill + (255,),
                stroke_width=stroke, stroke_fill=stroke_fill + (255,))
    return im


def _rgba_to_bgr_alpha(im):
    a = np.asarray(im, np.uint8)
    return a[:, :, 2::-1].astype(np.float32), a[:, :, 3:4].astype(np.float32) / 255.0


def blend(frame: np.ndarray, layer, x: int, y: int, opacity: float = 1.0) -> None:
    """Alpha-blend a (bgr float, alpha float) layer onto ``frame`` at (x, y), clipped."""
    bgr, alpha = layer
    h, w = alpha.shape[:2]
    H, W = frame.shape[:2]
    x0, y0, x1, y1 = max(0, x), max(0, y), min(W, x + w), min(H, y + h)
    if x1 <= x0 or y1 <= y0 or opacity <= 0:
        return
    a = alpha[y0 - y:y1 - y, x0 - x:x1 - x] * float(opacity)
    roi = frame[y0:y1, x0:x1].astype(np.float32)
    frame[y0:y1, x0:x1] = (roi * (1 - a) + bgr[y0 - y:y1 - y, x0 - x:x1 - x] * a + 0.5) \
        .astype(np.uint8)


class Captions:
    """Pre-rendered caption layers; ``apply(frame, t)`` draws the active ones."""

    def __init__(self, captions, cfg: dict) -> None:
        font = _font(cfg["font"], cfg["size"])
        self.items = []
        for c in captions or []:
            im = render_text_block(c["text"], font, cfg["max_width"],
                                   stroke=int(cfg.get("stroke", 4)))
            self.items.append((float(c["start"]), float(c["end"]), _rgba_to_bgr_alpha(im),
                               (BASE_W - im.width) // 2, int(cfg["y"]) - int(cfg.get("stroke", 4)) - 2))

    def apply(self, frame: np.ndarray, t: float) -> None:
        for s, e, layer, x, y in self.items:
            if s <= t <= e:
                f = min(1.0, (t - s) / CAPTION_FADE_S, (e - t) / CAPTION_FADE_S)
                blend(frame, layer, x, y, max(0.0, f))


def card_image(title: str, subtitle: Optional[str], cfg: dict) -> np.ndarray:
    """A 1920x1080 title card: near-black with a soft centre glow, a bold
    title, a thin blue|red alliance rule, and a grey subtitle."""
    yy, xx = np.mgrid[0:BASE_H, 0:BASE_W].astype(np.float32)
    r = np.sqrt(((xx - BASE_W / 2) / (BASE_W * 0.55)) ** 2
                + ((yy - BASE_H / 2) / (BASE_H * 0.6)) ** 2)
    glow = np.clip(1.0 - r, 0, 1)[..., None] * 14.0
    # +-0.5 level dither: the shallow glow otherwise bands into rings after yuv420p.
    noise = np.random.default_rng(0).uniform(-0.5, 0.5, (BASE_H, BASE_W, 1)).astype(np.float32)
    img = np.clip(np.array(CARD_BG, np.float32)[None, None, :] + glow + noise + 0.5,
                  0, 255).astype(np.uint8)

    tfont = _font(cfg["title_font"], cfg["title_size"])
    sfont = _font(cfg["subtitle_font"], cfg["subtitle_size"])
    timg = render_text_block(title or "", tfont, 1500, fill=(245, 245, 245), spacing=1.12)
    simg = render_text_block(subtitle, sfont, 1400, fill=(170, 172, 178), spacing=1.3) \
        if subtitle else None
    gap_rule, rule_h, gap_sub = 34, 4, 34
    total = timg.height + gap_rule + rule_h + ((gap_sub + simg.height) if simg else 0)
    y = (BASE_H - total) // 2 - 10
    blend(img, _rgba_to_bgr_alpha(timg), (BASE_W - timg.width) // 2, y)
    y += timg.height + gap_rule
    half = 90
    cx = BASE_W // 2
    cv2.rectangle(img, (cx - half, y), (cx - 3, y + rule_h - 1), (255, 120, 30), -1)
    cv2.rectangle(img, (cx + 3, y), (cx + half, y + rule_h - 1), (50, 50, 235), -1)
    y += rule_h + gap_sub
    if simg is not None:
        blend(img, _rgba_to_bgr_alpha(simg), (BASE_W - simg.width) // 2, y)
    return img


# ---------------------------------------------------------------- encoding

class Encoder:
    """Raw BGR frames piped into ffmpeg -> H.264 yuv420p (BT.709) mp4.

    ``master``: an upload master (YouTube's H.264 advice: High profile, 2 B-frames,
    closed GOP of half the frame rate) at a much higher quality than the review
    encode, since the site re-encodes whatever it is given."""

    def __init__(self, path: Path, fps: int, out_wh, preview: bool, master: bool = False) -> None:
        self.path, self.out_wh = path, tuple(out_wh)
        crf, preset = ("26", "veryfast") if preview else ("18", "medium")
        gop, extra = 2 * fps, []
        if master and not preview:
            crf, preset, gop = "12", "slow", max(1, fps // 2)
            extra = ["-profile:v", "high", "-bf", "2", "-flags", "+cgop"]
        cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
               "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{out_wh[0]}x{out_wh[1]}",
               "-r", str(fps), "-i", "-",
               "-vf", "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p",
               "-c:v", "libx264", "-preset", preset, "-crf", crf, *extra,
               "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
               "-g", str(gop), "-r", str(fps), "-an", "-movflags", "+faststart",
               str(path)]
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        self.frames = 0

    def write(self, frame: np.ndarray) -> None:
        if (frame.shape[1], frame.shape[0]) != self.out_wh:
            frame = cv2.resize(frame, self.out_wh, interpolation=cv2.INTER_AREA)
        self.proc.stdin.write(np.ascontiguousarray(frame).tobytes())
        self.frames += 1

    def close(self) -> int:
        try:
            self.proc.stdin.close()
        except BrokenPipeError:
            pass
        return self.proc.wait()

    def kill(self) -> None:
        self.proc.kill()
        self.proc.wait()


def pad_to_base(img: np.ndarray) -> np.ndarray:
    h, w = img.shape[:2]
    if (w, h) == (BASE_W, BASE_H):
        return img
    if w != BASE_W or h > BASE_H:
        s = min(BASE_W / w, BASE_H / h)
        img = cv2.resize(img, (int(round(w * s)), int(round(h * s))), interpolation=cv2.INTER_AREA)
        h, w = img.shape[:2]
    out = np.zeros((BASE_H, BASE_W, 3), np.uint8)
    x = (BASE_W - w) // 2
    out[:h, x:x + w] = img
    return out


# ---------------------------------------------------------------- replay context

def _replay_dir(row) -> Path:
    meta = Path(row.get("meta_path") or "")
    if meta.is_file():
        return meta.parent
    alt = REPO / "web" / "replays" / row["id"] / "meta.json"
    if alt.is_file():
        return alt.parent
    raise ReelError(f"meta.json missing for replay {row['id']}: {meta}")


def load_replay(replay_id: str, db_path=None) -> SimpleNamespace:
    """What hud_render.render_replay sets up before its frame loop (row, meta,
    draw list or back-fill, labels, corrections, ctx), with the OCR debug
    rectangles switched off."""
    from web import database
    from web.field.field_model import FieldModel
    from web.field.radar import Radar

    row = database.get_replay_sync(replay_id, db_path)
    if row is None:
        raise ReelError(f"replay not found: {replay_id}")
    out_dir = _replay_dir(row)
    meta = json.loads((out_dir / "meta.json").read_text())
    summary, frames = meta.get("summary") or {}, meta.get("frames") or []
    if not frames:
        raise ReelError(f"replay {replay_id} has no frames")
    src = row.get("source_video_path")
    corrections = hud_labels.effective_corrections(
        database.get_slot_corrections_sync(replay_id, db_path))
    corr_by_label = {hud_draw.slot_label(s): c for s, c in corrections.items()}

    vw, vh = 1920, 1080
    if src and Path(src).is_file():
        cap = cv2.VideoCapture(str(src))
        if cap.isOpened():
            vw, vh = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap.release()
    warnings: list = []
    static = summary.get("hud_static")
    draw_path = out_dir / "draw.jsonl.gz"
    if static and draw_path.is_file():
        approx = False
        lines = hud_render.load_draw_list(draw_path)
        flags = hud_draw.flags_from_dict(static.get("flags"))
        overhead_height = int(static.get("overhead_height")
                              or int(vh * hud_render.OVERHEAD_CROP_RATIO))
        views = static.get("views") or []
        refs = static.get("reference_paths") or []
        season = static.get("field_season")
        wire_cal = None
        if static.get("field_wireframe_overlay"):
            wire_cal = hud_render._main_calibration(
                row.get("event_key") or static.get("event_key"), static.get("camera"),
                static.get("calibration_version"), row.get("match_key"), warnings)
    else:
        approx = True
        flags = hud_draw.draw_flags()
        overhead_height = int(vh * hud_render.OVERHEAD_CROP_RATIO)
        cal = hud_render._main_calibration(row.get("event_key"), "main",
                                           summary.get("calibration_version"),
                                           row.get("match_key"), warnings)
        if cal is None:
            lines = {}
            warnings.append("no draw list and no main calibration: no boxes")
        else:
            lines = hud_render.build_backfill_lines(
                frames, cal, hud_render._ground_center_offset(summary), (vw, overhead_height))
        views = hud_render._corner_views(row.get("event_key"), row.get("match_key"))
        refs, wire_cal = [], None
        season = getattr(cal, "field_season", None) if cal is not None else None
    if not season:
        from web.field.season import layout_for_event
        season = layout_for_event(row.get("event_key") or (static or {}).get("event_key"))
    field_model = FieldModel.load(season or hud_render.DEFAULT_FIELD_SEASON)
    radar = Radar(field_model.length_m, field_model.width_m, field_model=field_model)
    if refs:
        radar.set_reference_paths([SimpleNamespace(**r) for r in refs])
    ctx = SimpleNamespace(flags=flags, overhead_height=overhead_height, views=views,
                          ocr_regions={},            # reel: no OCR debug rectangles
                          wire_cal=wire_cal, field_model=field_model, radar=radar,
                          approx=approx, phantoms=0,
                          panel_max_width=int((static or {}).get("panel_max_width")
                                              or hud_draw.PANEL_MAX_WIDTH))
    # Lines aligned with meta.frames (index -> line, or None when missing / misaligned).
    by_index = []
    for idx, mf in enumerate(frames):
        ln = lines.get(int(mf.get("i", idx)))
        if ln is not None and ln.get("frame_num") not in (None, mf.get("frame_num")):
            ln = None
        by_index.append(ln)
    return SimpleNamespace(row=row, dir=out_dir, frames=frames, lines=by_index, src=src,
                           corr_by_label=corr_by_label, ctx=ctx, warnings=warnings,
                           static=static, summary=summary,
                           vw=vw, vh=vh, fps=float(summary.get("fps") or 5.0),
                           corner_w={v["name"]: float(v["crop"][2]) for v in views})


def replay_fingerprint(replay_dir: Path) -> list:
    out = []
    for name in ("meta.json", "draw.jsonl.gz", "hud.mp4"):
        p = replay_dir / name
        if p.is_file():
            st = p.stat()
            out.append([name, st.st_size, int(st.st_mtime)])
    return out


# ---------------------------------------------------------------- source frame picking

class SourceReader:
    """Sequential decode of the source video from ``first``; ``get(n)`` returns
    frame n (n never decreasing by more than the small look-back buffer)."""

    def __init__(self, path: str, first: int) -> None:
        self.cap = cv2.VideoCapture(str(path))
        if not self.cap.isOpened():
            raise ReelError(f"cannot open source video: {path}")
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, int(first)))
        self.next = max(0, int(first))
        self.buf: dict = {}

    def get(self, n: int):
        n = int(n)
        if n in self.buf:
            return self.buf[n]
        if n < self.next:
            raise ReelError(f"source frame {n} already passed (decoder at {self.next})")
        while self.next <= n:
            ok, img = self.cap.read()
            if not ok:
                raise ReelError(f"source video ended at frame {self.next}")
            self.buf[self.next] = img
            self.next += 1
        for k in [k for k in self.buf if k < n - 2]:
            del self.buf[k]
        return self.buf[n]

    def release(self) -> None:
        self.cap.release()


def _small_grey(img) -> np.ndarray:
    return cv2.resize(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (96, 54),
                      interpolation=cv2.INTER_AREA).astype(np.int16)


def source_position(t: float, ts: list, fns: list) -> float:
    """Fractional source frame at replay time t (piecewise linear over meta.frames)."""
    k = bisect.bisect_right(ts, t) - 1
    k = max(0, min(k, len(ts) - 2))
    t0, t1 = ts[k], ts[k + 1]
    a = 0.0 if t1 <= t0 else (t - t0) / (t1 - t0)
    return fns[k] + a * (fns[k + 1] - fns[k])


def source_interval(fns: list, c: int) -> tuple:
    """(i, alpha): the draw-list interval [fns[i], fns[i+1]) holding source
    frame c and how far into it c is (0 past the last line)."""
    i = bisect.bisect_right(fns, c) - 1
    i = max(0, min(i, len(fns) - 1))
    span = (fns[i + 1] - fns[i]) if i + 1 < len(fns) else 0
    return i, ((c - fns[i]) / span if span > 0 else 0.0)


def line_for_source_frame(rp, fns: list, c: int) -> tuple:
    """(interpolated draw-list line at source frame c, interval index i)."""
    i, alpha = source_interval(fns, c)
    b_line = rp.lines[i + 1] if i + 1 < len(fns) else None
    return interp_line(rp.lines[i], b_line, alpha, main_w=rp.vw, corner_w=rp.corner_w), i


def radar_velocity(lines: list, ts: list, i: int) -> dict:
    """{slot: (vx, vy) m/s} at line i: central difference of the radar dots of
    lines i-1 and i+1 (one-sided at the ends / when a side is missing); a slot
    must occur once in both lines used and move <= RADAR_JUMP_M per 0.2 s."""
    def pick(lo, hi):
        if lo < 0 or hi >= len(lines) or lines[lo] is None or lines[hi] is None:
            return None
        dt = ts[hi] - ts[lo]
        return (lo, hi, dt) if dt > 0 else None

    out = {}
    for lo, hi in ((i - 1, i + 1), (i, i + 1), (i - 1, i)):
        p = pick(lo, hi)
        if p is None:
            continue
        ua = _unique_by_slot(lines[lo].get("radar"))
        ub = _unique_by_slot(lines[hi].get("radar"))
        for s, ea in ua.items():
            eb = ub.get(s)
            if s in out or eb is None or ea.get("pos") is None or eb.get("pos") is None:
                continue
            dx, dy = eb["pos"][0] - ea["pos"][0], eb["pos"][1] - ea["pos"][1]
            if math.hypot(dx, dy) > RADAR_JUMP_M * (hi - lo):
                continue
            out[s] = (dx / p[2], dy / p[2])
    return out


# ---------------------------------------------------------------- x-ray segments

_XRAY = None


def xray_module():
    """scripts/xray_layers.py as a module (scripts/ is not a package)."""
    global _XRAY
    if _XRAY is None:
        import importlib.util
        mod = sys.modules.get("xray_layers")
        main_mod = sys.modules.get("__main__")
        if mod is None and main_mod is not None \
                and Path(getattr(main_mod, "__file__", "") or "").name == "xray_layers.py":
            mod = main_mod
        if mod is None:
            spec = importlib.util.spec_from_file_location(
                "xray_layers", Path(__file__).resolve().parent / "xray_layers.py")
            mod = importlib.util.module_from_spec(spec)
            sys.modules["xray_layers"] = mod
            spec.loader.exec_module(mod)
        _XRAY = mod
    return _XRAY


def xray_fingerprint(cache_file: Path, wire_calibration=None) -> list:
    """What an x-ray unit's key depends on beyond the replay files: the layer
    cache's content, the x-ray drawing code and any wire_calibration file."""
    xl = xray_module()
    code = hashlib.sha256(Path(xl.__file__).read_bytes()).hexdigest()[:12]
    fp = ["xray", Path(cache_file).name, xl.cache_digest(cache_file), code]
    if wire_calibration:
        p = Path(wire_calibration)
        p = p if p.is_absolute() else REPO / p
        fp.append(hashlib.sha256(p.read_bytes()).hexdigest()[:12] if p.is_file() else "missing")
    return fp


def load_wire_calibration(path):
    """A CameraCalibration from a to_json() file (a segment's "wire_calibration"
    override: a per-match pose refit for display when the job's stored
    calibration has drifted), or None when no path is given."""
    if not path:
        return None
    from web.field.calibration import CameraCalibration
    p = Path(path)
    p = p if p.is_absolute() else REPO / p
    if not p.is_file():
        raise ReelError(f"wire_calibration not found: {p}")
    return CameraCalibration.from_json(json.loads(p.read_text()))


def xray_ctx(rp, wire_calibration=None) -> SimpleNamespace:
    """rp.ctx with every HudFlag on, the OCR regions and the field wireframe
    (drawn through ``wire_calibration`` when given, else the job's calibration)."""
    flags = hud_draw.HudFlags(**{f.name: True for f in dataclasses.fields(hud_draw.HudFlags)})
    static = rp.static or {}
    job_cal = rp.ctx.wire_cal
    if job_cal is None:
        job_cal = hud_render._main_calibration(
            rp.row.get("event_key") or static.get("event_key"), static.get("camera") or "main",
            static.get("calibration_version") or (rp.summary.get("calibration_version")),
            rp.row.get("match_key"), rp.warnings)
        if job_cal is None:
            rp.warnings.append("x-ray: no main calibration: no wireframe / ground plane")
    ctx = copy.copy(rp.ctx)
    ctx.flags = flags
    ctx.ocr_regions = {k: tuple(int(v) for v in r)
                       for k, r in (static.get("ocr_regions") or {}).items()}
    # The x-ray frame draws the wireframe itself (guarded). The ground plane and
    # velocity arrows stay on the job's calibration: the field positions they
    # project were computed through it, so a display refit would shift them.
    ctx.wire_cal = wire_calibration if wire_calibration is not None else job_cal
    ctx.motion_cal = job_cal
    return ctx


def scoreboard_guard(ocr_regions: dict, width: int) -> list:
    """[(x0, y0, x1, y1)] the field wireframe is kept off: the broadcast
    scoreboard (the OCR regions widened to the score bar, plus the period
    box below it) and the alliance score boxes along the top edge."""
    if not ocr_regions:
        return []
    xs0 = min(r[0] for r in ocr_regions.values())
    xs1 = max(r[0] + r[2] for r in ocr_regions.values())
    ys1 = max(r[1] + r[3] for r in ocr_regions.values())
    return [(0, 0, int(width), int(ys1) - 4),
            (max(0, int(xs0) - 360), 0, min(int(width), int(xs1) + 360), int(ys1) + 35)]


def legend_origin(main_h: int, main_w: int, has_corners: bool) -> tuple:
    """(x, y) left of which the dashboard title strip is used: right of the
    "CORNER CAMERA HUD" (or "FIELD MAP") title hud_draw.compose writes."""
    pad = 12
    if has_corners:
        x = int(main_w * 0.34) + pad
        title = "CORNER CAMERA HUD"
    else:
        x, title = pad, "FIELD MAP"
    (tw, _), _ = cv2.getTextSize(title, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 1)
    return x + tw + 24, main_h + 9


def draw_xray_motion(main_view: np.ndarray, line: dict, rows_by_slot: dict,
                     corr_by_label: dict, cal, vel: dict, flags) -> None:
    """Ground-plane strip + velocity arrow for each tracked robot (the
    renderer's draw_frame passes no calibration / field position)."""
    if cal is None:
        return
    pos = {r.get("slot"): r.get("pos") for r in line.get("radar") or []}
    for e in line.get("main") or []:
        kind, _ = hud_labels.entry_text(e, rows_by_slot, corr_by_label)
        p = pos.get(e.get("slot"))
        if kind != "robot" or p is None:
            continue
        hud_draw.draw_projected_robot_plane(main_view, cal, p, vel.get(e.get("slot")),
                                            hud_draw.alliance_color(e.get("alliance")),
                                            flags, e["box"])


# ---------------------------------------------------------------- unit renderers

def render_card_unit(unit: dict, settings: dict, path: Path) -> int:
    fps = settings["fps"]
    base = card_image(unit.get("title", ""), unit.get("subtitle"), settings["card"])
    n = max(1, int(round(float(unit.get("seconds", 3)) * fps)))
    fade = min(float(unit.get("fade", settings["card"]["fade"])), n / fps / 3)
    enc = Encoder(path, fps, settings["out_wh"], settings["preview"])
    try:
        cache = {}
        for k in range(n):
            t = k / fps
            f = 1.0 if fade <= 0 else min(1.0, (t + 1 / fps) / fade, (n / fps - t) / fade)
            f = round(max(0.0, f), 3)
            if f not in cache:
                cache[f] = base if f >= 1 else (base.astype(np.float32) * f).astype(np.uint8)
            enc.write(cache[f])
    except BaseException:
        enc.kill()
        raise
    if enc.close() != 0:
        raise ReelError("ffmpeg failed on card")
    return n


def _clip_range(unit: dict, ts: list) -> tuple:
    start = max(float(unit.get("start", 0.0)), ts[0])
    end = unit.get("end")
    end = ts[-1] if end is None else min(float(end), ts[-1])
    if end <= start:
        raise ReelError(f"empty clip: start {start} end {end} (replay t {ts[0]}..{ts[-1]})")
    return start, end


def xray_setup(replay_id: str, rp, start: float, end: float,
               wire_calibration=None) -> SimpleNamespace:
    """Per-clip x-ray state: the layer cache index, the all-flags ctx, the
    wireframe calibration + scoreboard guard, and the legend position."""
    xl = xray_module()
    cpath = xl.cache_path(replay_id, start, end)
    _header, layer_frames = xl.load_cache(cpath)
    if not layer_frames:
        raise ReelError(f"x-ray layer cache missing: {cpath} (run scripts/xray_layers.py)")
    xctx = xray_ctx(rp, load_wire_calibration(wire_calibration))
    return SimpleNamespace(xl=xl, index=xl.LayerIndex(layer_frames), ctx=xctx, vel={},
                           cal=xctx.wire_cal, motion_cal=xctx.motion_cal,
                           guard=scoreboard_guard(xctx.ocr_regions, rp.vw),
                           draw_ctx=SimpleNamespace(**{**vars(xctx), "wire_cal": None}),
                           legend_xy=legend_origin(rp.ctx.overhead_height, rp.vw,
                                                   bool(rp.ctx.views)),
                           legend_cache={}, legend_size=None)


def _draw_xray_frame(xr, rp, ts, i, img, line, c, rows_by_slot) -> np.ndarray:
    """draw_frame with every layer: cached SAM masks + raw detections under the
    HUD (all flags on, OCR regions, wireframe; the line's own hub boxes give
    way to the cached hub-opening detections), ground plane + velocity arrows,
    and the legend in the dashboard title strip."""
    xl = xr.xl
    oh = rp.ctx.overhead_height
    layer = xr.index.at(c)
    work = img.copy()
    # Under-layers (wireframe, SAM masks, raw detections) on a copy of the main
    # view, kept off the broadcast scoreboard.
    under = work[:oh].copy()
    if xr.cal is not None:
        try:
            hud_draw.draw_field_wireframe(under, xr.cal, rp.ctx.field_model)
        except Exception:
            pass
    xl.draw_masks(under, layer)
    xl.draw_detections(under, layer)
    keep = np.ones(under.shape[:2], bool)
    for x0, y0, x1, y1 in xr.guard:
        keep[y0:y1, x0:x1] = False
    work[:oh][keep] = under[keep]
    line = dict(line or {}, hub_boxes=[])
    composed = hud_render.draw_frame(work, line, rows_by_slot, rp.corr_by_label, xr.draw_ctx)
    if i not in xr.vel:
        xr.vel = {i: radar_velocity(rp.lines, ts, i)}
    draw_xray_motion(composed[:oh], line, rows_by_slot, rp.corr_by_label, xr.motion_cal,
                     xr.vel[i], xr.ctx.flags)
    tracked = sum(1 for e in line.get("main") or []
                  if hud_labels.entry_text(e, rows_by_slot, rp.corr_by_label)[0] == "robot")
    counts = xl.legend_counts(layer, tracked)
    key = tuple(n for _, _, n in counts)
    if key not in xr.legend_cache:
        x0, y0 = xr.legend_xy
        if getattr(xr, "legend_size", None) is None:
            # One font size per clip, fitted to worst-case (two-digit) counts,
            # so the legend never changes size from frame to frame.
            avail = composed.shape[1] - 10 - x0
            worst = [(k, lbl, 88) for k, lbl, _ in counts]
            xr.legend_size = 12
            for size in (18, 17, 16, 15, 14, 13, 12):
                if xl.legend_image(worst, font_size=size).width <= avail:
                    xr.legend_size = size
                    break
        im = xl.legend_image(counts, font_size=xr.legend_size)
        if len(xr.legend_cache) > 512:
            xr.legend_cache.clear()
        xr.legend_cache[key] = (_rgba_to_bgr_alpha(im), max(x0, composed.shape[1] - 10 - im.width))
    layer_img, x = xr.legend_cache[key]
    blend(composed, layer_img, x, xr.legend_xy[1])
    return composed


def render_match_interp(unit: dict, settings: dict, path: Path, stats: dict) -> int:
    rp = load_replay(unit["replay_id"], settings.get("db"))
    if not rp.src or not Path(rp.src).is_file():
        raise ReelError(f"source video missing: {rp.src} (use \"mode\": \"hud\")")
    fps = settings["fps"]
    ts = [float(f["t"]) for f in rp.frames]
    fns = [int(f["frame_num"]) for f in rp.frames]
    start, end = _clip_range(unit, ts)
    n = int(math.floor((end - start) * fps + 1e-6)) + 1
    caps = Captions(unit.get("captions"), settings["caption"])
    xr = (xray_setup(unit["replay_id"], rp, start, end, unit.get("wire_calibration"))
          if unit.get("xray") else None)
    first_src = int(math.floor(source_position(start, ts, fns)))
    reader = SourceReader(rp.src, first_src)
    enc = Encoder(path, fps, settings["out_wh"], settings["preview"])
    last_n, last_grey = first_src - 1, None
    checked = mism = dup_skips = 0
    thumb_checked: set = set()
    t_draw = 0.0
    try:
        for k in range(n):
            t = start + k / fps
            p = source_position(t, ts, fns)
            c = max(int(round(p)), last_n + 1)
            img = reader.get(c)
            grey = _small_grey(img)
            # 60 fps broadcast files carry ~30 fps content (frames in near-identical
            # pairs, cadence drifts): skip a frame that only repeats the last output.
            if last_grey is not None and c + 1 <= int(round(p)) + 1 \
                    and float(np.abs(grey - last_grey).mean()) < DUP_MEAN_DIFF:
                nxt = reader.get(c + 1)
                g2 = _small_grey(nxt)
                if float(np.abs(g2 - last_grey).mean()) > float(np.abs(grey - last_grey).mean()):
                    c, img, grey = c + 1, nxt, g2
                    dup_skips += 1
            last_n, last_grey = c, grey
            # Draw-list interval holding source frame c.
            i, _alpha = source_interval(fns, c)
            a_line = rp.lines[i]
            if c == fns[i] and a_line is not None and a_line.get("main_thumb") \
                    and i not in thumb_checked:
                thumb_checked.add(i)
                checked += 1
                if hud_draw.thumb_diff(hud_draw.main_thumb(img[:rp.ctx.overhead_height]),
                                       a_line["main_thumb"]) > hud_render.THUMB_MAX_DIFF:
                    mism += 1
                    if checked >= 10 and mism > max(2, 0.05 * checked):
                        raise ReelError(f"decode misaligned: {mism}/{checked} thumbnails differ "
                                        f"(use \"mode\": \"hud\")")
            line, _ = line_for_source_frame(rp, fns, c)
            rows_by_slot = {r.get("slot"): r for r in rp.frames[i].get("robots") or []}
            t0 = time.perf_counter()
            if xr is None:
                composed = hud_render.draw_frame(img, line, rows_by_slot, rp.corr_by_label,
                                                 rp.ctx)
            else:
                composed = _draw_xray_frame(xr, rp, ts, i, img, line, c, rows_by_slot)
            t_draw += time.perf_counter() - t0
            frame = pad_to_base(composed)
            caps.apply(frame, t)
            enc.write(frame)
    except BaseException:
        enc.kill()
        reader.release()
        raise
    reader.release()
    if enc.close() != 0:
        raise ReelError("ffmpeg failed on match clip")
    stats.update(thumbs_checked=checked, thumb_mismatches=mism, dup_skips=dup_skips,
                 draw_s=round(t_draw, 1), clip=[round(start, 3), round(end, 3)],
                 warnings=rp.warnings)
    return n


def render_match_hud(unit: dict, settings: dict, path: Path, stats: dict) -> int:
    from web import database
    row = database.get_replay_sync(unit["replay_id"], settings.get("db"))
    if row is None:
        raise ReelError(f"replay not found: {unit['replay_id']}")
    rdir = _replay_dir(row)
    meta = json.loads((rdir / "meta.json").read_text())
    ts = [float(f["t"]) for f in meta.get("frames") or []]
    hud_fps = float((meta.get("summary") or {}).get("fps") or 5.0)
    start, end = _clip_range(unit, ts)
    fps = settings["fps"]
    n = int(math.floor((end - start) * fps + 1e-6)) + 1
    caps = Captions(unit.get("captions"), settings["caption"])
    cap = cv2.VideoCapture(str(rdir / "hud.mp4"))
    if not cap.isOpened():
        raise ReelError(f"cannot open {rdir / 'hud.mp4'}")
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    first = int(math.floor(start * hud_fps + 1e-6))
    cap.set(cv2.CAP_PROP_POS_FRAMES, first)
    cur_idx, cur = first - 1, None
    enc = Encoder(path, fps, settings["out_wh"], settings["preview"])
    try:
        for k in range(n):
            t = start + k / fps
            want = min(int(math.floor(t * hud_fps + 1e-6)), total - 1)
            while cur_idx < want:
                ok, img = cap.read()
                if not ok:
                    break
                cur, cur_idx = pad_to_base(img), cur_idx + 1
            if cur is None:
                raise ReelError("hud.mp4 has no frames in range")
            frame = cur.copy()
            caps.apply(frame, t)
            enc.write(frame)
    except BaseException:
        enc.kill()
        cap.release()
        raise
    cap.release()
    if enc.close() != 0:
        raise ReelError("ffmpeg failed on hud clip")
    stats.update(clip=[round(start, 3), round(end, 3)])
    return n


# ---------------------------------------------------------------- spec -> units

def build_settings(spec: dict, preview: bool, db=None) -> dict:
    fps = int(spec.get("fps", 30))
    w, h = int(spec.get("width", BASE_W)), int(spec.get("height", BASE_H))
    if preview:
        w, h = w // 2, h // 2
    return {"fps": fps, "out_wh": (w - w % 2, h - h % 2), "preview": bool(preview),
            "caption": {**DEFAULT_CAPTION, **(spec.get("caption") or {})},
            "card": {**DEFAULT_CARD, **(spec.get("card_style") or {})},
            "db": db}


def expand_units(spec: dict) -> list:
    """[(segment index, kind, unit dict)]: a match segment with a "card"
    becomes a card unit followed by the match unit."""
    units = []
    for si, seg in enumerate(spec.get("segments") or []):
        kind = seg.get("type", "match")
        if kind == "card":
            units.append((si, "card", seg))
        elif kind == "match":
            if seg.get("card"):
                units.append((si, "card", {"type": "card", **seg["card"]}))
            m = {k: v for k, v in seg.items() if k != "card"}
            units.append((si, "hud" if m.get("mode") == "hud" else "match", m))
        else:
            raise ReelError(f"segment {si}: unknown type {kind!r}")
    return units


def unit_key(kind: str, unit: dict, settings: dict, fingerprint) -> str:
    blob = json.dumps({"v": RENDER_VERSION, "kind": kind, "unit": unit,
                       "s": {k: v for k, v in settings.items() if k != "db"},
                       "replay": fingerprint}, sort_keys=True, default=list)
    return hashlib.sha256(blob.encode()).hexdigest()[:12]


def ensure_xray_cache(unit: dict, db=None) -> Path:
    """The x-ray layer cache of a match unit, computed first (GPU, in a
    subprocess so the models' memory is gone before rendering) when missing
    or stale."""
    from web import database
    xl = xray_module()
    row = database.get_replay_sync(unit["replay_id"], db)
    meta = json.loads((_replay_dir(row) / "meta.json").read_text())
    ts = [float(f["t"]) for f in meta.get("frames") or []]
    start, end = _clip_range(unit, ts)
    path = xl.cache_path(unit["replay_id"], start, end)
    header, frames = xl.load_cache(path)
    base_ok = bool(frames) and xl.cache_valid(header, unit["replay_id"], xl.LAYER_FPS)
    if base_ok and xl.tags_current(header):
        return path
    cmd = [sys.executable, str(Path(xl.__file__).resolve()), unit["replay_id"],
           "--start", repr(start), "--end", repr(end),
           "--tags-only" if base_ok else "--force"]
    if db:
        cmd += ["--db", str(db)]
    print(f"[xray] computing layers: {' '.join(cmd[1:])}", flush=True)
    env = dict(os.environ, PYTHONPATH=str(REPO) + os.pathsep + os.environ.get("PYTHONPATH", ""))
    subprocess.run(cmd, check=True, cwd=str(REPO), env=env)
    return path


def render_unit(job: tuple) -> dict:
    """Worker: render one unit to ``path`` (tmp + rename). Returns stats."""
    kind, unit, settings, path = job
    path = Path(path)
    tmp = path.with_name(path.stem + ".tmp.mp4")
    t0 = time.perf_counter()
    stats: dict = {"path": str(path), "kind": kind}
    try:
        if kind == "card":
            n = render_card_unit(unit, settings, tmp)
        elif kind == "hud":
            n = render_match_hud(unit, settings, tmp, stats)
        else:
            n = render_match_interp(unit, settings, tmp, stats)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    os.replace(tmp, path)
    stats.update(frames=n, seconds_out=round(n / settings["fps"], 2),
                 wall_s=round(time.perf_counter() - t0, 1))
    return stats


def concat(parts: list, out: Path, fps: int) -> None:
    lst = out.with_name(out.stem + ".concat.txt")
    lst.write_text("".join(f"file '{Path(p).resolve()}'\n" for p in parts))
    tmp = out.with_name(out.stem + ".tmp" + out.suffix)
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
           "-f", "concat", "-safe", "0", "-i", str(lst),
           "-f", "lavfi", "-i", "anullsrc=channel_layout=stereo:sample_rate=48000",
           "-map", "0:v", "-map", "1:a", "-c:v", "copy", "-c:a", "aac", "-b:a", "128k",
           "-shortest", "-movflags", "+faststart", str(tmp)]
    subprocess.run(cmd, check=True)
    os.replace(tmp, out)
    lst.unlink(missing_ok=True)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("spec")
    ap.add_argument("--only", type=int, default=None, help="render only segment N (0-based)")
    ap.add_argument("--preview", action="store_true", help="half-size, fast encode")
    ap.add_argument("--jobs", type=int, default=1, help="render N parts in parallel")
    ap.add_argument("--db", default=None, help="SQLite DB (default: web.database.DB_PATH)")
    ap.add_argument("--prune", action="store_true",
                    help="delete cached parts (same full/preview kind) this spec no longer uses")
    args = ap.parse_args(argv)

    spec = json.loads(Path(args.spec).read_text())
    settings = build_settings(spec, args.preview, args.db)
    out = Path(spec.get("out") or "data/demo_reel/reel.mp4")
    if not out.is_absolute():
        out = REPO / out
    if args.preview:
        out = out.with_name(out.stem + ".preview" + out.suffix)
    if args.only is not None:
        out = out.with_name(f"{out.stem}.seg{args.only}{out.suffix}")
    parts_dir = out.parent / (Path(spec.get("out") or "reel.mp4").stem + "_parts")
    parts_dir.mkdir(parents=True, exist_ok=True)

    from web import database
    units = expand_units(spec)
    if args.only is not None:
        units = [u for u in units if u[0] == args.only]
        if not units:
            raise SystemExit(f"no segment {args.only}")
    fp_cache: dict = {}
    jobs, parts = [], []
    for si, kind, unit in units:
        fp = None
        if kind != "card":
            rid = unit["replay_id"]
            if rid not in fp_cache:
                row = database.get_replay_sync(rid, args.db)
                if row is None:
                    raise SystemExit(f"segment {si}: replay not found: {rid}")
                fp_cache[rid] = [rid, replay_fingerprint(_replay_dir(row))]
            fp = fp_cache[rid]
            if kind == "match" and unit.get("xray"):
                fp = fp + [xray_fingerprint(ensure_xray_cache(unit, args.db),
                                             unit.get("wire_calibration"))]
        key = unit_key(kind, unit, settings, fp)
        tag = "p" if args.preview else "f"
        path = parts_dir / f"seg{si:03d}_{kind}_{tag}_{key}.mp4"
        parts.append(path)
        if not path.is_file():
            # The same unit cached under another segment index (segments
            # inserted / moved): reuse it (hard link; --prune drops the old name).
            for old in sorted(parts_dir.glob(f"seg*_{kind}_{tag}_{key}.mp4")):
                if old.stat().st_size > 0:
                    try:
                        os.link(old, path)
                    except OSError:
                        import shutil
                        shutil.copy2(old, path)
                    break
        if path.is_file() and path.stat().st_size > 0:
            print(f"[seg {si:3d}] {kind:5s} cached  {path.name}", flush=True)
        else:
            jobs.append((si, (kind, unit, settings, str(path))))

    t0 = time.perf_counter()
    total_out = 0.0

    def report(si, st):
        nonlocal total_out
        total_out += st["seconds_out"]
        extra = ""
        if st["kind"] == "match":
            extra = (f"  thumbs {st['thumbs_checked'] - st['thumb_mismatches']}/"
                     f"{st['thumbs_checked']} ok, dup-skips {st['dup_skips']}, "
                     f"draw {st['draw_s']} s")
            for w in st.get("warnings") or []:
                extra += f"\n            warning: {w}"
        speed = st["seconds_out"] / max(1e-6, st["wall_s"])
        print(f"[seg {si:3d}] {st['kind']:5s} {st['seconds_out']:7.1f} s out in "
              f"{st['wall_s']:6.1f} s ({speed:.2f}x){extra}", flush=True)

    if args.jobs > 1 and len(jobs) > 1:
        with ProcessPoolExecutor(max_workers=args.jobs) as ex:
            futs = [(si, ex.submit(render_unit, job)) for si, job in jobs]
            for si, fut in futs:
                report(si, fut.result())
    else:
        for si, job in jobs:
            print(f"[seg {si:3d}] {job[0]:5s} rendering ...", flush=True)
            report(si, render_unit(job))
    wall = time.perf_counter() - t0
    if jobs:
        print(f"rendered {total_out:.1f} s of video in {wall:.1f} s "
              f"({total_out / max(1e-6, wall):.2f}x real time)", flush=True)
    concat(parts, out, settings["fps"])
    print(f"wrote {out}", flush=True)
    if args.prune and args.only is None:
        keep = {p.name for p in parts}
        tag = "p" if args.preview else "f"
        for old in parts_dir.glob(f"seg*_*_{tag}_*.mp4"):
            if old.name not in keep:
                old.unlink()
                print(f"pruned {old.name}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
