"""Sizzle reel: one well-tracked stretch of a match, re-played section by section
with one overlay family isolated at a time, titles drawn ON the match video.

    PYTHONPATH=. .venv/bin/python scripts/sizzle_reel.py [--stills] [--only KEY,...] [--preview]

Inputs (precomputed, see data/demo_reel/sizzle_qm8/NOTES.md):
- replay REPLAY (draw list + final labels, via demo_reel.load_replay);
- x-ray layer cache (scripts/xray_layers.py: YOLO robots/bumpers, AprilTags,
  SAM 3 box-prompted masks) covering every match section's window;
- floor-fuel doc (scripts/floor_fuel_run.py --out ...): density grid, pieces,
  shooting/passing volleys;
- scouting captures (data/demo_reel/sizzle_qm8/scouting/) for the two
  page sections.

Layout (1920x1080): the broadcast's main view (top MAIN_H rows, native) and a
dark lower band holding the section title, live counters and (when a section
uses 2D) the field map. Each section opens with its title slammed big over the
live video, which then settles into the band. ``--stills`` writes review PNGs
instead of the video.
"""
from __future__ import annotations

import argparse
import bisect
import json
import math
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Optional

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

REPO = Path(__file__).resolve().parent.parent
for p in (REPO, REPO / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import demo_reel as dr  # noqa: E402
from web import hud_draw, hud_labels  # noqa: E402
from web.field.floor_fuel import decode_grid, load_floor_fuel  # noqa: E402
from web.field.radar import Radar, RadarTrack  # noqa: E402

REPLAY = "db5e219e-88c3-4cfa-89b7-c93fcfb2ecf8"     # 2026cur_qm8, original video, q8orig_off
OUT_DIR = REPO / "data" / "demo_reel" / "sizzle_qm8"
XRAY_CACHE = REPO / "data" / "demo_reel" / "xray_cache" / f"{REPLAY}_92_109.jsonl.gz"
import os
FUEL_DOC = Path(os.environ.get("SIZZLE_FUEL_DOC", OUT_DIR / "floor_fuel_db5e219e_5hz_60hz.json.gz"))
READS = OUT_DIR / "bumper_reads_71_107.json.gz"   # scripts/sizzle_bumper_reads.py --start 71 --end 107
SCOUT_DIR = OUT_DIR / "scouting"
FPS = 30
W, H = 1920, 1080
XFADE = 0                      # hard cuts (sizzle)

FONT_DIR = Path("/usr/share/fonts/opentype/fira")
F_TITLE = str(FONT_DIR / "FiraSans-ExtraBold.otf")
F_SUB = str(FONT_DIR / "FiraSans-Regular.otf")
F_SEMI = str(FONT_DIR / "FiraSans-SemiBold.otf")
F_MONO = str(FONT_DIR / "FiraMono-Bold.otf")

# BGR
BLUE = (255, 140, 40)
RED = (60, 60, 245)
ALLY = {"blue": BLUE, "red": RED}
GOLD = (0, 200, 255)
SHOT = (0, 150, 255)           # orange
PASS = (255, 230, 60)          # cyan
WIRE = (255, 255, 120)
BAND_BG = (20, 16, 14)

# One continuous stretch of the match (replay seconds), overlays cutting on it.
# "shots" sits on 2724's real 114-ball volley (t 104.8) + 3128's pass (104.7);
# "all" opens on 6497's real volley (95.2-97.9).
REEL_T0 = 95.85
TRAIL_FROM = 93.0            # tracking trails start here, so the 1.5 s beat shows paths
SECTIONS = [
    {"key": "all", "t0": 95.85, "t1": 98.35,
     "title": "Every Layer", "sub": "2026 Curie  ·  Qualification 8  ·  one broadcast camera",
     "accent": (255, 255, 255),
     "layers": {"wire", "tags", "yolo", "masks", "labels", "fuel3d", "balls60"},
     "map": "band", "map_layers": {"fuel", "arcs", "tracks"}},
    {"key": "calib", "t0": 98.35, "t1": 99.6,
     "title": "Camera Calibration", "sub": "AprilTags pin the camera to the field",
     "accent": WIRE, "layers": {"wire", "tags"}, "map": None},
    {"key": "detect", "t0": 99.6, "t1": 100.85,
     "title": "Robot Detection", "sub": "YOLO finds every robot and bumper",
     "accent": (255, 255, 255), "layers": {"yolo"}, "map": None},
    {"key": "identity", "t0": 100.85, "t1": 102.1,
     "title": "Robot Identity", "sub": "Every bumper cropped, its number read",
     "accent": (255, 170, 90), "layers": {"reads"}, "map": None},
    {"key": "tracking", "t0": 102.1, "t1": 103.6,
     "title": "Robot Tracking", "sub": "SAM 3 follows each robot onto the map",
     "accent": (120, 255, 120), "layers": {"masks", "labels"}, "map": "big", "grow_at": 0.55,
     "map_layers": {"tracks", "trails"}},
    {"key": "fuel", "t0": 103.6, "t1": 104.6,
     "title": "Ball Density", "sub": "Fuel on the carpet, in 3D and 2D",
     "accent": GOLD, "layers": {"fuel3d"}, "map": "band", "map_layers": {"fuel", "tracks"}},
    {"key": "shots", "t0": 104.6, "t1": 106.6,
     "title": "Shooting and Passing", "sub": "Every ball tracked at 60 Hz, traced to its launcher",
     "accent": SHOT, "layers": {"balls60", "labels_slim"}, "map": "band",
     "map_layers": {"arcs", "tracks"}},
    {"key": "autos", "kind": "scout", "seconds": 1.75,
     "title": "Auto Paths", "sub": "Team 3128's autos across 2026 Curie",
     "accent": (120, 255, 255)},
    {"key": "data", "kind": "scout", "seconds": 2.5,
     "title": "Data!", "sub": "Team 3128, every match of 2026 Curie",
     "accent": (255, 120, 255)},
]

# Long cut (--variant long, 60 s): 5 s per beat, one continuous stretch t 71.8 -> 106.8,
# then Auto Paths, Data!, Fuel / Shooting / Passing Data;
# the shots beat holds 6497's (t 102.1) and 2724's (102.6, 104.8) real volleys
# and 3128's pass (104.7).
LONG = {
    "reel_t0": 71.8, "trail_from": 89.8,
    "xray": REPO / "data" / "demo_reel" / "xray_cache" / f"{REPLAY}_71_107.jsonl.gz",
    "out": OUT_DIR / "sizzle_qm8_long.mp4", "stills": "stills_long",
    "sections": [
        dict(SECTIONS[0], t0=71.8, t1=76.8,
             sub="2026 Curie  ·  Qualification 8  ·  one broadcast camera, no robot data"),
        dict(SECTIONS[1], t0=76.8, t1=81.8,
             sub="AprilTags pin the broadcast camera to the field: every pixel maps to metres"),
        dict(SECTIONS[2], t0=81.8, t1=86.8,
             sub="A YOLO detector finds every robot and bumper, every frame"),
        dict(SECTIONS[3], t0=86.8, t1=91.8,
             sub="Each bumper is cropped and its team number read"),
        dict(SECTIONS[4], t0=91.8, t1=96.8,
             sub="SAM 3 masks follow every robot; each path lands on the map", grow_at=2.2),
        dict(SECTIONS[5], t0=96.8, t1=101.8,
             sub="Fuel on the carpet, measured in 3D and mapped in 2D"),
        dict(SECTIONS[6], t0=101.8, t1=106.8,
             sub="Every ball in flight tracked at 60 Hz, traced back to the robot that launched it"),
        dict(SECTIONS[7], seconds=5.0, plan="autos_long"),
        dict(SECTIONS[8], seconds=5.0, plan="data_long"),
        # fuel / shooting / passing scouting data (captures: scouting/tools/capture_fuel.py)
        {"key": "fueldata", "kind": "scout", "seconds": 5.0, "plan": "fuel_long",
         "title": "Fuel Data", "sub": "How team 3128 harvests fuel off the floor, every match",
         "accent": GOLD},
        {"key": "shootdata", "kind": "scout", "seconds": 5.0, "plan": "shoot_long",
         "title": "Shooting Data", "sub": "Every 3128 shot tracked at 60 Hz and credited with points",
         "accent": SHOT},
        {"key": "passdata", "kind": "scout", "seconds": 5.0, "plan": "pass_long",
         "title": "Passing Data", "sub": "Every 3128 pass and feed, and where the event's fuel moves",
         "accent": PASS},
    ],
}

# Five-beat cut (--variant five): Everything / Detection / Identity / Tracking /
# Ball Density, 5 s each on one continuous stretch t 81.75 -> 106.75 (best 25 s
# GT window inside the 71-107 x-ray cache: cov 77%, labels right 69%, 0 wrong).
FIVE = {
    "reel_t0": 81.75, "trail_from": 93.75,
    "xray": LONG["xray"],
    "out": OUT_DIR / "sizzle_qm8_five.mp4", "stills": "stills_five",
    "sections": [
        dict(LONG["sections"][0], t0=81.75, t1=86.75),
        dict(LONG["sections"][2], t0=86.75, t1=91.75),
        dict(LONG["sections"][3], t0=91.75, t1=96.75),
        dict(LONG["sections"][4], t0=96.75, t1=101.75),
        dict(LONG["sections"][5], t0=101.75, t1=106.75),
    ],
}

# ---------------------------------------------------------------- small helpers

_FONTS: dict = {}


def font(path: str, size: int) -> ImageFont.FreeTypeFont:
    k = (path, size)
    if k not in _FONTS:
        _FONTS[k] = ImageFont.truetype(path, size)
    return _FONTS[k]


def ease(x: float) -> float:
    x = min(1.0, max(0.0, x))
    return 1 - (1 - x) ** 3


def ease_io(x: float) -> float:
    x = min(1.0, max(0.0, x))
    return 4 * x ** 3 if x < 0.5 else 1 - (-2 * x + 2) ** 3 / 2


def text_rgba(text: str, fpath: str, size: int, fill=(255, 255, 255), stroke=0,
              stroke_fill=(0, 0, 0), shadow=0) -> Image.Image:
    f = font(fpath, size)
    l, t, r, b = f.getbbox(text, stroke_width=stroke)
    pad = 4 + shadow * 2
    im = Image.new("RGBA", (r - l + 2 * pad, b - t + 2 * pad), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    if shadow:
        sh = Image.new("RGBA", im.size, (0, 0, 0, 0))
        ImageDraw.Draw(sh).text((pad - l + shadow, pad - t + shadow), text, font=f,
                                fill=(0, 0, 0, 200), stroke_width=stroke, stroke_fill=(0, 0, 0, 200))
        from PIL import ImageFilter
        sh = sh.filter(ImageFilter.GaussianBlur(shadow))
        im = Image.alpha_composite(im, sh)
        d = ImageDraw.Draw(im)
    d.text((pad - l, pad - t), text, font=f, fill=fill, stroke_width=stroke, stroke_fill=stroke_fill)
    return im


def blend_rgba(dst: np.ndarray, im: Image.Image, x: int, y: int, opacity: float = 1.0,
               scale: float = 1.0) -> None:
    if opacity <= 0:
        return
    if abs(scale - 1.0) > 1e-3:
        im = im.resize((max(1, int(im.width * scale)), max(1, int(im.height * scale))),
                       Image.LANCZOS)
    dr.blend(dst, dr._rgba_to_bgr_alpha(im), int(x), int(y), opacity)


def glow_add(dst: np.ndarray, layer: np.ndarray, sigma: float = 7.0, gain: float = 1.4) -> None:
    """Additive neon: blurred halo + the crisp layer on top (both saturating)."""
    halo = cv2.GaussianBlur(layer, (0, 0), sigma)
    cv2.add(dst, cv2.convertScaleAbs(halo, alpha=gain), dst)
    m = layer.max(axis=2) > 0
    dst[m] = np.maximum(dst[m], layer[m])


def chip(img: np.ndarray, text: str, x: int, y: int, color, size: int = 22,
         below: bool = False, fpath: str = F_SEMI) -> None:
    """Rounded alliance-coloured label chip (white text), anchored at its
    bottom-left (or top-left when ``below``)."""
    f = font(fpath, size)
    l, t, r, b = f.getbbox(text)
    tw, th = r - l, b - t
    pw, ph = tw + 16, th + 12
    x = int(max(2, min(img.shape[1] - pw - 2, x)))
    y0 = int(y) if below else int(y) - ph
    y0 = max(2, min(img.shape[0] - ph - 2, y0))
    im = Image.new("RGBA", (pw, ph), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    c = tuple(int(v) for v in color[::-1])
    d.rounded_rectangle((0, 0, pw - 1, ph - 1), radius=ph // 3, fill=c + (235,))
    d.text((8 - l, 6 - t), text, font=f, fill=(255, 255, 255, 255))
    dr.blend(img, dr._rgba_to_bgr_alpha(im), x, y0, 1.0)


def corner_brackets(img, box, color, thick=2, frac=0.22):
    x1, y1, x2, y2 = map(int, box)
    lx = max(6, int((x2 - x1) * frac))
    ly = max(6, int((y2 - y1) * frac))
    for (cx, cy, dx, dy) in ((x1, y1, 1, 1), (x2, y1, -1, 1), (x1, y2, 1, -1), (x2, y2, -1, -1)):
        cv2.line(img, (cx, cy), (cx + dx * lx, cy), color, thick, cv2.LINE_AA)
        cv2.line(img, (cx, cy), (cx, cy + dy * ly), color, thick, cv2.LINE_AA)


# ---------------------------------------------------------------- data context

class Ctx:
    def __init__(self):
        self.rp = dr.load_replay(REPLAY)
        rp = self.rp
        rp.ctx.roster_alliance = hud_labels.roster_alliance_map(
            rp.row.get("blue_teams"), rp.row.get("red_teams"))
        self.ts = [float(f["t"]) for f in rp.frames]
        self.fns = [int(f["frame_num"]) for f in rp.frames]
        self.cal = rp.ctx.wire_cal
        if self.cal is None:
            from web import hud_render
            warn: list = []
            self.cal = hud_render._main_calibration(
                rp.row.get("event_key"), "main",
                rp.summary.get("calibration_version"), rp.row.get("match_key"), warn)
            if self.cal is None:
                raise SystemExit(f"no main calibration for {REPLAY}: {warn}")
            print(f"[sizzle] main calibration {rp.summary.get('calibration_version')} {warn}", flush=True)
        self.fm = rp.ctx.field_model
        self.main_h = rp.ctx.overhead_height
        xl = dr.xray_module()
        header, frames = xl.load_cache(XRAY_CACHE)
        if not frames:
            raise SystemExit(f"x-ray cache missing: {XRAY_CACHE}")
        self.xray = xl.LayerIndex(frames)
        self.xl = xl
        # floor fuel
        self.fuel = load_floor_fuel(FUEL_DOC)
        g = self.fuel["grid"]
        self.nx, self.ny, self.cell = int(g["nx"]), int(g["ny"]), float(g["cell_m"])
        self.dscale = float(g.get("density_scale", 255))
        self.ball_z = float(self.fuel.get("config", {}).get("ball_z_m", 0.075))
        ff = sorted(self.fuel["frames"], key=lambda f: f["frame_num"])
        self.fuel_frames = ff
        self.fuel_fns = [int(f["frame_num"]) for f in ff]
        self._grid_cache: dict = {}
        tm = [(f["t_match"], f["frame_num"]) for f in ff if f.get("t_match") is not None]
        self.tm_t = np.array([a for a, _ in tm], float)
        self.tm_f = np.array([b for _, b in tm], float)
        self.volleys = []
        for v in self.fuel.get("volleys") or []:
            fs = float(np.interp(v["t_start"], self.tm_t, self.tm_f))
            fe = float(np.interp(v["t_end"], self.tm_t, self.tm_f))
            self.volleys.append(dict(v, fs=fs, fe=fe))
        # 60 Hz airborne ball tracks (AirborneBallTracker): video-time events with
        # a <=10-point pixel trail each, owner robot, hub-bound flag
        bt = self.fuel.get("ball_tracking") or {}
        # source frames are video frames; the tracker stamps balls in video seconds
        self.vid_fps = float(bt.get("video_fps") or 60.0)
        self.ball_hz = float(bt.get("effective_hz") or 0.0)
        self.balls = []
        for ev in bt.get("events") or []:
            pts = ev.get("pts") or []
            if len(pts) < 2:
                continue
            if ev.get("kind") == "airborne":      # failed the pass gate: a floor / carried ball, neither shot nor pass
                continue
            self.balls.append(dict(ev, c0=float(ev["t_launch"]) * self.vid_fps,
                                   c1=float(ev["t_end"]) * self.vid_fps,
                                   P=_ball_path(np.asarray(pts, np.float32))))
        self.balls.sort(key=lambda b: b["c0"])
        self.ball_c0 = [b["c0"] for b in self.balls]
        pa = self.fuel.get("point_attribution") or {}
        self.pa_events = sorted(pa.get("events") or [], key=lambda e: float(e["t"]))
        # radar (band size + big size), shared fuel base via the Radar class
        self.radar_band = Radar(self.fm.length_m, self.fm.width_m, px_per_m=56, field_model=self.fm)
        self.radar_big = Radar(self.fm.length_m, self.fm.width_m, px_per_m=84, field_model=self.fm)
        # hub centres (for shot targets in 3D)
        self.src_fps = self.vid_fps     # video frames (the row's fps is the 10 fps processing rate)
        # bumper crops + S1 reads (identity beat)
        self.reads, self.reads_deint = {}, False
        if READS.exists():
            import gzip
            with gzip.open(READS, "rt") as f:
                rd = json.load(f)
            self.reads = {int(k): v for k, v in rd["frames"].items()}
            self.reads_deint = bool(rd.get("deinterlace"))

    # -- frames -------------------------------------------------------------
    def frames(self, t0: float, t1: float, every: Optional[list] = None):
        """Yield (k, t, c, img) for output frames of replay window [t0, t1);
        ``every``: only these output indices (stills)."""
        rp, ts, fns = self.rp, self.ts, self.fns
        n = int(math.floor((t1 - t0) * FPS + 1e-6))
        first = int(math.floor(dr.source_position(t0, ts, fns)))
        reader = dr.SourceReader(rp.src, first)
        last_n, last_grey = first - 1, None
        want = set(every) if every is not None else None
        try:
            for k in range(n):
                t = t0 + k / FPS
                p = dr.source_position(t, ts, fns)
                c = max(int(round(p)), last_n + 1)
                if want is not None and k not in want:
                    last_n = c
                    continue
                img = reader.get(c)
                if want is None:
                    grey = dr._small_grey(img)
                    if last_grey is not None and float(np.abs(grey - last_grey).mean()) < dr.DUP_MEAN_DIFF:
                        nxt = reader.get(c + 1)
                        g2 = dr._small_grey(nxt)
                        if float(np.abs(g2 - last_grey).mean()) > float(np.abs(grey - last_grey).mean()):
                            c, img, grey = c + 1, nxt, g2
                    last_grey = grey
                last_n = c
                yield k, t, c, img
        finally:
            reader.release()

    def line_at(self, c: int):
        line, i = dr.line_for_source_frame(self.rp, self.fns, c)
        rows = {r.get("slot"): r for r in self.rp.frames[i].get("robots") or []}
        return line or {}, rows

    # -- labels ---------------------------------------------------------------
    def team_of(self, slot, rows) -> Optional[str]:
        if slot is None or slot not in rows:
            return None
        has, lab = hud_labels.radar_text({"slot": slot}, rows, self.rp.corr_by_label)
        if not has or lab is None or str(lab) == str(slot):
            return None
        return str(lab)

    def alliance_of(self, e, rows):
        return hud_labels.resolved_alliance(e, rows, self.rp.corr_by_label,
                                            self.rp.ctx.roster_alliance)

    # -- floor fuel ------------------------------------------------------------
    def _grid(self, idx: int) -> np.ndarray:
        if idx not in self._grid_cache:
            d, _ = decode_grid(self.fuel_frames[idx], self.nx, self.ny, self.dscale)
            self._grid_cache[idx] = d
            if len(self._grid_cache) > 12:
                self._grid_cache.pop(next(iter(self._grid_cache)))
        return self._grid_cache[idx]

    def fuel_at(self, c: int) -> tuple:
        """(density grid interpolated to source frame c, fuel frame record a)."""
        k = bisect.bisect_right(self.fuel_fns, c) - 1
        k = max(0, min(k, len(self.fuel_fns) - 1))
        a = self._grid(k)
        if k + 1 < len(self.fuel_fns):
            f0, f1 = self.fuel_fns[k], self.fuel_fns[k + 1]
            al = 0.0 if f1 <= f0 else min(1.0, max(0.0, (c - f0) / (f1 - f0)))
            d = a * (1 - al) + self._grid(k + 1) * al
        else:
            d = a
        return d, self.fuel_frames[k]

    def floor_fuel_dict(self, c: int) -> dict:
        d, rec = self.fuel_at(c)
        return {"density": d, "clusters": rec.get("clusters") or [],
                "pieces": rec.get("pieces") or [], "launches": rec.get("launches") or []}

    def fuel_count(self, c: int) -> int:
        _, rec = self.fuel_at(c)
        return int(sum(z.get("piece_count", 0) for z in (rec.get("zones") or {}).values()))

    # -- volleys ---------------------------------------------------------------
    def active_volleys(self, c: int, tail_s: float = 1.2) -> list:
        tail = tail_s * self.src_fps
        return [v for v in self.volleys if v["fs"] - 2 <= c <= v["fe"] + tail]

    def slot_pos(self, line: dict, slot: str, rows: Optional[dict] = None):
        """Field position of ``slot`` — a tracker slot ("R2") or, as newer
        floor-fuel docs name volley robots, a team number ("2724")."""
        for r in line.get("radar") or []:
            if r.get("slot") == slot and r.get("pos") is not None:
                return float(r["pos"][0]), float(r["pos"][1])
        if rows is not None:
            for r in line.get("radar") or []:
                if r.get("pos") is not None and self.team_of(r.get("slot"), rows) == str(slot):
                    return float(r["pos"][0]), float(r["pos"][1])
        return None

    def launcher_name(self, v: dict, rows: dict) -> str:
        rb = str(v.get("robot") or "")
        if rb.isdigit():
            return rb
        return self.team_of(rb, rows) or (v.get("alliance") or "").upper() or rb


# ---------------------------------------------------------------- 3D layers

def project(ctx: Ctx, pts) -> tuple:
    pts = np.asarray(pts, np.float64).reshape(-1, 3)
    uv, ok = ctx.cal.project_checked(pts, margin_px=None)
    ok = ok & np.all(np.isfinite(uv), axis=1)
    return uv, ok


def draw_wire(ctx: Ctx, img: np.ndarray, t_local: float) -> None:
    layer = np.zeros_like(img)
    hud_draw.draw_field_wireframe(layer, ctx.cal, ctx.fm)
    # recolour everything drawn to a cool neon, keep relative brightness
    g = layer.max(axis=2).astype(np.float32) / 255.0
    neon = np.zeros_like(layer)
    for ch, v in enumerate(WIRE):
        neon[..., ch] = np.clip(g * v * 1.15, 0, 255).astype(np.uint8)
    # draw-on reveal (sweeps left->right over the first 1.2 s of a section)
    if t_local < 0.35:
        xcut = int(img.shape[1] * ease(t_local / 0.35))
        neon[:, xcut:] = 0
    glow_add(img, neon, sigma=5, gain=1.2)


def draw_tags(ctx: Ctx, img: np.ndarray, layer: Optional[dict]) -> None:
    layer = layer or {}
    sub = {"tags": layer.get("tags") or [], "tags_located": layer.get("tags_located") or []}
    ctx.xl.draw_detections(img, sub)


def draw_yolo(ctx: Ctx, img: np.ndarray, layer: Optional[dict], chips: bool = True) -> None:
    layer = layer or {}
    for d in layer.get("bumpers") or []:
        col = ALLY.get(d.get("color"), (200, 200, 200))
        x1, y1, x2, y2 = map(int, d["box"])
        ov = img.copy()
        cv2.rectangle(ov, (x1, y1), (x2, y2), col, -1)
        cv2.addWeighted(ov, 0.30, img, 0.70, 0, img)
        cv2.rectangle(img, (x1, y1), (x2, y2), col, 2, cv2.LINE_AA)
    for d in layer.get("robots") or []:
        x1, y1, x2, y2 = map(int, d["box"])
        cv2.rectangle(img, (x1, y1), (x2, y2), (255, 255, 255), 1, cv2.LINE_AA)
        corner_brackets(img, (x1, y1, x2, y2), (255, 255, 255), 3)
        if chips:
            chip(img, f"robot {d['conf']:.2f}", x1, y1 - 2, (60, 60, 60), size=17)


def draw_masks(ctx: Ctx, img: np.ndarray, layer: Optional[dict], line: dict, rows: dict,
               with_labels: bool) -> None:
    masks = [m for m in (layer or {}).get("masks") or [] if m.get("poly")]
    ov = img.copy()
    for m in masks:
        al = ctx.alliance_of({"slot": m.get("slot"), "alliance": m.get("alliance")}, rows)
        cv2.fillPoly(ov, [np.asarray(m["poly"], np.int32)], ALLY.get(al, (200, 200, 200)))
    cv2.addWeighted(ov, 0.48, img, 0.52, 0, img)
    edge = np.zeros_like(img)
    for m in masks:
        al = ctx.alliance_of({"slot": m.get("slot"), "alliance": m.get("alliance")}, rows)
        col = tuple(min(255, int(c * 0.45 + 150)) for c in ALLY.get(al, (200, 200, 200)))
        cv2.polylines(edge, [np.asarray(m["poly"], np.int32)], True, col, 2, cv2.LINE_AA)
    glow_add(img, edge, sigma=4, gain=1.0)
    if with_labels:
        for m in masks:
            team = ctx.team_of(m.get("slot"), rows)
            al = ctx.alliance_of({"slot": m.get("slot"), "alliance": m.get("alliance")}, rows)
            p = np.asarray(m["poly"])
            x, y = int(p[:, 0].min()), int(p[:, 1].min())
            if team:
                chip(img, team, x, y - 4, ALLY.get(al, (90, 90, 90)), size=24, fpath=F_TITLE)


def draw_slim_labels(ctx: Ctx, img: np.ndarray, line: dict, rows: dict, brackets=True) -> None:
    for e in line.get("main") or []:
        kind, _ = hud_labels.entry_text(e, rows, ctx.rp.corr_by_label)
        if kind != "robot" or e.get("box") is None:
            continue
        al = ctx.alliance_of(e, rows)
        team = ctx.team_of(e.get("slot"), rows)
        col = ALLY.get(al, (160, 160, 160))
        if brackets:
            corner_brackets(img, e["box"], col, 3)
        x1, y1 = int(e["box"][0]), int(e["box"][1])
        if team:
            chip(img, team, x1, y1 - 4, col, size=22, fpath=F_TITLE)


# ---------------------------------------------------------------- identity: bumper reads

READ_MIN_P = 0.80            # S1 reads shown on screen (below: box only)
CARD_W, CARD_GAP, CARD_X0 = 196, 22, 712
CARD_CROP_H = 112
READ_HOLD_S = 0.6            # a card stays lit this long after its last read


def bumper_reads(ctx: "Ctx", c: int, line: dict, rows: dict) -> list:
    """S1 reads of source frame c (scripts/sizzle_bumper_reads.py), each with
    ``shown``: named at READ_MIN_P or above and not contradicting the team the
    tracker finally gave the robot the bumper sits on."""
    out = []
    for b in ctx.reads.get(c) or ctx.reads.get(c - 1) or []:
        b = dict(b)
        b["shown"] = False
        if b.get("team") and b.get("p", 0) >= READ_MIN_P:
            cx, cy = (b["box"][0] + b["box"][2]) / 2, (b["box"][1] + b["box"][3]) / 2
            lab = None
            for e in line.get("main") or []:
                if e.get("box") is None:
                    continue
                x1, y1, x2, y2 = e["box"]
                if x1 - 10 <= cx <= x2 + 10 and y1 - 10 <= cy <= y2 + 30:
                    lab = ctx.team_of(e.get("slot"), rows)
                    break
            b["shown"] = lab is None or lab == b["team"]
        out.append(b)
    return out


def best_reads(reads: list) -> dict:
    """team -> its most confident shown read this frame."""
    best: dict = {}
    for b in reads:
        if b["shown"] and (b["team"] not in best or b["p"] > best[b["team"]]["p"]):
            best[b["team"]] = b
    return best


def draw_bumper_boxes(ctx: "Ctx", img: np.ndarray, reads: list, best: dict) -> None:
    ov = img.copy()
    for b in reads:
        col = ALLY.get(b.get("colour"), (190, 190, 190))
        x1, y1, x2, y2 = map(int, b["box"])
        if b["shown"]:
            cv2.rectangle(ov, (x1, y1), (x2, y2), col, -1)
    cv2.addWeighted(ov, 0.28, img, 0.72, 0, img)
    for b in reads:
        col = ALLY.get(b.get("colour"), (190, 190, 190))
        x1, y1, x2, y2 = map(int, b["box"])
        cv2.rectangle(img, (x1, y1), (x2, y2), col if b["shown"] else (150, 150, 150),
                      2 if b["shown"] else 1, cv2.LINE_AA)
    for team, b in best.items():
        x1, y1 = int(b["box"][0]), int(b["box"][1])
        chip(img, team, x1, y1 - 3, ALLY.get(b.get("colour"), (90, 90, 90)), size=20, fpath=F_TITLE)


class ReadCards:
    """One card per team in the lower band: the latest bumper crop S1 read for
    it (enlarged, as the reader saw it), the number read and its confidence.
    Card order is fixed per section (team's mean screen x), so cards don't jump."""

    def __init__(self, ctx: "Ctx", sec: dict):
        c0 = int(dr.source_position(sec["t0"], ctx.ts, ctx.fns))
        c1 = int(dr.source_position(sec["t1"], ctx.ts, ctx.fns))
        xs: dict = {}
        cols: dict = {}
        for c in range(c0, c1 + 1):
            for b in ctx.reads.get(c) or []:
                if b.get("team") and b.get("p", 0) >= READ_MIN_P:
                    xs.setdefault(b["team"], []).append((b["box"][0] + b["box"][2]) / 2)
                    cols.setdefault(b["team"], []).append(b.get("colour"))
        self.order = sorted(xs, key=lambda t: float(np.mean(xs[t])))[:5]
        self.colour = {t: max(set(v), key=v.count) for t, v in cols.items()}
        self.state: dict = {}         # team -> {crop, box, p, top, c}
        self.reads_seen = 0

    def update(self, ctx: "Ctx", img: np.ndarray, c: int, best: dict) -> None:
        main = img[:ctx.main_h]
        for team, b in best.items():
            x0, y0, x1, y1 = b["pad"]
            crop = main[y0:y1, x0:x1]
            if crop.size == 0:
                continue
            if ctx.reads_deint:
                from web.bumper_register import deinterlace_crop
                crop = deinterlace_crop(crop.copy())
            self.state[team] = {"crop": crop.copy(), "box": b["box"], "p": b["p"],
                                "top": b.get("top") or [], "c": c}
            self.reads_seen += 1

    def draw(self, ctx: "Ctx", frame: np.ndarray, c: int, band_y: int, tl: float) -> None:
        n = len(self.order)
        if not n:
            return
        hold = READ_HOLD_S * ctx.src_fps
        x = W - 40 - n * CARD_W - (n - 1) * CARD_GAP
        x = max(CARD_X0, x)
        y = band_y + 30
        lead = np.zeros_like(frame)
        for j, team in enumerate(self.order):
            cx0 = x + j * (CARD_W + CARD_GAP)
            col = ALLY.get(self.colour.get(team), (160, 160, 160))
            st = self.state.get(team)
            live = st is not None and c - st["c"] <= hold
            # pop-in per card (staggered 40 ms)
            m = ease(max(0.0, min(1.0, (tl - 0.04 * j) / 0.15)))
            if m <= 0:
                continue
            panel = frame[y:y + 290, cx0:cx0 + CARD_W]
            panel[:] = (panel.astype(np.float32) * (1 - 0.55 * m) + np.array((34, 28, 26)) * 0.55 * m).astype(np.uint8)
            cv2.rectangle(frame, (cx0, y), (cx0 + CARD_W, y + 290), col if live else (70, 70, 70), 2,
                          cv2.LINE_AA)
            cv2.rectangle(frame, (cx0, y), (cx0 + CARD_W, y + 6), col if live else (70, 70, 70), -1)
            # crop, contained in the crop area
            ca_y = y + 14
            if st is not None:
                crop = st["crop"]
                s = min((CARD_W - 16) / crop.shape[1], CARD_CROP_H / crop.shape[0])
                cw, ch = max(1, int(crop.shape[1] * s)), max(1, int(crop.shape[0] * s))
                big = cv2.resize(crop, (cw, ch), interpolation=cv2.INTER_CUBIC)
                if not live:
                    big = (big.astype(np.float32) * 0.4).astype(np.uint8)
                ox, oy = cx0 + (CARD_W - cw) // 2, ca_y + (CARD_CROP_H - ch) // 2
                frame[oy:oy + ch, ox:ox + cw] = big
                cv2.rectangle(frame, (ox - 1, oy - 1), (ox + cw, oy + ch), (90, 90, 90), 1)
            else:
                t = text_rgba("reading…", F_SUB, 22, fill=(120, 120, 128))
                blend_rgba(frame, t, cx0 + (CARD_W - t.width) // 2, ca_y + CARD_CROP_H // 2 - 12, m)
            # the read
            ty = ca_y + CARD_CROP_H + 10
            lab = text_rgba("S1 READ", F_SEMI, 15, fill=(150, 150, 160))
            blend_rgba(frame, lab, cx0 + 12, ty, m)
            if st is not None:
                num = text_rgba(team, F_TITLE, 50, fill=tuple(int(v) for v in (col if live else (110, 110, 110))[::-1]))
                blend_rgba(frame, num, cx0 + 10, ty + 16, m)
                pct = text_rgba(f"{min(99.9, 100 * st['p']):.1f}%", F_MONO, 18,
                                fill=(225, 225, 225) if live else (110, 110, 110))
                blend_rgba(frame, pct, cx0 + CARD_W - 12 - pct.width, ty - 2, m)
                # confidence bar
                by = ty + 16 + num.height + 8
                cv2.rectangle(frame, (cx0 + 12, by), (cx0 + CARD_W - 12, by + 6), (60, 60, 60), -1)
                cv2.rectangle(frame, (cx0 + 12, by), (cx0 + 12 + int((CARD_W - 24) * st["p"]), by + 6),
                              col if live else (90, 90, 90), -1)
                # runner-up, so the read reads as a choice among the roster
                ru = [kv for kv in st["top"] if kv[0] not in (team, "other")]
                if ru:
                    r = text_rgba(f"next: {ru[0][0]} {100 * ru[0][1]:.2f}%", F_SUB, 16, fill=(130, 130, 140))
                    blend_rgba(frame, r, cx0 + 12, by + 12, m)
            # leader line from the card up to the bumper on the video
            if live and tl > 0.12:
                bx = int((st["box"][0] + st["box"][2]) / 2)
                bby = int(st["box"][3]) + 2
                cxm = cx0 + CARD_W // 2
                pts = np.array([(cxm, y), (cxm, band_y - 18), (bx, bby + 26), (bx, bby)], np.int32)
                cv2.polylines(lead, [pts], False, col, 2, cv2.LINE_AA)
                cv2.circle(lead, (bx, bby), 5, col, -1, cv2.LINE_AA)
        glow_add(frame, lead, sigma=3, gain=1.0)


def _fuel_colour(t: np.ndarray) -> np.ndarray:
    """t in [0,1] -> BGR ramp olive-gold -> hot orange (like the radar)."""
    lo = np.array([40, 200, 175], np.float32)
    mid = np.array([20, 225, 255], np.float32)
    hi = np.array([0, 140, 255], np.float32)
    t = t[..., None]
    return np.where(t < 0.5, lo + (mid - lo) * (t / 0.5), mid + (hi - mid) * ((t - 0.5) / 0.5))


_FLOOR_MAP: dict = {}


def floor_map(ctx: Ctx, w: int, h: int) -> tuple:
    """(mapx, mapy) float32 (h, w): grid-cell coordinates of the carpet point each
    main-view pixel sees (NaN-free; off-field pixels map outside the grid). The
    broadcast camera is fixed, so this inverse projection is built once (scattered
    linear interpolation of a dense projected field lattice) and cached on disk."""
    key = (w, h)
    if key in _FLOOR_MAP:
        return _FLOOR_MAP[key]
    cache = OUT_DIR / f"floor_map_{w}x{h}.npz"
    if cache.is_file():
        z = np.load(cache)
        _FLOOR_MAP[key] = (z["mx"], z["my"])
        return _FLOOR_MAP[key]
    from scipy.interpolate import griddata
    L, Wd = ctx.fm.length_m, ctx.fm.width_m
    xs = np.arange(-0.25, L + 0.25, 0.05)
    ys = np.arange(-0.25, Wd + 0.25, 0.05)
    gx, gy = np.meshgrid(xs, ys)
    pts = np.stack([gx.ravel(), gy.ravel(), np.full(gx.size, 0.02)], axis=1)
    uv, ok = project(ctx, pts)
    ok = ok & (uv[:, 0] > -50) & (uv[:, 0] < w + 50) & (uv[:, 1] > -50) & (uv[:, 1] < h + 50)
    uv, fx, fy = uv[ok], pts[ok, 0], pts[ok, 1]
    py, px = np.mgrid[0:h, 0:w]
    q = np.stack([px.ravel(), py.ravel()], axis=1).astype(np.float64)
    mx = griddata(uv, fx, q, method="linear", fill_value=-99.0).reshape(h, w)
    my = griddata(uv, fy, q, method="linear", fill_value=-99.0).reshape(h, w)
    mx = (mx / ctx.cell - 0.5).astype(np.float32)   # grid cell centres at (i + 0.5) * cell
    my = (my / ctx.cell - 0.5).astype(np.float32)
    np.savez_compressed(cache, mx=mx, my=my)
    _FLOOR_MAP[key] = (mx, my)
    return mx, my


def draw_fuel3d(ctx: Ctx, img: np.ndarray, c: int, line: dict, t_local: float,
                rings: bool = True) -> None:
    d, rec = ctx.fuel_at(c)
    h, w = img.shape[:2]
    mx, my = floor_map(ctx, w, h)
    dg = cv2.GaussianBlur(d.astype(np.float32), (0, 0), 0.7)
    dens = cv2.remap(dg, mx, my, cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    v = np.clip(dens / 0.55, 0, 1) ** 0.75
    reveal = ease(t_local / 0.15)
    alpha = np.where(v > 0.04, 0.12 + 0.55 * v, 0.0).astype(np.float32) * reveal
    # keep robots readable: no heat over tracked robot boxes
    for e in line.get("main") or []:
        if e.get("box") is not None:
            x1, y1, x2, y2 = map(int, e["box"])
            alpha[max(0, y1):max(0, y2), max(0, x1):max(0, x2)] *= 0.12
    col = _fuel_colour(v.astype(np.float32))
    a = alpha[..., None]
    img[:] = np.clip(img.astype(np.float32) * (1 - a) + col * a, 0, 255).astype(np.uint8)
    if not rings:
        return
    # tracked individual pieces: thin gold rings, sized by perspective
    pcs = [p for p in rec.get("pieces") or [] if p.get("x") is not None]
    if pcs:
        pts = [(p["x"], p["y"], ctx.ball_z) for p in pcs]
        top = [(p["x"], p["y"], ctx.ball_z + 0.075) for p in pcs]
        uv, ok = project(ctx, pts)
        uv2, ok2 = project(ctx, top)
        layer = np.zeros_like(img)
        for (u, vv), (u2, v2), good, g2, p in zip(uv, uv2, ok, ok2, pcs):
            if not (good and g2) or not (0 <= u < w and 0 <= vv < h):
                continue
            r = int(max(4, min(16, 1.6 * math.hypot(u2 - u, v2 - vv))))
            colr = (60, 235, 255) if p.get("state", "visible") == "visible" else (70, 150, 170)
            cv2.circle(layer, (int(u), int(vv)), r, colr, 1, cv2.LINE_AA)
        glow_add(img, layer, sigma=2.5, gain=0.8)


def _ball_path(pts: np.ndarray, n: int = 40) -> np.ndarray:
    """Ballistic fit through the tracker's <=10 trail samples (evenly spaced in
    track steps, so ~evenly in time): u, v each quadratic in time. The raw
    samples carry +-10 px blob jitter; the fit is the smooth flight they imply."""
    k = np.arange(len(pts), dtype=np.float64)
    deg = min(2, len(pts) - 1)
    fu = np.polyfit(k, pts[:, 0], deg)
    fv = np.polyfit(k, pts[:, 1], deg)
    t = np.linspace(0, len(pts) - 1, n)
    return np.stack([np.polyval(fu, t), np.polyval(fv, t)], axis=1).astype(np.float32)


BALL_TAIL_S = 0.35       # a finished ball's trail fades over this long
CLEAN = (0, 200, 255)    # gold: hub-bound shot with a clear launcher
AMBIG = (0, 120, 255)    # deep orange: hub-bound, launcher ambiguous


def ball_colour(b: dict):
    if b.get("kind") == "passing" and not b.get("hub_bound"):
        return PASS
    if b.get("hub_bound"):
        return AMBIG if b.get("ambiguous") else CLEAN
    return tuple(int(x * 0.7) for x in SHOT)     # shot the tracker lost before the hub


def _ball_word(b: dict) -> str:
    return "PASS" if b.get("kind") == "passing" and not b.get("hub_bound") else "SHOT"


def balls_between(ctx: Ctx, ca: float, cb: float) -> list:
    i0 = bisect.bisect_left(ctx.ball_c0, ca)
    i1 = bisect.bisect_right(ctx.ball_c0, cb)
    return ctx.balls[i0:i1]


def draw_balls60(ctx: Ctx, img: np.ndarray, c: int, line: dict, rows: dict,
                 c_from: float, chips: bool = True) -> dict:
    """The 60 Hz airborne ball tracker's real trajectories: each counted ball's
    trail grows from its launch to where the tracker lost / landed it (hub-bound
    balls flash at the hopper), coloured by shot / pass / ambiguous launcher.
    Returns per-frame stats for the band."""
    sf = ctx.vid_fps
    tail = BALL_TAIL_S * sf
    layer = np.zeros_like(img)
    live = [b for b in balls_between(ctx, c - 3 * sf, c + 1) if c <= b["c1"] + tail]
    in_air = 0
    for b in live:
        col = np.array(ball_colour(b), float)
        P = b["P"]
        n = len(P)
        prog = min(1.0, max(0.0, (c - b["c0"]) / max(1.0, b["c1"] - b["c0"])))
        k = max(2, int(round(prog * (n - 1))) + 1)
        fade = 1.0 if c <= b["c1"] else max(0.0, 1.0 - (c - b["c1"]) / tail)
        seg = P[:k]
        # trail brightens toward the ball
        for i in range(len(seg) - 1):
            a = fade * (0.25 + 0.75 * (i + 1) / len(seg))
            cv2.line(layer, tuple(np.round(seg[i]).astype(int)), tuple(np.round(seg[i + 1]).astype(int)),
                     tuple(int(x * a) for x in col), 3, cv2.LINE_AA)
        head = tuple(np.round(seg[-1]).astype(int))
        if c <= b["c1"]:
            in_air += 1
            cv2.circle(layer, head, 9, tuple(int(x) for x in col), -1, cv2.LINE_AA)
            cv2.circle(img, head, 4, (255, 255, 255), -1, cv2.LINE_AA)
        elif b.get("hub_bound"):
            # into the hub: an expanding ring where the tracker saw it drop in
            r = int(8 + 26 * (1 - fade))
            cv2.circle(layer, head, r, tuple(int(x * fade) for x in col), 3, cv2.LINE_AA)
    # launcher chips: each robot's count for this clip, ticking the frame a ball leaves it
    # (shown while it shoots and for a second after its last ball)
    out = {"in_air": in_air}
    if chips:
        recent: dict = {}
        for b in balls_between(ctx, c - 1.0 * sf, c):
            if b.get("robot") and not b.get("ambiguous"):
                recent[str(b["robot"])] = b              # the robot's latest ball
        pushed: list = []
        for rb, b in recent.items():
            team = ctx.launcher_name({"robot": rb, "alliance": b.get("alliance")}, rows)
            word = _ball_word(b)
            n_clip = sum(1 for o in balls_between(ctx, c_from, c) if str(o.get("robot")) == rb
                         and not o.get("ambiguous") and _ball_word(o) == word)
            pos = ctx.slot_pos(line, rb, rows) or tuple(b.get("robot_pos") or (0, 0))
            auv, aok = project(ctx, [(pos[0], pos[1], 1.1)])
            if not aok[0]:
                continue
            # sits above the robot's own team label, and never over the scoreboard's scores
            cx, cy = int(auv[0][0]) - 50, int(auv[0][1]) - 44
            if SCORE_ROIS:
                # the whole scoreboard graphic: the alliance name plates run ~3 score widths either side
                sx0 = min(r[0] for r in SCORE_ROIS.values()) - 3 * max(r[2] for r in SCORE_ROIS.values()) - 170
                sx1 = max(r[0] + r[2] for r in SCORE_ROIS.values()) + 3 * max(r[2] for r in SCORE_ROIS.values())
                sy1 = max(r[1] + r[3] for r in SCORE_ROIS.values()) + 44
                if sx0 <= cx <= sx1 and cy <= sy1 + 34:
                    cy = sy1 + 40
                    while any(abs(cx - px) < 210 and abs(cy - py) < 30 for px, py in pushed):
                        cy += 34                             # two robots under the scoreboard: stack them
                    pushed.append((cx, cy))
            pop = 1.0 - ease((c - b["c0"]) / (0.15 * sf))       # a small jump when the count ticks
            chip(img, f"{team}  {word} ×{n_clip}", cx, cy,
                 (0, 110, 230) if word == "SHOT" else (200, 150, 20), size=22 + int(round(5 * pop)), fpath=F_TITLE)
    glow_add(img, layer, sigma=5, gain=1.6)
    return out


SCORE_ROIS: dict = {}        # {"blue": (x, y, w, h), "red": ...}: the job's scoreboard OCR regions, main-view px
POINTS = (120, 240, 140)     # green: points, which only ever come from the scoreboard
POINTS_CHIP = (60, 150, 60)


def whole_split(e: dict) -> dict:
    """A scoreboard increment's per-robot split in whole points that add up to
    the increment (largest remainder)."""
    sp = {str(k): float(v) for k, v in (e.get("splits") or {}).items()}
    out = {k: int(v) for k, v in sp.items()}
    left = int(round(sum(sp.values()))) - sum(out.values())
    for k in sorted(sp, key=lambda k: sp[k] - out[k], reverse=True)[:max(0, left)]:
        out[k] += 1
    return out


def score_points(ctx: Ctx, ta: float, tb: float) -> dict:
    """team -> whole points the scoreboard added in video seconds (ta, tb]."""
    out: dict = {}
    for e in ctx.pa_events:
        if ta < float(e["t"]) <= tb:
            for k, v in whole_split(e).items():
                out[k] = out.get(k, 0) + v
    return out


SCORE_ROLL_S = 0.3           # an increment rolls in one point at a time over this long


def score_rolled(ctx: Ctx, t_from: float, t_now: float, alliance: Optional[str] = None) -> list:
    """The scoreboard increments in video seconds (t_from, t_now] as
    [(event, points of it shown so far)]: each rolls in one point at a time over
    SCORE_ROLL_S, so equal increments in a row still read as a sum going up."""
    out = []
    for e in ctx.pa_events:
        t = float(e["t"])
        if t_from < t <= t_now and (alliance is None or e.get("alliance") == alliance):
            d = int(round(float(e.get("delta") or 0)))
            out.append((e, int(d * min(1.0, (t_now - t) / SCORE_ROLL_S) + 1e-6)))
    return out


def draw_score_credits(ctx: Ctx, img: np.ndarray, t_now: float, t_from: float, hold: float = 0.85) -> None:
    """Where the points come from: the two scoreboard regions the job reads are
    outlined (they flash when the score moves) and under each score ONE chip
    carries the running total since ``t_from``, rolling up point by point. Nothing
    is drawn on the robots here: the scoreboard moves seconds after the balls
    left, so per robot the picture shows shots, counted as they are launched."""
    if not SCORE_ROIS:
        return
    live = [e for e in ctx.pa_events if 0.0 <= t_now - float(e["t"]) < hold]
    layer = np.zeros_like(img)
    flashes = {}
    for al, (x, y, w, h) in SCORE_ROIS.items():
        ages = [t_now - float(e["t"]) for e in live if e.get("alliance") == al]
        flash = flashes[al] = max([1.0 - ease(a / 0.5) for a in ages] or [0.0])
        col = tuple(int(v * (0.55 + 0.45 * flash)) for v in POINTS)
        cv2.rectangle(layer, (x - 4, y - 4), (x + w + 4, y + h + 4), col, 2 + int(round(3 * flash)), cv2.LINE_AA)
    glow_add(img, layer, sigma=4, gain=1.0)
    for al, (x, y, w, h) in SCORE_ROIS.items():
        rolled = score_rolled(ctx, t_from, t_now, al)
        if rolled:
            text = f"+{sum(k for _e, k in rolled)}"
            size = 30 + int(round(6 * flashes[al]))
            tw = font(F_TITLE, size).getbbox(text)[2]
            chip(img, text, int(x + w / 2 - (tw + 16) / 2), int(y + h + 8), POINTS_CHIP, size=size,
                 below=True, fpath=F_TITLE)


def ball_counts(ctx: Ctx, c_from: float, c: int) -> dict:
    """Clip totals from the tracker (balls whose flight has ended by frame c) and
    the points the attribution credited in that time."""
    hub = passes = 0
    for b in balls_between(ctx, c_from, c):
        m = int(b.get("mult") or 1)
        if b.get("hub_bound"):
            hub += m if b["c1"] <= c else 0      # counted once it drops in
        elif b.get("kind") == "passing":
            passes += m                          # counted at launch
    ta, tb = c_from / ctx.vid_fps, c / ctx.vid_fps
    pts = sum(sum(float(v) for v in (e.get("splits") or {}).values())
              for e in ctx.pa_events if ta <= float(e["t"]) <= tb)
    return {"hub": hub, "passes": passes, "points": pts}



# ---------------------------------------------------------------- 2D map

def map_tracks(ctx: Ctx, line: dict, rows: dict) -> list:
    out = []
    for r in line.get("radar") or []:
        has, label = hud_labels.radar_text(r, rows, ctx.rp.corr_by_label)
        al = ctx.alliance_of(r, rows)
        out.append(RadarTrack(pos=tuple(r["pos"]), alliance=al if has else None, team=label,
                              slot_id=hud_draw.slot_id_from_label(r.get("slot")),
                              state=r.get("state") or "visible",
                              corner_only=bool(r.get("corner_only")), trail=()))
    return out


class Trails:
    """Long per-slot paths accumulated over a section (broken on jumps)."""

    def __init__(self):
        self.segs: dict = {}

    def add(self, line: dict, rows: dict, ctx: Ctx):
        for r in line.get("radar") or []:
            if r.get("state") == "coasting":
                continue
            slot, pos = r.get("slot"), r.get("pos")
            if slot is None or pos is None:
                continue
            al = ctx.alliance_of(r, rows)
            segs = self.segs.setdefault(slot, [[al, []]])
            cur = segs[-1][1]
            if cur and math.hypot(pos[0] - cur[-1][0], pos[1] - cur[-1][1]) > 1.2:
                segs.append([al, []])
                cur = segs[-1][1]
            segs[-1][0] = al
            cur.append((float(pos[0]), float(pos[1])))

    @classmethod
    def upto(cls, ctx: "Ctx", c0: int, c: int, line: dict, rows: dict) -> "Trails":
        """Paths from the 5 fps draw-list lines in source frames [c0, c] plus the
        current interpolated position (independent of which frames were rendered)."""
        tr = cls()
        i0 = bisect.bisect_left(ctx.fns, c0)
        i1 = bisect.bisect_right(ctx.fns, c)
        for i in range(i0, i1):
            ln = ctx.rp.lines[i]
            if ln:
                tr.add(ln, rows, ctx)
        tr.add(line, rows, ctx)
        return tr

    def draw(self, img: np.ndarray, radar: Radar):
        layer = np.zeros_like(img)
        for segs in self.segs.values():
            for al, pts in segs:
                if len(pts) < 2:
                    continue
                col = np.array(ALLY.get(al, (180, 180, 180)), float)
                px = np.array([radar.field_to_pixel(p) for p in pts], np.float32)
                n = len(px)
                for i in range(n - 1):
                    a = 0.35 + 0.65 * (i + 1) / n
                    cv2.line(layer, tuple(map(int, px[i])), tuple(map(int, px[i + 1])),
                             tuple(int(x * a) for x in col), 5, cv2.LINE_AA)
        glow_add(img, layer, sigma=5, gain=1.0)


def render_map(ctx: Ctx, radar: Radar, c: int, line: dict, rows: dict, which: set,
               trails: Optional[Trails]) -> np.ndarray:
    fuel = ctx.floor_fuel_dict(c) if "fuel" in which else None
    tracks = map_tracks(ctx, line, rows) if "tracks" in which else []
    img = radar.render([], floor_fuel=fuel, pieces=(fuel or {}).get("pieces") if fuel else [],
                       launches=None)
    if trails is not None:
        trails.draw(img, radar)
    if "arcs" in which:
        lns = []
        for v in ctx.active_volleys(c, tail_s=0.8):
            if v["fs"] - 2 <= c:
                p0 = ctx.slot_pos(line, v["robot"], rows) or tuple(v.get("mean_pos") or (0, 0))
                lns.append({"action": v["action"], "x": p0[0], "y": p0[1], "target": v.get("target")})
        radar._draw_launches(img, lns)
    for t in tracks:
        radar._draw_track(img, t)
    return img


# ---------------------------------------------------------------- band / titles

BAND_Y = None   # set from main_h


class TitleArt:
    def __init__(self, sec: dict, idx: int, total: int):
        self.big = text_rgba(sec["title"].upper() if sec["key"] != "data" else sec["title"],
                             F_TITLE, 132, stroke=3, stroke_fill=(0, 0, 0), shadow=8)
        self.band = text_rgba(sec["title"], F_TITLE, sec.get("title_size", 66))
        self.sub = text_rgba(sec["sub"], F_SUB, 27, fill=(205, 205, 210))
        self.sub_big = text_rgba(sec["sub"], F_SEMI, 34, fill=(235, 235, 235), stroke=2,
                                 stroke_fill=(0, 0, 0), shadow=4)
        self.idx = text_rgba(f"{idx:02d} / {total:02d}", F_MONO, 24,
                             fill=tuple(int(x) for x in sec["accent"][::-1]))
        self.accent = sec["accent"]


def draw_title(frame: np.ndarray, art: TitleArt, tl: float, band_y: int, band_x: int = 56) -> None:
    """Lower-bar title only: snaps in with a short slide from the left (0.12 s)."""
    m = ease(tl / 0.12)
    dx = int(-40 * (1 - m))
    blend_rgba(frame, art.idx, band_x + dx, band_y + 26, m)
    blend_rgba(frame, art.band, band_x - 4 + dx, band_y + 62, m)
    blend_rgba(frame, art.sub, band_x + dx, band_y + 62 + art.band.height + 4, m)


def draw_band(frame: np.ndarray, band_y: int, accent) -> None:
    frame[band_y:] = BAND_BG
    grad = np.linspace(1.0, 0.65, H - band_y, dtype=np.float32)[:, None, None]
    frame[band_y:] = (frame[band_y:].astype(np.float32) * grad).astype(np.uint8)
    cv2.line(frame, (0, band_y), (W, band_y), accent, 3)


def draw_stats(frame: np.ndarray, stats: list, band_y: int, x0: int, x1: int,
               opacity: float = 1.0) -> None:
    """Big-number counters on a row under the subtitle (left aligned columns)."""
    x = x0
    for val, label in stats:
        num = text_rgba(str(val), F_TITLE, 54)
        lab = text_rgba(label.upper(), F_SEMI, 18, fill=(160, 160, 170))
        blend_rgba(frame, num, x, band_y + 212, opacity)
        blend_rgba(frame, lab, x + 2, band_y + 214 + num.height, opacity)
        x += max(num.width, lab.width) + 64
        if x > x1:
            break


# ---------------------------------------------------------------- section renderers

def place_map(frame, mimg, x, y, w):
    h = int(round(mimg.shape[0] * w / mimg.shape[1]))
    m = cv2.resize(mimg, (int(w), h), interpolation=cv2.INTER_AREA)
    x, y = int(x), int(y)
    # drop shadow
    sh = frame[max(0, y + 8):y + 8 + h, max(0, x + 8):x + 8 + int(w)]
    sh[:] = (sh.astype(np.float32) * 0.45).astype(np.uint8)
    y2, x2 = min(H, y + h), min(W, x + int(w))
    frame[y:y2, x:x2] = m[:y2 - y, :x2 - x]
    cv2.rectangle(frame, (x - 1, y - 1), (x2, y2), (70, 70, 70), 1)


class Punch:
    """Push-in on the main view (overlays included). ``sec["punch"]`` =
    {"at": s, "zoom": z, "ramp": s,
     "focus": "robots" | "centre" | ("team", "6497") | ("xy", x, y)}:
    from ``at`` the view scales to ``zoom`` over ``ramp`` seconds about the focus."""

    def __init__(self, spec: dict):
        self.spec, self.f = spec, None

    def focus(self, ctx: Ctx, line: dict, rows: dict, main_h: int):
        want = self.spec.get("focus", "centre")
        if isinstance(want, tuple) and want[0] == "xy":
            self.f = (float(want[1]), float(want[2]))
            return self.f
        pts = []
        for e in line.get("main") or []:
            if e.get("box") is None:
                continue
            kind, _ = hud_labels.entry_text(e, rows, ctx.rp.corr_by_label)
            if kind != "robot":
                continue
            b = e["box"]
            if isinstance(want, tuple) and ctx.team_of(e.get("slot"), rows) != str(want[1]):
                continue
            pts.append(((b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0))
        if want == "centre" or not pts:
            tgt = self.f if (self.f is not None and want != "centre") else (W / 2.0, main_h * 0.52)
        else:
            tgt = (sum(p[0] for p in pts) / len(pts), sum(p[1] for p in pts) / len(pts))
        a = 1.0 if self.f is None else 0.12          # smooth the focus (boxes jitter)
        self.f = tgt if self.f is None else (self.f[0] + (tgt[0] - self.f[0]) * a,
                                             self.f[1] + (tgt[1] - self.f[1]) * a)
        return self.f

    def apply(self, ctx: Ctx, main: np.ndarray, tl: float, line: dict, rows: dict) -> np.ndarray:
        sp = self.spec
        fx, fy = self.focus(ctx, line, rows, main.shape[0])
        g = ease_io((tl - sp.get("at", 0.0)) / max(1e-6, sp.get("ramp", 0.12)))
        z = 1.0 + (sp.get("zoom", 1.2) - 1.0) * g
        if z <= 1.0005:
            return main
        h, w = main.shape[:2]
        cw, ch = w / z, h / z
        x0 = min(max(fx - cw / 2, 0.0), w - cw)
        y0 = min(max(fy - ch / 2, 0.0), h - ch)
        M = np.array([[z, 0, -x0 * z], [0, z, -y0 * z]], np.float32)
        return cv2.warpAffine(main, M, (w, h), flags=cv2.INTER_CUBIC)


def render_match_section(ctx: Ctx, sec: dict, idx: int, total: int, every=None):
    main_h = ctx.main_h
    if sec.get("raw"):                      # untouched broadcast frame, no band
        for k, t, c, img in ctx.frames(sec["t0"], sec["t1"], every):
            yield k, (img if img.shape[:2] == (H, W) else cv2.resize(img, (W, H)))
        return
    punch = Punch(sec["punch"]) if sec.get("punch") else None
    art = TitleArt(sec, idx, total)
    layers, mlayers = sec.get("layers", set()), sec.get("map_layers", set())
    trails = Trails() if "trails" in mlayers else None
    cards = ReadCards(ctx, sec) if "reads" in layers else None
    c_trail = int(math.floor(dr.source_position(TRAIL_FROM, ctx.ts, ctx.fns)))
    c_sec0 = float(dr.source_position(sec["t0"], ctx.ts, ctx.fns))
    for k, t, c, img in ctx.frames(sec["t0"], sec["t1"], every):
        tl = k / FPS
        line, rows = ctx.line_at(c)
        layer = ctx.xray.at(c)
        frame = np.zeros((H, W, 3), np.uint8)
        main = img[:main_h].copy()
        if sec["key"] != "all":
            main = (main.astype(np.float32) * 0.88).astype(np.uint8)
        is_all = sec["key"] == "all"
        if "fuel3d" in layers:
            draw_fuel3d(ctx, main, c, line, tl, rings=not is_all)
        if "wire" in layers:
            draw_wire(ctx, main, tl if sec["key"] == "calib" else 9.9)
        if "tags" in layers:
            draw_tags(ctx, main, layer)
        if "yolo" in layers:
            draw_yolo(ctx, main, layer, chips=not is_all)
        if "masks" in layers:
            draw_masks(ctx, main, layer, line, rows, with_labels="labels" in layers)
        if "labels_slim" in layers:
            draw_slim_labels(ctx, main, line, rows, brackets=True)
        reads = best = None
        if cards is not None:
            reads = bumper_reads(ctx, c, line, rows)
            best = best_reads(reads)
            cards.update(ctx, img, c, best)
            draw_bumper_boxes(ctx, main, reads, best)
        bstat = None
        if "balls60" in layers:
            bstat = draw_balls60(ctx, main, c, line, rows, c_from=c_sec0, chips=not is_all)
        if "score" in layers:
            draw_score_credits(ctx, main, c / ctx.vid_fps, c_sec0 / ctx.vid_fps)
        if punch is not None:
            main = punch.apply(ctx, main, tl, line, rows)
        frame[:main_h] = main
        draw_band(frame, main_h, sec["accent"])
        if trails is not None:
            trails = Trails.upto(ctx, c_trail, c, line, rows)
        # stats per section
        layer = layer or {}
        n_tracked = sum(1 for e in line.get("main") or []
                        if hud_labels.entry_text(e, rows, ctx.rp.corr_by_label)[0] == "robot")
        n_map = len(line.get("radar") or [])
        named = sum(1 for r in line.get("radar") or [] if ctx.team_of(r.get("slot"), rows))
        key = sec["key"]
        if key == "all":
            bc = ball_counts(ctx, c_sec0, c)
            stats = [(n_map, "robots on map"), (ctx.fuel_count(c), "fuel on floor"),
                     (bc["hub"] + bc["passes"], "balls tracked")]
        elif key == "calib":
            stats = [(len(layer.get("tags") or []), "tags read"),
                     (len(layer.get("tags_located") or []), "tags located")]
        elif key == "detect":
            confs = [d["conf"] for d in layer.get("robots") or []]
            stats = [(len(layer.get("robots") or []), "robots"), (len(layer.get("bumpers") or []), "bumpers"),
                     (f"{(sum(confs) / len(confs)) if confs else 0:.2f}", "mean confidence")]
        elif key == "identity":
            stats = [(len(reads or []), "bumpers"), (len(best or {}), "numbers read"),
                     (cards.reads_seen if every is None else len(best or {}), "reads this clip")]
        elif key == "tracking":
            dist = 0.0
            if trails:
                for segs in trails.segs.values():
                    for _, pts in segs:
                        dist += sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(pts, pts[1:]))
            stats = [(len(layer.get("masks") or []), "SAM masks"), (n_map, "on map"),
                     (f"{dist:.0f} m", "driven")]
        elif key == "fuel":
            _, rec = ctx.fuel_at(c)
            dense = sum(1 for cl in rec.get("clusters") or [] if cl.get("tier") == "dense")
            stats = [(ctx.fuel_count(c), "fuel on floor"), (dense, "dense piles")]
        elif key == "shots":
            bc = ball_counts(ctx, c_sec0, c)
            stats = [(bc["hub"], "into the hub"), (bc["passes"], "passes"),
                     (f"{bc['points']:.0f}", "points, on the scoreboard" if SCORE_ROIS else "points credited")]
        else:
            stats = []
        mode = sec.get("map")
        stats_x1 = W - 56
        if mode == "band":
            mimg = render_map(ctx, ctx.radar_band, c, line, rows, mlayers, trails)
            mw = 650
            mh = int(round(mimg.shape[0] * mw / mimg.shape[1]))
            place_map(frame, mimg, W - 40 - mw, main_h + (H - main_h - mh) // 2 + 2, mw)
            stats_x1 = W - 40 - mw - 30
        elif mode == "big":
            mimg = render_map(ctx, ctx.radar_big, c, line, rows, mlayers, trails)
            # SAM 3 masks on the full video first, then the map grows over it
            g = ease_io(max(0.0, tl - sec.get("grow_at", 0.0)) / 0.25)
            # small (band slot) -> big (over the video, right side)
            w0, x0b, y0b = 650.0, W - 40 - 650, main_h + 20
            w1 = 1100.0
            h1 = mimg.shape[0] * w1 / mimg.shape[1]
            x1b, y1b = W - 40 - w1, main_h - h1 - 14
            wcur = w0 + (w1 - w0) * g
            if g > 0:
                frame[:main_h] = (frame[:main_h].astype(np.float32) * (1 - 0.35 * g)).astype(np.uint8)
            place_map(frame, mimg, x0b + (x1b - x0b) * g, y0b + (y1b - y0b) * g, wcur)
            stats_x1 = W - 40 - 650 - 30
        if cards is not None:
            cards.draw(ctx, frame, c, main_h, tl)
            stats_x1 = CARD_X0 - 30
        draw_stats(frame, stats, main_h, 56, stats_x1, 1.0)
        if not sec.get("untitled"):
            draw_title(frame, art, tl, main_h)
        yield k, frame


def _cover(img: np.ndarray, w: int, h: int) -> np.ndarray:
    s = max(w / img.shape[1], h / img.shape[0])
    r = cv2.resize(img, (int(math.ceil(img.shape[1] * s)), int(math.ceil(img.shape[0] * s))),
                   interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
    y0 = (r.shape[0] - h) // 2
    x0 = (r.shape[1] - w) // 2
    return r[y0:y0 + h, x0:x0 + w]


def _contain(img: np.ndarray, w: int, h: int) -> np.ndarray:
    s = min(w / img.shape[1], h / img.shape[0])
    return cv2.resize(img, (max(1, int(img.shape[1] * s)), max(1, int(img.shape[0] * s))),
                      interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)


def render_scout_section(ctx: Ctx, sec: dict, idx: int, total: int, every=None):
    """Scouting captures: shots listed in SCOUT_DIR/sizzle_plan.json under the
    section key ({"stills": [...], "video": "..."}), each shown with a slow push-in."""
    plan = json.loads((SCOUT_DIR / "sizzle_plan.json").read_text())[sec.get("plan", sec["key"])]
    art = TitleArt(sec, idx, total)
    n = int(round(sec["seconds"] * FPS))
    band_y = ctx.main_h
    items = plan["items"]
    durs = [it.get("seconds", sec["seconds"] / len(items)) for it in items]
    bounds = np.cumsum([0] + durs)
    vid = None
    imgs = {}
    for k in range(n):
        if every is not None and k not in set(every):
            continue
        tl = k / FPS
        j = int(min(len(items) - 1, bisect.bisect_right(bounds, tl) - 1))
        it = items[j]
        lt = tl - bounds[j]
        frac = lt / max(1e-6, durs[j])
        if it.get("video"):
            if vid is None or vid[0] != it["video"]:
                cap = cv2.VideoCapture(str(SCOUT_DIR / it["video"]))
                vid = (it["video"], cap, cap.get(cv2.CAP_PROP_FPS) or 30.0, None)
            name, cap, vfps, last = vid
            want = int((it.get("start", 0.0) + lt * it.get("speed", 1.0)) * vfps)
            pos = int(cap.get(cv2.CAP_PROP_POS_FRAMES))
            if want < pos - 1:
                cap.set(cv2.CAP_PROP_POS_FRAMES, want)
            while int(cap.get(cv2.CAP_PROP_POS_FRAMES)) <= want:
                ok, im = cap.read()
                if not ok:
                    break
                last = im
            vid = (name, cap, vfps, last)
            src = last
        else:
            if j not in imgs:
                im = cv2.imread(str(SCOUT_DIR / it["still"]))
                if it.get("highlight"):
                    x0h, y0h, x1h, y1h = it["highlight"]
                    ov = im.copy()
                    cv2.rectangle(ov, (x0h, y0h), (x1h, y1h), sec["accent"], -1)
                    cv2.addWeighted(ov, 0.18, im, 0.82, 0, im)
                    cv2.rectangle(im, (x0h, y0h), (x1h, y1h), sec["accent"], 6, cv2.LINE_AA)
                if it.get("crop"):
                    x0c, y0c, x1c, y1c = it["crop"]
                    im = im[y0c:y1c, x0c:x1c]
                imgs[j] = im
            src = imgs[j]
        frame = np.zeros((H, W, 3), np.uint8)
        frame[:] = (18, 15, 14)
        # Ken Burns without cropping: grow from (1 - zoom) of the fitted size to full
        z = it.get("zoom", 0.06)
        sc = (1.0 - z) + z * ease_io(frac)
        area_h = band_y - 30
        crop = _contain(src, int((W - 80) * sc), int(area_h * sc))
        ch, cw = crop.shape[:2]
        ox, oy = (W - cw) // 2, 12 + (area_h - ch) // 2
        # fade between items
        op = 1.0
        region = frame[oy:oy + ch, ox:ox + cw]
        region[:] = (region.astype(np.float32) * (1 - op) + crop.astype(np.float32) * op).astype(np.uint8)
        draw_band(frame, band_y, sec["accent"])
        cap_txt = it.get("caption")
        if cap_txt:
            cimg = text_rgba(cap_txt, F_SEMI, 26, fill=(200, 200, 205))
            blend_rgba(frame, cimg, W - 56 - cimg.width, band_y + 100)
        draw_title(frame, art, tl, band_y)
        yield k, frame


# ---------------------------------------------------------------- main

def section_frames(ctx, sec, idx, total, every=None):
    if sec.get("kind") == "scout":
        return render_scout_section(ctx, sec, idx, total, every)
    return render_match_section(ctx, sec, idx, total, every)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stills", action="store_true", help="write review PNGs, no video")
    ap.add_argument("--still-times", default="0.3,1.0,1.6,3.0,6.0")
    ap.add_argument("--only", default="")
    ap.add_argument("--preview", action="store_true")
    ap.add_argument("--out", default=None)
    ap.add_argument("--variant", choices=("short", "long", "five"), default="short")
    args = ap.parse_args(argv)
    global SECTIONS, REEL_T0, TRAIL_FROM, XRAY_CACHE
    stills_dir = "stills"
    if args.variant in ("long", "five"):
        V = LONG if args.variant == "long" else FIVE
        SECTIONS, REEL_T0, TRAIL_FROM = V["sections"], V["reel_t0"], V["trail_from"]
        XRAY_CACHE, stills_dir = V["xray"], V["stills"]
        args.out = args.out or str(V["out"])
    args.out = args.out or str(OUT_DIR / "sizzle_qm8.mp4")
    ctx = Ctx()
    only = {s for s in args.only.split(",") if s}
    secs = [s for s in SECTIONS if not only or s["key"] in only]
    total = len(SECTIONS)
    t_start = time.time()
    if args.stills:
        sd = OUT_DIR / stills_dir
        sd.mkdir(exist_ok=True)
        times = [float(x) for x in args.still_times.split(",")]
        for sec in secs:
            idx = SECTIONS.index(sec) + 1
            every = [int(round(x * FPS)) for x in times]
            for k, frame in section_frames(ctx, sec, idx, total, every):
                p = sd / f"{idx:02d}_{sec['key']}_{k / FPS:05.2f}.jpg"
                cv2.imwrite(str(p), frame, [cv2.IMWRITE_JPEG_QUALITY, 90])
                print(p, flush=True)
        return 0
    out = Path(args.out)
    tmp = out.with_suffix(".video.mp4")
    enc = dr.Encoder(tmp, FPS, (W, H) if not args.preview else (960, 540), args.preview)
    tail: list = []
    n_frames = 0
    try:
        for sec in secs:
            idx = SECTIONS.index(sec) + 1
            buf_head = []
            for k, frame in section_frames(ctx, sec, idx, total):
                if tail and k < XFADE:
                    a = (k + 1) / (XFADE + 1)
                    prev = tail.pop(0)
                    frame = cv2.addWeighted(prev, 1 - a, frame, a, 0)
                    enc.write(frame)
                    n_frames += 1
                    continue
                if tail:  # flush any leftover
                    for p in tail:
                        enc.write(p)
                        n_frames += 1
                    tail = []
                buf_head.append(frame)
                if len(buf_head) > XFADE:
                    enc.write(buf_head.pop(0))
                    n_frames += 1
            tail = buf_head  # last XFADE frames crossfade into the next section
            print(f"[sizzle] {sec['key']} done ({n_frames} frames, {time.time() - t_start:.0f} s)", flush=True)
        for p in tail:
            enc.write(p)
            n_frames += 1
    except BaseException:
        enc.kill()
        raise
    if enc.close() != 0:
        raise SystemExit("ffmpeg failed")
    # silent AAC track for player compatibility (like demo_reel)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(tmp), "-f", "lavfi", "-i",
                    "anullsrc=r=48000:cl=stereo", "-c:v", "copy", "-c:a", "aac", "-shortest",
                    "-movflags", "+faststart", str(out)], check=True)
    tmp.unlink()
    print(f"[sizzle] wrote {out} ({n_frames / FPS:.1f} s) in {time.time() - t_start:.0f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
