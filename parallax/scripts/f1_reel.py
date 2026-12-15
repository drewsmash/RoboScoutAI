"""F1 reel: the sizzle half of the Parallax demo video, cut to the bars of F1.

    PYTHONPATH=. .venv/bin/python scripts/f1_reel.py --preview            # 960x540, 30 fps
    PYTHONPATH=. .venv/bin/python scripts/f1_reel.py --stills             # review JPGs
    PYTHONPATH=. .venv/bin/python scripts/f1_reel.py --only logo,shots

Timeline comes from data/demo_reel/f1_reel/beat_grid.json (bar k starts at
drop_downbeat_s + k * bar_s; plan in PLAN.md beside it). Every cut is a bar
number snapped to the nearest output frame. The match footage is one continuous
real-time stretch of 2026cur qm8, placed so that 6497's first ball leaves on
the drop downbeat. Section drawing is scripts/sizzle_reel.py's.
"""
from __future__ import annotations

import argparse
import bisect
import json
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

REPO = Path(__file__).resolve().parent.parent
for p in (REPO, REPO / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import demo_reel as dr  # noqa: E402
import sizzle_reel as sr  # noqa: E402

F1_DIR = REPO / "data" / "demo_reel" / "f1_reel"
GRID = F1_DIR / "beat_grid.json"
ANCHOR_TEAM = "6497"
ANCHOR_VIDEO_T = 99.05          # 6497's first ball of the volley (video seconds) -> the drop
# --config reel.json overrides the match: {"replay", "anchor_team", "anchor_video_t",
#   "xray", "fuel_doc", "reads", "work_dir"} (paths relative to the repo), and "score_rois"
#   {"blue": [x, y, w, h], "red": ...}: the job's scoreboard OCR regions (its log's "OCR regions" line)

# bar -> section (keys are sizzle_reel's, so its per-section counters apply)
TIMELINE = [
    (-11, -10, {"key": "raw", "raw": True, "title": "", "sub": "", "accent": (255, 255, 255)}),
    (-10, -8, {"key": "calib", "title": "Calibration: Wireframe",
               "sub": "AprilTags pin the camera to the field", "accent": sr.WIRE,
               "layers": {"wire", "tags"}, "map": None}),
    (-8, -6, {"key": "detect", "title": "Detection: YOLO",
              "sub": "Every robot and bumper, every frame", "accent": (255, 255, 255),
              "layers": {"yolo"}, "map": None}),
    (-6, -4, {"key": "tracking", "title": "Tracking: SAM",
              "sub": "SAM 3 masks follow each robot onto the map", "accent": (120, 255, 120),
              "layers": {"masks"}, "map": "big", "grow_bar": 1,
              "map_layers": {"tracks", "trails"}}),
    (-4, -2, {"key": "identity", "title": "Identity: bumper OCR + Gemma 4",
              "sub": "Every bumper cropped, its number read", "accent": (255, 170, 90),
              "layers": {"reads"}, "map": None, "title_size": 44}),
    (-2, -1, {"key": "fuel", "title": "Fuel Tracking",
              "sub": "Fuel on the carpet, in 3D and 2D", "accent": sr.GOLD,
              "layers": {"fuel3d"}, "map": "band", "map_layers": {"fuel", "tracks"}}),
    (-1, 0, {"key": "all", "title": "", "sub": "", "accent": (255, 255, 255), "untitled": True,
             "layers": {"wire", "tags", "yolo", "masks", "labels", "fuel3d", "balls60"},
             "map": "band", "map_layers": {"fuel", "arcs", "tracks"}}),
    (0, 6, {"key": "shots", "title": "Shooting and Passing",
            "sub": "Balls in the air show who shot. The scoreboard counts the points.", "accent": sr.SHOT,
            "layers": {"balls60", "labels_slim", "score"}, "map": "band",
            "map_layers": {"arcs", "tracks"}}),
]


# ---------------------------------------------------------------- logo

BRAND_FONT = "/usr/share/fonts/opentype/fira/FiraSansCondensed-Heavy.otf"
L_BLUE = np.array((0xf6, 0x82, 0x3b), np.float32)      # BGR of #3b82f6
L_RED = np.array((0x44, 0x44, 0xef), np.float32)       # BGR of #ef4444
L_INK = np.array((0xf0, 0xea, 0xe8), np.float32)       # BGR of #e8eaf0


class Wordmark:
    """The stereo wordmark (scripts/make_brand.py geometry) as per-letter masks, so
    the blue/red split can be animated: split_i = cap * (dmax * far_i * m + u)."""

    def __init__(self, cap_px: float = 190.0, dmax: float = 0.08, tracking: float = 0.03):
        text = "PARALLAX"
        probe = ImageFont.truetype(BRAND_FONT, 1000)
        box = probe.getbbox("H")
        size = int(round(1000 * cap_px / (box[3] - box[1])))
        f = ImageFont.truetype(BRAND_FONT, size)
        self.cap, self.dmax = cap_px, dmax
        self.glyphs = []
        pad = 8
        for i, ch in enumerate(text):
            x = f.getlength(text[:i]) + tracking * cap_px * i       # kerned pen position
            l, t, r, b = f.getbbox(ch)
            im = Image.new("L", (r - l + 2 * pad, b - t + 2 * pad), 0)
            ImageDraw.Draw(im).text((pad - l, pad - t), ch, font=f, fill=255)
            self.glyphs.append((np.asarray(im, np.float32) / 255.0, x + l - pad, t - pad,
                                (len(text) - 1 - i) / (len(text) - 1)))
        self.width = f.getlength(text) + tracking * cap_px * (len(text) - 1)
        self.top = min(g[2] for g in self.glyphs)
        self.height = max(g[2] + g[0].shape[0] for g in self.glyphs) - self.top

    def frame(self, m: float, u: float, scale: float, opacity: float) -> np.ndarray:
        W, H = sr.W, sr.H
        blue = np.zeros((H, W), np.float32)
        red = np.zeros((H, W), np.float32)
        ox = (W - self.width * scale) / 2.0
        oy = (H - self.height * scale) / 2.0 - self.top * scale
        for mask, gx, gy, far in self.glyphs:
            d = self.cap * (self.dmax * far * m + u) * scale
            for layer, sgn in ((blue, -1.0), (red, 1.0)):
                M = np.array([[scale, 0, ox + gx * scale + sgn * d / 2.0],
                              [0, scale, oy + gy * scale]], np.float32)
                g = cv2.warpAffine(mask, M, (W, H), flags=cv2.INTER_LINEAR)
                np.maximum(layer, g, out=layer)
        both = blue * red
        out = ((blue - both)[..., None] * L_BLUE + (red - both)[..., None] * L_RED
               + both[..., None] * L_INK)
        return np.clip(out * opacity, 0, 255).astype(np.uint8)


BYLINE_TOP = "by Team Paradox 2102"
BYLINE_SUB = "featuring 3128"
BYLINE = f"{BYLINE_TOP} {BYLINE_SUB}"
BYLINE_Y = 138                                                    # below the frame centre (the cap height is 190)
BYLINE_SIZE = 42                                                  # the second line; the first is 20 % larger


def byline_rgba(size: int = BYLINE_SIZE, fill=(215, 220, 230)) -> Image.Image:
    """The two-line byline, centred: the team line 20 % larger, the featuring line under it."""
    top = sr.text_rgba(BYLINE_TOP, sr.F_SEMI, int(round(size * 1.2)), fill=fill, shadow=4)
    sub = sr.text_rgba(BYLINE_SUB, sr.F_SEMI, size, fill=fill, shadow=4)
    step = int(round(size * 1.48))                                # line pitch (the pads of the two images overlap)
    im = Image.new("RGBA", (max(top.width, sub.width), step + sub.height), (0, 0, 0, 0))
    im.alpha_composite(top, ((im.width - top.width) // 2, 0))
    im.alpha_composite(sub, ((im.width - sub.width) // 2, step))
    return im


def render_logo(n: int, fps: int, every=None):
    """Black; the two copies fade up far apart and converge into the wordmark, then the byline comes up under it."""
    wm = Wordmark()
    by = byline_rgba()
    dur = n / fps
    want = set(every) if every is not None else None
    for k in range(n):
        if want is not None and k not in want:
            continue
        t = k / fps
        g = 1.0 - (1.0 - min(1.0, t / (dur * 0.78))) ** 3          # ease-out, settled at 78 %
        m = 9.0 + (1.0 - 9.0) * g                                  # letter-depth split 9x -> 1x
        u = 0.55 * (1.0 - g)                                       # whole-word split -> 0
        op = sr.ease(t / 1.6)
        f = wm.frame(m, u, 0.92 + 0.08 * g, op)
        sr.blend_rgba(f, by, (sr.W - by.width) // 2, sr.H // 2 + BYLINE_Y, sr.ease((t - dur * 0.6) / 0.9))
        yield k, f


# ---------------------------------------------------------------- timeline

def build(fps: int) -> tuple:
    """Every section with its output frame range; match sections get replay times later."""
    import f1_chapters as ch
    grid = json.loads(GRID.read_text())
    t_drop, bar = float(grid["drop_downbeat_s"]), float(grid["bar_s"])
    frame_of = lambda k: int(round((t_drop + k * bar) * fps))      # noqa: E731
    secs = [{"key": "logo", "kind": "logo", "f0": 0, "f1": frame_of(TIMELINE[0][0])}]
    for b0, b1, spec in TIMELINE:
        s = dict(spec, kind="match", bar0=b0, bar1=b1, f0=frame_of(b0), f1=frame_of(b1))
        if "punch" in s:
            pz = dict(s["punch"])
            pz["at"] = pz.pop("bar") * bar
            pz["ramp"] = pz.pop("bars") * bar if "bars" in pz else 0.14
            s["punch"] = pz
        if "grow_bar" in s:
            s["grow_at"] = s.pop("grow_bar") * bar
        secs.append(s)
    for b0, b1, key, cls in ch.CHAPTERS:
        secs.append({"key": key, "kind": "chapter", "cls": cls, "bar0": b0, "bar1": b1,
                     "f0": frame_of(b0), "f1": frame_of(b1)})
    return secs, bar, frame_of


def match_ctx(secs: list, cfg: dict, fps: int, frame_of) -> "sr.Ctx":
    """Load the match and give every match section its replay window: the anchor
    ball leaves on the drop downbeat, everything else follows frame for frame."""
    sr.XRAY_CACHE = REPO / cfg["xray"] if cfg else sr.LONG["xray"]
    ctx = sr.Ctx()
    c_anchor = ANCHOR_VIDEO_T * ctx.vid_fps
    i = max(1, min(bisect.bisect_left(ctx.fns, c_anchor), len(ctx.fns) - 1))
    a = (c_anchor - ctx.fns[i - 1]) / max(1, ctx.fns[i] - ctx.fns[i - 1])
    rt_drop = ctx.ts[i - 1] + a * (ctx.ts[i] - ctx.ts[i - 1])
    for s in secs:
        if s["kind"] == "match":
            s["t0"] = rt_drop + (s["f0"] - frame_of(0)) / fps
            s["t1"] = rt_drop + (s["f1"] - frame_of(0)) / fps
    sr.TRAIL_FROM = next(s["t0"] for s in secs if s["kind"] == "match")
    near = [b for b in ctx.balls if abs(b["c0"] / ctx.vid_fps - ANCHOR_VIDEO_T) < 0.02]
    print(f"[f1] drop = frame {frame_of(0)} = replay t {rt_drop:.3f}; "
          f"anchor ball: {[(b.get('robot'), round(b['c0'] / ctx.vid_fps, 3)) for b in near]}", flush=True)
    if near:                    # the riser pushes in on the spot the first ball leaves from
        x0, y0 = (float(v) for v in near[0]["P"][0][:2])
        for s in secs:
            if s.get("punch", {}).get("focus") == ("team", ANCHOR_TEAM):
                s["punch"]["focus"] = ("xy", x0, y0)
    return ctx


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stills", action="store_true", help="write review JPGs, no video")
    ap.add_argument("--still-times", default="0.2,2.4", help="seconds into each section")
    ap.add_argument("--only", default="", help="section keys, e.g. logo,shots or ch3,ch4")
    ap.add_argument("--preview", action="store_true", help="960x540 at 30 fps")
    ap.add_argument("--master", action="store_true",
                    help="upload master: CRF 12 slow, closed half-second GOP, 384k 48 kHz audio")
    ap.add_argument("--fps", type=int, default=None)
    ap.add_argument("--audio", default=str(F1_DIR / "F1_full.wav"))
    ap.add_argument("--out", default=None)
    ap.add_argument("--config", default=str(F1_DIR / "reel.json"),
                    help="match config (missing file = the qm8 defaults)")
    args = ap.parse_args(argv)
    global ANCHOR_TEAM, ANCHOR_VIDEO_T
    cfg = json.loads(Path(args.config).read_text()) if Path(args.config).is_file() else {}
    if cfg:
        ANCHOR_TEAM, ANCHOR_VIDEO_T = str(cfg["anchor_team"]), float(cfg["anchor_video_t"])
        sr.REPLAY = cfg["replay"]
        sr.FUEL_DOC, sr.READS = REPO / cfg["fuel_doc"], REPO / cfg["reads"]
        sr.OUT_DIR = REPO / cfg["work_dir"]          # floor-map cache lives per match
        sr.SCORE_ROIS = {k: tuple(int(v) for v in r) for k, r in (cfg.get("score_rois") or {}).items()}
        for s in TIMELINE:
            if s[2].get("punch", {}).get("focus", (None,))[0] == "team":
                s[2]["punch"]["focus"] = ("team", ANCHOR_TEAM)
        print(f"[f1] config {args.config}: replay {sr.REPLAY[:8]}, anchor {ANCHOR_TEAM} @ {ANCHOR_VIDEO_T}", flush=True)
    grid = json.loads(GRID.read_text())
    fps = args.fps or (30 if args.preview else int(grid.get("video_fps", 60)))
    sr.FPS = fps
    secs, bar, frame_of = build(fps)
    only = [s for s in args.only.split(",") if s]
    run = sorted((s for s in secs if not only or s["key"] in only), key=lambda s: s["f0"])   # in playing order
    if not run:
        raise SystemExit(f"no such section; keys: {[s['key'] for s in secs]}")
    is_clip = lambda s: bool(((cfg.get("chapters") or {}).get(s["key"]) or {}).get("clip"))   # noqa: E731
    needs = lambda s: s["kind"] == "match" or (getattr(s.get("cls"), "needs_ctx", False)      # noqa: E731
                                               and not is_clip(s))
    ctx = match_ctx(secs, cfg, fps, frame_of) if any(needs(s) for s in run) else None
    titled = [s for s in secs if s.get("title")]
    for s in run:
        print(f"[f1] frames {s['f0']:>5}..{s['f1']:>5}  {s['f0'] / fps:7.2f} s  {s['key']}", flush=True)

    def frames_of(s, every=None):
        if s["kind"] == "logo":
            return render_logo(s["f1"] - s["f0"], fps, every)
        if s["kind"] == "chapter":
            cls = s["cls"]          # match-dependent chapters get the loaded match + their reel.json options
            opts = (cfg.get("chapters") or {}).get(s["key"], {})
            if opts.get("clip"):    # a finished clip stands in for the chapter
                import f1_chapters as ch
                return ch.PreRendered(opts).frames(s["f1"] - s["f0"], fps, bar, every)
            obj = cls(ctx, opts) if getattr(cls, "needs_ctx", False) else cls()
            return obj.frames(s["f1"] - s["f0"], fps, bar, every)
        idx = titled.index(s) + 1 if s in titled else 0
        return sr.render_match_section(ctx, s, idx, len(titled), every)

    out_dir = F1_DIR / "preview"
    out_dir.mkdir(exist_ok=True)
    t_start = time.time()
    if args.stills:
        sd = out_dir / "stills"
        sd.mkdir(exist_ok=True)
        for s in run:
            n = s["f1"] - s["f0"]
            times = ([1.0, 4.0, 7.0, 9.5] if s["kind"] == "logo"
                     else [float(x) for x in args.still_times.split(",")])
            every = sorted({min(n - 1, int(round(x * fps))) for x in times})
            for k, frame in frames_of(s, every):
                p = sd / f"{secs.index(s):02d}_{s['key']}_{k / fps:05.2f}.jpg"
                cv2.imwrite(str(p), frame, [cv2.IMWRITE_JPEG_QUALITY, 88])
                print(p, flush=True)
        return 0
    stem = "f1_sizzle" if not only else "f1_" + "_".join(s["key"] for s in run)
    out = Path(args.out) if args.out else out_dir / f"{stem}{'_preview' if args.preview else ''}.mp4"
    tmp = out.with_suffix(".video.mp4")
    enc = dr.Encoder(tmp, fps, (960, 540) if args.preview else (sr.W, sr.H), args.preview, args.master)
    n_frames = 0
    try:
        for s in run:
            got = 0
            for _, frame in frames_of(s):
                enc.write(frame)
                got += 1
            if got != s["f1"] - s["f0"]:
                raise SystemExit(f"{s['key']}: {got} frames, expected {s['f1'] - s['f0']}")
            n_frames += got
            print(f"[f1] {s['key']} done ({n_frames} frames, {time.time() - t_start:.0f} s)", flush=True)
    except BaseException:
        enc.kill()
        raise
    if enc.close() != 0:
        raise SystemExit("ffmpeg failed")
    dur = n_frames / fps
    contiguous = all(a["f1"] == b["f0"] for a, b in zip(run, run[1:]))
    cmd = ["ffmpeg", "-v", "error", "-y", "-i", str(tmp)]
    if contiguous and Path(args.audio).exists():     # the music from where this stretch starts
        cmd += ["-ss", f"{run[0]['f0'] / fps:.4f}", "-t", f"{dur:.3f}", "-i", args.audio,
                "-af", f"afade=t=in:d=0.02,afade=t=out:st={max(0.0, dur - 0.4):.3f}:d=0.4"]
    else:
        cmd += ["-f", "lavfi", "-i", "anullsrc=r=48000:cl=stereo", "-shortest"]
    audio = ["-b:a", "384k", "-ar", "48000"] if args.master else ["-b:a", "192k"]
    cmd += ["-c:v", "copy", "-c:a", "aac", *audio, "-movflags", "+faststart", str(out)]
    subprocess.run(cmd, check=True)
    tmp.unlink()
    print(f"[f1] wrote {out} ({dur:.2f} s, {n_frames} frames) in {time.time() - t_start:.0f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
