"""Turn reel_shots.py's two frame ranges into preview clips (pipeline venv, after Blender):

    .venv/bin/python scripts/blender/reel_clips_post.py orbit data/demo_reel/f1_reel/blender_tests/orbit
    .venv/bin/python scripts/blender/reel_clips_post.py wipe  data/demo_reel/f1_reel/blender_tests/passes_seq

    orbit   orbit_#####.png + orbit.json -> the orbiting view with the rig's event name and its height / distance
            back riding along (the numbers roll while it snaps), and the poses it left named
    wipe    the main camera's full frame, with two slanted lines sweeping between three layers of the same frame:
            the render (render_match.py's frames), the per-object ID pass (robots and FUEL, over a dim grey
            copy of the render) and the exact depth pass

Both get the reel's lower-left type and the music from --bar (bar k of beat_grid.json), so a snap can be judged
against the bar line. Frames come from team 3128's sim scene: never commit the clips, and get their OK before
anything built from them is published.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent))
import reel_shots_post as rp  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
F1 = REPO / "data" / "demo_reel" / "f1_reel"
W, H = rp.W, rp.H
SIM_CREDIT = "3128 Aluminum Narwhals' Manta Simulation"        # Nick's wording for the sim attribution


def credit(pil: Image.Image) -> None:
    """The sim attribution, lower right on the sub-title's line."""
    d = ImageDraw.Draw(pil)
    f = rp.font("FiraSans-SemiBold.otf", 26)
    w = d.textlength(SIM_CREDIT, font=f)
    d.text((W - 56 - w, H - 60), SIM_CREDIT, font=f, fill=(200, 205, 215))


NAMES = {"2026cur": "CURIE, HOUSTON", "2026utwv": "UTAH REGIONAL", "2026hiho": "HAWAII REGIONAL"}


def ease(u: float) -> float:
    u = min(1.0, max(0.0, u))
    return u * u * u * (u * (6 * u - 15) + 10)


def encoder(out: Path, size, fps: float, bar: float | None, n: int):
    grid = json.loads((F1 / "beat_grid.json").read_text())
    cmd = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{size[0]}x{size[1]}",
           "-r", f"{fps}", "-i", "-"]
    audio = F1 / grid["track"]
    if bar is not None and audio.exists():
        cmd += ["-ss", f"{grid['drop_downbeat_s'] + bar * grid['bar_s']:.4f}", "-t", f"{n / fps:.3f}", "-i", str(audio),
                "-c:a", "aac", "-b:a", "192k"]
    cmd += ["-c:v", "libx264", "-crf", "17", "-preset", "medium", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out)]
    return subprocess.Popen(cmd, stdin=subprocess.PIPE)


def label(d: ImageDraw.ImageDraw, centre, lines, pad=(12, 8), gap=4):
    """Stacked chips centred on `centre`: lines = [(text, size, fill, ink)]. Kept inside the frame."""
    boxes = []
    for text, size, fill, ink in lines:
        f = rp.font("FiraSans-ExtraBold.otf", size)
        l, t, r, b = d.textbbox((0, 0), text, font=f)
        boxes.append((text, f, fill, ink, r - l + 2 * pad[0], b - t + 2 * pad[1], l, t))
    wmax = max(b[4] for b in boxes)
    htot = sum(b[5] for b in boxes) + gap * (len(boxes) - 1)
    cx = min(W - wmax / 2 - 10, max(wmax / 2 + 10, centre[0]))
    y = min(H - 230 - htot, max(10, centre[1] - htot / 2))
    for text, f, fill, ink, w, h, l, t in boxes:
        x0 = cx - w / 2
        d.rounded_rectangle((x0, y, x0 + w, y + h), radius=h // 3, fill=fill)
        d.text((x0 + pad[0] - l, y + pad[1] - t), text, font=f, fill=ink)
        y += h + gap
    return wmax, htot


def orbit(d: Path, out: Path, size, bar) -> None:
    a = json.loads((d / "orbit.json").read_text())
    ev, cols = a["events"], a["colours"]
    rows = {r["i"]: r for r in a["frames"]}
    todo = [i for i in range(a["n"]) if i in rows and (d / f"orbit_{i:05d}.png").exists()]
    enc = encoder(out, size, 30.0, bar, len(todo))
    for i in todo:
        r = rows[i]
        im = cv2.imread(str(d / f"orbit_{i:05d}.png"))
        im = cv2.resize(im, (W, H), interpolation=cv2.INTER_CUBIC)
        pil = Image.fromarray(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
        rp.title(pil, "One field, a different camera at every event",
                 "The AprilTags on the field pin each venue's camera to the same field model")
        credit(pil)
        dr = ImageDraw.Draw(pil)
        for g in r["ghosts"]:
            c = tuple(int(90 * v) for v in cols[g["key"]])
            rp.chip(dr, (g["px"][0] + 24, g["px"][1] - 8), NAMES.get(g["key"], g["key"]), c, size=19, anchor="lb",
                    ink=(215, 215, 220))
        u = r["u"]
        e0, e1 = ev[r["from"]], ev[r["to"]]
        key = r["to"] if u >= 0.5 else r["from"]
        up = e0["height_m"] + (e1["height_m"] - e0["height_m"]) * u
        back = e0["back_m"] + (e1["back_m"] - e0["back_m"]) * u
        col = tuple(int(165 * v) for v in r["colour"])
        x, y = r["px"]
        lines = [(NAMES.get(key, key), 28, col, (255, 255, 255)),
                 (f"{up:.1f} m up   {back:.1f} m back", 24, (34, 34, 40), (235, 235, 240))]
        wmax, htot = label(ImageDraw.Draw(Image.new("RGB", (8, 8))), (0, 0), lines)       # measure
        k = ease((y - 150) / 110)                         # room above the rig? otherwise beside it
        beside, above = (x - 40 - wmax / 2, y), (x, y - 44 - htot / 2)
        label(dr, (beside[0] + (above[0] - beside[0]) * k, beside[1] + (above[1] - beside[1]) * k), lines)
        fr = cv2.cvtColor(np.asarray(pil), cv2.COLOR_RGB2BGR)
        if (W, H) != tuple(size):
            fr = cv2.resize(fr, tuple(size), interpolation=cv2.INTER_AREA)
        enc.stdin.write(fr.tobytes())
        if i in (30, 61, 100, 127, 190):
            cv2.imwrite(str(out.with_name(f"{out.stem}_{i:03d}.jpg")), fr, [cv2.IMWRITE_JPEG_QUALITY, 90])
    enc.stdin.close()
    enc.wait()
    print(f"wrote {out}")


# bars -> (line 1, line 2) as fractions of the frame width: left of line 2 is depth, between the lines the ID
# pass, right of line 1 the render. Depth chases the IDs across, then both come back to rest on thirds.
WIPE_KEYS = [(0.0, -0.22, -0.22), (0.25, -0.22, -0.22), (1.0, 0.62, -0.22), (2.0, 1.22, 0.60), (2.6, 0.67, 0.33),
             (3.0, 0.655, 0.345)]
SLANT = -0.22
DEPTH_SHOW = (5.0, 24.0)       # metres shown bright .. dark: the field, not the hall behind it


def wipe_at(b: float):
    for (b0, p0, q0), (b1, p1, q1) in zip(WIPE_KEYS, WIPE_KEYS[1:]):
        if b <= b1:
            u = ease((b - b0) / (b1 - b0))
            return p0 + (p1 - p0) * u, q0 + (q1 - q0) * u
    return WIPE_KEYS[-1][1:]


def wipe(d: Path, out: Path, size, bar, beauty: Path) -> None:
    meta = json.loads((d / "passes_seq.json").read_text()) if (d / "passes_seq.json").exists() else {}
    l, t, r, b = meta.get("overscan_ltrb") or [315, 175, 398, 109]
    frames = sorted(int(p.stem.split("_")[1]) for p in d.glob("depth_*.png"))
    frames = [f for f in frames if (d / f"ids_{f:05d}.png").exists()]
    grid = json.loads((F1 / "beat_grid.json").read_text())
    per_bar = grid["bar_s"] * 30.0
    n = len(frames)
    enc = encoder(out, size, 30.0, bar, n)
    y0 = 64
    xs = ys = None
    for i, f in enumerate(frames):
        pic = cv2.imread(str(beauty / f"main_{f:05d}.png"))
        ids = cv2.imread(str(d / f"ids_{f:05d}.png"))
        dep = cv2.imread(str(d / f"depth_{f:05d}.png"), cv2.IMREAD_UNCHANGED)
        if dep.ndim == 3:
            dep = dep[..., 0]
        hh, ww = pic.shape[:2]
        crop = (slice(t, hh - b), slice(l, ww - r))
        pic, ids = pic[crop], ids[crop]
        near, far = meta.get("depth_m") or [4.0, 32.0]             # the pass stores 1 at `near` .. 0 at `far`
        metres = near + (1.0 - dep[crop].astype(np.float32) / 65535.0) * (far - near)
        shade = np.clip((DEPTH_SHOW[1] - metres) / (DEPTH_SHOW[1] - DEPTH_SHOW[0]), 0, 1) ** 1.25
        dep = cv2.applyColorMap((shade * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
        # the ID pass is flat colour on black: sit it on a dim grey copy of the render so the field stays readable
        on = np.clip((ids.max(axis=2).astype(np.float32) - 24.0) / 60.0, 0, 1)[..., None]
        ghost = cv2.cvtColor(pic, cv2.COLOR_BGR2GRAY).astype(np.float32)[..., None] * np.float32([0.34, 0.30, 0.28])
        ids = ids.astype(np.float32) * on + ghost * (1 - on)
        fh, fw = pic.shape[:2]
        if xs is None:
            ys, xs = np.mgrid[0:fh, 0:fw].astype(np.float32)
            xs = xs - SLANT * (ys - fh / 2)                       # x of each pixel measured along the slanted lines
        p, q = (v * fw for v in wipe_at(i / per_bar))
        a1 = np.clip((p - xs) / 2.0 + 0.5, 0, 1)[..., None]
        a2 = np.clip((q - xs) / 2.0 + 0.5, 0, 1)[..., None]
        fr = pic.astype(np.float32) * (1 - a1) + ids.astype(np.float32) * a1
        fr = fr * (1 - a2) + dep.astype(np.float32) * a2
        for v in (p, q):                                          # the lines themselves, with a soft glow
            dist = np.abs(xs - v)[..., None]
            fr += 255.0 * np.clip(1.0 - dist / 3.0, 0, 1) + 70.0 * np.clip(1.0 - dist / 18.0, 0, 1) ** 2
        canvas = np.full((H, W, 3), (14, 12, 10), np.uint8)
        canvas[y0:y0 + fh, (W - fw) // 2:(W - fw) // 2 + fw] = np.clip(fr, 0, 255).astype(np.uint8)
        pil = Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))
        rp.title(pil, "Sim frames label themselves",
                 "Every rendered frame comes with exact masks and exact depth: nothing to annotate by hand")
        credit(pil)
        dr = ImageDraw.Draw(pil)
        top = SLANT * (-fh / 2)                                   # where a line crosses the top row, relative to its middle
        x_off = (W - fw) // 2
        edges = [min(fw, max(0.0, q + top)), min(fw, max(0.0, p + top))]
        for (x_a, x_b), text, need in (((0.0, edges[0]), "EXACT DEPTH", 250), ((edges[0], edges[1]), "EXACT ROBOT + FUEL MASKS", 420),
                                       ((edges[1], float(fw)), "THE RENDER", 250)):
            if x_b - x_a >= need:
                rp.chip(dr, (x_off + (x_a + x_b) / 2, y0 + 16), text, (34, 34, 40), size=26, anchor="ct")
        out_fr = cv2.cvtColor(np.asarray(pil), cv2.COLOR_RGB2BGR)
        if (W, H) != tuple(size):
            out_fr = cv2.resize(out_fr, tuple(size), interpolation=cv2.INTER_AREA)
        enc.stdin.write(out_fr.tobytes())
        if i in (40, 62, 100, 130, 190):
            cv2.imwrite(str(out.with_name(f"{out.stem}_{i:03d}.jpg")), out_fr, [cv2.IMWRITE_JPEG_QUALITY, 90])
    enc.stdin.close()
    enc.wait()
    print(f"wrote {out} ({n} frames)")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("shot", choices=("orbit", "wipe"))
    ap.add_argument("dir", type=Path)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--size", default="960x540")
    ap.add_argument("--bar", type=float, help="music from this bar of beat_grid.json (default: orbit 6, wipe 14)")
    ap.add_argument("--beauty", type=Path, default=REPO / "data/blender_sim/renders/full_v1/f1/main")
    args = ap.parse_args()
    size = tuple(int(v) for v in args.size.split("x"))
    out = args.out or F1 / "preview" / f"f1_blender_{args.shot}_preview.mp4"
    if args.shot == "orbit":
        orbit(args.dir, out, size, 6.0 if args.bar is None else args.bar)
    else:
        wipe(args.dir, out, size, 14.0 if args.bar is None else args.bar, args.beauty)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
