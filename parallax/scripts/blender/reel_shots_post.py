"""Label the reel_shots.py test stills (run in the pipeline venv, after Blender):

    .venv/bin/python scripts/blender/reel_shots_post.py data/demo_reel/f1_reel/blender_tests

Writes <dir>/labelled/{flyout,boxray,passes}.jpg at 1920x1080: the render plus the reel's own type, placed from the
pixel anchors reel_shots.py saved. The stills come from team 3128's sim scene: never commit them.
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

FONT = Path("/usr/share/fonts/opentype/fira")
W, H = 1920, 1080


def font(name: str, size: int):
    return ImageFont.truetype(str(FONT / name), size)


def chip(d: ImageDraw.ImageDraw, xy, text: str, fill, size: int = 26, anchor: str = "lb", ink=(255, 255, 255)):
    f = font("FiraSans-ExtraBold.otf", size)
    l, t, r, b = d.textbbox((0, 0), text, font=f)
    w, h = r - l + 22, b - t + 16
    x, y = xy
    x0 = x if anchor[0] == "l" else (x - w if anchor[0] == "r" else x - w // 2)
    y0 = y - h if anchor[1] == "b" else y
    x0, y0 = max(8, min(W - w - 8, int(x0))), max(8, min(H - h - 8, int(y0)))
    d.rounded_rectangle((x0, y0, x0 + w, y0 + h), radius=h // 3, fill=fill)
    d.text((x0 + 11 - l, y0 + 8 - t), text, font=f, fill=ink)


def title(im: Image.Image, head: str, sub: str) -> None:
    """The reel's lower-left chapter type on a short gradient."""
    a = np.asarray(im).astype(np.float32)
    g = np.linspace(1.0, 0.18, 210, dtype=np.float32)[:, None, None]
    a[H - 210:] *= g
    im.paste(Image.fromarray(a.astype(np.uint8)))
    d = ImageDraw.Draw(im)
    d.text((56, H - 128), head, font=font("FiraSans-ExtraBold.otf", 52), fill=(255, 255, 255))
    d.text((58, H - 60), sub, font=font("FiraSans-Regular.otf", 27), fill=(210, 210, 216))


def load(path: Path) -> Image.Image:
    im = Image.open(path).convert("RGB")
    return im if im.size == (W, H) else im.resize((W, H), Image.LANCZOS)


def flyout(d: Path, out: Path) -> None:
    a = json.loads((d / "flyout.json").read_text())
    im = load(d / "flyout.png")
    dr = ImageDraw.Draw(im)
    names = {"cam_main": ("MAIN CAMERA", (40, 150, 170)), "cam_blueCorner": ("CORNER CAMERA", (170, 60, 150)),
             "cam_redCorner": ("CORNER CAMERA", (170, 60, 150))}
    for k, c in a["cameras"].items():
        x, y = c["px"]
        chip(dr, (x - 20, y - 46), names[k][0], names[k][1], anchor="rb" if k != "cam_redCorner" else "lb")
    title(im, "Tags pin the cameras to the field",
          f"The main camera's real view, and the {len(a['tags'])} AprilTags it can see this frame")
    im.save(out / "flyout.jpg", quality=92)


def boxray(d: Path, out: Path) -> None:
    a = json.loads((d / "boxray.json").read_text())
    im = load(d / "boxray.png")
    dr = ImageDraw.Draw(im)
    p = a["px"]
    ft, ct = p["foot_top"], p["centre_top"]
    chip(dr, (ft[0] + 14, ft[1] - 14), "BOX BOTTOM LANDS HERE", (150, 140, 70), anchor="lb")
    chip(dr, (ct[0] - 14, ct[1] - 14), "ROBOT CENTRE", (40, 150, 70), anchor="rb")
    chip(dr, ((ft[0] + ct[0]) / 2, max(ft[1], ct[1]) + 14), f"{a['offset_m']:.2f} m", (200, 50, 40), size=30, anchor="ct")
    chip(dr, (W - 40, 70), "RAY FROM THE BROADCAST CAMERA", (60, 60, 66), size=24, anchor="rt")
    title(im, "Why the bottom of a box is not the robot",
          "The camera's ray through the box bottom reaches the carpet at the near bumper, short of the centre")
    im.save(out / "boxray.jpg", quality=92)


def passes(d: Path, out: Path) -> None:
    pic = cv2.imread(str(d / "passes_picture.png"))
    ids = cv2.imread(str(d / "passes_ids.png"), cv2.IMREAD_UNCHANGED)[..., :3]
    dep = cv2.imread(str(d / "passes_depth.png"), cv2.IMREAD_UNCHANGED)[..., 0]
    ids = (ids.astype(np.float32) / 65535 * 255).clip(0, 255).astype(np.uint8)
    dep = cv2.applyColorMap((dep.astype(np.float32) / 65535 * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
    # the same part of the frame three ways, side by side (the end of the field where three robots sit)
    x0, x1 = int(pic.shape[1] * 0.585), int(pic.shape[1] * 0.995)
    pw = W // 3
    h = int(round(pic.shape[0] * pw / (x1 - x0)))
    canvas = np.full((H, W, 3), (14, 12, 10), np.uint8)
    y0 = 150
    for i, layer in enumerate((pic, ids, dep)):
        canvas[y0:y0 + h, i * pw:(i + 1) * pw] = cv2.resize(layer[:, x0:x1], (pw, h), interpolation=cv2.INTER_AREA)
        if i:
            canvas[y0:y0 + h, i * pw - 2:i * pw + 2] = (255, 255, 255)
    im = Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))
    dr = ImageDraw.Draw(im)
    for i, text in enumerate(("THE RENDER", "WHICH PIXELS ARE WHICH ROBOT", "EXACT DEPTH")):
        chip(dr, (i * pw + pw // 2, y0 - 16), text, (60, 60, 66), size=26, anchor="cb")
    title(im, "Sim frames label themselves",
          "One rendered frame, with its robot masks and depth exact and free: nothing to annotate by hand")
    im.save(out / "passes.jpg", quality=92)


def main() -> int:
    d = Path(sys.argv[1])
    out = d / "labelled"
    out.mkdir(exist_ok=True)
    for fn in (flyout, boxray, passes):
        try:
            fn(d, out)
            print(f"wrote {out / (fn.__name__ + '.jpg')}")
        except FileNotFoundError as e:
            print(f"skipped {fn.__name__}: {e}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
