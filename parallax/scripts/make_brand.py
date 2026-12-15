#!/usr/bin/env python3
"""Generate the Parallax wordmark and favicon as plain SVG paths.

The look is a stereo pair: the word is drawn twice, a blue-alliance copy
shifted left and a red-alliance copy shifted right, and where the two copies
overlap the letter is solid.  The shift (disparity) is widest at the P and
falls to zero at the X, which is how a plane tilted away from the viewer looks
when two cameras see it.  ``--pivot`` puts the zero point mid-word instead, so
the colours swap sides past it (the plane passes through the screen).

Letters are converted to outlines, so the SVGs need no font installed.

Needs fonttools + uharfbuzz (+ cairosvg for --png):
    uv venv /tmp/brandenv && VIRTUAL_ENV=/tmp/brandenv uv pip install fonttools uharfbuzz cairosvg
    /tmp/brandenv/bin/python scripts/make_brand.py --png   # option 1 -> docs/brand/stereo/
    (option 2, the word folded at the LL, is scripts/make_brand_fold.py)
"""
from __future__ import annotations

import argparse
from pathlib import Path

from fontTools.pens.svgPathPen import SVGPathPen
from fontTools.pens.transformPen import TransformPen
from fontTools.ttLib import TTFont

FONT = "/usr/share/fonts/opentype/fira/FiraSansCondensed-Heavy.otf"
BLUE = "#3b82f6"       # --blue-alliance in web/static/style.css
RED = "#ef4444"        # --red-alliance
INK_ON_DARK = "#e8eaf0"   # --foreground
INK_ON_LIGHT = "#0a0e1a"  # --background
CAP = 100.0            # everything is laid out with cap height = 100 units


class Face:
    def __init__(self, path: str):
        self.path = path
        self.tt = TTFont(path)
        self.gs = self.tt.getGlyphSet()
        self.order = self.tt.getGlyphOrder()
        self.cmap = self.tt.getBestCmap()
        cap_units = self.tt["OS/2"].sCapHeight
        self.scale = CAP / cap_units

    def shape(self, text: str) -> list[tuple[str, float]]:
        """(glyph name, advance in CAP units) per glyph, with the font's kerning."""
        import uharfbuzz as hb
        blob = hb.Blob.from_file_path(self.path)
        font = hb.Font(hb.Face(blob))
        buf = hb.Buffer()
        buf.add_str(text)
        buf.guess_segment_properties()
        hb.shape(font, buf, {"kern": True, "liga": False})
        return [(self.order[i.codepoint], p.x_advance * self.scale)
                for i, p in zip(buf.glyph_infos, buf.glyph_positions)]

    def outline(self, glyph: str, dx: float, baseline: float) -> str:
        pen = SVGPathPen(self.gs, ntos=lambda v: f"{v:.2f}".rstrip("0").rstrip("."))
        s = self.scale
        self.gs[glyph].draw(TransformPen(pen, (s, 0, 0, -s, dx, baseline)))
        return pen.getCommands()

    def bounds(self, glyph: str) -> tuple[float, float]:
        from fontTools.pens.boundsPen import BoundsPen
        bp = BoundsPen(self.gs)
        self.gs[glyph].draw(bp)
        xmin, _, xmax, _ = bp.bounds
        return xmin * self.scale, xmax * self.scale


def stereo_layers(face: Face, text: str, disparity: list[float], tracking: float):
    """Blue and red path data for ``text``; disparity[i] is the total split of glyph i."""
    glyphs = face.shape(text)
    x = 0.0
    blue, red, solo, extents = [], [], [], []
    for (name, adv), d in zip(glyphs, disparity):
        if d == 0:
            # no split: ink only, so no red/blue antialiasing leaks at the edges
            solo.append(face.outline(name, x, CAP))
        else:
            blue.append(face.outline(name, x - d / 2, CAP))
            red.append(face.outline(name, x + d / 2, CAP))
        lo, hi = face.bounds(name)
        extents.append((x + lo - abs(d) / 2, x + hi + abs(d) / 2))
        x += adv + tracking
    left = min(e[0] for e in extents)
    right = max(e[1] for e in extents)
    return " ".join(blue), " ".join(red), " ".join(solo), left, right


def stereo_svg(blue: str, red: str, viewbox: str, ink_css: str, uid: str,
               label: str, background: str = "", solo: str = "") -> str:
    """Three fills: blue copy, red copy, and the overlap in ink on top."""
    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="{viewbox}" role="img" aria-label="{label}">
<title>{label}</title>
<style>{ink_css}</style>
<defs><clipPath id="{uid}"><path d="{red}"/></clipPath></defs>
{background}<path fill="{BLUE}" d="{blue}"/>
<path fill="{RED}" d="{red}"/>
<path class="ink" clip-path="url(#{uid})" d="{blue}"/>
{f'<path class="ink" d="{solo}"/>' if solo else ''}
</svg>
"""


def ink_css(mode: str) -> str:
    if mode == "dark":
        return f".ink{{fill:{INK_ON_DARK}}}"
    if mode == "light":
        return f".ink{{fill:{INK_ON_LIGHT}}}"
    # "auto": follows the page / browser theme (works in SVG favicons too)
    return (f".ink{{fill:{INK_ON_LIGHT}}}"
            f"@media (prefers-color-scheme: dark){{.ink{{fill:{INK_ON_DARK}}}}}")


def wordmark(face: Face, mode: str, dmax: float, tracking: float, pivot: bool,
             dmin: float = 0.0, suffix: str = "") -> str:
    """``dmin``: splits smaller than this snap to zero (small sizes, where a
    sub-pixel fringe only reads as blur)."""
    text = "PARALLAX"
    n = len(text)
    if pivot:
        mid = (n - 1) / 2
        disparity = [dmax * (mid - i) / mid for i in range(n)]
    else:
        disparity = [dmax * (n - 1 - i) / (n - 1) for i in range(n)]
    disparity = [d if abs(d) >= dmin else 0.0 for d in disparity]
    blue, red, solo, left, right = stereo_layers(face, text, disparity, tracking)
    pad = 4.0
    vb = f"{left - pad:.2f} {-pad:.2f} {right - left + 2 * pad:.2f} {CAP + 2 * pad:.2f}"
    uid = f"px-wm-{mode}{'-pivot' if pivot else ''}{suffix}"
    return stereo_svg(blue, red, vb, ink_css(mode), uid, "Parallax", solo=solo)


def favicon(face: Face, mode: str, disparity: float, tile: bool) -> str:
    """The P alone, centred in a 100x100 box. ``tile`` adds a dark rounded square."""
    (name, _adv), = face.shape("P")
    lo, hi = face.bounds(name)
    glyph_w = hi - lo + disparity
    size = 100.0
    fill = 0.80 if tile else 0.94          # cap height as a share of the box
    k = fill * size / CAP
    # lay the P out in CAP units, then scale into the box
    x0 = (size / k - glyph_w) / 2 - lo + disparity / 2
    y0 = (size / k - CAP) / 2
    blue = face.outline(name, x0 - disparity / 2, y0 + CAP)
    red = face.outline(name, x0 + disparity / 2, y0 + CAP)
    vb_side = size / k
    bg = ""
    if tile:
        r = vb_side * 0.2
        bg = f'<rect width="{vb_side:.2f}" height="{vb_side:.2f}" rx="{r:.2f}" fill="{INK_ON_LIGHT}"/>\n'
        mode = "dark"
    uid = f"px-fav-{mode}{'-tile' if tile else ''}"
    return stereo_svg(blue, red, f"0 0 {vb_side:.2f} {vb_side:.2f}", ink_css(mode),
                      uid, "Parallax", bg)


# Tab-size P drawn on the 16 px grid itself, so every edge lands on a whole
# pixel at 16 and 32 px.  Local coords: stem 3 wide, bars 2 tall, counter 3x3,
# one-pixel chamfers on the bowl.  The red copy sits one pixel right of the
# blue one, which leaves a 2 px solid stem with a 1 px colour edge each side.
PIXEL_P = ("M0 0H8V1H9V6H8V7H3V12H0Z"      # outer
           "M3 2V5H6V2Z")                     # counter (opposite winding)


def pixel_favicon(mode: str) -> str:
    def at(x: int, y: int) -> str:
        return f'<path transform="translate({x} {y})" d="{PIXEL_P}"/>'
    blue_x, red_x, top = 3, 4, 2   # 10 px wide x 12 px tall, centred in 16
    uid = f"px-fav-{mode}"
    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 16 16" shape-rendering="crispEdges" role="img" aria-label="Parallax">
<title>Parallax</title>
<style>{ink_css(mode)}</style>
<defs><clipPath id="{uid}">{at(red_x, top)}</clipPath></defs>
<g fill="{BLUE}">{at(blue_x, top)}</g>
<g fill="{RED}">{at(red_x, top)}</g>
<g class="ink" clip-path="url(#{uid})">{at(blue_x, top)}</g>
</svg>
"""


def pixel_favicon_tile() -> str:
    """The tab P on a dark rounded square: for favicon.ico, where there is no
    light/dark switch and the icon must show on any tab colour."""
    svg = pixel_favicon("dark")
    return svg.replace('<defs>', f'<rect width="16" height="16" rx="3" fill="{INK_ON_LIGHT}" shape-rendering="geometricPrecision"/>\n<defs>', 1).replace("px-fav-dark", "px-fav-tile")


def install(out: Path, web_dir: Path) -> None:
    """Copy the chosen assets into the web app (web/static/brand/)."""
    import io

    import cairosvg
    from PIL import Image

    web_dir.mkdir(parents=True, exist_ok=True)
    (web_dir / "favicon.svg").write_text((out / "favicon.svg").read_text())
    (web_dir / "wordmark-header.svg").write_text((out / "parallax-wordmark-dark-small.svg").read_text())
    (web_dir / "wordmark-dark.svg").write_text((out / "parallax-wordmark-dark.svg").read_text())
    (web_dir / "wordmark-light.svg").write_text((out / "parallax-wordmark-light.svg").read_text())
    cairosvg.svg2png(url=str(out / "app-icon.svg"), write_to=str(web_dir / "apple-touch-icon.png"),
                     output_width=180, output_height=180)
    tile = pixel_favicon_tile()
    frames = [Image.open(io.BytesIO(cairosvg.svg2png(bytestring=tile.encode(), output_width=px,
                                                     output_height=px))).convert("RGBA")
              for px in (48, 32, 16)]
    frames[0].save(web_dir / "favicon.ico", format="ICO", sizes=[(48, 48), (32, 32), (16, 16)],
                   append_images=frames[1:])
    for f in sorted(web_dir.iterdir()):
        print(f"installed {f}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", default="docs/brand/stereo")
    ap.add_argument("--font", default=FONT)
    ap.add_argument("--disparity", type=float, default=8.0,
                    help="total blue-red split at the P, in cap-height percent")
    ap.add_argument("--fav-disparity", type=float, default=11.0,
                    help="split for the large app icon P")
    ap.add_argument("--tracking", type=float, default=3.0)
    ap.add_argument("--png", action="store_true", help="also rasterise previews (cairosvg)")
    ap.add_argument("--install", metavar="DIR", nargs="?", const="web/static/brand",
                    help="copy the app's assets (favicon svg+ico, touch icon, header wordmark) here")
    args = ap.parse_args()

    face = Face(args.font)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    files = {
        "parallax-wordmark-dark.svg": wordmark(face, "dark", args.disparity, args.tracking, False),
        "parallax-wordmark-light.svg": wordmark(face, "light", args.disparity, args.tracking, False),
        # one file for forum posts and READMEs: ink follows the reader's light/dark setting
        "parallax-wordmark-auto.svg": wordmark(face, "auto", args.disparity, args.tracking, False),
        # header cut (~22 px tall): wider split, far letters snapped clean
        "parallax-wordmark-dark-small.svg": wordmark(face, "dark", 13.0, args.tracking + 2, False,
                                                     dmin=4.5, suffix="-small"),
        "parallax-wordmark-dark-pivot.svg": wordmark(face, "dark", args.disparity, args.tracking, True),
        "favicon.svg": pixel_favicon("auto"),
        "favicon-on-light.svg": pixel_favicon("light"),
        "favicon-on-dark.svg": pixel_favicon("dark"),
        "app-icon.svg": favicon(face, "dark", args.fav_disparity, tile=True),
    }
    for name, svg in files.items():
        (out / name).write_text(svg)
        print(f"wrote {out / name} ({len(svg) / 1024:.1f} KB)")

    if args.png:
        import cairosvg
        for stem, sizes in {"favicon-on-light": (16, 32), "favicon-on-dark": (16, 32),
                            "app-icon": (180,)}.items():
            for px in sizes:
                dst = out / f"{stem}-{px}.png"
                cairosvg.svg2png(url=str(out / f"{stem}.svg"), write_to=str(dst),
                                 output_width=px, output_height=px)
                print(f"wrote {dst}")
    if args.install:
        install(out, Path(args.install))


if __name__ == "__main__":
    main()
