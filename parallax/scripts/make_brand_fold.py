#!/usr/bin/env python3
"""Parallax wordmark, option 2: the word folded at the LL.

The two Ls are solid panels, red and blue, either side of a narrow gap, each
taller at the gap than at its outer edge, so together they make a pointed
hexagon: the crease of a card folded toward the viewer.  PARA runs off to the
left and AX to the right in perspective.  Each wing starts exactly as tall as
the panel's outer edge and keeps shrinking and narrowing toward its far end,
so the tops and bottoms of the letters run on from the panel corners.

Chosen form (MAIN): panels and letters share one slope, so the letter tops
and bottoms run straight on from the panel corners, and each letter shrinks
evenly as it goes (height ~ exp(-slope*u/50) at distance u from the panel).
A slope that keeps PARA legible makes the panels only ~1.16x taller at the
gap; the favicon keeps the sketch's pointed panels (flat ones read as a
pause button at 16 px).  The earlier steeper-panel versions, where the
letters followed their own perspective, are written to explore/.

    /tmp/brandenv/bin/python scripts/make_brand_fold.py --png
"""
from __future__ import annotations

import argparse
import math
from dataclasses import dataclass, replace
from pathlib import Path

from fontTools.pens.basePen import BasePen

from make_brand import BLUE, CAP, INK_ON_DARK, INK_ON_LIGHT, RED, Face, ink_css

FONT = "/usr/share/fonts/opentype/fira/FiraSans-Heavy.otf"


@dataclass(frozen=True)
class Fold:
    inner: float = 200.0     # panel height at the gap (text cap height at the panel = 100)
    width: float = 44.0      # panel width
    gap: float = 17.0        # gap between the panels
    space: float = 13.0      # panel edge to first letter, measured along the wing
    taper: float = 0.0030    # a: how fast the wings shrink (per cap unit along the wing)
    squeeze: float = 0.92    # c: how much the wings are foreshortened sideways
    tracking: float = 4.0
    # Matched taper: when set, panels and letters share ONE slope (half-height
    # lost per unit across), so the letter tops/bottoms run straight on from
    # the panel edges.  ``inner`` is then derived and taper/squeeze are unused.
    slope: float | None = None

    @property
    def inner_height(self) -> float:
        if self.slope is None:
            return self.inner
        return CAP + 2 * self.slope * self.width


# Proportions of the sketch: inner 1203 px, outer 602, panel 267 wide, gap 102.
SKETCH = Fold()
SUBTLE = replace(SKETCH, inner=150.0, width=36.0, gap=13.0, taper=0.0020)
# Subtle panel width/gap, one shared slope.  The subtle panels' own slope
# (25/36 = 0.69) would run the letters out to nothing ~72 units past the panel.
MATCHED = {
    "gentle": replace(SUBTLE, slope=0.16),
    "medium": replace(SUBTLE, slope=0.22),
    "steep": replace(SUBTLE, slope=0.30),
}
MAIN = MATCHED["medium"]     # Nick's pick (Dec 3)
SMALL = MATCHED["gentle"]    # app header: medium's P gets ~7 px tall at 30 px


class FlatPen(BasePen):
    """Glyph outlines as point lists; curves flattened so each point can be projected."""

    def __init__(self, glyphset, steps: int = 12):
        super().__init__(glyphset)
        self.steps = steps
        self.contours: list[list[tuple[float, float]]] = []
        self.cur: list[tuple[float, float]] = []

    def _moveTo(self, p):
        self.cur = [p]

    def _lineTo(self, p):
        self.cur.append(p)

    def _curveToOne(self, p1, p2, p3):
        p0 = self.cur[-1]
        for i in range(1, self.steps + 1):
            t = i / self.steps
            m = 1 - t
            self.cur.append(tuple(m ** 3 * a + 3 * m * m * t * b + 3 * m * t * t * c + t ** 3 * d
                                  for a, b, c, d in zip(p0, p1, p2, p3)))

    def _qCurveToOne(self, p1, p2):
        p0 = self.cur[-1]
        self._curveToOne(tuple(a + 2 / 3 * (b - a) for a, b in zip(p0, p1)),
                         tuple(c + 2 / 3 * (b - c) for b, c in zip(p1, p2)), p2)

    def _closePath(self):
        if len(self.cur) > 2:
            self.contours.append(self.cur)
        self.cur = []

    _endPath = _closePath


def flat_word(face: Face, text: str, tracking: float):
    """Contours of ``text`` in cap units (baseline 0, cap 100, y up) plus its ink extent."""
    contours, x = [], 0.0
    lo = hi = None
    for name, adv in face.shape(text):
        pen = FlatPen(face.gs)
        face.gs[name].draw(pen)
        s = face.scale
        for c in pen.contours:
            contours.append([(x + px * s, py * s) for px, py in c])
        g_lo, g_hi = face.bounds(name)
        lo = x + g_lo if lo is None else lo
        hi = x + g_hi
        x += adv + tracking
    return contours, lo, hi


def fmt(pts) -> str:
    return "M" + "L".join(f"{x:.2f} {y:.2f}" for x, y in pts) + "Z"


def wing_paths(face: Face, text: str, f: Fold, side: int) -> tuple[str, float]:
    """``side`` -1 = left wing (reads toward the panel), +1 = right wing (reads away)."""
    contours, lo, hi = flat_word(face, text, f.tracking)
    x_edge = f.gap / 2 + f.width
    out, reach = [], 0.0
    for c in contours:
        pts = []
        for x, y in c:
            u = f.space + ((hi - x) if side < 0 else (x - lo))   # distance from the panel
            if f.slope is None:
                # true perspective: height ~ 1/(1+a u), letters also narrow
                k = 1.0 / (1.0 + f.taper * u)
                along = f.squeeze * u * k
            else:
                # shared slope: half-height falls on a straight line, and each
                # letter shrinks evenly (keeps its shape) as it goes
                half = CAP / 2
                k = math.exp(-f.slope * u / half)
                along = half / f.slope * (1.0 - k)
            sx = side * (x_edge + along)
            sy = -(y - CAP / 2) * k            # centred on the panel's midline, SVG y down
            pts.append((sx, sy))
            reach = max(reach, abs(sx))
        out.append(fmt(pts))
    return " ".join(out), reach


def panels(f: Fold) -> tuple[str, str]:
    gi, go = f.gap / 2, f.gap / 2 + f.width
    hi, ho = f.inner_height / 2, CAP / 2
    left = [(-gi, -hi), (-gi, hi), (-go, ho), (-go, -ho)]
    right = [(gi, -hi), (go, -ho), (go, ho), (gi, hi)]
    return fmt(left), fmt(right)


def wordmark(face: Face, f: Fold, mode: str) -> str:
    left_txt, l_reach = wing_paths(face, "PARA", f, -1)
    right_txt, r_reach = wing_paths(face, "AX", f, +1)
    red, blue = panels(f)
    pad = 4.0
    top = f.inner_height / 2 + pad
    vb = f"{-l_reach - pad:.2f} {-top:.2f} {l_reach + r_reach + 2 * pad:.2f} {2 * top:.2f}"
    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="{vb}" role="img" aria-label="Parallax">
<title>Parallax</title>
<style>{ink_css(mode)}</style>
<path fill="{RED}" d="{red}"/>
<path fill="{BLUE}" d="{blue}"/>
<path class="ink" d="{left_txt} {right_txt}"/>
</svg>
"""


def emblem(tile: bool) -> str:
    """The LL panels alone, on the 16 px grid: inner 14 tall, outer 8, panels 4 wide, gap 2."""
    left = "M7 1V15L3 12V4Z"
    right = "M9 1L13 4V12L9 15Z"
    if not tile:
        return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 16 16" role="img" aria-label="Parallax">
<title>Parallax</title>
<path fill="{RED}" d="{left}"/>
<path fill="{BLUE}" d="{right}"/>
</svg>
"""
    # app icon: same panels, smaller, on a dark rounded square
    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 16 16" role="img" aria-label="Parallax">
<title>Parallax</title>
<rect width="16" height="16" rx="3.4" fill="{INK_ON_LIGHT}"/>
<g transform="translate(8 8) scale(0.72) translate(-8 -8)">
<path fill="{RED}" d="{left}"/>
<path fill="{BLUE}" d="{right}"/>
</g>
</svg>
"""


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", default="docs/brand/fold")
    ap.add_argument("--font", default=FONT)
    ap.add_argument("--png", action="store_true")
    args = ap.parse_args()

    face = Face(args.font)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    files = {
        # chosen: medium shared slope; the gentle one is the small (header) cut
        "parallax-wordmark-dark.svg": wordmark(face, MAIN, "dark"),
        "parallax-wordmark-light.svg": wordmark(face, MAIN, "light"),
        "parallax-wordmark-dark-small.svg": wordmark(face, SMALL, "dark"),
        "parallax-wordmark-light-small.svg": wordmark(face, SMALL, "light"),
        "favicon.svg": emblem(tile=False),
        "app-icon.svg": emblem(tile=True),
        # the road here, for comparison (explore/matched.html)
        "explore/sketch-dark.svg": wordmark(face, SKETCH, "dark"),
        "explore/subtle-dark.svg": wordmark(face, SUBTLE, "dark"),
        **{f"explore/matched-{name}-{mode}.svg": wordmark(face, f, mode)
           for name, f in MATCHED.items() for mode in ("dark", "light")},
    }
    (out / "explore").mkdir(exist_ok=True)
    for name, svg in files.items():
        (out / name).write_text(svg)
        print(f"wrote {out / name} ({len(svg) / 1024:.1f} KB)")
    if args.png:
        import cairosvg
        for stem, sizes in {"favicon": (16, 32), "app-icon": (180,)}.items():
            for px in sizes:
                cairosvg.svg2png(url=str(out / f"{stem}.svg"), write_to=str(out / f"{stem}-{px}.png"),
                                 output_width=px, output_height=px)


if __name__ == "__main__":
    main()
