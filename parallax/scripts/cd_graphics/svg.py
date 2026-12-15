"""House style and drawing helpers for Chief Delphi figures.

Every colour is a CSS class with a light value and a dark value under
``@media (prefers-color-scheme: dark)``: a CD post shows the SVG as an ``<img>``, and the forum palette's
``color-scheme`` decides which one the reader sees. 800 wide, system-ui text, sentence case, no em
dashes. Generalised from data/demo_reel/cd_defense/src/svgkit.py and cd_archetypes/src/svgkit.py.
"""
from __future__ import annotations

import math
import re
from pathlib import Path

from . import discourse

W = 800                                   # figure width; <= 579 tall draws at the full 690 px post width
FONT_STACK = "system-ui,-apple-system,'Segoe UI',Roboto,Helvetica,Arial,sans-serif"


def theme_css(classes):
    """CSS for figure-specific classes: {'cx': ('fill:#f47230', 'fill:#e76624'), ...} gives
    ``.cx{fill:#f47230}`` plus the dark value under prefers-color-scheme: dark. A plain string
    (or a dark value of None) is used in both themes."""
    light, dark = [], []
    for cls, v in classes.items():
        lv, dv = (v, None) if isinstance(v, str) else v
        light.append(f".{cls}{{{lv}}}")
        if dv:
            dark.append(f".{cls}{{{dv}}}")
    return "".join(light) + ("@media (prefers-color-scheme: dark){" + "".join(dark) + "}" if dark else "")


# Neutral classes every figure gets. fills: ink ink2 fieldbg block hub bump trench muted card cardf;
# strokes: rule grid inks ink2s mutedl ring cards (ring/cards = a halo in the page background colour).
NEUTRAL = {
    "ink": ("fill:#191919", "fill:#efefef"),
    "ink2": ("fill:#666666", "fill:#9c9c9c"),
    "rule": ("stroke:#c2c2c2;fill:none", "stroke:#474747"),
    "grid": ("stroke:#e7e7e7;fill:none", "stroke:#303030"),
    "inks": ("stroke:#191919;fill:none", "stroke:#efefef"),
    "ink2s": ("stroke:#8a8a8a;fill:none", "stroke:#8a8a8a"),
    "fieldbg": ("fill:#f4f5f7;stroke:#c2c2c2", "fill:#20232a;stroke:#474747"),
    "block": ("fill:#c9ccd2", "fill:#3a3e47"),
    "hub": ("fill:#b3b7bf", "fill:#4a4f5a"),
    "bump": ("fill:#d6d9df", "fill:#353943"),
    "trench": ("fill:#ebecef;stroke:#c9ccd2", "fill:#25282f;stroke:#3a3e47"),
    "muted": ("fill:#9aa0a8", "fill:#6b717b"),
    "mutedl": ("stroke:#9aa0a8", "stroke:#6b717b"),
    "ring": ("stroke:#ffffff", "stroke:#1d1f24"),
    "card": ("fill:#ffffff;stroke:#e1e3e7", "fill:#1d1f24;stroke:#34373e"),
    "cardf": ("fill:#ffffff", "fill:#1d1f24"),
    "cards": ("stroke:#ffffff", "stroke:#1d1f24"),
}
BASE_CSS = f"text{{font-family:{FONT_STACK}}}" + theme_css(NEUTRAL)

# The defense post (Dec 2026): crossing / zone / neutral fills and strokes, plus the fuel ball.
DEFENSE_PALETTE = {
    "cx": ("fill:#f47230", "fill:#e76624"), "zn": ("fill:#257de0", "fill:#338ced"),
    "nt": ("fill:#00b894", "fill:#00a888"),
    "cxs": ("stroke:#f47230", "stroke:#e76624"), "zns": ("stroke:#257de0", "stroke:#338ced"),
    "nts": ("stroke:#00b894", "stroke:#00a888"),
    "fuel": ("fill:#f5c518;stroke:#8f7200", "fill:#f2c230;stroke:#5c4a00"),
}
# The archetype post (Dec 2026): a = trench / turret blue, b = bump / drum orange (s = stroke, f = fill).
ARCHETYPE_PALETTE = {
    "a": ("stroke:#257de0", "stroke:#338ced"), "af": ("fill:#257de0", "fill:#338ced"),
    "b": ("stroke:#f47230", "stroke:#e76624"), "bf": ("fill:#f47230", "fill:#e76624"),
    "azone": ("fill:#257de0;fill-opacity:.22", "fill:#338ced;fill-opacity:.28"),
    "bzone": ("fill:#f47230;fill-opacity:.20", "fill:#e76624;fill-opacity:.26"),
    "faint": ("stroke:#191919;stroke-opacity:.13;fill:none", "stroke:#efefef;stroke-opacity:.16"),
    "ring": ("stroke:#ffffff", "stroke:#191919"),
}


# ------------------------------------------------------------------ document
def esc(s):
    return str(s).replace("&", "&amp;").replace("<", "&lt;").replace('"', "&quot;")


def svg_doc(w, h, body, label, css=""):
    """The whole SVG document: BASE_CSS + css in one <style>, role="img" with an aria-label."""
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w:.0f} {h:.0f}" width="{w:.0f}" '
            f'height="{h:.0f}" role="img" aria-label="{esc(label)}"><style>{BASE_CSS}{css}</style>{body}</svg>')


# ------------------------------------------------------------------ text
def t(x, y, s, cls="ink", size=13, anchor="start", weight=400, extra=""):
    """One line of text. extra = raw attributes, e.g. 'opacity="0"' or a rotate transform."""
    return (f'<text x="{x:.1f}" y="{y:.1f}" class="{cls}" font-size="{size}" text-anchor="{anchor}" '
            f'font-weight="{weight}" {extra}>{esc(s)}</text>')


def tw(s, size, weight=400):
    """Rough rendered width of a string in system-ui (px)."""
    w = 0.0
    for ch in str(s):
        if ch in "il.,:;|!'1 \u00a0":
            w += 0.28 if ch in " \u00a0" else 0.30
        elif ch in "mwMW":
            w += 0.85
        elif ch.isupper() or ch.isdigit():
            w += 0.63
        else:
            w += 0.53
    return w * size * (1.06 if weight >= 600 else 1.0)


def wrap(s, max_px, size, weight=400):
    """Lines of at most max_px. Breaks on plain spaces only: a no-break space (\\u00a0) keeps a
    number with its unit."""
    lines, cur = [], ""
    for word in str(s).split(" "):
        if not word:
            continue
        nxt = f"{cur} {word}" if cur else word
        if cur and tw(nxt, size, weight) > max_px:
            lines.append(cur)
            cur = word
        else:
            cur = nxt
    return lines + [cur] if cur else lines


def head(title, sub, x=20):
    """Title (18 px bold) at y 28 and a subtitle (13 px, ink2) at y 49."""
    return t(x, 28, title, "ink", 18, weight=700) + t(x, 49, sub, "ink2", 13)


# ------------------------------------------------------------------ marks
def rbar(x, y, w, h, r=4, cls=""):
    """Bar with only the far (right) end rounded."""
    r = max(0.0, min(r, w / 2, h / 2))
    return (f'<path d="M{x:.1f},{y:.1f} H{x + w - r:.1f} A{r},{r} 0 0 1 {x + w:.1f},{y + r:.1f} '
            f'V{y + h - r:.1f} A{r},{r} 0 0 1 {x + w - r:.1f},{y + h:.1f} H{x:.1f} Z" class="{cls}"/>')


_clip_n = [0]


def hatched(x, y, w, h, fill_cls, stroke_cls, rx=3, step=5, cid=None):
    """A hatched bar (for 'hidden' or 'uncertain'): faint fill + diagonal lines clipped to the shape.
    Drawn with a clipPath because <pattern> is deleted by the CD cleaner."""
    if cid is None:
        _clip_n[0] += 1
        cid = f"hc{_clip_n[0]}"
    box = f'x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{rx}"'
    o = [f'<defs><clipPath id="{cid}"><rect {box}/></clipPath></defs>',
         f'<rect {box} class="{fill_cls}" fill-opacity="0.25"/>',
         f'<g clip-path="url(#{cid})" class="{stroke_cls}" stroke-width="1.6">']
    k = x - h
    while k < x + w:
        o.append(f'<line x1="{k:.1f}" y1="{y + h:.1f}" x2="{k + h:.1f}" y2="{y:.1f}"/>')
        k += step
    o.append(f'</g><rect {box} class="{stroke_cls}" fill="none" stroke-width="1.2"/>')
    return "".join(o)


def arrow(x0, y0, x1, y1, cls="ink2s", fcls="ink2", sw=1.6, dash="5 4", head=8):
    """Dashed shaft with a solid triangular head (drawn, not a marker)."""
    a = math.atan2(y1 - y0, x1 - x0)
    bx, by = x1 - head * math.cos(a), y1 - head * math.sin(a)
    nx, ny = -math.sin(a) * head * 0.5, math.cos(a) * head * 0.5
    return (f'<line x1="{x0:.1f}" y1="{y0:.1f}" x2="{bx:.1f}" y2="{by:.1f}" class="{cls}" stroke-width="{sw}" '
            f'stroke-dasharray="{dash}" stroke-linecap="round"/>'
            f'<polygon points="{x1:.1f},{y1:.1f} {bx + nx:.1f},{by + ny:.1f} {bx - nx:.1f},{by - ny:.1f}" class="{fcls}"/>')


def swatch(x, y, cls, label, size=12):
    """Colour square + label on baseline y. Returns (markup, width used incl. the gap after it)."""
    return (f'<rect x="{x:.1f}" y="{y - 10:.1f}" width="12" height="12" rx="2.5" class="{cls}"/>'
            + t(x + 18, y, label, "ink", size)), 18 + tw(label, size) + 18


def legend(x, y, items, size=12.5):
    """A row of swatches from [(cls, label), ...]. Returns (markup, x after the last item)."""
    o = []
    for cls, lab in items:
        s, dx = swatch(x, y, cls, lab, size)
        o.append(s)
        x += dx
    return "".join(o), x


def robot(cx, cy, side, fill_cls=None, label="T", ring_cls="cards", size=13):
    """A robot marker: outlined rounded square (fill_cls None), or filled with fill_cls and a halo
    stroke (ring_cls) so it stands off the field. The letter (size px) is drawn in ink."""
    x, y = cx - side / 2, cy - side / 2
    box = f'x="{x:.1f}" y="{y:.1f}" width="{side:.1f}" height="{side:.1f}" rx="4"'
    if fill_cls is None:
        r = f'<rect {box} class="cardf"/><rect {box} class="inks" stroke-width="2"/>'
    else:
        r = f'<rect {box} class="{fill_cls} {ring_cls}" stroke-width="1.5"/>'
    return r + t(cx, cy + 0.354 * size, label, "ink", size, "middle", 700)


# ------------------------------------------------------------------ field
class Field:
    """Top-down field in one alliance's frame: its wall at x = 0 on the left, y up.

    rules: web.scouting.field_rules.auto_rules(year) (field_m, obstacles, bumps, alliance_zone_x,
    barrier_far_x). (x0, y0) = top-left corner in px, S = px per metre, xmax = draw only 0..xmax m."""

    def __init__(self, rules, x0, y0, S, xmax=None):
        self.R = rules
        self.L, self.W = rules.field_m
        self.x0, self.y0, self.S = x0, y0, S
        self.xmax = self.L if xmax is None else xmax

    def X(self, x):
        return self.x0 + x * self.S

    def Y(self, y):
        return self.y0 + (self.W - y) * self.S

    @property
    def w(self):
        return self.xmax * self.S

    @property
    def h(self):
        return self.W * self.S

    def rect(self, xa, ya, xb, yb, cls, extra=""):
        if xa >= self.xmax:
            return ""
        xb = min(xb, self.xmax)
        return (f'<rect x="{self.X(xa):.1f}" y="{self.Y(yb):.1f}" width="{(xb - xa) * self.S:.1f}" '
                f'height="{(yb - ya) * self.S:.1f}" class="{cls}" {extra}/>')

    def base(self):
        """Carpet, trench lanes, bumps, hub and trench blocks."""
        R, o = self.R, []
        o.append(f'<rect x="{self.X(0):.1f}" y="{self.Y(self.W):.1f}" width="{self.w:.1f}" height="{self.h:.1f}" '
                 f'rx="3" class="fieldbg" stroke-width="1"/>')
        thin = sorted({(ob[1], ob[3]) for ob in R.obstacles if (ob[3] - ob[1]) < 1.0})
        if thin:
            lo, hi = thin[0][0], thin[-1][1]
            for bx0, bx1 in sorted({(ob[0], ob[2]) for ob in R.obstacles}):
                o.append(self.rect(bx0, 0, bx1, lo, "trench", 'stroke-width="0.8"'))
                o.append(self.rect(bx0, hi, bx1, self.W, "trench", 'stroke-width="0.8"'))
        for b in getattr(R, "bumps", ()):
            o.append(self.rect(b[0], b[1], b[2], b[3], "bump"))
        for ob in R.obstacles:
            o.append(self.rect(ob[0], ob[1], ob[2], ob[3], "hub" if (ob[3] - ob[1]) > 1.0 else "block"))
        return "".join(o)

    def outlines(self):
        """Thin outlines of the hub and bumps, drawn over a heat map so the barrier still reads."""
        o = []
        for ob in list(getattr(self.R, "bumps", ())) + [ob for ob in self.R.obstacles if (ob[3] - ob[1]) > 1.0]:
            o.append(self.rect(ob[0], ob[1], ob[2], ob[3], "ink2s", 'fill="none" stroke-width="0.8" stroke-opacity="0.7"'))
        return "".join(o)

    def clip(self, cid):
        """<defs> with a clipPath of the drawn field, for heat maps and moving markers."""
        return (f'<defs><clipPath id="{cid}"><rect x="{self.X(0):.1f}" y="{self.Y(self.W):.1f}" width="{self.w:.1f}" '
                f'height="{self.h:.1f}" rx="3"/></clipPath></defs>')

    def rules_on_top(self, centre=True):
        """Dashed zone lines (alliance zone, barrier far face, both ends) and the centre line."""
        R, o = self.R, []
        for x in (R.alliance_zone_x, R.barrier_far_x, self.L - R.barrier_far_x, self.L - R.alliance_zone_x):
            if 0 < x < self.xmax:
                o.append(f'<line x1="{self.X(x):.1f}" y1="{self.Y(self.W):.1f}" x2="{self.X(x):.1f}" '
                         f'y2="{self.Y(0):.1f}" class="ink2s" stroke-width="1" stroke-dasharray="4 3" stroke-opacity="0.8"/>')
        if centre and self.L / 2 <= self.xmax:
            xc = self.X(self.L / 2)
            o.append(f'<line x1="{xc:.1f}" y1="{self.Y(self.W):.1f}" x2="{xc:.1f}" y2="{self.Y(0):.1f}" '
                     f'class="rule" stroke-width="1.2"/>')
        return "".join(o)


# ------------------------------------------------------------------ checks
_URL_EXTERNAL = re.compile(r"""url\(\s*['"]?(?!#|data:)""", re.I)


def problems(svg_text):
    """Everything validate() objects to, as a list of strings."""
    bad = []
    try:
        root = discourse.parse(svg_text)
    except Exception as e:                       # noqa: BLE001
        return [f"not XML: {e}"]
    if root.tag != "svg":
        bad.append(f"root is <{root.tag}>")
    for el in root.iter():
        if not isinstance(el.tag, str):
            continue
        if el.tag not in discourse.ALLOWED:
            bad.append(f"<{el.tag}> (CD deletes it)")
        for k, v in el.attrib.items():
            if (k == "href" or k.endswith(":href")) and not v.startswith("#"):
                bad.append(f'<{el.tag}> {k}="{v[:60]}" (external reference)')
    for word in ("@import", "<script", "\u2014"):
        if word in svg_text:
            bad.append({"\u2014": "em dash (house rule: no em dashes)"}.get(word, word))
    if _URL_EXTERNAL.search(svg_text):
        bad.append("url() that is not #id or data: (external reference)")
    return sorted(set(bad))


def validate(svg):
    """Raise ValueError unless the SVG is XML with an <svg> root, only elements CD keeps, no external
    references (href, url(http...), @import), no <script> and no em dash. svg = text or a path."""
    text = svg if isinstance(svg, str) and svg.lstrip().startswith("<") else Path(svg).read_text(encoding="utf-8")
    bad = problems(text)
    if bad:
        name = "" if text is svg else f"{Path(svg).name}: "
        raise ValueError(f"{name}invalid SVG for Chief Delphi: {bad}")
