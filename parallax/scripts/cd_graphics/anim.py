"""Animated figures for Chief Delphi, and the checked writer every figure goes through.

Binding rules for an animated figure (CD = Discourse; an uploaded SVG is shown as an <img>):

1. CSS ``@keyframes`` inside ``<style>`` only. No SMIL (the cleaner deletes it), no script, no hover
   or click (an <img> gets no events), no ``offset-path`` / ``path()`` motion.
2. Animate ``opacity``, ``transform`` and ``stroke-dashoffset`` only. Colours stay on the theme
   classes so dark mode keeps working: never keyframe a fill or stroke value. To change a colour,
   crossfade stacked copies that carry different classes.
3. The BASE markup (no animation) is the complete, readable still. That is what
   prefers-reduced-motion readers and any renderer that ignores CSS animation see. ``write()`` adds
   ``REDUCED``, which switches every animation off for them.
4. One loop length per figure; every animation runs on it with no ``animation-delay``, so all parts
   stay in sync; keyframe percentages carry the timing. Close each loop (0% == 100%) or hide the jump.
5. It plays from the moment the image loads, usually before the reader scrolls to it, and loops
   forever: every moment of the loop must be readable. No one-shot intros.
6. 800 wide and at most 579 tall, so the post draws it at the full 690 px (it fits images into
   690 x 500, scaled down only). ``write()`` refuses taller unless allow_tall=True.

Lessons from the five animated defense figures (data/demo_reel/cd_defense/src/anim_fig1..5.py):

- A CSS transform REPLACES an element's transform attribute. Position with an outer
  ``<g transform="translate(...)">`` and animate an inner ``<g>``.
- CSS cannot change text or animate a line's x1/y1. Draw one text copy per state and crossfade them
  (``opacity_kf``); no tether lines between moving robots.
- An orange-to-blue crossfade passes through a muddy purple. Stagger it: fade the old copy out
  slightly before the new one comes in.
- ``transform-box: fill-box`` (+ transform-origin) to scale or rotate around an element's own box
  (progress bars, pulses).
- Robot tracks: use the same replay the metric used. An older export of the same match can be ~1 m off.
- Keep the source of every printed number in the figure's JSON (``write(..., data=...)``).
"""
from __future__ import annotations

import json
import math
import re
from pathlib import Path

from . import discourse
from .svg import W, problems, svg_doc

HMAX = discourse.full_width_max_height(W)          # 579
REDUCED = "@media (prefers-reduced-motion: reduce){*{animation:none!important}}"
SMIL = {"animate", "animateMotion", "animateTransform", "animateColor", "set", "mpath"}


# ------------------------------------------------------------------ keyframes
def pct(t, loop):
    """Loop seconds -> keyframe percentage ('12.5%')."""
    return f"{100.0 * t / loop:.3f}".rstrip("0").rstrip(".") + "%"


def kf(name, stops, loop):
    """@keyframes from [(t_seconds, 'css declarations'), ...], t in 0..loop. Make the first and last
    stop equal so the loop is seamless. Two stops closer than ~0.01 s can round to one percentage."""
    body = "".join(f"{pct(t, loop)}{{{decl}}}" for t, decl in stops)
    return f"@keyframes {name}{{{body}}}"


def anim(cls, name, loop, timing="linear", extra=""):
    """CSS rule running keyframes `name` on `.cls` forever, in step with the figure loop.
    extra: more declarations, e.g. 'transform-box:fill-box;transform-origin:0 50%;'."""
    return f".{cls}{{animation:{name} {loop}s {timing} infinite both;{extra}}}"


def opacity_kf(name, spans, loop, fade=0.25, low=0.0, high=1.0):
    """Opacity keyframes: `high` inside each (t_on, t_off) span, `low` elsewhere, fading over `fade`
    seconds before t_on and after t_off. Spans may run past 0 or loop (they wrap). Reveals, dimming
    (low=0.35) and per-state text copies: for a staggered crossfade end the old copy's span `stagger`
    s before the new one's starts."""
    def f(t):
        v = low
        for a, z in spans:
            for s in (-loop, 0.0, loop):
                a2, z2 = a + s, z + s
                if a2 <= t <= z2:
                    u = 1.0
                elif a2 - fade < t < a2:
                    u = (t - (a2 - fade)) / fade
                elif z2 < t < z2 + fade:
                    u = 1 - (t - z2) / fade
                else:
                    continue
                v = max(v, low + (high - low) * u)
        return v
    pts = {0.0, float(loop)}
    for a, z in spans:
        for s in (-loop, 0.0, loop):
            pts |= {p for p in (a + s - fade, a + s, z + s, z + s + fade) if 0 <= p <= loop}
    return kf(name, [(p, f"opacity:{f(p):.3g}") for p in sorted(pts)], loop)


def move_kf(name, stops, loop, origin=(0.0, 0.0)):
    """translate() keyframes moving an element through [(t, x, y[, timing]), ...] (px), relative to
    `origin` = where its base markup draws it (usually the rest pose, so the still needs no CSS).
    The optional 4th item is the timing function from that stop to the next. Held at the first and
    last stop outside their times; hide the marker (opacity_kf) if it jumps across the loop end."""
    rows = []
    s = list(stops)
    if s[0][0] > 0:
        s.insert(0, (0.0, s[0][1], s[0][2]))
    if s[-1][0] < loop:
        s.append((loop, s[-1][1], s[-1][2]))
    for st in s:
        t, x, y = st[:3]
        d = f"transform:translate({x - origin[0]:.2f}px,{y - origin[1]:.2f}px)"
        if len(st) > 3:
            d += f";animation-timing-function:{st[3]}"
        rows.append((t, d))
    return kf(name, rows, loop)


def draw_on_kf(name, stops, loop, reset_at=None):
    """stroke-dashoffset keyframes that draw the polyline through the (t, x, y) stops in step with
    move_kf(stops): its drawn end stays under the marker (both linear between the same points).
    Returns (css, dash): give the polyline stroke-dasharray="{dash} {dash}"; its base markup (offset 0)
    is the whole line. dash = path length + 2 px, so a round line cap never leaves a dot at the far end
    of the undrawn line. reset_at: loop second where it snaps back to undrawn (hide it first)."""
    cum = [0.0]
    for (_, x0, y0, *_), (_, x1, y1, *_) in zip(stops, stops[1:]):
        cum.append(cum[-1] + math.hypot(x1 - x0, y1 - y0))
    L = round(cum[-1] + 2, 2)
    rows = [(st[0], f"stroke-dashoffset:{L - c:.2f}") for st, c in zip(stops, cum)]
    if rows[0][0] > 0:
        rows.insert(0, (0.0, f"stroke-dashoffset:{L:.2f}"))
    if reset_at is not None:
        rows += [(reset_at, "stroke-dashoffset:0"), (min(reset_at + 0.01, loop), f"stroke-dashoffset:{L:.2f}")]
    if rows[-1][0] < loop:
        rows.append((loop, rows[0][1] if reset_at is not None else rows[-1][1]))
    return kf(name, rows, loop), L


# ------------------------------------------------------------------ motion helpers
EASE = {"linear": (0.0, 0.0, 1.0, 1.0), "ease": (0.25, 0.1, 0.25, 1.0), "ease-in": (0.42, 0.0, 1.0, 1.0),
        "ease-out": (0.0, 0.0, 0.58, 1.0), "ease-in-out": (0.42, 0.0, 0.58, 1.0)}


def ease(timing, u):
    """Progress at time fraction u for a CSS timing function name (cubic-bezier solved on x)."""
    x1, y1, x2, y2 = EASE[timing]
    if timing == "linear":
        return u
    lo, hi = 0.0, 1.0
    for _ in range(40):
        s = (lo + hi) / 2
        x = 3 * (1 - s) ** 2 * s * x1 + 3 * (1 - s) * s ** 2 * x2 + s ** 3
        lo, hi = (s, hi) if x < u else (lo, s)
    s = (lo + hi) / 2
    return 3 * (1 - s) ** 2 * s * y1 + 3 * (1 - s) * s ** 2 * y2 + s ** 3


def at(stops, t):
    """Position at loop second t on a move_kf track [(t, x, y[, timing]), ...], as the browser plays
    it: for overlap / collision checks before writing (two robots never inside each other)."""
    for a, b in zip(stops, stops[1:]):
        if a[0] <= t <= b[0]:
            u = 0.0 if b[0] == a[0] else ease(a[3] if len(a) > 3 else "linear", (t - a[0]) / (b[0] - a[0]))
            return a[1] + (b[1] - a[1]) * u, a[2] + (b[2] - a[2]) * u
    s = stops[0] if t < stops[0][0] else stops[-1]
    return s[1], s[2]


def simplify(pts, tol=0.5):
    """Douglas-Peucker in time on [(t, x, y), ...] (px): keep the samples needed so that linear
    interpolation between kept ones stays within tol px of every dropped one. Dense tracks -> few
    keyframes."""
    n = len(pts)
    if n <= 2:
        return list(pts)
    keep = [False] * n
    keep[0] = keep[-1] = True
    stack = [(0, n - 1)]
    while stack:
        a, b = stack.pop()
        ta, xa, ya = pts[a][:3]
        tb, xb, yb = pts[b][:3]
        worst, wi = 0.0, None
        for i in range(a + 1, b):
            ti, xi, yi = pts[i][:3]
            f = (ti - ta) / (tb - ta) if tb > ta else 0.0
            e = math.hypot(xi - (xa + f * (xb - xa)), yi - (ya + f * (yb - ya)))
            if e > worst:
                worst, wi = e, i
        if wi is not None and worst > tol:
            keep[wi] = True
            stack += [(a, wi), (wi, b)]
    return [p for p, k in zip(pts, keep) if k]


# ------------------------------------------------------------------ data + writing
def _jsonable(o):
    if hasattr(o, "tolist"):          # numpy arrays and scalars
        return o.tolist()
    raise TypeError(f"not JSON serializable: {type(o).__name__}")


def cached_json(path, fn, refresh=False):
    """fn()'s result, cached as JSON at path (slow inputs: the defense metric took ~90 s per event).
    Always returns the JSON round-trip, first run included, so callers see one shape: int dict keys
    come back as strings, tuples as lists."""
    p = Path(path)
    if refresh or not p.exists():
        r = fn()
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_name(p.name + ".tmp")
        tmp.write_text(json.dumps(r, default=_jsonable), encoding="utf-8")
        tmp.replace(p)
    return json.loads(p.read_text(encoding="utf-8"))


def _motion_problems(text):
    bad = []
    root = discourse.parse(text)
    for el in root.iter():
        if not isinstance(el.tag, str):
            continue
        if discourse.local(el.tag) in SMIL:
            bad.append(f"SMIL <{el.tag}> (CD deletes it: use CSS @keyframes)")
        bad += [f"<{el.tag}> {k} (event handler)" for k in el.attrib if k.lower().startswith("on")]
    css = "".join(e.text or "" for e in root.iter() if isinstance(e.tag, str) and discourse.local(e.tag) == "style")
    css += "".join(e.get("style", "") for e in root.iter() if isinstance(e.tag, str))
    if "offset-path" in css or re.search(r"\bpath\(", css):
        bad.append("offset-path / path() motion (use translate keyframes)")
    if "javascript:" in text:
        bad.append("javascript:")
    return bad


def write(path, w, h, body, label, css="", data=None, allow_tall=False, max_kb=300):
    """Build the SVG (BASE_CSS + css, plus REDUCED when it animates), refuse anything Chief Delphi would
    strip or that breaks the rules above, then write it and `data` as <stem>.json beside it.

    Raises ValueError (nothing written) on: validate() problems, SMIL, on* attributes, offset-path /
    path(), anything the CD cleaner would delete, a height above full_width_max_height(w) (579 at 800
    wide) unless allow_tall, or more than max_kb. Prints size, KB and the width CD draws it at."""
    path = Path(path)
    H = int(f"{h:.0f}")
    text = svg_doc(w, H, body, label, css + (REDUCED if "@keyframes" in css else ""))
    bad = problems(text)
    if any(b.startswith("not XML") for b in bad):
        raise ValueError(f"{path.name}: {bad[0]}")
    bad = _motion_problems(text) + bad
    chk = discourse.check(text)
    if not chk.keeps_all:
        bad.append("the CD cleaner " + chk.summary())
    hmax = discourse.full_width_max_height(w)
    if H > hmax and not allow_tall:
        bad.append(f"height {H} > {hmax}: CD would draw it {discourse.cd_display_size(w, H)[0]} px wide, "
                   f"not {min(w, discourse.POST_W)} (allow_tall=True to accept)")
    kb = len(text.encode()) / 1024
    if kb > max_kb:
        bad.append(f"{kb:.0f} KB > {max_kb} KB")
    if bad:
        raise ValueError(f"{path.name}: " + "; ".join(dict.fromkeys(bad)))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    if data is not None:
        path.with_suffix(".json").write_text(json.dumps(data, indent=1, ensure_ascii=False, default=_jsonable),
                                             encoding="utf-8")
    dw, dh = discourse.cd_display_size(w, H)
    print(f"{path.name}: {w:.0f}x{H}, {kb:.0f} KB -> CD draws it {dw}x{dh}")
    return path
