# cd_graphics: figures for Chief Delphi posts

The team's toolbox for graphics in Parallax posts on [Chief Delphi](https://www.chiefdelphi.com), a
Discourse forum. Theme-aware SVG (light and dark), CSS-animated SVG that survives the forum's upload
cleaner, and the checks to run before a figure is uploaded.

Start a new figure by copying `example.py` next to the post's other assets (`data/demo_reel/<post>/src/`)
and replacing its made-up numbers with a metric result. People upload the files; the tools never post.

## Module map

**`svg.py`**: house style and drawing helpers
- `W`: figure width, 800. `FONT_STACK`: the system-ui stack every `text` uses.
- `NEUTRAL` / `BASE_CSS`: neutral classes in every figure, light + dark (fills `ink ink2 fieldbg block hub bump trench muted card cardf`; strokes `rule grid inks ink2s mutedl ring cards`).
- `theme_css({'cx': ('fill:#f47230', 'fill:#e76624'), ...})`: figure classes as light/dark pairs (a plain string = both themes).
- `DEFENSE_PALETTE`, `ARCHETYPE_PALETTE`: the class dicts of the Dec 2026 defense and archetype posts, to rebuild those figures.
- `svg_doc(w, h, body, label, css='')`: the whole document, `<style>` = BASE_CSS + css, `role="img"` + `aria-label`.
- `esc(s)`: escape text for markup.
- `t(x, y, s, cls, size, anchor, weight, extra)`: one line of text.
- `tw(s, size, weight)`: rough rendered width of a string in px.
- `wrap(s, max_px, size, weight)`: lines that fit; breaks on plain spaces only (a `\u00a0` no-break space keeps "1.5 m" together).
- `head(title, sub)`: 18 px title at y 28 and 13 px subtitle at y 49.
- `rbar(x, y, w, h, r, cls)`: bar with only the far end rounded.
- `hatched(x, y, w, h, fill_cls, stroke_cls)`: hatched bar via clipPath (`<pattern>` is deleted by CD).
- `arrow(x0, y0, x1, y1)`: dashed shaft with a drawn triangular head (no marker needed).
- `swatch(x, y, cls, label)` / `legend(x, y, [(cls, label), ...])`: colour key; both return the x reached.
- `robot(cx, cy, side, fill_cls=None, label='T')`: robot marker, outlined (None) or filled with a halo.
- `Field(rules, x0, y0, S, xmax)`: top-down field from `web.scouting.field_rules.auto_rules(year)`, own wall at x = 0: `X(m)`, `Y(m)`, `w`, `h`, `rect()`, `base()` (carpet, trenches, bumps, hub), `outlines()`, `clip(id)`, `rules_on_top()` (zone lines, centre line).
- `problems(svg_text)` / `validate(svg)`: XML with an `<svg>` root, only elements CD keeps, no external references (`href`, `url()` that isn't `#id` or `data:`, `@import`), no `<script>`, no em dash. `validate` takes text or a path and raises `ValueError`.

**`anim.py`**: rules for animated figures (its docstring) and the checked writer
- `HMAX` (579), `REDUCED`: the prefers-reduced-motion rule `write()` adds to animated figures.
- `pct(t, loop)`: loop seconds as a keyframe percentage.
- `kf(name, [(t, 'css'), ...], loop)`: `@keyframes` from loop-second stops.
- `anim(cls, name, loop, timing, extra)`: `.cls{animation:name loop linear infinite both}`.
- `opacity_kf(name, spans, loop, fade, low, high)`: on inside (t_on, t_off) spans, faded edges, wraps across the loop end; reveals, dimming, per-state text copies.
- `move_kf(name, [(t, x, y[, timing]), ...], loop, origin)`: translate keyframes relative to the rest pose.
- `draw_on_kf(name, stops, loop, reset_at)`: stroke-dashoffset that draws a polyline in step with `move_kf(stops)`; returns (css, dash length).
- `ease(timing, u)`, `at(stops, t)`: where a `move_kf` track is at time t, for overlap checks before writing.
- `simplify(pts, tol)`: Douglas-Peucker in time; dense tracks to few keyframes.
- `cached_json(path, fn)`: cache a slow result as JSON; always returns the JSON round-trip (int keys become strings).
- `write(path, w, h, body, label, css='', data=None, allow_tall=False, max_kb=300)`: build, check, write `<stem>.svg` + `<stem>.json`, print size, KB and CD display width. Raises `ValueError` and writes nothing on: validate problems, SMIL, `on*`, `offset-path`/`path()`, anything the cleaner would delete, height > 579 at 800 wide, size > max_kb.

**`discourse.py`**: Discourse's SVG upload cleaner, stdlib only (expat + `xml.etree`)
- `ALLOWED_SVG_ELEMENTS` / `ALLOWED`: the 23 kept elements, case-sensitive.
- `clean(svg_text)`: the file as CD stores it.
- `census(svg_text)`: `Census(elements, attributes, style)`.
- `check(svg_text)`: `Check(keeps_all, lost_elements, attributes, style_same, removed, cleaned)`; `.summary()` is one line.
- `cd_display_size(w, h)`: the size a post draws it at. `full_width_max_height(w)`: tallest that still draws full width. `svg_size(text)`: from the viewBox.
- `parse(text)` / `serialize(root)`: names kept exactly as written (what XPath `name()` sees).

**`frames.py`**: `render(svg, times, scale)` seeks every CSS animation in headless Chrome and screenshots light, dark and reduced motion; `contact_sheet()`; `loop_of(svg_text)` reads the loop length. CLI below.

**`preview.py`**: `report(path)` (cleaner check, CD size, @keyframes, KB) and `page(rows, out)` (light/dark preview). CLI below.

**`example.py`**: `chart(out)` (static bars), `robot_path(out)` (animated field figure), `build(out)` (both). The template to copy.

## Commands

Run from the repo root with the project venv.

```bash
# build: the example, or your copy of it (copies need PYTHONPATH=.)
.venv/bin/python -m scripts.cd_graphics.example --out /tmp/cd_example
PYTHONPATH=. .venv/bin/python data/demo_reel/<post>/src/fig1.py --out data/demo_reel/<post>/anim

# frames: light_t*.png, dark_t*.png, reduced_*.png and contact sheets in frames/<stem>/ next to the SVG
.venv/bin/python -m scripts.cd_graphics.frames fig.svg 0 2.5 7             # chosen moments
.venv/bin/python -m scripts.cd_graphics.frames fig.svg --every 1           # whole loop (length read from the SVG)
.venv/bin/python -m scripts.cd_graphics.frames fig.svg --every 0.5 --loop 9 --scale 2 --out /tmp/f

# preview: cleaner report per file, cleaned copies in <dir>/cd_clean/, <dir>/cd_preview.html; exit 1 if the cleaner changes anything
.venv/bin/python -m scripts.cd_graphics.preview data/demo_reel/<post>/anim/
.venv/bin/python -m scripts.cd_graphics.preview a.svg b.svg --out /tmp/check

# tests (this file only: a full-suite run can disturb a live vLLM server)
.venv/bin/python -m pytest tests/test_cd_graphics.py -q
```

Look at the frames (mid-transition moments too), then open `cd_preview.html` in a browser and watch the
figures play at the size CD draws them. Each frames run starts its own Chrome on a port Chrome picks, so
several can run at once.

## What Chief Delphi does with an upload (verified on the live forum, Dec 2026)

- An uploaded SVG passes an allowlist cleaner and is then served unchanged inside an `<img>`.
- Kept elements, case-sensitive: circle, clipPath, defs, ellipse, feGaussianBlur, filter, g, line,
  linearGradient, marker, path, polygon, polyline, radialGradient, rect, stop, style, svg, text, textPath,
  tref, tspan, use.
- The cleaner removes everything else, children included. It also removes every `on*` attribute, and any
  `<use>` `href`/`xlink:href` that doesn't start with `#`.
- `<style>` is kept, so CSS `@keyframes` and `@media` (prefers-color-scheme, prefers-reduced-motion, width)
  work. SMIL, `<a>`, `<image>`, `foreignObject`, `mask`, `pattern`, `symbol` and `title` are deleted.
- Posts fit images into 690 x 500, scaled down only. An 800-wide figure needs a height of 579 or less to show
  at the full 690 px width (a posted 800 x 1123 heat map showed 356 px wide).
- No hover, no click, no script: it's an `<img>`. The animation starts when the image loads, usually before
  the reader scrolls to it, so every moment of an infinite loop must be readable.
- The forum palette declares `color-scheme`, which drives `prefers-color-scheme` inside the image: every
  colour needs a dark variant, which is what the theme classes give you.

## Rules for animated figures

The binding list is the `anim.py` docstring. In short:

1. CSS `@keyframes` in `<style>` only. No SMIL, script, hover or `offset-path`.
2. Animate `opacity`, `transform` and `stroke-dashoffset` only; colours stay on theme classes.
3. The base markup (no animation) is the complete, readable still. Reduced-motion readers, and any renderer
   that ignores CSS animation, see exactly that.
4. One loop length per figure, no `animation-delay`; keyframe percentages carry the timing.
5. Loop forever; every moment readable; no one-shot intros.
6. 800 wide, at most 579 tall.

## Lessons

From building the five animated defense figures:

- **A CSS transform replaces the element's `transform` attribute.** Position with an outer
  `<g transform="translate(...)">` and animate an inner `<g>` (see the marker in `example.py`).
- **Animate opacity, transform and stroke-dashoffset only.** Never keyframe a fill or stroke colour: the
  keyframe value is fixed, so dark mode breaks. Change colour by crossfading stacked copies that carry the
  theme classes.
- **CSS can't change text or animate a line's x1/y1.** Draw one text copy per state and crossfade them
  (`opacity_kf`). Don't draw tether lines between moving robots.
- **An orange/blue crossfade passes through a muddy purple.** Stagger it: fade the old copy out slightly
  before the new one comes in (`anim_fig2.py` uses 0.15 s each side).
- **One loop length per figure, no animation-delay**, so everything stays in sync. The base markup is the
  complete still: that is what prefers-reduced-motion readers and any non-animating renderer see.
- **Robot tracks: use the same replay the metric used.** An older export of the same match can be about
  1 m off (`anim_fig5.py` records its track source in the JSON).
- **`transform-box: fill-box`** (with `transform-origin`) to scale or rotate around an element's own box:
  progress bars, pulses.
- **Keep the source of every printed number in the JSON** (`write(..., data=...)`), with the loop timings.
- Element ids live in the image's own document, but keep them unique within a figure (`hatched()` numbers
  its clipPaths). Two keyframe stops closer than about 0.01 s can round to the same percentage.
- A polyline drawn on with `stroke-dasharray` exactly equal to its length leaves a round-cap dot at the far
  end while undrawn; `draw_on_kf` pads the dash by 2 px.
- Slow metric inputs (the defense metric took about 90 s per event) go through `cached_json`, which hands
  back the JSON shape on the first run too, so int dict keys are strings from the start.

## The cleaner copy

`discourse.py` re-implements `UploadCreator#clean_svg!` without lxml (the project venv has none). On Dec 10,
2026 it was compared with the lxml copy (`discourse_clean` in `data/cd_capability_test/make_kit.py`, run
under `/usr/bin/python3`) on the 6 test-kit SVGs (`t04_elements.svg` holds the forbidden elements) and the 5
posted defense figures: identical element census, attribute count, `<style>` text and canonical XML for all
11. Where they differ, the stdlib copy follows Nokogiri, not lxml: text that follows a removed element stays
(Nokogiri keeps sibling text nodes; lxml drops an element's tail with it). Both drop the XML declaration.

## Worked examples and findings

- `data/demo_reel/cd_defense/src/anim_fig1.py` .. `anim_fig5.py` (local, untracked): the five animated
  defense figures. fig1: robots acting out a definition on field cards; fig2: one field cycling three heat
  maps with tabs, a progress bar and a different reduced-motion layout; fig3: a real-time race strip on the
  metric's own start and finish lines; fig4: stacked bars re-ranking by type; fig5: a match replayed at 10x
  along real tracks with a playhead.
- `data/cd_capability_test/README.md`: what else a post can carry. iframes only from CD's allowlist
  (CodePen click-to-load embeds, Google Drive, maps, `widgets.lumynlabs.com`, which a CD admin added);
  animated WebP/AVIF uploads for video-like clips (much smaller than GIF; APNG over 512 KB becomes a still
  JPEG); the CodePen embed for anything interactive; and what hosting our own widgets would need (our domain
  on CD's iframe allowlist).
