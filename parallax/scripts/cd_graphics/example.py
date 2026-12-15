"""Template for a new Chief Delphi figure. Copy it next to the post's other assets
(data/demo_reel/<post>/src/) and swap the made-up numbers for a metric result.

    .venv/bin/python -m scripts.cd_graphics.example --out /tmp/cd_example
    PYTHONPATH=. .venv/bin/python data/demo_reel/<post>/src/fig1.py --out data/demo_reel/<post>/anim   (a copy)
    .venv/bin/python -m scripts.cd_graphics.frames /tmp/cd_example/example_robot_path.svg --every 1
    .venv/bin/python -m scripts.cd_graphics.preview /tmp/cd_example

Writes two figures, each with a JSON of every number it prints:
  example_chart.svg       static and theme-aware: a few labelled bars.
  example_robot_path.svg  animated: a robot marker drives a short path on the 2026 field, its trail
                          draws on, the leg it is on is highlighted under the field and a progress bar
                          runs; the base markup (what reduced-motion readers see) is the finished drive.
Every number here is MADE UP and the figures say "example". A real figure reads its numbers from a
metric (cache slow ones with anim.cached_json) and its tracks from the replay the metric used.
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path

from scripts.cd_graphics.anim import anim, draw_on_kf, kf, move_kf, opacity_kf, simplify, write
from scripts.cd_graphics.svg import W, Field, head, legend, rbar, robot, t, theme_css

PALETTE = {"acc": ("fill:#f47230", "fill:#e76624"), "accs": ("stroke:#f47230", "stroke:#e76624")}


# ------------------------------------------------------------------ 1. static chart
def chart(out):
    rows = [("Robot A", 17.5), ("Robot B", 14.0), ("Robot C", 12.5), ("Robot D", 9.0), ("Robot E", 6.5)]
    pick = "Robot B"
    b = [head("Example chart: fuel scored per match", "Made-up numbers for five made-up robots. One is highlighted.")]
    lg, _ = legend(20, 78, [("acc", "highlighted robot"), ("muted", "other robots")])
    b.append(lg)
    X0, X1, vmax = 100, W - 90, 20.0
    xs = lambda v: X0 + v / vmax * (X1 - X0)  # noqa: E731
    y0, rh, bh = 98, 34, 20
    yb = y0 + rh * len(rows)
    for v in range(0, 21, 5):
        b.append(f'<line x1="{xs(v):.1f}" y1="{y0 - 6}" x2="{xs(v):.1f}" y2="{yb}" class="grid" stroke-width="1"/>')
        b.append(t(xs(v), yb + 17, v, "ink2", 11.5, "middle"))
    printed = {}
    for i, (name, v) in enumerate(rows):
        y = y0 + i * rh + (rh - bh) / 2
        printed[name] = f"{v:.1f}"
        b.append(t(X0 - 10, y + bh - 5, name, "ink", 13, "end", 700 if name == pick else 400))
        b.append(rbar(X0, y, xs(v) - X0, bh, 4, "acc" if name == pick else "muted"))
        b.append(t(xs(v) + 7, y + bh - 5, printed[name], "ink", 12.5))
    b.append(f'<line x1="{X0}" y1="{y0 - 6}" x2="{X0}" y2="{yb}" class="rule" stroke-width="1.2"/>')
    b.append(t((X0 + X1) / 2, yb + 37, "fuel per match (example)", "ink2", 12.5, "middle"))
    b.append(t(20, yb + 62, "Example figure from scripts/cd_graphics/example.py: every number on it is made up.", "ink2", 12))
    return write(Path(out) / "example_chart.svg", W, yb + 72, "".join(b),
                 "Example bar chart of made-up fuel per match for five robots, Robot B highlighted",
                 theme_css(PALETTE),
                 {"note": "made-up demo numbers (toolkit example)", "highlight": pick, "axis_max": vmax,
                  "rows": [{"label": n, "value": v, "printed": printed[n]} for n, v in rows]})


# ------------------------------------------------------------------ 2. animated field figure
LOOP = 9.0          # one loop for every animation in the figure (no delays)
GO = 0.5            # robot leaves the start
PAUSE = 1.0         # stopped at the pick-up point
FADE_AT = 8.1       # end of the hold on the finished drive: marker, trail and bar fade out
RESET = 8.45        # hidden: marker and trail jump back to the start
SPEED = 3.2         # m/s, made up
SIDE_M = 0.9        # robot marker side, to scale
OUT_LEG = [(1.3, 2.3), (3.3, 2.5), (5.9, 2.5), (7.2, 2.9), (7.5, 3.9)]       # metres, own wall at x = 0
HOME_LEG = [(7.5, 3.9), (7.2, 5.1), (5.9, 5.55), (3.3, 5.55), (1.6, 5.4)]    # over the bumps, not the hub


def spline(pts, n=16):
    """Catmull-Rom through the waypoints, n samples per segment: a stand-in for a dense real track."""
    P = [pts[0], *pts, pts[-1]]
    out = []
    for i in range(1, len(P) - 2):
        for k in range(n):
            u = k / n
            out.append(tuple(0.5 * (2 * b + (c - a) * u + (2 * a - 5 * b + 4 * c - d) * u * u + (3 * b - a - 3 * c + d) * u ** 3)
                             for a, b, c, d in zip(P[i - 1], P[i], P[i + 1], P[i + 2])))
    return out + [pts[-1]]


def timed(pts, t0):
    """[(t, x, y)] at SPEED along the samples, starting at t0; and the leg length in metres."""
    out, d = [(t0, *pts[0])], 0.0
    for p, q in zip(pts, pts[1:]):
        d += math.dist(p, q)
        out.append((t0 + d / SPEED, *q))
    return out, d


def robot_path(out):
    from web.scouting.field_rules import auto_rules
    R = auto_rules(2026)
    S = (W - 40) / R.field_m[0]
    F = Field(R, 20, 70, S)
    px = lambda tr: [(tt, F.X(x), F.Y(y)) for tt, x, y in tr]  # noqa: E731
    leg1, d1 = timed(spline(OUT_LEG), GO)
    T1 = leg1[-1][0]
    T2 = T1 + PAUSE
    leg2, d2 = timed(spline(HOME_LEG), T2)
    ARRIVE = leg2[-1][0]
    assert ARRIVE < FADE_AT - 1.5, "keep a readable hold on the finished drive"
    stops = simplify(px(leg1), 0.4) + simplify(px(leg2), 0.4)        # dense track -> few keyframes
    start, end = stops[0][1:], stops[-1][1:]
    css = [theme_css(PALETTE)]
    b = [head("Example: one robot's drive, out and back over the bumps",
              "Made-up path on the 2026 field, own wall on the left. The trail draws on as the robot drives.")]
    b.append(F.base() + F.rules_on_top())
    for x, y, s in ((4.63, 1.95, "bump"), (4.63, 6.15, "bump"), (4.63, 4.0, "hub")):
        b.append(t(F.X(x), F.Y(y) + 3.5, s, "ink2", 10.5, "middle"))
    side = SIDE_M * S
    for (x, y), s, dx, dy, anchor in ((OUT_LEG[0], "start", 0, side / 2 + 15, "middle"),
                                      (OUT_LEG[-1], "pick up", side / 2 + 8, 4, "start"),
                                      (HOME_LEG[-1], "home", 0, -side / 2 - 8, "middle")):
        b.append(t(F.X(x) + dx, F.Y(y) + dy, s, "ink2", 12, anchor))

    # trail: draws on under the marker (same stops), fades out after the hold, resets while hidden.
    # Two animations = two elements: opacity on the <g>, stroke-dashoffset on the polyline.
    trail_kf, L = draw_on_kf("ktrail", stops, LOOP, reset_at=RESET)
    css += [trail_kf, anim("trail", "ktrail", LOOP),
            opacity_kf("ktrailo", [(0, FADE_AT)], LOOP, fade=0.3), anim("trailo", "ktrailo", LOOP)]
    pts = " ".join(f"{x:.1f},{y:.1f}" for _, x, y in stops)
    b.append(f'<g class="trailo"><polyline points="{pts}" class="accs trail" fill="none" stroke-width="3" '
             f'stroke-linecap="round" stroke-linejoin="round" stroke-opacity="0.85" stroke-dasharray="{L} {L}"/></g>')

    # marker: the outer <g transform> puts it at its rest pose (home: the still shows the finished
    # drive); the inner <g> carries the CSS translate (a CSS transform would REPLACE the attribute),
    # and the innermost <g> fades it out after the hold and back in at the start.
    css += [move_kf("kmove", [(0, *start), *stops, (RESET, *end), (RESET + 0.01, *start)], LOOP, origin=end),
            anim("mv", "kmove", LOOP),
            opacity_kf("kmvo", [(0, FADE_AT)], LOOP, fade=0.3), anim("mvo", "kmvo", LOOP)]
    b.append(f'<g transform="translate({end[0]:.1f},{end[1]:.1f})"><g class="mv"><g class="mvo">'
             f'{robot(0, 0, side, "acc", "R")}</g></g></g>')

    # legs under the field: the one being driven is full ink, the others dimmed. Base markup (and the
    # hold at the end of the loop) = all three at full strength.
    ly = F.y0 + F.h + 26
    legs = [("1  Out over the bump", [(RESET - LOOP, T1)]), ("2  Pick up fuel", [(T1, T2)]),   # spans wrap
            ("3  Home over the other bump", [(T2, ARRIVE)])]
    for i, (s, spans) in enumerate(legs):
        css += [opacity_kf(f"kleg{i}", spans + [(ARRIVE, FADE_AT)], LOOP, fade=0.2, low=0.35),
                anim(f"leg{i}", f"kleg{i}", LOOP)]
        b.append(f'<g class="leg{i}">{t(20 + i * 250, ly, s, "ink", 13, weight=600)}</g>')

    # progress bar: scaleX from its own left edge (transform-box: fill-box). Base markup = full.
    by = ly + 14
    css += [kf("kbar", [(0, "transform:scaleX(0);opacity:1"), (GO, "transform:scaleX(0);opacity:1"),
                        (ARRIVE, "transform:scaleX(1);opacity:1"), (FADE_AT, "transform:scaleX(1);opacity:1"),
                        (FADE_AT + 0.3, "transform:scaleX(1);opacity:0"), (RESET, "transform:scaleX(0);opacity:0"),
                        (RESET + 0.25, "transform:scaleX(0);opacity:1"), (LOOP, "transform:scaleX(0);opacity:1")], LOOP),
            anim("bar", "kbar", LOOP, extra="transform-box:fill-box;transform-origin:0 50%;")]
    b.append(f'<rect x="20" y="{by}" width="{W - 40}" height="4" rx="2" class="grid" fill="none" stroke-width="1"/>'
             f'<rect x="20" y="{by}" width="{W - 40}" height="4" rx="2" class="acc bar"/>')
    b.append(t(20, by + 20, "0 s", "ink2", 11.5) + t(W - 20, by + 20, f"{ARRIVE - GO:.1f} s, home", "ink2", 11.5, "end"))
    b.append(t(20, by + 44, f"Made-up path and timing (toolkit example), {SPEED:g} m/s, robot drawn to scale.", "ink2", 12))
    H = by + 54
    data = {"note": "made-up path and numbers (toolkit example)", "loop_s": LOOP, "go_s": GO,
            "pickup_s": [round(T1, 3), round(T2, 3)], "home_s": round(ARRIVE, 3), "fade_at_s": FADE_AT,
            "reset_s": RESET, "speed_mps": SPEED, "out_leg_m": round(d1, 2), "home_leg_m": round(d2, 2),
            "printed": {"drive_s": f"{ARRIVE - GO:.1f} s", "speed": f"{SPEED:g} m/s"},
            "waypoints_m": {"out": OUT_LEG, "home": HOME_LEG}, "field_scale_px_per_m": round(S, 3),
            "keyframes": len(stops), "trail_px": L}
    return write(Path(out) / "example_robot_path.svg", W, H, "".join(b),
                 "Example animation: a robot marker drives out over one bump, picks up fuel and comes home over "
                 "the other, on a top-down 2026 field; made-up path", "".join(css), data)


def build(out):
    """Write both example figures (+ JSON) into out; returns their paths."""
    return [chart(out), robot_path(out)]


def main(argv=None):
    ap = argparse.ArgumentParser(description="Write the two cd_graphics example figures.")
    ap.add_argument("--out", required=True, help="folder for the SVGs and JSON")
    build(ap.parse_args(argv).out)


if __name__ == "__main__":
    main()
