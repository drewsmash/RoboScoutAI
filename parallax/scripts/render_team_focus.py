#!/usr/bin/env python
"""Team-focus HUD render: the app's replay HUD (web/hud_render.draw_frame) at
30 fps with one team spotlighted and a tracking / shot / pass timeline strip.

    .venv/bin/python scripts/render_team_focus.py --replay 7c5b3118 --team 254
    .venv/bin/python scripts/render_team_focus.py --replay 7c5b3118 --team 254 \
        --t0 20 --t1 26 --stills         # quick check: a few PNGs, no video

What is drawn, on top of the normal replay HUD:
  - robot overlays (boxes, masks, field-map dots) are the 10 Hz tracker output,
    linearly interpolated between consecutive processed frames so they move at
    the output rate (a held box lags a 6 m/s robot by up to 0.3 m);
  - the 60 Hz airborne-ball layer (gold = hub shot, orange = ambiguous shooter,
    cyan = pass) is evaluated at every output frame;
  - the focus team gets corner brackets + a callout in the main view, a ring on
    the field map, and white halos on the ball trails attributed to it;
  - a bottom strip: the team's state (tracked / coasting / not labelled),
    running hub-shot / pass counts, and a whole-match timeline with the team's
    tracking state, shot and pass ticks, and a playhead.

Reads only the replay folder (meta.json, draw.jsonl.gz, floor_fuel.json.gz) and
the source video; writes one mp4 (source audio muxed in). CPU only.
"""
from __future__ import annotations

import argparse
import bisect
import json
import sqlite3
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from web import hud_draw, hud_labels, hud_render  # noqa: E402

FONT = cv2.FONT_HERSHEY_SIMPLEX
GOLD = (0, 215, 255)
WHITE = (245, 245, 245)
AMBER = (0, 170, 255)
CYAN = (255, 235, 70)
MAGENTA = (255, 80, 255)
STRIP_H = 132
STATE_COL = {"visible": (70, 200, 90), "coasting": (0, 165, 255), None: (50, 45, 150)}


# ---------------------------------------------------------------- setup

def resolve_replay(prefix: str, db_path: Path) -> str:
    con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=30)
    try:
        rows = con.execute("SELECT id FROM replays WHERE id LIKE ?", (prefix + "%",)).fetchall()
    finally:
        con.close()
    if len(rows) != 1:
        raise SystemExit(f"replay prefix {prefix!r} matches {len(rows)} replays")
    return rows[0][0]


def build_ctx(replay_id: str, db_path: Path, fuel_path: Path | None = None) -> SimpleNamespace:
    """The same render context web/hud_render.render_replay builds (draw-list
    replays only), plus the replay row, meta frames and draw lines."""
    from web import database
    from web.field.field_model import FieldModel
    from web.field.radar import Radar

    row = database.get_replay_sync(replay_id, str(db_path))
    out_dir = Path(row["meta_path"]).parent
    meta = json.loads(Path(row["meta_path"]).read_text())
    summary, frames = meta.get("summary") or {}, meta.get("frames") or []
    static = summary.get("hud_static")
    draw_path = out_dir / "draw.jsonl.gz"
    if not static or not draw_path.is_file():
        raise SystemExit("replay has no draw list (recorded before hud_post_render)")
    src = row["source_video_path"]
    cap = cv2.VideoCapture(str(src))
    vw = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    vh = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    src_fps = float(cap.get(cv2.CAP_PROP_FPS) or 60.0)
    cap.release()

    warnings: list = []
    corr_rows = database.get_slot_corrections_sync(replay_id, str(db_path))
    corrections = hud_labels.effective_corrections(corr_rows)
    corr_by_label = {hud_draw.slot_label(s): c for s, c in corrections.items()}
    event_key = row.get("event_key") or static.get("event_key")
    wire_cal, wire_segments = None, []
    if static.get("field_wireframe_overlay"):
        wire_cal = hud_render._main_calibration(event_key, static.get("camera"),
                                                static.get("calibration_version"),
                                                row.get("match_key"), warnings)
        if static.get("calibration_segments"):
            wire_segments = hud_render._segment_calibrations(
                event_key, static.get("camera"), static["calibration_segments"], warnings)
    season = static.get("field_season")
    if not season:
        from web.field.season import layout_for_event
        season = layout_for_event(event_key) or hud_render.DEFAULT_FIELD_SEASON
    field_model = FieldModel.load(season)
    radar = Radar(field_model.length_m, field_model.width_m, field_model=field_model)
    if static.get("reference_paths"):
        radar.set_reference_paths([SimpleNamespace(**r) for r in static["reference_paths"]])
    overhead_height = int(static.get("overhead_height") or int(vh * hud_render.OVERHEAD_CROP_RATIO))
    cal_sz = tuple(wire_cal.image_size) if wire_cal is not None else None
    fuel_dir = out_dir
    if fuel_path is not None:   # an offline floor_fuel_run output instead of the replay's own
        import tempfile
        fuel_dir = Path(tempfile.mkdtemp(prefix="team_focus_fuel_"))
        (fuel_dir / "floor_fuel.json.gz").symlink_to(Path(fuel_path).resolve())
    fuel_lookup = hud_render._load_floor_fuel_lookup(
        fuel_dir, source_fps=src_fps, main_size=(vw, overhead_height), cal_size=cal_sz)
    ctx = SimpleNamespace(
        flags=hud_draw.flags_from_dict(static.get("flags")),
        overhead_height=overhead_height, views=static.get("views") or [],
        ocr_regions=static.get("ocr_regions") or {}, wire_cal=wire_cal,
        field_model=field_model, radar=radar, approx=False, phantoms=0,
        floor_fuel_lookup=fuel_lookup,
        roster_alliance=hud_labels.roster_alliance_map(row.get("blue_teams"),
                                                       row.get("red_teams")),
        wire_segments=wire_segments,
        camera_gaps={c: [(int(a), int(b)) for a, b in g]
                     for c, g in (static.get("camera_gaps") or {}).items()},
        panel_max_width=int(static.get("panel_max_width") or hud_draw.PANEL_MAX_WIDTH))
    return SimpleNamespace(row=row, out_dir=out_dir, summary=summary, frames=frames,
                           lines=hud_render.load_draw_list(draw_path), ctx=ctx,
                           corr_by_label=corr_by_label, src=src, src_fps=src_fps,
                           warnings=warnings)


# ---------------------------------------------------------------- per-frame helpers

def _lerp_entries(ea, eb, t: float) -> list:
    """Draw-list robot entries of line A moved a fraction ``t`` toward the
    same slot's entry in line B (box lerp, mask shifted with the box centre).
    Entries without a partner (or that change ghost state) are held."""
    by_slot = {e.get("slot"): e for e in eb or () if e.get("slot")}
    out = []
    for e in ea or ():
        f = by_slot.get(e.get("slot")) if e.get("slot") else None
        if f is None or bool(f.get("ghost")) != bool(e.get("ghost")):
            out.append(e)
            continue
        a, b = e["box"], f["box"]
        box = [a[i] + (b[i] - a[i]) * t for i in range(4)] + list(a[4:])
        e2 = dict(e, box=box)
        if e.get("mask_poly"):
            dx = ((box[0] + box[2]) - (a[0] + a[2])) / 2.0
            dy = ((box[1] + box[3]) - (a[1] + a[3])) / 2.0
            e2["mask_poly"] = [[p[0] + dx, p[1] + dy] for p in e["mask_poly"]]
        out.append(e2)
    return out


def interp_line(la: dict, lb: dict | None, t: float, c: int) -> dict:
    line = dict(la, frame_num=c)
    if lb is None or t <= 0.0:
        return line
    line["main"] = _lerp_entries(la.get("main"), lb.get("main"), t)
    corners_b = lb.get("corners") or {}
    line["corners"] = {v: _lerp_entries(es, corners_b.get(v), t)
                       for v, es in (la.get("corners") or {}).items()}
    rb = {r.get("slot"): r for r in lb.get("radar") or () if r.get("slot")}
    radar = []
    for r in la.get("radar") or ():
        q = rb.get(r.get("slot"))
        if q is not None and r.get("pos") and q.get("pos"):
            pos = [r["pos"][i] + (q["pos"][i] - r["pos"][i]) * t for i in range(2)]
            r = dict(r, pos=pos, trail=list(r.get("trail") or ()) + [pos])
        radar.append(r)
    line["radar"] = radar
    return line


def slot_team(slot, rows_by_slot, corr_by_label):
    row = rows_by_slot.get(slot)
    if row is None:
        return None
    return hud_labels.final_label(row.get("team_number"), row.get("confirmed"),
                                  corr_by_label.get(slot))[0]


class SpotRadar:
    """Radar proxy: the normal field map plus a ring on the focus team."""

    def __init__(self, radar, team: str):
        self._r, self._team = radar, team

    def __getattr__(self, name):
        return getattr(self._r, name)

    def render(self, tracks, **kw):
        img = self._r.render(tracks, **kw)
        for t in tracks:
            if t.team == self._team:
                x, y = (int(round(v)) for v in self._r.field_to_pixel(t.pos))
                col = GOLD if t.state == "visible" else AMBER
                cv2.circle(img, (x, y), 17, (20, 20, 20), 5, cv2.LINE_AA)
                cv2.circle(img, (x, y), 17, col, 2, cv2.LINE_AA)
        return img


def draw_spotlight(img, box, team: str, ghost: bool) -> None:
    x1, y1, x2, y2 = (int(round(v)) for v in box[:4])
    pad = 8
    x1, y1, x2, y2 = x1 - pad, y1 - pad, x2 + pad, y2 + pad
    col = AMBER if ghost else GOLD
    L = max(14, int(0.25 * min(x2 - x1, y2 - y1)))
    for (cx, cy, sx, sy) in ((x1, y1, 1, 1), (x2, y1, -1, 1), (x1, y2, 1, -1), (x2, y2, -1, -1)):
        for c, th in (((15, 15, 15), 6), (col, 3)):
            cv2.line(img, (cx, cy), (cx + sx * L, cy), c, th, cv2.LINE_AA)
            cv2.line(img, (cx, cy), (cx, cy + sy * L), c, th, cv2.LINE_AA)
    text = f"{team} coast" if ghost else team
    (tw, th), _ = cv2.getTextSize(text, FONT, 0.85, 2)
    cx = (x1 + x2) // 2
    bx0, by1 = cx - tw // 2 - 9, max(th + 14, y1 - 30)
    bx0 = max(2, min(img.shape[1] - tw - 20, bx0))
    cv2.rectangle(img, (bx0, by1 - th - 12), (bx0 + tw + 18, by1), (18, 18, 22), -1)
    cv2.rectangle(img, (bx0, by1 - th - 12), (bx0 + tw + 18, by1), col, 2)
    cv2.putText(img, text, (bx0 + 9, by1 - 7), FONT, 0.85, col, 2, cv2.LINE_AA)
    cv2.line(img, (cx, by1), (cx, y1), col, 2, cv2.LINE_AA)


def ball_colour(b: dict):
    if b.get("kind") == "passing" and not b.get("hub_bound"):
        return CYAN
    if b.get("hub_bound") and not b.get("ambiguous"):
        return (0, 235, 255)
    if b.get("hub_bound"):
        return (0, 145, 255)
    return (180, 220, 180)


def halo_team_balls(img, ball_hud: dict | None, team: str) -> str | None:
    """Re-draw the team's active ball trails with a white halo; returns
    "SHOOTING" / "PASSING" when one is in the air."""
    if not ball_hud:
        return None
    sx, sy = float(ball_hud.get("scale_x", 1.0)), float(ball_hud.get("scale_y", 1.0))
    action = None
    for b in ball_hud.get("active_balls") or ():
        # hub rule (robot behind its hub): magenta ring + label at the ball head
        if b.get("hub_rule") and len(b.get("pts") or ()) >= 2:
            pts = b["pts"]
            n = max(2, min(len(pts), int(round(float(b.get("progress", 1.0)) * len(pts)))))
            hx, hy = int(pts[n - 1][0] * sx), int(pts[n - 1][1] * sy)
            cv2.circle(img, (hx, hy), 12, (15, 15, 15), 4, cv2.LINE_AA)
            cv2.circle(img, (hx, hy), 12, WHITE, 2, cv2.LINE_AA)
            if b.get("show_tag"):
                cv2.putText(img, f"{b.get('robot')} behind hub", (hx + 13, hy - 8), FONT, 0.45,
                            (15, 15, 15), 4, cv2.LINE_AA)
                cv2.putText(img, f"{b.get('robot')} behind hub", (hx + 13, hy - 8), FONT, 0.45,
                            WHITE, 1, cv2.LINE_AA)
    for b in ball_hud.get("active_balls") or ():
        if str(b.get("robot")) != team or len(b.get("pts") or ()) < 2:
            continue
        if b.get("kind") == "airborne" and not b.get("hub_bound"):
            continue    # failed the pass gate: neither a shot nor a pass
        pts = np.array([[p[0] * sx, p[1] * sy] for p in b["pts"]], np.int32)
        n = max(2, min(len(pts), int(round(float(b.get("progress", 1.0)) * len(pts)))))
        seg = pts[:n]
        rc = ball_hud.get("robot_colors") or {}
        col = rc.get(team) or ball_colour(b)
        if rc and b.get("kind") == "passing" and not b.get("hub_bound"):
            hud_draw._dashed_polyline(img, seg, WHITE, 6)
            hud_draw._dashed_polyline(img, seg, col, 3)
        else:
            cv2.polylines(img, [seg], False, WHITE, 6, cv2.LINE_AA)
            cv2.polylines(img, [seg], False, col, 3, cv2.LINE_AA)
        cv2.circle(img, tuple(int(v) for v in seg[-1]), 7, WHITE, -1, cv2.LINE_AA)
        cv2.circle(img, tuple(int(v) for v in seg[-1]), 5, col, -1, cv2.LINE_AA)
        action = "PASSING" if b.get("kind") == "passing" else (action or "SHOOTING")
    return action


# ---------------------------------------------------------------- strip

class Strip:
    """Static timeline image (built once) + per-frame text and playhead."""

    def __init__(self, width: int, team: str, frames: list, corr_by_label: dict,
                 events: list, periods: list, c0: int, c1: int, src_fps: float):
        self.w, self.team, self.c0, self.c1, self.fps = width, team, c0, c1, src_fps
        self.x0, self.x1 = 600, width - 24
        self.base = np.full((STRIP_H, width, 3), (20, 16, 14), np.uint8)
        cv2.line(self.base, (0, 0), (width, 0), (80, 80, 80), 1)
        b = self.base
        # tracking state per processed frame
        self.fns, self.state_cum = [], []
        tracked = visible = 0
        prev_x = None
        for i, f in enumerate(frames):
            fn = f.get("frame_num")
            if fn is None:
                continue
            rows = {r.get("slot"): r for r in f.get("robots") or ()}
            st = None
            for slot, r in rows.items():
                if slot_team(slot, rows, corr_by_label) == team:
                    st = r.get("state") or "visible"
                    break
            tracked += st is not None
            visible += st == "visible"
            self.fns.append(int(fn))
            self.state_cum.append((tracked, visible, st))
            x = self.x(fn)
            if c0 <= fn <= c1:
                xa = prev_x if prev_x is not None else x
                cv2.rectangle(b, (xa, 58), (max(xa, x), 80),
                              STATE_COL.get(st, STATE_COL["coasting"]), -1)
                prev_x = x
        n = max(1, len(self.fns))
        self.match_tracked, self.match_visible = tracked / n, visible / n
        # period bands
        for p in periods:
            xa, xb = self.x(p["start_frame"]), self.x(p["end_frame"])
            cv2.rectangle(b, (xa, 84), (xb, 90), (110, 110, 110), -1)
            cv2.putText(b, p.get("label", "").upper(), (xa + 3, 104), FONT, 0.42,
                        (170, 170, 170), 1, cv2.LINE_AA)
        # shot / pass ticks
        self.ev_t, self.ev_cum = [], []
        hub = clean = passes = other = 0
        hidden_n = 0
        self.hidden_cum = []
        for e in events:
            fn = float(e["t_launch"]) * src_fps
            x = self.x(fn)
            m = int(e.get("mult") or 1)
            if e.get("kind") == "passing":
                passes += m
                cv2.line(b, (x, 42), (x, 54), CYAN, 1)
            elif e.get("hub_bound"):
                hub += m
                clean += m if not e.get("ambiguous") else 0
                behind = team in (e.get("hidden") or ())
                hidden_n += m if behind else 0
                cv2.line(b, (x, 20), (x, 38), MAGENTA if behind else GOLD, 2)
            else:
                other += m
                cv2.line(b, (x, 28), (x, 38), (150, 190, 150), 1)
            self.ev_t.append(float(e["t_launch"]))
            self.ev_cum.append((hub, clean, passes, other))
            self.hidden_cum.append(hidden_n)
        self.totals = (hub, clean, passes, other)
        for y, lab, col in ((31, "hub shots", GOLD), (51, "passes", CYAN),
                            (73, "tracked", (200, 200, 200))):
            cv2.putText(b, lab, (self.x0 - 74, y), FONT, 0.4, col, 1, cv2.LINE_AA)
        legend = ("bar: green = tracked & seen, amber = coasting (predicted), dark red = "
                  f"{team} not labelled | magenta tick / white ring = hub rule (behind its hub) "
                  "| robot overlay = 10 Hz tracker, interpolated")
        cv2.putText(b, legend, (self.x0, 124), FONT, 0.4, (150, 150, 150), 1, cv2.LINE_AA)

    def x(self, fn) -> int:
        f = (float(fn) - self.c0) / max(1.0, float(self.c1 - self.c0))
        return int(round(self.x0 + min(1.0, max(0.0, f)) * (self.x1 - self.x0)))

    def render(self, c: int, action: str | None) -> np.ndarray:
        img = self.base.copy()
        k = bisect.bisect_right(self.fns, c) - 1
        tracked, visible, st = self.state_cum[k] if k >= 0 else (0, 0, None)
        j = bisect.bisect_right(self.ev_t, c / self.fps) - 1
        hub, clean, passes, other = self.ev_cum[j] if j >= 0 else (0, 0, 0, 0)
        behind = self.hidden_cum[j] if j >= 0 else 0
        cv2.putText(img, f"TEAM {self.team}", (16, 38), FONT, 1.05, WHITE, 2, cv2.LINE_AA)
        lab = {"visible": "TRACKED", "coasting": "COASTING"}.get(st, "NOT LABELLED")
        col = STATE_COL.get(st, STATE_COL["coasting"]) if st else (70, 70, 210)
        cv2.rectangle(img, (200, 14), (200 + 150, 44), col, -1)
        cv2.putText(img, lab, (208, 36), FONT, 0.58, (15, 15, 15), 2, cv2.LINE_AA)
        if action:
            acol = CYAN if action == "PASSING" else GOLD
            cv2.rectangle(img, (360, 14), (360 + 128, 44), acol, -1)
            cv2.putText(img, action, (368, 36), FONT, 0.58, (15, 15, 15), 2, cv2.LINE_AA)
        cv2.putText(img, f"hub {hub:3d} ({clean} clean, {behind} behind hub)  pass {passes:3d}",
                    (16, 72), FONT, 0.52, (230, 230, 230), 1, cv2.LINE_AA)
        n = max(1, k + 1)
        cv2.putText(img, f"labelled {tracked / n:4.0%} so far  (match {self.match_tracked:.0%}, "
                    f"seen {self.match_visible:.0%})", (16, 100), FONT, 0.5,
                    (190, 190, 190), 1, cv2.LINE_AA)
        x = self.x(c)
        cv2.line(img, (x, 12), (x, 92), WHITE, 2)
        cv2.putText(img, f"{c / self.fps:5.1f}s", (min(x + 4, self.w - 60), 14), FONT, 0.38,
                    WHITE, 1, cv2.LINE_AA)
        return img


# ---------------------------------------------------------------- main

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--replay", required=True, help="replay id (or unique prefix)")
    ap.add_argument("--team", required=True)
    ap.add_argument("--fps", type=float, default=30.0)
    ap.add_argument("--t0", type=float, help="start, source-video seconds")
    ap.add_argument("--t1", type=float, help="end, source-video seconds")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--stills", action="store_true", help="write PNGs every 0.5 s, no video")
    ap.add_argument("--crf", type=int, default=20)
    ap.add_argument("--db", type=Path, default=REPO / "frc_scorer.db")
    ap.add_argument("--floor-fuel", type=Path,
                    help="floor_fuel.json.gz to draw instead of the replay's own "
                         "(e.g. a scripts/floor_fuel_run.py output)")
    a = ap.parse_args(argv)

    rid = resolve_replay(a.replay, a.db)
    R = build_ctx(rid, a.db, a.floor_fuel)
    team = str(a.team)
    ctx, frames, lines = R.ctx, R.frames, R.lines
    ctx.radar = SpotRadar(ctx.radar, team)
    base_lookup = ctx.floor_fuel_lookup
    memo: dict = {}

    def lookup(fn: int):
        if memo.get("k") != fn:
            memo["k"], memo["v"] = fn, base_lookup(fn) if base_lookup else None
        return memo["v"]
    ctx.floor_fuel_lookup = lookup if base_lookup else None

    order = sorted((int(f["frame_num"]), i) for i, f in enumerate(frames)
                   if f.get("frame_num") is not None)
    fns = [fn for fn, _ in order]
    nominal = int(np.median(np.diff(fns))) if len(fns) > 1 else 6
    c0 = max(fns[0], int(round(a.t0 * R.src_fps))) if a.t0 is not None else fns[0]
    c1 = min(fns[-1], int(round(a.t1 * R.src_fps))) if a.t1 is not None else fns[-1]
    step = max(1, int(round(R.src_fps / a.fps)))
    out_fps = R.src_fps / step

    from web.field.floor_fuel import load_floor_fuel
    ff = load_floor_fuel(a.floor_fuel or (R.out_dir / "floor_fuel.json.gz"))
    events = sorted((e for e in (ff.get("ball_tracking") or {}).get("events") or ()
                     if str(e.get("robot")) == team), key=lambda e: float(e["t_launch"]))

    match_key = R.row.get("match_key") or rid[:8]
    out = a.out or REPO / "data" / "demo_reel" / "team_focus" / f"{match_key}_{team}.mp4"
    out.parent.mkdir(parents=True, exist_ok=True)
    stills_dir = out.with_suffix("") if a.stills else None
    if stills_dir:
        stills_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(R.src))
    cap.set(cv2.CAP_PROP_POS_FRAMES, c0)
    strip = None
    enc = None
    t_start = time.perf_counter()
    n_out = 0
    still_every = max(1, int(round(out_fps * 0.5)))
    c = c0
    try:
        while c <= c1:
            ok, img = cap.read()
            if not ok:
                break
            k = bisect.bisect_right(fns, c) - 1
            if k < 0:
                k = 0
            fa, ia = order[k]
            mf = frames[ia]
            la = lines.get(int(mf.get("i", ia)))
            if la is not None and la.get("frame_num") not in (None, fa):
                la = None
            lb, t = None, 0.0
            if la is not None and k + 1 < len(order):
                fb, ib = order[k + 1]
                if fb - fa <= 2 * nominal:
                    lb = lines.get(int(frames[ib].get("i", ib)))
                    if lb is not None and lb.get("frame_num") not in (None, fb):
                        lb = None
                    t = (c - fa) / float(fb - fa)
            line = interp_line(la, lb, t, c) if la is not None else None
            rows_by_slot = {r.get("slot"): r for r in mf.get("robots") or []}
            composed = hud_render.draw_frame(img, line, rows_by_slot, R.corr_by_label,
                                             ctx, frame_num=c)
            for e in (line or {}).get("main") or ():
                if slot_team(e.get("slot"), rows_by_slot, R.corr_by_label) == team:
                    draw_spotlight(composed, e["box"], team, bool(e.get("ghost")))
            fuel = lookup(c) if base_lookup else None
            action = halo_team_balls(composed, (fuel or {}).get("ball_hud"), team)
            if strip is None:
                strip = Strip(composed.shape[1], team, frames, R.corr_by_label, events,
                              R.summary.get("periods") or [], c0, c1, R.src_fps)
            frame = np.vstack([composed, strip.render(c, action)])
            if stills_dir:
                if n_out % still_every == 0:
                    cv2.imwrite(str(stills_dir / f"t{c / R.src_fps:07.2f}.jpg"), frame,
                                [cv2.IMWRITE_JPEG_QUALITY, 88])
            else:
                if enc is None:
                    h, w = frame.shape[:2]
                    ss = c0 / R.src_fps
                    dur = (c1 - c0) / R.src_fps
                    enc = subprocess.Popen(
                        ["ffmpeg", "-y", "-loglevel", "error",
                         "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}",
                         "-r", f"{out_fps:g}", "-i", "-",
                         "-ss", f"{ss:.3f}", "-t", f"{dur:.3f}", "-i", str(R.src),
                         "-map", "0:v", "-map", "1:a:0?",
                         "-c:v", "libx264", "-preset", "medium", "-crf", str(a.crf),
                         "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "128k",
                         "-movflags", "+faststart", str(out)],
                        stdin=subprocess.PIPE)
                enc.stdin.write(frame.tobytes())
            n_out += 1
            if n_out % 300 == 0:
                el = time.perf_counter() - t_start
                print(f"  {c / R.src_fps:6.1f}s  {n_out} frames  {n_out / el:.1f} fps",
                      flush=True)
            for _ in range(step - 1):
                if not cap.grab():
                    break
            c += step
    finally:
        cap.release()
        if enc is not None:
            enc.stdin.close()
            enc.wait()
    el = time.perf_counter() - t_start
    hub, clean, passes, other = strip.totals if strip else (0, 0, 0, 0)
    print(json.dumps({
        "replay": rid, "match": match_key, "team": team,
        "output": str(stills_dir or out), "frames": n_out, "fps": out_fps,
        "seconds": round(el, 1), "team_labelled_frac": round(strip.match_tracked, 3) if strip else None,
        "team_seen_frac": round(strip.match_visible, 3) if strip else None,
        "team_hub_shots": hub, "team_clean_shots": clean, "team_passes": passes,
        "team_other_shots": other, "warnings": R.warnings}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
