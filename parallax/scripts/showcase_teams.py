#!/usr/bin/env python3
"""Team-page extras for the Parallax showcase: robot photos, highlight clips,
plain-language facts and the cross-event team index.

Used by scripts/publish_showcase.py (``--teams-only`` patches events that are
already published; a full publish carries the media blocks over). Everything
here comes from the tracking alone: the broadcast video, the tracker's robot
boxes and team labels, the ball tracker, and the numbers already in the
published team file. Scout labels, pit answers, measured-height tables and
partner (Manta) data are never read.

PHOTOS. Two to five per team, one per view of the robot. A photo is a square
crop of the broadcast around one of the tracker's robot boxes. The broadcast
is a composite: a high main camera on top and low corner cameras underneath,
so the views are the main camera with the robot in the left, middle and right
of the picture (the camera looks at a different side of it in each) and each
corner camera (side-on, at field level). Only frames where the label is
trustworthy and the robot is alone are used: the slot's label came from a
digit read (``window_digits``, confirmed) with segment score >=
PHOTO_MIN_SCORE, no other robot box within a few pixels, a plausible box
shape, the robot slow (less motion blur). Each view gives its sharpest frame.
A frame with a person standing in front of the robot (a referee at the near
wall, usually) is not used; nor is a corner frame whose crop would take in a
broadcast overlay. Frames torn by interlacing (a moving robot on an interlaced
broadcast) rank low, and a torn frame that is still picked is cut from one
field.

HIGHLIGHTS. The team's three most notable moments as short clips (static
crop, 30 fps, no audio, CLIP_MAX_S at most) cut from the broadcast with the
robot bracketed and, for volleys, its tracked balls drawn. One clip per kind:
the kind that is the team's main job first, then the kinds in which its best
moment ranks highest among the event's teams.

  volley    the shooting volley with the most balls counted
  pass      the passing volley with the most balls counted
  sprint    the fastest 2 s of driving
  crossing  a barrier crossing in the lane that names its build (trench / bump)
  auto      the first seconds of its most-used auto routine

A moment is only used when the robot's box is on screen for most of it.

FACTS. One sentence per thing the numbers say (``team_facts``), written from
the published team file so the page and the text cannot disagree.

TEAM INDEX. ``site/teams/<team>.json`` lists a team's published events oldest
first with the same summary rows, so its page can show change over time.
"""
from __future__ import annotations

import bisect
import gzip
import hashlib
import json
import math
import re
import subprocess
from collections import Counter
from pathlib import Path
from statistics import median
from typing import Optional

REPO = Path(__file__).resolve().parents[1]
CACHE_DIR = REPO / "data" / "showcase_cache"
SCAN_VERSION = 3
RENDER_VERSION = 3
PHOTO_VERSION = 5                   # bump to re-measure and re-cut every photo

# ---- photos
PHOTO_MIN_SCORE = 0.95
PHOTO_MIN_W_PX = 64
PHOTO_ASPECT = (0.7, 1.75)          # box h / w
PHOTO_MAX_SPEED = 2.0               # m/s
PHOTO_GAP_PX = 10
PHOTO_PER_MATCH = 2                 # candidates decoded per view per match (sharpest kept first)
PHOTO_MIN_APART_S = 6.0
# A box that leaps or changes shape between two analysed frames was not on the
# robot on one side of the leap (typically parked on field equipment, then
# snapped back). No photo is taken within PHOTO_JUMP_GUARD_S of one.
PHOTO_JUMP = 1.25                   # centre move, in box sizes per 0.2 s
PHOTO_JUMP_SHAPE = 1.8              # height changing by this factor
PHOTO_JUMP_GUARD_S = 1.5
PHOTO_PAD = 1.45                    # crop side = PAD * max(box w, box h)
PHOTO_OUT_PX = 480
N_PHOTOS = 5
PHOTO_WEAK = 0.4                    # under this share of the camera's best photo quality: a last resort
PHOTO_MIN_KEEP = 2                  # last-resort photos are used only to reach this many
# Views. The main camera looks at a different side of a robot depending on where
# in the picture it stands, so its view is split into side-by-side zones; two
# main-camera photos must also sit PHOTO_VIEW_SHIFT of the picture's width apart.
PHOTO_ZONES = 3
PHOTO_VIEW_SHIFT = 0.18
# Corner cameras are low and close: boxes are wider than tall and blur sooner.
PHOTO_CORNER_MIN_W_PX = 80
PHOTO_CORNER_ASPECT = (0.4, 1.4)    # box h / w
PHOTO_CORNER_MAX_SPEED = 1.5        # m/s
PHOTO_MASK_OVERLAP = 0.01           # share of a crop a broadcast overlay may cover
# People stand at the near wall, between the camera and the robot. A stock COCO
# detector looks for them in each candidate's crop; "in front" = the person's box
# overlaps the robot's and reaches as low in the picture as the robot does.
PERSON_WEIGHTS = REPO / "yolov8m.pt"
PERSON_CONF = 0.2
PERSON_IMG = 480
PERSON_MAX = 0.02                   # share of the robot's box a person in front may cover
PHOTO_MIN_SHIFT = 0.6               # two photos' box centres this many box sizes apart, or closer, show the same spot
# Interlaced broadcasts tear a moving robot into comb teeth. The comb score is the
# mean difference between neighbouring rows over that between rows two apart:
# about 0.5 on a clean frame, above 1 when the two fields disagree.
COMB_CLEAN = 0.7                    # at or under: no penalty, cut as is
COMB_BAD = 1.2                      # at or over: the full penalty
COMB_WORST_FACTOR = 0.3

# ---- clips
N_CLIPS = 3
CLIP_MIN_S, CLIP_MAX_S = 4.0, 9.0     # the page promises clips of 15 s at most (CLIP_LIMIT_S)
CLIP_LIMIT_S = 15.0
RANK_SHOWN = 10                     # a clip's caption gives its rank in the event down to this place
CLIP_MIN_COVERAGE = 0.6             # analysed frames of the window that have the robot's box
CLIP_OUT_W = 960
CLIP_FPS = 30.0
CLIP_MIN_CROP_W = 540               # source px: never magnify more than ~1.8x
BOX_HOLD_FRAMES = 30                # source frames a box may be interpolated / held across
BALL_TAIL_MS = 450.0                # how much of a ball's flight its trail shows
BOX_JUMP = 1.0                      # box centre moving this many box sizes per 0.1 s = a label jump
SPRINT_WINDOW_S = 2.0
SPRINT_MAX_STEP_MPS = 6.5           # faster between two samples = an identity jump
VOLLEY_MIN_BALLS = 5
PASS_MIN_BALLS = 3
AUTO_CLIP_S = 8.0

SRC_CODE = {"window_digits": "d", "window_fill": "f", "window_lineup": "l"}
# scan row columns
R_FRAME, R_X0, R_Y0, R_X1, R_Y1, R_CLEAR, R_SRC, R_SCORE, R_CONF, R_SPEED, R_T, R_PERIOD = range(12)


def r(v, nd: int = 2):
    if v is None or isinstance(v, bool):
        return v
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return round(f, nd) if math.isfinite(f) else None


# ================================================================= scan
def _segment_lookup(identity_segments: list) -> dict:
    """{slot: ([start_frame...], [segment...])} sorted by start."""
    by: dict = {}
    for s in identity_segments or ():
        if s.get("slot"):
            by.setdefault(s["slot"], []).append(s)
    out = {}
    for slot, segs in by.items():
        segs.sort(key=lambda s: s["start_frame"])
        out[slot] = ([s["start_frame"] for s in segs], segs)
    return out


def segment_at(lookup: dict, slot: str, frame: int) -> Optional[dict]:
    starts, segs = lookup.get(slot) or ((), ())
    i = bisect.bisect_right(starts, frame) - 1
    if i >= 0 and segs[i]["start_frame"] <= frame <= segs[i]["end_frame"]:
        return segs[i]
    return None


def box_clear(box, others, size, edge_px: float = 8, gap_px: float = PHOTO_GAP_PX) -> bool:
    """The box is inside the view and no other robot box comes within ``gap_px``."""
    x0, y0, x1, y1 = (float(v) for v in box[:4])
    w, h = float(size[0]), float(size[1])
    if x0 < edge_px or y0 < edge_px or x1 > w - edge_px or y1 > h - edge_px:
        return False
    for o in others:
        if (min(x1, float(o[2])) - max(x0, float(o[0])) > -gap_px
                and min(y1, float(o[3])) - max(y0, float(o[1])) > -gap_px):
            return False
    return True


def sample_speeds(samples: list, max_gap_s: float = 0.45) -> dict:
    """{frame_num: speed m/s} from consecutive samples of one team."""
    out = {}
    s = sorted(samples, key=lambda q: q.frame_num)
    for a, b in zip(s, s[1:]):
        dt = b.t_match - a.t_match
        if 0 < dt <= max_gap_s and a.period == b.period:
            v = math.hypot(b.x - a.x, b.y - a.y) / dt
            out[b.frame_num] = v
            out.setdefault(a.frame_num, v)
    return out


def main_view_size(md, video_wh: Optional[tuple] = None) -> Optional[tuple]:
    """(w, h) of the main view in tracker-box pixels: the main calibration's
    image size, else the usual top 67% of the video frame."""
    try:
        from web.scouting import robot_height
        cal = robot_height.calibration_for(md.event_key,
                                           ((md.cameras or {}).get("main") or {}).get("version_id"))
        if cal is not None and cal.image_size:
            return int(cal.image_size[0]), int(cal.image_size[1])
    except Exception:                                  # no calibration store: fall back
        pass
    if video_wh:
        return int(video_wh[0]), int(video_wh[1] * 0.67)
    return None


def scan_all(md, draw_lines, main_size: tuple, views: Optional[dict] = None) -> tuple:
    """({team: [row, ...]}, {camera: {team: [row, ...]}}): the main view's rows
    and each corner camera's (see R_* columns), one row per analysed frame
    where the team's tracker slot has a real (non-ghost) box in that view. A
    corner row needs exactly one box of that camera carrying the slot; its box
    is in the camera's own pixels. ``draw_lines`` yields {frame_num, main:
    [{slot, box, ghost}], corners: {camera: [{slot, box}]}} dicts; ``views`` is
    corner_views() (corner cameras not in it are skipped)."""
    by_frame: dict = {}
    speeds = {}
    for team, tm in (md.teams or {}).items():
        speeds[team] = sample_speeds(tm.samples or [])
        for s in tm.samples or ():
            if s.slot:
                by_frame.setdefault(int(s.frame_num), []).append((int(team), s))
    lookup = _segment_lookup(md.identity_segments)
    rows: dict = {}
    corner: dict = {}

    def make(fn, team, s, box, clear):
        seg = segment_at(lookup, s.slot, fn)
        if seg is not None and seg.get("team") != team:
            seg = None
        return [int(fn), *(round(float(v), 1) for v in box[:4]), 1 if clear else 0,
                SRC_CODE.get((seg or {}).get("source"), "n"), r((seg or {}).get("score"), 3),
                1 if s.confirmed else 0, r(speeds[team].get(fn), 2), r(s.t_match, 2),
                "a" if s.period == "auto" else "t"]

    for d in draw_lines:
        fn = d.get("frame_num")
        want = by_frame.get(fn)
        if not want:
            continue
        boxes = [(m.get("slot"), m["box"], bool(m.get("ghost"))) for m in d.get("main") or []
                 if m.get("box") and len(m["box"]) >= 4]
        for team, s in want:
            mine = next((b for sl, b, g in boxes if sl == s.slot and not g), None)
            if mine is None:
                continue
            others = [b for _, b, _ in boxes if b is not mine]
            rows.setdefault(team, []).append(make(fn, team, s, mine, box_clear(mine, others, main_size)))
        for cam, lst in (d.get("corners") or {}).items():
            view = (views or {}).get(cam)
            if not view:
                continue
            cboxes = [(e.get("slot"), e["box"]) for e in lst or ()
                      if e.get("box") and len(e["box"]) >= 4]
            for team, s in want:
                mine = [b for sl, b in cboxes if sl == s.slot]
                if len(mine) != 1:
                    continue
                others = [b for _, b in cboxes if b is not mine[0]]
                corner.setdefault(cam, {}).setdefault(team, []).append(
                    make(fn, team, s, mine[0], box_clear(mine[0], others, view["crop"][2:4])))
    for by_team in (rows, *corner.values()):
        for v in by_team.values():
            v.sort(key=lambda row: row[R_FRAME])
    return rows, corner


def scan_rows(md, draw_lines, main_size: tuple) -> dict:
    """The main view's rows of scan_all()."""
    return scan_all(md, draw_lines, main_size)[0]


def corner_views(md) -> dict:
    """{camera: {"crop": [x, y, w, h], "masks": [[x, y, w, h], ...]}}: where each
    corner camera of one match sits in the composite frame, and the broadcast
    overlays inside it (in the camera's own pixels). {} when the event has no
    corner cameras or its layout cannot be loaded."""
    try:
        from web import hud_render
        return {v["name"]: {"crop": [int(c) for c in v["crop"]],
                            "masks": [[int(c) for c in m] for m in v.get("masks") or ()]}
                for v in hud_render._corner_views(md.event_key, md.match_key)}
    except Exception:                                  # no layout / calibration store
        return {}


def _draw_lines(replay_dir):
    from web.scouting.provenance import _draw_line
    with gzip.open(Path(replay_dir) / "draw.jsonl.gz", "rt", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            try:
                yield _draw_line(line)
            except ValueError:
                continue


def scan_match(md, video_wh: Optional[tuple] = None, use_cache: bool = True) -> Optional[dict]:
    """{"main_size": [w, h], "teams": {team: rows}, "views": corner_views(),
    "corners": {camera: {team: rows}}} for one match (cached per replay under
    data/showcase_cache/team_scan/), or None without a draw log."""
    if not md.replay_dir:
        return None
    draw = Path(md.replay_dir) / "draw.jsonl.gz"
    if not draw.is_file():
        return None
    st = draw.stat()
    tag = [SCAN_VERSION, int(st.st_mtime), st.st_size, md.replay_created_at]
    cache = CACHE_DIR / "team_scan" / f"{md.replay_id}.json"
    if use_cache and cache.is_file():
        try:
            doc = json.loads(cache.read_text())
            if doc.get("tag") == tag:
                doc["teams"] = {int(k): v for k, v in doc["teams"].items()}
                doc["corners"] = {cam: {int(k): v for k, v in by.items()}
                                  for cam, by in (doc.get("corners") or {}).items()}
                return doc
        except (OSError, ValueError):
            pass
    size = main_view_size(md, video_wh)
    if size is None:
        return None
    views = corner_views(md)
    rows, corner = scan_all(md, _draw_lines(md.replay_dir), size, views)
    doc = {"tag": tag, "main_size": list(size), "teams": rows, "views": views, "corners": corner}
    if use_cache:
        cache.parent.mkdir(parents=True, exist_ok=True)
        tmp = cache.with_suffix(".tmp")
        tmp.write_text(json.dumps(doc, separators=(",", ":")))
        tmp.replace(cache)
    return doc


# ================================================================= photos
def photo_ok(row) -> bool:
    w, h = row[R_X1] - row[R_X0], row[R_Y1] - row[R_Y0]
    if not (row[R_CLEAR] and row[R_CONF] and row[R_SRC] == "d"):
        return False
    if row[R_SCORE] is None or row[R_SCORE] < PHOTO_MIN_SCORE:
        return False
    if w < PHOTO_MIN_W_PX or not PHOTO_ASPECT[0] <= h / w <= PHOTO_ASPECT[1]:
        return False
    return row[R_SPEED] is None or row[R_SPEED] <= PHOTO_MAX_SPEED


def corner_photo_ok(row) -> bool:
    """photo_ok for a corner camera's row (low and close: wider boxes, more blur)."""
    w, h = row[R_X1] - row[R_X0], row[R_Y1] - row[R_Y0]
    if not (row[R_CLEAR] and row[R_CONF] and row[R_SRC] == "d"):
        return False
    if row[R_SCORE] is None or row[R_SCORE] < PHOTO_MIN_SCORE:
        return False
    if w < PHOTO_CORNER_MIN_W_PX or not PHOTO_CORNER_ASPECT[0] <= h / w <= PHOTO_CORNER_ASPECT[1]:
        return False
    return row[R_SPEED] is None or row[R_SPEED] <= PHOTO_CORNER_MAX_SPEED


def view_zone(row, width: float, zones: int = PHOTO_ZONES) -> int:
    """Which side-by-side zone of a ``width`` px view the box's centre is in (0 = left)."""
    cx = (row[R_X0] + row[R_X1]) / 2.0
    return max(0, min(zones - 1, int(zones * cx / float(width))))


def overlay_share(rect: tuple, masks) -> float:
    """Share of a square crop (x, y, side) that the [x, y, w, h] ``masks`` cover."""
    x, y, side = rect
    if side <= 0:
        return 1.0
    area = 0.0
    for mx, my, mw, mh in masks or ():
        area += (max(0.0, min(x + side, mx + mw) - max(x, mx))
                 * max(0.0, min(y + side, my + mh) - max(y, my)))
    return area / float(side * side)


def photo_rank(row) -> float:
    """Bigger (closer to the camera) and slower is better."""
    area = (row[R_X1] - row[R_X0]) * (row[R_Y1] - row[R_Y0])
    sp = row[R_SPEED] if row[R_SPEED] is not None else 1.0
    return area / (1.0 + sp)


def box_leaps(rows: list, fps: float) -> list:
    """Frames at which the box leapt or changed shape since the row before
    (rows at most 0.25 s apart; see PHOTO_JUMP)."""
    out = []
    for a, b in zip(rows, rows[1:]):
        dt = (b[R_FRAME] - a[R_FRAME]) / fps
        if not 0 < dt <= 0.25:
            continue
        ha, hb = max(a[R_Y1] - a[R_Y0], 1.0), max(b[R_Y1] - b[R_Y0], 1.0)
        size = max(a[R_X1] - a[R_X0], ha)
        d = math.hypot((b[R_X0] + b[R_X1] - a[R_X0] - a[R_X1]) / 2,
                       (b[R_Y0] + b[R_Y1] - a[R_Y0] - a[R_Y1]) / 2)
        if d / size > PHOTO_JUMP * max(1.0, dt / 0.2) or max(ha / hb, hb / ha) > PHOTO_JUMP_SHAPE:
            out.append(b[R_FRAME])
    return out


def photo_candidates(rows: list, fps: float, per_match: int = PHOTO_PER_MATCH,
                     min_apart_s: float = PHOTO_MIN_APART_S, ok=photo_ok, group=None) -> list:
    """The best ``per_match`` usable rows of one match and one view, at least
    ``min_apart_s`` apart and clear of any box leap, best first. ``ok`` is the
    row gate; ``group`` (row -> key) keeps ``per_match`` rows per key instead."""
    out, n = [], Counter()
    leaps = box_leaps(rows, fps)
    guard = PHOTO_JUMP_GUARD_S * fps
    steady = lambda row: not leaps or all(abs(row[R_FRAME] - f) > guard for f in leaps)   # noqa: E731
    for row in sorted((x for x in rows if ok(x) and steady(x)), key=photo_rank, reverse=True):
        g = group(row) if group else None
        if n[g] >= per_match:
            continue
        if all(abs(row[R_FRAME] - o[R_FRAME]) >= min_apart_s * fps for o in out):
            out.append(row)
            n[g] += 1
    return out


def match_candidates(scan: dict, team: int, fps: float) -> list:
    """One team's photo candidates of one scanned match, every view:
    [{camera, zone, row, origin: [x, y], bounds: [w, h]}]. ``origin`` /
    ``bounds`` place the row's view in the composite frame (tracker pixels)."""
    W, H = scan["main_size"]
    out = [{"camera": "main", "zone": view_zone(row, W), "row": row, "origin": [0, 0], "bounds": [W, H]}
           for row in photo_candidates(scan["teams"].get(team) or [], fps,
                                       group=lambda row: view_zone(row, W))]
    for cam, by_team in sorted((scan.get("corners") or {}).items()):
        view = (scan.get("views") or {}).get(cam)
        if not view:
            continue
        x, y, w, h = view["crop"]
        clear = lambda row: (corner_photo_ok(row) and overlay_share(   # noqa: E731
            photo_crop_rect(row[R_X0:R_Y1 + 1], (w, h)), view["masks"]) <= PHOTO_MASK_OVERLAP)
        out += [{"camera": cam, "zone": 0, "row": row, "origin": [x, y], "bounds": [w, h]}
                for row in photo_candidates(by_team.get(team) or [], fps, ok=clear)]
    return out


def same_spot(a: dict, b: dict, frac: float = PHOTO_MIN_SHIFT) -> bool:
    """True when two candidates' boxes sit at about the same place in the frame:
    the same view of the robot (typically its start position, match after match)."""
    ra, rb = a.get("row"), b.get("row")
    if not ra or not rb:
        return False
    size = max(ra[R_X1] - ra[R_X0], ra[R_Y1] - ra[R_Y0], rb[R_X1] - rb[R_X0], rb[R_Y1] - rb[R_Y0])
    d = math.hypot((ra[R_X0] + ra[R_X1]) / 2 - (rb[R_X0] + rb[R_X1]) / 2,
                   (ra[R_Y0] + ra[R_Y1]) / 2 - (rb[R_Y0] + rb[R_Y1]) / 2)
    return d <= frac * size


def photo_view(c: dict) -> tuple:
    """(camera, zone): the view a candidate shows the robot from."""
    cam = c.get("camera") or "main"
    return (cam, int(c.get("zone") or 0) if cam == "main" else 0)


def _near_in_view(a: dict, b: dict, frac: float = PHOTO_VIEW_SHIFT) -> bool:
    """Two main-camera candidates whose boxes sit less than ``frac`` of the
    view's width apart: the camera looks at the robot from the same side."""
    ra, rb, w = a.get("row"), b.get("row"), (a.get("bounds") or [0])[0]
    if not ra or not rb or not w:
        return False
    return abs((ra[R_X0] + ra[R_X1]) - (rb[R_X0] + rb[R_X1])) / 2.0 < frac * w


def pick_photos(scored: list, n: int = N_PHOTOS) -> list:
    """``scored`` = [{match_key, quality, camera?, zone?, person?, row?, bounds?}].
    One photo per view (photo_view), each view's best: the main camera's zones
    (best zone first, and no two main photos from the same side, see
    PHOTO_VIEW_SHIFT) dealt in turn with the corner cameras, up to ``n``. A
    candidate with a person in front (PERSON_MAX) or far worse than its
    camera's best (PHOTO_WEAK: torn, tiny or soft) is a last resort, as is a
    second photo of a view: they are used only to reach PHOTO_MIN_KEEP."""
    if not scored:
        return []
    kind = lambda c: "main" if photo_view(c)[0] == "main" else "corner"   # noqa: E731
    best: dict = {}
    for c in scored:
        best[kind(c)] = max(best.get(kind(c), 0.0), c["quality"])
    poor = lambda c: (c["quality"] < PHOTO_WEAK * best[kind(c)]            # noqa: E731
                      or (c.get("person") or 0.0) > PERSON_MAX)
    by_q = sorted(scored, key=lambda c: -c["quality"])
    views: dict = {}
    for c in by_q:
        if not poor(c):
            views.setdefault(photo_view(c), []).append(c)
    mains, corners = [], []
    for v in sorted(views, key=lambda v: -views[v][0]["quality"]):
        if v[0] != "main":
            corners.append(views[v][0])
            continue
        pick = next((c for c in views[v] if not any(_near_in_view(c, o) for o in mains)), None)
        if pick is not None:
            mains.append(pick)
    out = []
    for i in range(max(len(mains), len(corners))):
        out += mains[i:i + 1] + corners[i:i + 1]
    out = out[:n]
    for strict in (True, False):                # a second photo of a view, then a poor one
        for c in sorted(by_q, key=poor):
            if len(out) >= min(n, PHOTO_MIN_KEEP):
                break
            if any(c is o for o in out):
                continue
            if strict and any(photo_view(c) == photo_view(o) and (same_spot(c, o) or _near_in_view(c, o))
                              for o in out):
                continue
            out.append(c)
    return out


def photo_crop_rect(box, main_size, pad: float = PHOTO_PAD) -> tuple:
    """Square (x0, y0, side) around ``box``, shifted (then shrunk) to stay in the main view."""
    x0, y0, x1, y1 = (float(v) for v in box[:4])
    W, H = float(main_size[0]), float(main_size[1])
    side = min(pad * max(x1 - x0, y1 - y0), W, H)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    ax = min(max(cx - side / 2, 0.0), W - side)
    ay = min(max(cy - side / 2, 0.0), H - side)
    return int(round(ax)), int(round(ay)), int(round(side))


def sharpness(img, box) -> float:
    """Variance of the Laplacian of the box region at a fixed size."""
    import cv2
    crop = box_crop(img, box)
    if crop.size == 0:
        return 0.0
    g = cv2.cvtColor(cv2.resize(crop, (128, 128), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(g, cv2.CV_64F).var())


def comb_score(img) -> float:
    """Interlace tearing of a BGR image: neighbouring-row difference over the
    two-rows-apart difference (see COMB_CLEAN)."""
    import cv2
    import numpy as np
    if img is None or img.shape[0] < 8 or img.shape[1] < 2:
        return 0.0
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    d2 = float(np.abs(g[2:] - g[:-2]).mean())
    return float(np.abs(g[1:-1] - g[:-2]).mean()) / d2 if d2 > 1e-6 else 0.0


def comb_factor(comb: Optional[float]) -> float:
    """Quality multiplier for a comb score: 1 when clean, COMB_WORST_FACTOR when torn."""
    if comb is None or comb <= COMB_CLEAN:
        return 1.0
    k = min(1.0, (comb - COMB_CLEAN) / (COMB_BAD - COMB_CLEAN))
    return 1.0 - k * (1.0 - COMB_WORST_FACTOR)


def one_field(img):
    """One field of an interlaced frame, stretched back to full height."""
    import cv2
    return cv2.resize(img[::2], (img.shape[1], img.shape[0]), interpolation=cv2.INTER_LINEAR)


_PERSON: dict = {}


def person_model():
    """The stock COCO detector at PERSON_WEIGHTS, loaded once per process and
    run on the CPU (one thread: several of these run side by side). None when
    the weights or the library are missing; photos are then not checked for people."""
    if "model" not in _PERSON:
        model = None
        if PERSON_WEIGHTS.is_file():
            try:
                import numpy as np
                import torch
                from ultralytics import YOLO
                model = YOLO(str(PERSON_WEIGHTS))
                # the library turns torch back up to 8 threads when a model first
                # predicts on the CPU: do that first call here, then pin to one
                model.predict(np.zeros((64, 64, 3), np.uint8), imgsz=PERSON_IMG, device="cpu",
                              verbose=False)
                torch.set_num_threads(1)
            except Exception:                          # no ultralytics / torch here
                model = None
        _PERSON["model"] = model
    return _PERSON["model"]


def person_check_available() -> bool:
    """Whether person_model() can load, without loading it (the measuring runs
    in worker processes; the parent must not start the library's threads)."""
    import importlib.util
    return PERSON_WEIGHTS.is_file() and importlib.util.find_spec("ultralytics") is not None


def person_share(people: list, box) -> float:
    """Largest share of ``box`` that one of the ``people`` boxes covers, counting
    only a person in front of the robot: one whose box reaches as low in the
    picture as the robot's does (someone behind it stands higher up)."""
    x0, y0, x1, y1 = (float(v) for v in box[:4])
    area = max((x1 - x0) * (y1 - y0), 1.0)
    worst = 0.0
    for p in people:
        if float(p[3]) <= y1 - 0.1 * (y1 - y0):
            continue
        iw = min(x1, float(p[2])) - max(x0, float(p[0]))
        ih = min(y1, float(p[3])) - max(y0, float(p[1]))
        if iw > 0 and ih > 0:
            worst = max(worst, iw * ih / area)
    return worst


def person_in_front(crop, box) -> Optional[float]:
    """person_share for a photo crop (BGR) and the robot's box inside it; None
    when the detector is not available."""
    model = person_model()
    if model is None or crop is None or crop.size == 0:
        return None
    import torch
    if torch.get_num_threads() != 1:
        torch.set_num_threads(1)
    res = model.predict(crop, imgsz=PERSON_IMG, conf=PERSON_CONF, classes=[0], device="cpu",
                        verbose=False)[0]
    return person_share(res.boxes.xyxy.cpu().numpy().tolist(), box)


def box_crop(img, box):
    x0, y0, x1, y1 = (int(round(float(v))) for v in box[:4])
    return img[max(0, y0):max(0, y1), max(0, x0):max(0, x1)]


def read_frames(video_path: str, frames: list) -> dict:
    """{frame_num: BGR image} for the wanted source frames of one video."""
    import cv2
    cap = cv2.VideoCapture(str(video_path))
    out = {}
    try:
        for fn in sorted(set(int(f) for f in frames)):
            cap.set(cv2.CAP_PROP_POS_FRAMES, fn)
            ok, img = cap.read()
            if ok:
                out[fn] = img
    finally:
        cap.release()
    return out


def video_info(video_path: str) -> Optional[dict]:
    import cv2
    cap = cv2.VideoCapture(str(video_path))
    try:
        if not cap.isOpened():
            return None
        return {"fps": float(cap.get(cv2.CAP_PROP_FPS) or 0.0) or 60.0,
                "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))}
    finally:
        cap.release()


def rect_crop(img, rect, sx: float = 1.0):
    """The square (x, y, side) of ``img``, given in tracker pixels (``sx`` image px each)."""
    ax, ay, side = rect
    return img[int(ay * sx):int((ay + side) * sx), int(ax * sx):int((ax + side) * sx)]


def write_photo(img, box, rect, sx: float, dest: Path, out_px: int = PHOTO_OUT_PX) -> None:
    """Cut the square ``rect`` (x, y, side) around the robot's ``box`` out of a
    video frame; both are in composite-frame tracker pixels, ``sx`` image px each."""
    import cv2
    crop = rect_crop(img, rect, sx)
    if comb_score(box_crop(img, [v * sx for v in box[:4]])) > COMB_CLEAN:
        crop = one_field(crop)                 # a moving robot on an interlaced broadcast
    interp = cv2.INTER_AREA if crop.shape[0] >= out_px else cv2.INTER_LANCZOS4
    crop = cv2.resize(crop, (out_px, out_px), interpolation=interp)
    dest.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(dest), crop, [cv2.IMWRITE_JPEG_QUALITY, 86])


# ================================================================= highlights: finding moments
def _dist(a, b) -> Optional[float]:
    if not a or not b:
        return None
    return math.hypot(a[0] - b[0], a[1] - b[1])


def volley_moments(match_doc: dict, team: int, kind: str = "shot") -> list:
    """The team's volleys of one match as moments, most balls first."""
    fps = (match_doc.get("source") or {}).get("fps") or 60.0
    floor = VOLLEY_MIN_BALLS if kind == "shot" else PASS_MIN_BALLS
    out = []
    for s in match_doc.get("shots") or ():
        if s.get("team_number") != team or s.get("kind") != kind or (s.get("balls") or 0) < floor:
            continue
        f0, f1 = s["start_frame"], s["end_frame"]
        out.append({"kind": "volley" if kind == "shot" else "pass",
                    "f0": f0 - int(1.0 * fps), "f1": f1 + int(1.5 * fps), "core": [f0, f1],
                    "value": float(s["balls"]),
                    "stats": {"balls": int(s["balls"]), "duration_s": r((f1 - f0) / fps, 1),
                              "distance_m": r(_dist(s.get("pos"), s.get("target")), 1)}})
    out.sort(key=lambda m: -m["value"])
    return out


def sprint_moments(robot: dict, fps: float, window_s: float = SPRINT_WINDOW_S) -> list:
    """Fastest ``window_s`` stretches of one robot's published path (one per
    unbroken segment), fastest first. A step faster than SPRINT_MAX_STEP_MPS
    is an identity jump, and no window may contain one."""
    fr, xs, ys = robot.get("frame") or [], robot.get("x") or [], robot.get("y") or []
    out = []
    for i0, i1 in robot.get("segments") or ():
        cum, bad = [0.0], [0]
        for i in range(i0 + 1, i1 + 1):
            d = math.hypot(xs[i] - xs[i - 1], ys[i] - ys[i - 1])
            dt = (fr[i] - fr[i - 1]) / fps
            cum.append(cum[-1] + d)
            bad.append(bad[-1] + (1 if dt <= 0 or d / dt > SPRINT_MAX_STEP_MPS else 0))
        best, j = None, 0
        for k in range(len(cum)):
            while (fr[i0 + k] - fr[i0 + j]) / fps > window_s + 0.26:
                j += 1
            dur = (fr[i0 + k] - fr[i0 + j]) / fps
            if dur < window_s - 0.26 or bad[k] - bad[j]:
                continue
            v = (cum[k] - cum[j]) / dur
            if best is None or v > best[0]:
                best = (v, i0 + j, i0 + k, cum[k] - cum[j], dur)
        if best and best[0] >= 1.0:
            v, a, b, dist, dur = best
            out.append({"kind": "sprint", "f0": fr[a] - int(1.5 * fps), "f1": fr[b] + int(1.5 * fps),
                        "core": [fr[a], fr[b]], "value": v,
                        "stats": {"speed_mps": r(v, 1), "distance_m": r(dist, 1),
                                  "duration_s": r(dur, 1)}})
    out.sort(key=lambda m: -m["value"])
    return out


def crossing_moments(samples: list, rules, fps: float, lane: Optional[str]) -> list:
    """Barrier crossings of one team in one match, in ``lane`` ('trench' /
    'bump'; None = either), seen inside the band, quickest first."""
    from web.scouting import barrier_crossings
    s = sorted(samples or (), key=lambda q: q.t_match)
    ts = [q.t_match for q in s]
    out = []
    for c in barrier_crossings.crossings(s, rules):
        if c["lane"] not in ("trench", "bump") or (lane and c["lane"] != lane):
            continue
        if c["n_in_band"] < 2 or c["period"] != "teleop":
            continue
        a = s[bisect.bisect_left(ts, c["t"])]
        f0, f1 = a.frame_num, a.frame_num + int(c["gap_s"] * fps)
        out.append({"kind": "crossing", "f0": f0 - int(1.5 * fps), "f1": f1 + int(1.5 * fps),
                    "core": [f0, f1], "value": -c["gap_s"],
                    "stats": {"lane": c["lane"], "duration_s": r(c["gap_s"], 1)}})
    out.sort(key=lambda m: -m["value"])
    return out


def auto_moments(team_doc: dict, match_docs: dict, clip_s: float = AUTO_CLIP_S) -> list:
    """The start of the team's most-used auto routine, one moment per match
    that ran it (any auto when nothing repeats)."""
    auto = team_doc.get("auto") or {}
    paths = auto.get("paths") or []
    clusters = auto.get("clusters") or []
    top = clusters[0] if clusters else None
    n_autos = len(paths)
    out = []
    for p in paths:
        if top is not None and p.get("cluster") != top["id"]:
            continue
        doc = match_docs.get(p["match_key"]) or {}
        fps = (doc.get("source") or {}).get("fps") or 60.0
        ph = next((x for x in doc.get("phases") or () if x["phase"] == "auto"), None)
        if not ph or len(p.get("points") or ()) < 2:
            continue
        pts = p["points"]
        travel = sum(math.hypot(b[1] - a[1], b[2] - a[2]) for a, b in zip(pts, pts[1:])
                     if b[0] <= clip_s)
        f0 = ph["start_frame"]
        out.append({"kind": "auto", "match_key": p["match_key"], "f0": f0 - int(0.5 * fps),
                    "f1": f0 + int(clip_s * fps), "core": [f0, f0 + int(clip_s * fps)],
                    "value": travel,
                    "stats": {"routine_n": int(top["n"]) if top else None, "autos": n_autos,
                              "clip_s": clip_s}})
    out.sort(key=lambda m: -m["value"])
    return out


def clamp_window(m: dict, fps: float, frame_range: Optional[list]) -> dict:
    """Trim / pad a moment to CLIP_MIN_S..CLIP_MAX_S (keeping its start, the
    part that explains it) and to the analysed frames."""
    f0, f1 = int(m["f0"]), int(m["f1"])
    lo, hi = int(CLIP_MIN_S * fps), int(CLIP_MAX_S * fps)
    if f1 - f0 > hi:
        f1 = f0 + hi
    if f1 - f0 < lo:
        grow = lo - (f1 - f0)
        f0, f1 = f0 - grow // 2, f1 + (grow - grow // 2)
    if frame_range:
        f0, f1 = max(f0, int(frame_range[0])), min(f1, int(frame_range[1]))
    return {**m, "f0": f0, "f1": f1}


def window_coverage(rows: list, f0: int, f1: int, step: int) -> float:
    """Share of the analysed frames in [f0, f1] that have the robot's box."""
    if f1 <= f0 or not rows:
        return 0.0
    frames = [row[R_FRAME] for row in rows]
    n = bisect.bisect_right(frames, f1) - bisect.bisect_left(frames, f0)
    return min(1.0, n / max(1.0, (f1 - f0) / float(step or 6)))


def window_jumps(rows: list, f0: int, f1: int, fps: float) -> int:
    """Label jumps inside [f0, f1]: consecutive boxes (<= 0.5 s apart) whose
    centre moves more than BOX_JUMP box sizes per 0.1 s. A robot cannot do
    that; the label moved to another robot."""
    win = [row for row in rows if f0 <= row[R_FRAME] <= f1]
    n = 0
    for a, b in zip(win, win[1:]):
        dt = (b[R_FRAME] - a[R_FRAME]) / fps
        if not 0 < dt <= 0.5:
            continue
        size = max(a[R_X1] - a[R_X0], a[R_Y1] - a[R_Y0], 1.0)
        d = math.hypot((b[R_X0] + b[R_X1] - a[R_X0] - a[R_X1]) / 2,
                       (b[R_Y0] + b[R_Y1] - a[R_Y0] - a[R_Y1]) / 2)
        if d / size > BOX_JUMP * max(1.0, dt / 0.1):
            n += 1
    return n


def frame_step(rows_by_team: dict) -> int:
    gaps: Counter = Counter()
    for rows in rows_by_team.values():
        gaps.update(b[R_FRAME] - a[R_FRAME] for a, b in zip(rows, rows[1:]))
    return int(gaps.most_common(1)[0][0]) if gaps else 6


def standing(value: float, values: list) -> tuple:
    """(rank, share) of ``value`` among ``values``, every team's best moment of
    one kind (bigger is better): rank 1 = the event's best, share = the part
    of the teams it at least matches (1.0 = the best)."""
    if not values:
        return 1, 0.0
    return (1 + sum(1 for v in values if v > value),
            sum(1 for v in values if v <= value) / float(len(values)))


def choose_highlights(cands: dict, order: tuple, n: int = N_CLIPS,
                      standings: Optional[dict] = None) -> list:
    """``cands`` = {kind: [moment with match_key + coverage, best first]}.
    The ``n`` most notable kinds, one clip each: ``order[0]`` (the team's main
    job) leads when it has a moment, then the kinds by ``standings`` ({kind:
    share from standing()}), highest first; without standings, in ``order``.
    A kind takes its best moment from a match no earlier kind used when it has
    one (variety), and no two clips of one match may overlap."""
    kinds = [k for k in order if cands.get(k)]
    if standings:
        lead = [k for k in kinds if k == order[0]]
        rest = sorted((k for k in kinds if k != order[0]), key=lambda k: -standings.get(k, 0.0))
        kinds = lead + rest
    out, used = [], []
    for kind in kinds:
        ms = cands.get(kind) or []
        ok = [m for m in ms if not any(u["match_key"] == m["match_key"]
                                       and m["f0"] < u["f1"] and u["f0"] < m["f1"] for u in used)]
        if not ok:
            continue
        fresh = [m for m in ok[:3] if all(u["match_key"] != m["match_key"] for u in used)]
        pick = (fresh or ok)[0]
        out.append(pick)
        used.append(pick)
        if len(out) >= n:
            break
    return out


def highlight_order(summary: dict) -> tuple:
    """Kinds in priority order for one team."""
    if (summary or {}).get("role_profile") == "feeder":
        return ("pass", "crossing", "sprint", "auto", "volley")
    if (summary or {}).get("role_profile") == "hybrid":
        return ("volley", "crossing", "sprint", "pass", "auto")
    return ("volley", "crossing", "sprint", "auto", "pass")


def highlight_text(m: dict, team: int) -> tuple:
    """(title, caption) for one chosen moment. Plain sentences from its stats."""
    s, label = m.get("stats") or {}, m.get("label") or m.get("match_key")
    kind = m["kind"]
    # where the team's best of this kind ranks among the event's teams (top ten only)
    rank = ""
    if m.get("rank") and m.get("ranked") and m["rank"] <= RANK_SHOWN and m["ranked"] > m["rank"]:
        rank = f" Ranks {_ord(m['rank'])} of {m['ranked']} teams."
    if kind in ("volley", "pass"):
        verb = "shot" if kind == "volley" else "passed"
        parts = [f"{s['balls']} balls {verb} in {s['duration_s']:g} s"]
        if kind == "volley" and s.get("distance_m") is not None:
            parts.append(f"from {s['distance_m']:g} m out")
        return ("Biggest volley" if kind == "volley" else "Biggest pass",
                f"{' '.join(parts)}. {label}.{rank}")
    if kind == "sprint":
        return ("Fastest run", f"{s['distance_m']:g} m in {s['duration_s']:g} s, about "
                               f"{s['speed_mps']:g} m/s. {label}.{rank}")
    if kind == "crossing":
        return (("Under the trench" if s.get("lane") == "trench" else "Over the bump"),
                f"Crosses the barrier {'under the trench' if s.get('lane') == 'trench' else 'over the bump'} "
                f"in {s['duration_s']:g} s. {label}.{rank}")
    if kind == "auto":
        if s.get("routine_n") and s.get("autos"):
            return ("Most-used auto", f"The routine it ran in {s['routine_n']} of its {s['autos']} "
                                      f"tracked autos, first {s['clip_s']:g} s. {label}.")
        return ("Auto", f"The first {s['clip_s']:g} s of its auto. {label}.")
    return (kind, f"{label}.")


# ================================================================= highlights: rendering
def interp_boxes(rows: list, f0: int, f1: int, stride: int, hold: int = BOX_HOLD_FRAMES) -> dict:
    """{source frame: [x0, y0, x1, y1] | None} for f0, f0+stride, ... <= f1:
    the tracker box, linearly interpolated between analysed frames no more
    than ``hold`` source frames apart (None across longer gaps)."""
    frames = [row[R_FRAME] for row in rows]
    out = {}
    for f in range(int(f0), int(f1) + 1, int(stride)):
        i = bisect.bisect_right(frames, f)
        a = rows[i - 1] if i > 0 else None
        b = rows[i] if i < len(rows) else None
        if a is not None and a[R_FRAME] == f:
            out[f] = list(a[R_X0:R_Y1 + 1])
        elif a is not None and b is not None and b[R_FRAME] - a[R_FRAME] <= hold:
            u = (f - a[R_FRAME]) / float(b[R_FRAME] - a[R_FRAME])
            out[f] = [a[k] + (b[k] - a[k]) * u for k in range(R_X0, R_Y1 + 1)]
        else:
            out[f] = None
    return out


def clip_crop(boxes: list, extra_pts: list, main_size: tuple, aspect: float = 16 / 9,
              min_w: float = CLIP_MIN_CROP_W) -> tuple:
    """One static crop (x0, y0, w, h) in main-view pixels that holds every box
    (and ``extra_pts``, the ball positions) with room around it. The whole
    main view when the action is wider than a 16:9 window can hold."""
    W, H = float(main_size[0]), float(main_size[1])
    bw = median([b[2] - b[0] for b in boxes])
    bh = median([b[3] - b[1] for b in boxes])
    xs = [b[0] for b in boxes] + [b[2] for b in boxes] + [p[0] for p in extra_pts]
    ys = [b[1] for b in boxes] + [b[3] for b in boxes] + [p[1] for p in extra_pts]
    x0, x1 = min(xs) - 0.9 * bw, max(xs) + 0.9 * bw
    y0, y1 = min(ys) - 0.9 * bh, max(ys) + 0.6 * bh
    need_w, need_h = x1 - x0, y1 - y0
    w = max(need_w, min_w)
    h = max(need_h, w / aspect)
    w = max(w, h * aspect)
    if h > H or w > W:                         # the biggest 16:9 window the view allows
        h = min(H, W / aspect)
        w = h * aspect
        if need_w > w or need_h > h:           # still too small: the whole main view
            return 0, 0, int(W), int(H)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    ax = min(max(cx - w / 2, 0.0), W - w)
    ay = min(max(cy - h / 2, 0.0), H - h)
    return int(round(ax)), int(round(ay)), int(round(w)), int(round(h))


def team_balls(floor_fuel_doc: Optional[dict], team: int, t0: float, t1: float) -> list:
    """Ball-tracker events credited directly to ``team`` that fly inside
    [t0, t1] (video seconds): [{t0, kind, obs: [[dt_ms, x, y]]}]."""
    out = []
    for e in ((floor_fuel_doc or {}).get("ball_tracking") or {}).get("events") or ():
        if str(e.get("robot")) != str(team) or e.get("view", "main") != "main":
            continue
        if e.get("kind") == "airborne" and not e.get("hub_bound"):
            continue                                   # neither a shot nor a pass
        tl = float(e.get("t_launch", 0.0))
        te = float(e.get("t_end", tl + 0.25))
        if te < t0 or tl > t1 or len(e.get("obs") or ()) < 2:
            continue
        out.append({"t0": tl, "kind": "pass" if e.get("kind") == "passing" else "shot",
                    "obs": [[float(o[0]), float(o[1]), float(o[2])] for o in e["obs"]]})
    return out


GOLD = (61, 184, 245)       # #f5b83d (BGR), the site's shot colour
CYAN = (224, 212, 95)       # #5fd4e0, the site's pass colour
INK = (35, 18, 14)
WHITE = (250, 250, 250)


def draw_bracket(img, box, label: str) -> None:
    """Corner brackets around ``box`` (output pixels) and a small name tag."""
    import cv2
    x0, y0, x1, y1 = (int(round(v)) for v in box)
    L = max(8, int(0.24 * min(x1 - x0, y1 - y0)))
    segs = [((x0, y0), (x0 + L, y0)), ((x0, y0), (x0, y0 + L)), ((x1, y0), (x1 - L, y0)),
            ((x1, y0), (x1, y0 + L)), ((x0, y1), (x0 + L, y1)), ((x0, y1), (x0, y1 - L)),
            ((x1, y1), (x1 - L, y1)), ((x1, y1), (x1, y1 - L))]
    for col, th in ((INK, 5), (WHITE, 2)):
        for a, b in segs:
            cv2.line(img, a, b, col, th, cv2.LINE_AA)
    font, scale = cv2.FONT_HERSHEY_SIMPLEX, 0.55
    (tw, th_), _ = cv2.getTextSize(label, font, scale, 2)
    tx = min(max(x0, 2), img.shape[1] - tw - 10)
    ty = y0 - 8 if y0 - th_ - 14 > 0 else y1 + th_ + 12
    cv2.rectangle(img, (tx - 1, ty - th_ - 6), (tx + tw + 9, ty + 5), INK, -1, cv2.LINE_AA)
    cv2.putText(img, label, (tx + 4, ty), font, scale, WHITE, 2, cv2.LINE_AA)


def draw_balls(img, balls: list, t: float, to_out) -> None:
    """Trails of the balls in the air at video time ``t``."""
    import cv2
    import numpy as np
    for b in balls:
        dt_ms = (t - b["t0"]) * 1000.0
        if dt_ms < 0 or dt_ms > b["obs"][-1][0] + 250:
            continue
        pts = [to_out(o[1], o[2]) for o in b["obs"] if dt_ms - BALL_TAIL_MS <= o[0] <= dt_ms]
        if len(pts) < 2:
            continue
        col = CYAN if b["kind"] == "pass" else GOLD
        arr = np.array(pts, np.int32)
        cv2.polylines(img, [arr], False, INK, 4, cv2.LINE_AA)
        cv2.polylines(img, [arr], False, col, 2, cv2.LINE_AA)
        if dt_ms <= b["obs"][-1][0] + 60:
            cv2.circle(img, tuple(int(v) for v in arr[-1]), 5, INK, -1, cv2.LINE_AA)
            cv2.circle(img, tuple(int(v) for v in arr[-1]), 4, col, -1, cv2.LINE_AA)


def render_clip(job: dict) -> dict:
    """Cut one highlight clip (+ poster). ``job`` = {video, f0, f1, src_fps,
    rows, main_size, team, out, poster, balls, poster_frame}. Returns
    {ok, width, height, fps, n_frames, duration_s} or {ok: False, error}."""
    import cv2
    out, poster = Path(job["out"]), Path(job["poster"])
    try:
        src_fps = float(job["src_fps"])
        stride = max(1, int(round(src_fps / CLIP_FPS)))
        fps = src_fps / stride
        f0, f1 = int(job["f0"]), int(job["f1"])
        boxes = interp_boxes(job["rows"], f0, f1, stride)
        have = [b for b in boxes.values() if b is not None]
        if not have:
            return {"ok": False, "error": "no boxes in the window"}
        balls = job.get("balls") or []
        t0, t1 = f0 / src_fps, f1 / src_fps
        ball_pts = [(o[1], o[2]) for b in balls for o in b["obs"]
                    if t0 <= b["t0"] + o[0] / 1000.0 <= t1]
        W, H = job["main_size"]
        ball_pts = [(min(max(x, 0), W), min(max(y, 0), H)) for x, y in ball_pts]
        cx, cy, cw, ch = clip_crop(have, ball_pts, (W, H))
        ow = CLIP_OUT_W
        oh = int(round(ow * ch / cw / 2)) * 2
        cap = cv2.VideoCapture(str(job["video"]))
        vw = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        s = vw / float(W)                              # tracker pixels -> video pixels
        k = ow / float(cw)                             # tracker pixels -> output pixels
        to_out = lambda x, y: (int(round((x - cx) * k)), int(round((y - cy) * k)))  # noqa: E731
        out.parent.mkdir(parents=True, exist_ok=True)
        part = out.with_suffix(".part.mp4")
        enc = subprocess.Popen(
            ["ffmpeg", "-hide_banner", "-nostdin", "-y", "-v", "error", "-f", "rawvideo",
             "-pix_fmt", "bgr24", "-s", f"{ow}x{oh}", "-r", f"{fps:.6f}", "-i", "-", "-an",
             "-c:v", "libx264", "-preset", "medium", "-crf", "23", "-profile:v", "high",
             "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(part)],
            stdin=subprocess.PIPE)
        cap.set(cv2.CAP_PROP_POS_FRAMES, f0)
        n = 0
        poster_at = int(job.get("poster_frame") or (f0 + f1) // 2)
        poster_img, poster_d = None, None
        try:
            for f in range(f0, f1 + 1):
                if (f - f0) % stride:
                    if not cap.grab():
                        break
                    continue
                ok, frame = cap.read()
                if not ok:
                    break
                crop = frame[int(cy * s):int((cy + ch) * s), int(cx * s):int((cx + cw) * s)]
                img = cv2.resize(crop, (ow, oh), interpolation=cv2.INTER_AREA
                                 if crop.shape[1] >= ow else cv2.INTER_CUBIC)
                draw_balls(img, balls, f / src_fps, to_out)
                b = boxes.get(f)
                if b is not None:
                    draw_bracket(img, [(b[0] - cx) * k, (b[1] - cy) * k,
                                       (b[2] - cx) * k, (b[3] - cy) * k], str(job["team"]))
                enc.stdin.write(img.tobytes())
                n += 1
                if b is not None and (poster_d is None or abs(f - poster_at) < poster_d):
                    poster_img, poster_d = img.copy(), abs(f - poster_at)
        finally:
            cap.release()
            enc.stdin.close()
            code = enc.wait()
        if code != 0 or n < int(fps):
            part.unlink(missing_ok=True)
            return {"ok": False, "error": f"encode failed (ffmpeg {code}, {n} frames)"}
        part.replace(out)
        if poster_img is not None:
            cv2.imwrite(str(poster), poster_img, [cv2.IMWRITE_JPEG_QUALITY, 84])
        meta = {"ok": True, "width": ow, "height": oh, "fps": r(fps, 3), "n_frames": n,
                "duration_s": r(n / fps, 2)}
        out.with_suffix(".json").write_text(json.dumps(meta))
        return meta
    except Exception as e:                             # one bad clip must not stop the event
        return {"ok": False, "error": f"{type(e).__name__}: {e}"}


def clip_cache_paths(event_key: str, team: int, m: dict, replay_id: str) -> tuple:
    """(mp4, poster jpg) cache paths of one moment's render."""
    key = hashlib.md5(json.dumps([RENDER_VERSION, replay_id, m["kind"], m["f0"], m["f1"]],
                                 sort_keys=True).encode()).hexdigest()[:12]
    base = CACHE_DIR / "teams" / event_key / str(team) / f"clip_{m['kind']}_{key}"
    return base.with_suffix(".mp4"), base.with_suffix(".jpg")


# ================================================================= facts
def _ord(n: int) -> str:
    v = int(n) % 100
    return f"{n}{'th' if 10 <= v <= 20 else {1: 'st', 2: 'nd', 3: 'rd'}.get(v % 10, 'th')}"


def _rank(ranks: dict, key: str, n_ranked) -> str:
    k = (ranks or {}).get(key)
    return f" ({_ord(int(k))} of {int(n_ranked)} teams)" if k and n_ranked else ""


def _g(v, nd: int = 1) -> str:
    return f"{round(float(v), nd):g}"


def height_text(arch: dict) -> Optional[str]:
    rng, h = arch.get("height_range_in"), arch.get("height_in")
    if rng and round(rng[0]) != round(rng[1]):
        return f"{round(rng[0])} to {round(rng[1])} in"
    if rng:
        return f"about {round(rng[0])} in"
    return f"about {round(h)} in" if h is not None else None


def team_facts(team_doc: dict) -> list:
    """[{key, label, text}]: what the tracking says about this robot, one
    plain sentence each, written only from the published team file."""
    s = team_doc.get("summary") or {}
    ranks, n_ranked = team_doc.get("ranks") or {}, team_doc.get("n_ranked")
    arch = s.get("archetype") or {}
    out = []

    def add(key, label, text):
        out.append({"key": key, "label": label, "text": text})

    ht = height_text(arch)
    n_x = arch.get("crossings") or 0
    if arch.get("height_class") == "trench":
        why = (f"{arch['trench_crossings']} of its {n_x} barrier crossings went under the trench"
               if n_x and arch.get("trench_crossings") else "its measured height fits under the trench")
        add("build", "Build", f"A low robot: {why}" + (f", and it measures {ht} tall." if ht else "."))
    elif arch.get("height_class") == "bump":
        why = (f"{arch.get('bump_crossings') or 0} of its {n_x} barrier crossings went over the bump"
               if n_x else "it is too tall for the trench by our measurement")
        add("build", "Build", f"A tall robot that drives over the bump: {why}"
            + (f", and it measures {ht} tall." if ht else "."))
    rel = arch.get("side_by_side_rel")
    if arch.get("shooter") == "drum":
        add("shooter", "Shooter", "Fires several balls at once, like a drum or multi-lane shooter"
            + (f": its balls fly side by side {_g(rel, 2)} times as often as the typical robot here." if rel else "."))
    elif arch.get("shooter") == "turret":
        add("shooter", "Shooter", "Fires one ball at a time in a single stream, like a turret or "
            "other single-lane shooter.")

    pts, shots = s.get("points_per_match"), s.get("shots_per_match")
    role = {"scorer": "Mostly a scorer", "hybrid": "Scores and passes", "feeder": "Mostly a feeder",
            "support": "Rarely handles fuel"}.get(s.get("role_profile"))
    if pts is not None:
        txt = f"about {_g(pts, 0)} HUB points a match{_rank(ranks, 'points_per_match', n_ranked)}"
        if shots:
            txt += f" from about {_g(shots, 0)} tracked shots"
        add("scoring", "Scoring", f"{role}: {txt}." if role else f"{txt[0].upper()}{txt[1:]}.")
    fr = s.get("peak_fire_rate_bps")
    if fr:
        add("fire_rate", "Fire rate", f"At its fastest it launches {_g(fr, 0)} balls in one second"
            f"{_rank(ranks, 'peak_fire_rate_bps', n_ranked)}.")

    sh = team_doc.get("shooting") or {}
    hist, bins = sh.get("shoot_dist_hist") or [], sh.get("dist_bins_m") or []
    total = sum(hist)
    if total >= 20 and len(bins) == len(hist):
        i = max(range(len(hist)), key=lambda k: hist[k])
        band = (f"{bins[i]:g} to {bins[i + 1]:g} m" if i + 1 < len(bins) else f"beyond {bins[i]:g} m")
        acc, med = 0, None
        for k, c in enumerate(hist):
            acc += c
            if acc >= total / 2:
                med = k
                break
        far = sum(c for k, c in enumerate(hist) if bins[k] >= 4) / total
        txt = f"Shoots most often from {band} from the HUB ({round(100 * hist[i] / total)}% of its shots)"
        if far >= 0.25:
            txt += f", and {round(100 * far)}% come from 4 m or farther"
        elif med is not None and bins[med] <= 1:
            txt += ", so it likes to shoot from close in"
        add("range", "Range", txt + ".")

    intake = s.get("intake_balls_per_match")
    if intake:
        add("intake", "Intake", f"Picks up about {_g(intake, 0)} balls off the floor per match"
            f"{_rank(ranks, 'intake_balls_per_match', n_ranked)}.")
    v, vmax, mov = s.get("avg_speed_mps"), s.get("max_sustained_mps"), s.get("moving_frac")
    if v is not None:
        txt = f"Averages {_g(v)} m/s{_rank(ranks, 'avg_speed_mps', n_ranked)}"
        if vmax:
            txt += f" and holds {_g(vmax)} m/s at full speed"
        if mov is not None:
            txt += f"; on the move {round(100 * mov)}% of the time"
        add("driving", "Driving", txt + ".")
    cyc = s.get("cycles_per_min")
    if cyc:
        add("cycles", "Cycles", f"{_g(cyc)} trips a minute between the neutral zone and its "
            f"alliance zone{_rank(ranks, 'cycles_per_min', n_ranked)}.")
    opp = s.get("opp_side_frac")
    if opp is not None:
        if opp >= 0.1:
            add("far_side", "Far side", f"Spends {round(100 * opp)}% of teleop on the opponent's side "
                f"of the field{_rank(ranks, 'opp_side_frac', n_ranked)}.")
        elif opp < 0.03:
            add("far_side", "Far side", "Stays on its own side: almost no time in the opponent's zone.")

    auto = team_doc.get("auto") or {}
    paths, clusters = auto.get("paths") or [], auto.get("clusters") or []
    if len(paths) >= 3:
        if clusters:
            top = clusters[0]["n"]
            if len(clusters) > 1:
                add("auto", "Auto", f"Has {len(clusters)} repeatable auto routines; its favourite "
                    f"ran in {top} of {len(paths)} tracked autos.")
            else:
                add("auto", "Auto", f"Runs one repeatable auto routine: it showed up in {top} of "
                    f"{len(paths)} tracked autos.")
        else:
            add("auto", "Auto", f"No auto routine repeats: {len(paths)} tracked autos, each different.")

    ms = [m for m in team_doc.get("matches") or () if m.get("points") is not None]
    if len(ms) >= 3:
        best = max(ms, key=lambda m: m["points"])
        if best["points"] > 0:
            add("best_match", "Best match", f"{best['label']}: {_g(best['points'], 0)} HUB points"
                + (f" from {best['shots']} shots." if best.get("shots") else "."))
    return out


# ================================================================= team index (change over time)
INDEX_MATCH_KEYS = ("match_key", "label", "points", "shots", "avg_speed_mps", "cycles", "tracked_s")


def index_event_entry(event_doc: dict, team_doc: dict) -> dict:
    return {"event_key": event_doc["event_key"], "name": event_doc.get("name"),
            "year": event_doc.get("year"), "start_date": event_doc.get("start_date"),
            "end_date": event_doc.get("end_date"),
            "summary": team_doc.get("summary") or {}, "ranks": team_doc.get("ranks") or {},
            "n_ranked": team_doc.get("n_ranked"),
            "matches": [{k: m.get(k) for k in INDEX_MATCH_KEYS} for m in team_doc.get("matches") or ()]}


def short_event_name(name) -> str:
    """An event's name without its sponsor tail ("... presented by X") or a
    leading "FIRST"; the site's trend.js shortens names the same way."""
    out = re.sub(r"\s+presented by\b.*$", "", str(name or ""), flags=re.I)
    return re.sub(r"^FIRST\s+", "", out).strip()


def _name_list(names: list) -> str:
    return names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]


def archetype_notes(entries: list) -> list:
    """Plain sentences on how the robot's build / shooter read across events
    (oldest first); [] with fewer than two events that have an archetype."""
    rows = [(short_event_name(e.get("name")) or e["event_key"], (e["summary"] or {}).get("archetype") or {})
            for e in entries]
    rows = [(n, a) for n, a in rows if a]
    if len(rows) < 2:
        return []
    out = []
    for key, label, names in (("height_class", "build", {"trench": "a low, trench-height robot",
                                                         "bump": "a tall robot that goes over the bump"}),
                              ("shooter", "shooter", {"drum": "a multi-ball (drum-style) shooter",
                                                      "turret": "a single-stream shooter"})):
        seen = [(n, a.get(key)) for n, a in rows if a.get(key)]
        if len(seen) < 2:
            continue
        if len({v for _, v in seen}) == 1:
            if len(seen) == len(rows):
                where = "both events" if len(seen) == 2 else f"all {len(seen)} events"
                out.append(f"Read as {names[seen[0][1]]} at {where}.")
            else:
                unclear = [n for n, a in rows if not a.get(key)]
                out.append(f"Read as {names[seen[0][1]]} at {len(seen)} of {len(rows)} events; "
                           f"the {label} was not clear at {_name_list(unclear)}.")
        else:
            out.append(f"Its {label} read changed: " + ", then ".join(
                f"{names[v]} at {n}" for n, v in seen) + ".")
    return out


def build_team_index(team: int, entries: list, generated_at: str) -> dict:
    """site/teams/<team>.json. ``entries`` = index_event_entry rows, any order."""
    ev = sorted(entries, key=lambda e: (e.get("start_date") or "9999", e["event_key"]))
    return {"schema": "parallax.showcase.team_index", "version": 1, "team_number": int(team),
            "generated_at": generated_at, "events": ev, "notes": archetype_notes(ev)}


# ================================================================= media jobs (run in worker processes)
def measure_job(job: dict) -> list:
    """{video, main_w, items: [[key, frame, [box], [rect]]]} -> [[key,
    [sharpness, comb, person]]]: what a candidate photo is judged on. ``box``
    and its square crop ``rect`` are in composite-frame tracker pixels;
    ``person`` is person_in_front() (None without the detector)."""
    frames = read_frames(job["video"], [it[1] for it in job["items"]])
    out = []
    for key, fn, box, rect in job["items"]:
        img = frames.get(int(fn))
        if img is None:
            continue
        s = img.shape[1] / float(job["main_w"])
        scaled = [v * s for v in box]
        crop = rect_crop(img, rect, s)
        person = person_in_front(crop, [scaled[0] - rect[0] * s, scaled[1] - rect[1] * s,
                                        scaled[2] - rect[0] * s, scaled[3] - rect[1] * s])
        out.append([key, [round(sharpness(img, scaled), 1), round(comb_score(box_crop(img, scaled)), 2),
                          None if person is None else round(person, 3)]])
    return out


def photo_job(job: dict) -> list:
    """{video, main_w, items: [[frame, [box], [rect], dest]]} -> dests written."""
    frames = read_frames(job["video"], [it[0] for it in job["items"]])
    done = []
    for fn, box, rect, dest in job["items"]:
        img = frames.get(int(fn))
        if img is None:
            continue
        write_photo(img, box, rect, img.shape[1] / float(job["main_w"]), Path(dest))
        done.append(dest)
    return done


def photo_geometry(cd: dict) -> tuple:
    """(box, rect) of a candidate in composite-frame tracker pixels: its
    tracker box and the square crop around it, kept inside its own view."""
    ox, oy = cd["origin"]
    box = [float(v) for v in cd["row"][R_X0:R_Y1 + 1]]
    ax, ay, side = photo_crop_rect(box, cd["bounds"])
    return [box[0] + ox, box[1] + oy, box[2] + ox, box[3] + oy], [ax + ox, ay + oy, side]


def _pool_map(fn, jobs: list, workers: int) -> list:
    if not jobs:
        return []
    if workers <= 1 or len(jobs) == 1:
        return [fn(j) for j in jobs]
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(max_workers=workers) as ex:
        return list(ex.map(fn, jobs))


def _pool_each(fn, jobs: list, workers: int):
    """(job, result) as each job finishes, in any order, so the caller can
    keep what is done if the run is stopped part way."""
    if not jobs:
        return
    if workers <= 1 or len(jobs) == 1:
        for j in jobs:
            yield j, fn(j)
        return
    from concurrent.futures import ProcessPoolExecutor, as_completed
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(fn, j): j for j in jobs}
        for f in as_completed(futs):
            yield futs[f], f.result()


# ================================================================= one event
def _sharp_cache(replay_id: str) -> Path:
    return CACHE_DIR / "team_scan" / f"{replay_id}_sharp{PHOTO_VERSION}.json"


def plan_event(event_key: str, event_doc: dict, team_docs: dict, match_docs: dict, mds: dict,
               log, workers: int = 4, only_teams: Optional[set] = None) -> dict:
    """Pick every team's photos and highlight moments for one event.
    Returns {team: {"photos": [cand], "moments": [moment]}} plus "_ctx"
    ({match_key: {scan, vinfo, step}}). Decodes candidate photo frames (to
    measure them, cached per replay); renders nothing. Moments are found for
    every team of the event even with ``only_teams``, since which of a team's
    moments are notable depends on the others'."""
    from web.scouting import field_rules
    year = int(event_doc.get("year") or 0)
    rules = field_rules.auto_rules(year)
    labels = {m["match_key"]: m["label"] for m in event_doc["matches"]}
    ctx = {}
    for mk in labels:
        md = mds.get(mk)
        if md is None or not md.video_path or not Path(md.video_path).is_file():
            continue
        vinfo = video_info(md.video_path)
        if not vinfo:
            continue
        scan = scan_match(md, (vinfo["width"], vinfo["height"]))
        if not scan:
            continue
        ctx[mk] = {"scan": scan, "vinfo": vinfo, "step": frame_step(scan["teams"]), "md": md}
    log(f"  {event_key}: scanned {len(ctx)} of {len(labels)} matches for robot boxes")

    all_teams = [t["team_number"] for t in event_doc["teams"]]
    teams = [t for t in all_teams if not only_teams or t in only_teams]
    if not person_check_available():
        log(f"  {event_key}: no person detector ({PERSON_WEIGHTS.name} or ultralytics missing): "
            "photos are not checked for people standing in front of the robot")
    # ---- photo candidates, then their measures (one decode pass per video, cached)
    cands = {t: [] for t in teams}
    for mk, c in ctx.items():
        md, fps = c["md"], c["vinfo"]["fps"]
        for t in teams:
            tm = md.teams.get(t)
            for cd in match_candidates(c["scan"], t, fps):
                cands[t].append({**cd, "match_key": mk, "label": labels[mk],
                                 "alliance": tm.alliance if tm else None})
    jobs, sharp = [], {}
    for mk, c in ctx.items():
        cache = _sharp_cache(c["md"].replay_id)
        known = {}
        if cache.is_file():
            try:
                known = json.loads(cache.read_text())
            except (OSError, ValueError):
                known = {}
        items = []
        for t in teams:
            for cd in cands[t]:
                if cd["match_key"] != mk:
                    continue
                key = f"{t}:{cd['camera']}:{cd['row'][R_FRAME]}"
                if key in known:
                    sharp[(mk, key)] = known[key]
                else:
                    items.append([key, cd["row"][R_FRAME], *photo_geometry(cd)])
        c["sharp_known"] = known
        if items:
            jobs.append({"mk": mk, "video": c["md"].video_path, "main_w": c["scan"]["main_size"][0],
                         "items": items})
    if jobs:
        log(f"  {event_key}: measuring {sum(len(j['items']) for j in jobs)} "
            f"candidate photos in {len(jobs)} videos")
    for job, res in _pool_each(measure_job, jobs, workers):
        c = ctx[job["mk"]]
        for key, val in res:
            sharp[(job["mk"], key)] = val
            c["sharp_known"][key] = val
        cache = _sharp_cache(c["md"].replay_id)
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps(c["sharp_known"], separators=(",", ":")))

    plan = {"_ctx": ctx}
    for t in teams:
        scored = []
        for cd in cands[t]:
            sv = sharp.get((cd["match_key"], f"{t}:{cd['camera']}:{cd['row'][R_FRAME]}"))
            if sv is None:
                continue
            row = cd["row"]
            area = (row[R_X1] - row[R_X0]) * (row[R_Y1] - row[R_Y0])
            scored.append({**cd, "sharpness": sv[0], "comb": sv[1], "person": sv[2],
                           "quality": math.sqrt(area) * math.log1p(sv[0]) * comb_factor(sv[1])})
        photos = pick_photos(scored)
        if len(photos) < 2:                    # one lonely crop is not a gallery
            photos = []
        plan[t] = {"photos": photos, "moments": []}

    # ---- highlight moments: every team's, then each team's most notable
    ready_by: dict = {}
    for t in all_teams:
        tdoc = team_docs.get(t) or {}
        summary = tdoc.get("summary") or {}
        lane = (summary.get("archetype") or {}).get("height_class")
        kinds: dict = {}
        for mk, c in ctx.items():
            doc = match_docs.get(mk) or {}
            rows = c["scan"]["teams"].get(t)
            if not rows:
                continue
            fps = (doc.get("source") or {}).get("fps") or c["vinfo"]["fps"]
            found = volley_moments(doc, t, "shot")[:3] + volley_moments(doc, t, "pass")[:3]
            robot = next((rb for rb in doc.get("robots") or () if rb.get("team_number") == t), None)
            if robot:
                found += sprint_moments(robot, fps)[:3]
            tm = c["md"].teams.get(t)
            if tm is not None and rules is not None:
                found += crossing_moments(tm.samples, rules, fps, lane)[:3]
            for m in found:
                kinds.setdefault(m["kind"], []).append({**m, "match_key": mk})
        for m in auto_moments(tdoc, match_docs):
            if m["match_key"] in ctx:
                kinds.setdefault("auto", []).append(m)
        ready: dict = {}
        for kind, ms in kinds.items():
            for m in sorted(ms, key=lambda m: -m["value"]):
                c = ctx[m["match_key"]]
                doc = match_docs.get(m["match_key"]) or {}
                fps = c["vinfo"]["fps"]
                m = clamp_window(m, fps, doc.get("frame_range"))
                rows = c["scan"]["teams"].get(t) or []
                cov = window_coverage(rows, m["f0"], m["f1"], c["step"])
                core = window_coverage(rows, m["core"][0], max(m["core"][1], m["core"][0] + c["step"]),
                                       c["step"])
                if cov < CLIP_MIN_COVERAGE or core < CLIP_MIN_COVERAGE:
                    continue
                if window_jumps(rows, m["f0"], m["f1"], fps):
                    continue
                ready.setdefault(kind, []).append({**m, "label": labels[m["match_key"]],
                                                   "coverage": r(cov, 2)})
                if len(ready[kind]) >= 5:
                    break
        ready_by[t] = ready
    bests: dict = {}                           # {kind: every team's best value}
    for ready in ready_by.values():
        for kind, ms in ready.items():
            bests.setdefault(kind, []).append(ms[0]["value"])
    for t in teams:
        ready = ready_by.get(t) or {}
        place = {kind: standing(ms[0]["value"], bests[kind]) for kind, ms in ready.items()}
        order = highlight_order((team_docs.get(t) or {}).get("summary") or {})
        picked = choose_highlights(ready, order, standings={k: v[1] for k, v in place.items()})
        for m in picked:                       # the rank is the team's best of the kind, which is
            if m is ready[m["kind"]][0]:       # not always the moment shown (match variety)
                m["rank"], m["ranked"] = place[m["kind"]][0], len(bests[m["kind"]])
        plan[t]["moments"] = picked
    return plan


def render_event(event_key: str, plan: dict, log, workers: int = 4) -> dict:
    """Write the planned photos and clips into the cache. Returns
    {team: {"photos": [{...cand, path}], "clips": [{...moment, path, poster, meta}]}}."""
    from web.field.floor_fuel import load_floor_fuel
    ctx = plan["_ctx"]
    out = {t: {"photos": [], "clips": []} for t in plan if t != "_ctx"}
    # ---- photos: one decode pass per video
    by_video: dict = {}
    for t, p in plan.items():
        if t == "_ctx":
            continue
        for cd in p["photos"]:
            c = ctx[cd["match_key"]]
            row = cd["row"]
            cam = "" if cd["camera"] == "main" else "_" + cd["camera"].replace("corner_", "c")
            dest = (CACHE_DIR / "teams" / event_key / str(t)
                    / f"photo_{c['md'].replay_id[:8]}_{row[R_FRAME]}{cam}_v{PHOTO_VERSION}.jpg")
            out[t]["photos"].append({**cd, "path": dest})
            if not dest.is_file():
                by_video.setdefault(cd["match_key"], []).append(
                    [row[R_FRAME], *photo_geometry(cd), str(dest)])
    jobs = [{"video": ctx[mk]["md"].video_path, "main_w": ctx[mk]["scan"]["main_size"][0],
             "items": items} for mk, items in by_video.items()]
    if jobs:
        log(f"  {event_key}: cutting {sum(len(j['items']) for j in jobs)} photos")
    _pool_map(photo_job, jobs, workers)
    for t in out:
        out[t]["photos"] = [p for p in out[t]["photos"] if Path(p["path"]).is_file()]

    # ---- clips
    fuel_docs: dict = {}

    def fuel(mk):
        if mk not in fuel_docs:
            md = ctx[mk]["md"]
            doc = None
            for cand in (Path(md.replay_dir) / "floor_fuel.json.gz" if md.replay_dir else None,
                         Path(md.floor_fuel_path) if md.floor_fuel_path else None):
                if cand is not None and cand.is_file() and cand.name.startswith("floor_fuel.json"):
                    try:
                        doc = {"ball_tracking": {"events": (load_floor_fuel(cand).get("ball_tracking")
                                                            or {}).get("events") or []}}
                        break
                    except (OSError, ValueError):
                        doc = None
            fuel_docs[mk] = doc
        return fuel_docs[mk]

    jobs, owners = [], []
    for t, p in plan.items():
        if t == "_ctx":
            continue
        for m in p["moments"]:
            c = ctx[m["match_key"]]
            mp4, poster = clip_cache_paths(event_key, t, m, c["md"].replay_id)
            rec = {**m, "path": mp4, "poster": poster}
            out[t]["clips"].append(rec)
            if mp4.is_file() and mp4.with_suffix(".json").is_file():
                continue
            fps = c["vinfo"]["fps"]
            rows = [row for row in c["scan"]["teams"].get(t) or []
                    if m["f0"] - BOX_HOLD_FRAMES <= row[R_FRAME] <= m["f1"] + BOX_HOLD_FRAMES]
            balls = []
            if m["kind"] in ("volley", "pass"):
                balls = team_balls(fuel(m["match_key"]), t, m["f0"] / fps, m["f1"] / fps)
            jobs.append({"video": c["md"].video_path, "f0": m["f0"], "f1": m["f1"], "src_fps": fps,
                         "rows": rows, "main_size": c["scan"]["main_size"], "team": t,
                         "out": str(mp4), "poster": str(poster), "balls": balls,
                         "poster_frame": (m["core"][0] + m["core"][1]) // 2})
            owners.append((t, m["match_key"], m["kind"]))
    if jobs:
        log(f"  {event_key}: rendering {len(jobs)} highlight clips ({workers} at a time)")
    for (t, mk, kind), res in zip(owners, _pool_map(render_clip, jobs, workers)):
        if not res.get("ok"):
            log(f"  {event_key}: team {t} {kind} clip of {mk} failed: {res.get('error')}")
    for t in out:
        keep = []
        for rec in out[t]["clips"]:
            meta_p = Path(rec["path"]).with_suffix(".json")
            if Path(rec["path"]).is_file() and meta_p.is_file():
                rec["meta"] = json.loads(meta_p.read_text())
                keep.append(rec)
        out[t]["clips"] = keep
    return out
