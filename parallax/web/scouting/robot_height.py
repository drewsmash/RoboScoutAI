"""Robot height from its image box + the main camera calibration (2026).

The main camera sits high behind one side wall looking down at the field, so a
robot's box top is the ray that grazes the robot's FAR top edge, which lies
about one robot depth beyond the near bumper edge (the box bottom). Per box
(all in the main view's pixels, the calibration's own frame):

* ``near`` = image_to_field((u_mid, y1), z=0): the near bumper edge on the carpet;
* ``width_m`` = carpet distance between the two bottom corners at z=0 (the
  robot's extent across the view);
* the top ray (u_mid, y0) is cast to z=0.2 and z=1.0; their horizontal distances
  d1, d2 from the camera centre give the ray's slope ``k = 0.8 / (d1 - d2)``
  (tan of its depression, positive) and its height above the near edge,
  ``z_near = 0.2 + (dn - d1) * 0.8 / (d2 - d1)``.

Height = ``z_near - clip(width_m - bumper, 0.5, 1.2) * k``: the ray drops ``k``
per metre beyond the near edge, and the far top edge is one robot depth beyond
it. For a roughly square robot the depth along the view equals the width across
it at any yaw, and width is measured from the box (minus one bumper thickness,
0.083 m). Checked on synthetic boxes through the real camera model: median
within 1.5 cm of truth for 0.60-0.76 m frames, per-box sd ~3.6 cm.

This only works with TIGHT whole-robot boxes (the unified detector's ``robot``
class). Replays before 2026-11-28 store bumper-expanded boxes in their draw log
(median h/w ~1.45) that read far too tall, so the boxes come from a sidecar
written by ``scripts/robot_height_backfill.py`` (detector pass over sampled
replay frames, or the draw log when its boxes are tight):

    data/robot_height/{event_key}/{match_key}.json
    {"schema_version": 1, "event_key", "match_key", "replay_id",
     "calibration_version", "source": "detector" | "draw", "model", "step_frames",
     "image_size": [w, h],
     "teams": {"3128": [[frame, x0, y0, x1, y1, conf, z_near, slope, width_m,
                         near_x, near_y], ...]}}

Rows are only boxes that passed the PIXEL filters (``box_clear``: off the
image edge, no other robot box within a few px). The field-position filters
(``usable``) and the height formula run at load time (``team_heights``), so both
can be retuned without a GPU. Per team the event statistic is a LOW quantile
(``summarise``, 25th percentile): robots carry fuel and raise mechanisms above
their frame, the low quartile is the stowed robot.
"""
from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Iterable, Optional

import numpy as np

REPO = Path(__file__).resolve().parents[2]
DATA_DIR = REPO / "data" / "robot_height"
SCHEMA_VERSION = 1

BUMPER_M = 0.083
DEPTH_CLIP_M = (0.5, 1.2)
Z_LO, Z_HI = 0.2, 1.0          # heights the top ray is cast to for its slope
EDGE_PX = 8
GAP_PX = 6

# load-time filters (team_heights)
DEFAULT_PARAMS = {
    "bumper_m": BUMPER_M,
    "band_margin_m": 0.9,      # near point this close to a barrier band (bump / hub / trench) is out
    "x_margin_m": 0.5,         # from the x = 0 / L walls
    "y_lo_margin_m": 0.4,      # from the y = 0 wall
    "y_hi_margin_m": 0.9,      # from the y = W wall
    "min_width_m": 0.6,
    "max_width_m": 1.5,
}

ROW_KEYS = ("frame", "x0", "y0", "x1", "y1", "conf", "z_near", "slope", "width_m",
            "near_x", "near_y")


def _hdist(p, cc) -> float:
    return math.hypot(float(p[0]) - float(cc[0]), float(p[1]) - float(cc[1]))


def box_observation(cal, box) -> Optional[dict]:
    """Geometry of one robot box (x0, y0, x1, y1) or None when a ray misses
    the plane, the camera has no pose, or the top ray is degenerate.

    {z_near, slope, width_m, near_xy, dist_m}: ``dist_m`` = horizontal distance
    from the camera centre to the near bumper edge."""
    cc = cal.camera_center
    if cc is None:
        return None
    x0, y0, x1, y1 = (float(v) for v in box[:4])
    um = (x0 + x1) / 2
    near = cal.image_to_field((um, y1), z=0.0)
    a = cal.image_to_field((x0, y1), z=0.0)
    b = cal.image_to_field((x1, y1), z=0.0)
    p1 = cal.image_to_field((um, y0), z=Z_LO)
    p2 = cal.image_to_field((um, y0), z=Z_HI)
    if None in (near, a, b, p1, p2):
        return None
    dn, d1, d2 = _hdist(near, cc), _hdist(p1, cc), _hdist(p2, cc)
    if not d2 - d1 < -1e-6:           # the ray must descend away from the camera
        return None
    dz = Z_HI - Z_LO
    return {"z_near": Z_LO + (dn - d1) * dz / (d2 - d1),
            "slope": -dz / (d2 - d1),
            "width_m": math.hypot(a[0] - b[0], a[1] - b[1]),
            "near_xy": (float(near[0]), float(near[1])),
            "dist_m": dn}


def observation_height(obs: dict, bumper_m: float = BUMPER_M) -> float:
    """Robot height (m) of one observation (see the module docstring)."""
    depth = min(max(float(obs["width_m"]) - bumper_m, DEPTH_CLIP_M[0]), DEPTH_CLIP_M[1])
    return float(obs["z_near"]) - depth * float(obs["slope"])


def usable(obs: dict, rules, field_m, band_margin_m: float = 0.9, x_margin_m: float = 0.5,
           y_lo_margin_m: float = 0.4, y_hi_margin_m: float = 0.9,
           min_width_m: float = 0.6, max_width_m: float = 1.5) -> bool:
    """Field-position + width filter: the near edge on flat carpet (away from
    barrier bands, where bumps / hub / trench change the geometry) and inside
    the field, and a plausible measured width."""
    from web.scouting.barrier_crossings import barrier_bands
    fx, fy = obs["near_xy"]
    L, W = float(field_m[0]), float(field_m[1])
    for b0, b1 in barrier_bands(rules):
        if b0 - band_margin_m <= fx <= b1 + band_margin_m:
            return False
    if not (x_margin_m < fx < L - x_margin_m and y_lo_margin_m < fy < W - y_hi_margin_m):
        return False
    return min_width_m < float(obs["width_m"]) < max_width_m


def box_clear(box, other_boxes: Iterable, image_size, edge_px: float = EDGE_PX,
              gap_px: float = GAP_PX) -> bool:
    """Pixel filter: the box is ``edge_px`` inside every image edge and no other
    robot box (``other_boxes`` must not include ``box`` itself) comes within
    ``gap_px`` of it (overlap test on boxes grown by ``gap_px``)."""
    x0, y0, x1, y1 = (float(v) for v in box[:4])
    w, h = float(image_size[0]), float(image_size[1])
    if x0 < edge_px or y0 < edge_px or x1 > w - edge_px or y1 > h - edge_px:
        return False
    for o in other_boxes:
        if (min(x1, float(o[2])) - max(x0, float(o[0])) > -gap_px
                and min(y1, float(o[3])) - max(y0, float(o[1])) > -gap_px):
            return False
    return True


def sidecar_row(frame: int, box, conf: float, obs: dict) -> list:
    """One sidecar row (rounded: pixels 0.1, metres / slope 1e-4, conf 1e-3)."""
    return [int(frame), *(round(float(v), 1) for v in box[:4]), round(float(conf), 3),
            round(obs["z_near"], 4), round(obs["slope"], 4), round(obs["width_m"], 4),
            round(obs["near_xy"][0], 4), round(obs["near_xy"][1], 4)]


def row_observation(row) -> dict:
    """The ``box_observation``-shaped dict of one sidecar row."""
    return {"z_near": float(row[6]), "slope": float(row[7]), "width_m": float(row[8]),
            "near_xy": (float(row[9]), float(row[10])), "frame": int(row[0]),
            "box": [float(v) for v in row[1:5]], "conf": float(row[5])}


_SAFE_KEY_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]*$")


def sidecar_path(event_key: str, match_key: str) -> Path:
    """data/robot_height/{event}/{match}.json. The keys come from a job request,
    so anything that is not a plain key (a path separator, "..", an empty
    string) raises ValueError: the path can never leave DATA_DIR."""
    for k in (event_key, match_key):
        if not isinstance(k, str) or not _SAFE_KEY_RE.match(k):
            raise ValueError(f"unsafe key for a robot-height sidecar: {k!r}")
    return DATA_DIR / event_key / f"{match_key}.json"


def write_sidecar(event_key: str, match_key: str, doc: dict) -> Path:
    p = sidecar_path(event_key, match_key)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_text(json.dumps(doc, separators=(",", ":")))
    tmp.replace(p)
    return p


def load_sidecar(event_key: str, match_key: str) -> Optional[dict]:
    """The sidecar doc, or None (missing, unreadable or another schema)."""
    try:
        p = sidecar_path(event_key, match_key)
    except ValueError:
        return None
    if not p.is_file():
        return None
    try:
        doc = json.loads(p.read_text())
    except (OSError, ValueError):
        return None
    if not isinstance(doc, dict) or doc.get("schema_version") != SCHEMA_VERSION:
        return None
    return doc


def team_heights(doc: Optional[dict], rules, field_m, params: Optional[dict] = None) -> dict:
    """{team: [height_m per usable box]} from one match's sidecar."""
    if not doc or rules is None:
        return {}
    p = {**DEFAULT_PARAMS, **(params or {})}
    filt = {k: float(p[k]) for k in ("band_margin_m", "x_margin_m", "y_lo_margin_m",
                                     "y_hi_margin_m", "min_width_m", "max_width_m")}
    out: dict = {}
    for team, rows in (doc.get("teams") or {}).items():
        try:
            t = int(team)
        except (TypeError, ValueError):
            continue
        hs = []
        for row in rows or ():
            try:
                obs = row_observation(row)
            except (TypeError, ValueError, IndexError):
                continue
            if usable(obs, rules, field_m, **filt):
                hs.append(round(observation_height(obs, float(p["bumper_m"])), 4))
        if hs:
            out[t] = hs
    return out


def summarise(heights: Iterable[float], quantile: float = 25) -> dict:
    """{height_m (the ``quantile`` percentile), p10_m, p50_m, n}."""
    a = np.asarray([h for h in heights if h is not None and math.isfinite(h)], float)
    if a.size == 0:
        return {"height_m": None, "p10_m": None, "p50_m": None, "n": 0}
    return {"height_m": round(float(np.percentile(a, quantile)), 3),
            "p10_m": round(float(np.percentile(a, 10)), 3),
            "p50_m": round(float(np.percentile(a, 50)), 3),
            "n": int(a.size)}


# ------------------------------------------------------------ building a sidecar
# Shared by scripts/robot_height_backfill.py (any replay, draw log or detector)
# and the job finalize hook (web/app.py, draw log only: a replay made now
# records the tracker's tight whole-robot boxes).
#
# Coordinate frame: draw-log ``main`` boxes are the tracker's boxes
# (``tracked_robot_boxes`` -> ``hud_draw.draw_robot`` + the draw line in
# web/app.py ``_live_hud``), which live in MAIN-VIEW pixels: the detector and
# SAM run on ``main_view.extract(frame)`` and field positions come from
# ``calibration.image_to_field`` on the same boxes. The main calibration is
# solved on that crop too (its image_size is the crop size), so draw-log boxes
# and ``CameraCalibration.image_to_field`` share one frame and need no
# ``crop_region`` offset. (The live HUD draws those boxes onto
# ``frame[:overhead_height]``, which only lines up because every composite
# layout puts the main crop at the origin.) The detector path crops the video
# frame to ``crop_region`` itself, so its boxes are main-view pixels as well.
STEP_FRAMES = 30
TIGHT_MAX_HW = 1.1          # median draw-box h/w above this = bumper-expanded boxes


def calibration_for(event_key: str, version_id) -> Optional[object]:
    """The main CameraCalibration with ``version_id`` (rejected versions
    included: the replay used it), or None."""
    if not version_id:
        return None
    from web.field import store
    for v in store.load_versions(event_key, "main", include_rejected=True):
        if v.get("version_id") == version_id:
            return v.get("calibration")
    return None


def team_of(rec) -> Optional[int]:
    try:
        return int(str(rec.get("team_number")).strip())
    except (TypeError, ValueError):
        return None


def wanted_frames(frames: Iterable[dict], step: int = STEP_FRAMES) -> dict:
    """{frame_num: [labelled robot records]} from replay meta frames, >= ``step``
    source frames apart (team + field position, ``state`` visible when set)."""
    want, last = {}, -(10 ** 9)
    for f in frames or ():
        fn = int(f.get("frame_num", -1))
        if fn - last < step:
            continue
        robots = [r for r in f.get("robots") or []
                  if team_of(r) is not None and r.get("field_pos") and len(r["field_pos"]) >= 2
                  and r.get("state", "visible") == "visible"]
        if robots:
            want[fn] = robots
            last = fn
    return want


def rows_for(cal, frame: int, pairs: Iterable, all_boxes: list, rows: dict) -> None:
    """Append sidecar rows for (team, box, conf) ``pairs`` that pass the pixel
    filters; ``all_boxes`` = every robot box of the frame (``box`` objects
    among them are skipped by identity)."""
    for team, box, conf in pairs:
        if not box_clear(box, [b for b in all_boxes if b is not box], cal.image_size):
            continue
        obs = box_observation(cal, box)
        if obs is not None:
            rows.setdefault(str(team), []).append(sidecar_row(frame, box, conf, obs))


def draw_boxes(replay_dir, frames: set) -> tuple:
    """({frame: [(slot, box), ...]} of non-ghost main boxes for ``frames``,
    median box h/w over the whole log or None)."""
    import gzip
    from statistics import median
    from web.scouting.provenance import _draw_line
    p = Path(replay_dir) / "draw.jsonl.gz"
    if not p.is_file():
        return {}, None
    out, hw = {}, []
    with gzip.open(p, "rt", encoding="utf-8") as fh:
        for line in fh:
            try:
                d = _draw_line(line)
            except ValueError:
                continue
            boxes = [(m.get("slot"), m["box"]) for m in d.get("main") or []
                     if not m.get("ghost") and m.get("box") and len(m["box"]) >= 4]
            for _, b in boxes:
                w, h = b[2] - b[0], b[3] - b[1]
                if w > 0:
                    hw.append(h / w)
            fn = d.get("frame_num")
            if fn in frames and boxes:
                out[int(fn)] = boxes
    return out, (median(hw) if hw else None)


def rows_from_draw(cal, replay_dir, want: dict) -> tuple:
    """(rows, None) from the replay's draw log, or (None, reason) when there
    is no log or its boxes are not tight (median h/w > TIGHT_MAX_HW)."""
    boxes, hw = draw_boxes(replay_dir, set(want))
    if hw is None:
        return None, "no draw-log boxes"
    if hw > TIGHT_MAX_HW:
        return None, f"draw boxes not tight (median h/w {hw:.2f})"
    rows: dict = {}
    for fn, robots in want.items():
        bx = boxes.get(fn)
        if not bx:
            continue
        slot_team = {r.get("slot"): team_of(r) for r in robots if r.get("slot")}
        pairs = [(slot_team[s], b, 1.0) for s, b in bx if slot_team.get(s) is not None]
        rows_for(cal, fn, pairs, [b for _, b in bx], rows)
    return rows, None


def sidecar_doc(event_key: str, match_key: str, replay_id, cal, version_id, source: str,
                rows: dict, step: int = STEP_FRAMES, model: Optional[str] = None) -> dict:
    return {"schema_version": SCHEMA_VERSION, "event_key": event_key, "match_key": match_key,
            "replay_id": replay_id, "calibration_version": version_id, "source": source,
            "model": model, "step_frames": int(step), "image_size": list(cal.image_size),
            "teams": rows}


def build_from_draw(event_key: str, match_key: str, replay_dir, frames: list,
                    version_id, replay_id=None, step: int = STEP_FRAMES) -> tuple:
    """(doc, None) for a draw-source sidecar of one replay, or (None, reason).
    ``frames`` = the replay's meta frames. Nothing is written."""
    if not event_key or not match_key:
        return None, "no event/match key"
    if not version_id:
        return None, "no calibration version"
    cal = calibration_for(event_key, version_id)
    if cal is None:
        return None, f"main calibration version {version_id!r} not found"
    if cal.camera_center is None:
        return None, f"calibration {version_id} has no camera pose"
    want = wanted_frames(frames, step)
    if not want:
        return None, "no labelled frames"
    rows, why = rows_from_draw(cal, replay_dir, want)
    if rows is None:
        return None, why
    return sidecar_doc(event_key, match_key, replay_id, cal, version_id, "draw", rows, step), None


def write_from_draw(event_key: str, match_key: str, replay_dir, frames: list, version_id,
                    replay_id=None, step: int = STEP_FRAMES) -> tuple:
    """build_from_draw + write_sidecar: (path, message) or (None, reason)."""
    doc, why = build_from_draw(event_key, match_key, replay_dir, frames, version_id,
                               replay_id, step)
    if doc is None:
        return None, why
    p = write_sidecar(event_key, match_key, doc)
    n = sum(len(v) for v in doc["teams"].values())
    return p, f"{n} boxes, {len(doc['teams'])} teams"
