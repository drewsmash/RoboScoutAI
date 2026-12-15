"""Output-only robot-centre push (knob ``output_center_push_m``).

A tracked robot position is the ground projection of its mask/box bottom: the
robot's NEAR bumper edge as seen from the main camera, so every output position
sits ~half a robot too close to that camera. Exact-truth sim (10 matches, Dec 4
2026: data/eval/output_push/NOTES.md) measures the bias at -0.36 m along the
main camera's ground ray (IQR -0.42..-0.28, sideways ~0), flat with range, and
the same for robots only a corner camera sees (those positions are main-derived
coasts). Pushing the FINAL positions after tracking, identity and fuel
attribution fixes that with no identity side effects. That was the problem with
the in-tracker ``ground_center_offset_m`` (Nov 7: qm8 blue labels moved slot).

The knob is the robot's TOTAL near-edge -> centre offset. The push applied here
is ``max(0, output_center_push_m - ground_center_offset_m)``, because an
in-tracker push already moved the positions. The replay summary records what
was applied under ``SUMMARY_KEY`` (metres + main camera ground xy per frame
range), so offline readers can:

* ``centre_offset_applied(summary)``: total offset already in ``field_pos``
  (in-tracker + output). Crop/HUD code that centres a robot volume pushes only
  the remainder up to its own 0.475 m.
* ``unpush_meta(meta)``: the raw positions back (exact inverse), for tools that
  join replay rows with LIVE tracker positions (fuel launch attribution).
"""
from __future__ import annotations

import copy
import math
from typing import Any, Callable, Iterable, Mapping, MutableMapping, Optional

SUMMARY_KEY = "output_center_push"


def push_xy(xy, cam_xy, s: float):
    """``xy`` moved ``s`` m further from ``cam_xy`` along the ground ray
    (calibration.push_from_camera geometry)."""
    dx, dy = float(xy[0]) - cam_xy[0], float(xy[1]) - cam_xy[1]
    d = math.hypot(dx, dy)
    if d < 1e-6 or s <= 0:
        return [float(xy[0]), float(xy[1])]
    k = s / d
    return [float(xy[0]) + k * dx, float(xy[1]) + k * dy]


def unpush_xy(xy, cam_xy, s: float):
    """Exact inverse of :func:`push_xy` (the ray direction is unchanged and
    the pushed distance is >= s)."""
    dx, dy = float(xy[0]) - cam_xy[0], float(xy[1]) - cam_xy[1]
    d = math.hypot(dx, dy)
    if d < 1e-6 or s <= 0:
        return [float(xy[0]), float(xy[1])]
    k = max(0.0, d - s) / d
    return [cam_xy[0] + k * dx, cam_xy[1] + k * dy]


def _segments(frame_nums: Iterable[int],
              cam_xy_at: Callable[[int], Optional[tuple]]) -> list[dict]:
    """Run-length segments ``{from_frame, until_frame, camera_xy}`` (inclusive)
    of the main camera ground xy over the sorted ``frame_nums``. Frames with no
    posed main calibration (a camera_segments gap, homography mode) are left
    out, so they're never pushed."""
    out: list[dict] = []
    gap = True                      # a None frame ends the current segment
    for fn in sorted(set(int(f) for f in frame_nums)):
        c = cam_xy_at(fn)
        if c is None:
            gap = True
            continue
        c = [round(float(c[0]), 4), round(float(c[1]), 4)]
        if out and not gap and out[-1]["camera_xy"] == c:
            out[-1]["until_frame"] = fn
        else:
            out.append({"from_frame": fn, "until_frame": fn, "camera_xy": c})
        gap = False
    return out


def _cam_for(segs: list[dict], fn) -> Optional[list]:
    if fn is None:
        return None
    fn = int(fn)
    for s in segs:
        if s["from_frame"] <= fn <= s["until_frame"]:
            return s["camera_xy"]
    return None


def apply_output_push(frames: list, autonomous_paths: Optional[Mapping],
                      cam_xy_at: Callable[[int], Optional[tuple]],
                      target_m: float, ground_center_offset_m: float = 0.0):
    """Push every robot ``field_pos`` in ``frames`` (replay records, mutated in
    place) by ``max(0, target_m - ground_center_offset_m)`` away from the main
    camera active at that frame (``cam_xy_at(frame_num)`` -> ground xy or None).

    Returns ``(record, paths)``. ``record`` is the summary entry (None when
    nothing was pushed). ``paths`` is a NEW autonomous_paths dict with pushed
    copies of the points, so the live dict (and anything still holding it)
    keeps the raw positions; it's the input object itself when no push applies.
    """
    s = max(0.0, float(target_m or 0.0) - float(ground_center_offset_m or 0.0))
    if s <= 0.0:
        return None, autonomous_paths
    fns = [f.get("frame_num") for f in frames if f.get("frame_num") is not None]
    for pts in (autonomous_paths or {}).values():
        fns += [p.get("frame_num") for p in pts or () if p.get("frame_num") is not None]
    segs = _segments(fns, cam_xy_at)
    if not segs:
        return None, autonomous_paths
    n = 0
    for f in frames:
        c = _cam_for(segs, f.get("frame_num"))
        if c is None:
            continue
        for r in f.get("robots") or ():
            pos = r.get("field_pos")
            if pos and len(pos) >= 2 and pos[0] is not None and pos[1] is not None:
                r["field_pos"] = push_xy(pos, c, s)
                n += 1
    paths = autonomous_paths
    if autonomous_paths:
        paths = {}
        for label, pts in autonomous_paths.items():
            new = []
            for p in pts or ():
                c = _cam_for(segs, p.get("frame_num"))
                pos = p.get("field_pos")
                if c is not None and pos and len(pos) >= 2:
                    q = push_xy(pos, c, s)
                    p = {**p, "field_pos": [round(q[0], 4), round(q[1], 4)]}
                new.append(p)
            paths[label] = new
    record = {"m": round(s, 4), "target_m": round(float(target_m), 4),
              "view": "main", "segments": segs, "n_positions": n}
    return record, paths


def applied_m(summary: Optional[Mapping]) -> float:
    """Output push (m) already applied to this replay's positions (0.0 for
    replays without one)."""
    rec = (summary or {}).get(SUMMARY_KEY) or {}
    try:
        return float(rec.get("m") or 0.0)
    except (TypeError, ValueError):
        return 0.0


def centre_offset_applied(summary: Optional[Mapping],
                          ground_center_offset_m: Optional[float] = None) -> float:
    """Total near-edge -> centre offset already in this replay's ``field_pos``:
    the in-tracker ``ground_center_offset_m`` (from summary.config, else the
    given value, else 0) plus the output push."""
    if ground_center_offset_m is None:
        cfg = (summary or {}).get("config") or {}
        ground_center_offset_m = cfg.get("ground_center_offset_m", 0.0)
    return float(ground_center_offset_m or 0.0) + applied_m(summary)


def unpush_frames(frames: list, summary: Optional[Mapping]) -> list:
    """Deep copy of replay ``frames`` with the output push undone (the frames
    themselves when the replay has none)."""
    rec = (summary or {}).get(SUMMARY_KEY) or {}
    s, segs = applied_m(summary), rec.get("segments") or []
    if s <= 0 or not segs:
        return frames
    out = copy.deepcopy(frames)
    for f in out:
        c = _cam_for(segs, f.get("frame_num"))
        if c is None:
            continue
        for r in f.get("robots") or ():
            pos = r.get("field_pos")
            if pos and len(pos) >= 2 and pos[0] is not None and pos[1] is not None:
                r["field_pos"] = unpush_xy(pos, c, s)
    return out


def unpush_meta(meta: MutableMapping[str, Any]) -> MutableMapping[str, Any]:
    """``meta`` (a replay meta.json dict) with raw (un-pushed) frame positions
    and autonomous_paths. A new dict when a push was applied, else ``meta``."""
    summary = meta.get("summary") or {}
    rec = summary.get(SUMMARY_KEY) or {}
    s, segs = applied_m(summary), rec.get("segments") or []
    if s <= 0 or not segs:
        return meta
    out = dict(meta)
    out["frames"] = unpush_frames(meta.get("frames") or [], summary)
    paths = summary.get("autonomous_paths")
    if paths:
        new = {}
        for label, pts in paths.items():
            lst = []
            for p in pts or ():
                c = _cam_for(segs, p.get("frame_num"))
                pos = p.get("field_pos")
                if c is not None and pos and len(pos) >= 2:
                    q = unpush_xy(pos, c, s)
                    p = {**p, "field_pos": [round(q[0], 4), round(q[1], 4)]}
                lst.append(p)
            new[label] = lst
        out["summary"] = {**summary, "autonomous_paths": new}
    return out
