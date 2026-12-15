"""Fuel playback payload for one match (GET /api/scouting/{event}/fuel/{match}/playback).

Frame-by-frame floor-fuel density (uint8 grid, base64), dense/sparse cluster
outlines, tracked pieces and robot positions, plus the match's pickup events
and per-team totals from ``fuel_harvest_core`` (the same numbers the
``fuel_harvest`` metric shows). Reads the FULL floor-fuel doc
(``MatchData.floor_fuel_path``: contours + pieces are not in the compact form)
and is cached on (path, mtime, size, replay, params).
"""
from __future__ import annotations

import base64
import gzip
import json
import threading
from pathlib import Path
from collections import OrderedDict

import numpy as np

from web.scouting import floor_fuel_store
from web.scouting import fuel_harvest_core as core
from web.scouting.ranking import r

_CACHE: "OrderedDict" = OrderedDict()
_CACHE_MAX = 6
_LOCK = threading.Lock()


def _density_b64(fr: dict, nx: int, ny: int) -> str:
    d = np.zeros((ny, nx), np.uint8)
    cells = fr.get("cells") or ()
    if cells:
        c = np.asarray(cells, dtype=np.int64).reshape(-1, 4)
        ok = (c[:, 0] >= 0) & (c[:, 0] < nx) & (c[:, 1] >= 0) & (c[:, 1] < ny)
        d[c[ok, 1], c[ok, 0]] = np.clip(c[ok, 2], 0, 255)
    elif fr.get("_d_u8") is not None:
        d = np.asarray(fr["_d_u8"], np.uint8)
    return base64.b64encode(np.ascontiguousarray(d).tobytes()).decode("ascii")


def _cluster(cl: dict) -> dict:
    return {"id": cl.get("id"), "cx": cl.get("cx"), "cy": cl.get("cy"), "tier": cl.get("tier"),
            "mass": cl.get("mass"), "zone": cl.get("zone"),
            "contour_m": cl.get("contour_m") or []}


def build_playback(md, params: dict) -> dict:
    """The playback JSON for one loaded match (raises LookupError without data)."""
    path = getattr(md, "floor_fuel_path", None)
    h = core.harvest_match(md, params)
    if not path or h is None:
        raise LookupError(f"no floor-fuel data for {md.match_key}")
    doc = floor_fuel_store.read_doc(Path(path))
    frames = doc.get("frames") or []
    if len(frames) != len(md.floor_fuel.get("frames") or []):
        raise LookupError(f"{md.match_key}: floor-fuel doc changed since the event was loaded")
    g = doc.get("grid") or {}
    nx, ny = int(g.get("nx") or h.nx), int(g.get("ny") or h.ny)
    out_frames = []
    for k, fi in enumerate(h.frame_idx.tolist()):
        fr = frames[fi]
        robots = []
        for j, rb in enumerate(h.robots):
            x, y = h.pos[k, j]
            if np.isfinite(x) and np.isfinite(y):
                robots.append({"team": rb.team, "alliance": rb.alliance,
                               "x": round(float(x), 2), "y": round(float(y), 2)})
        out_frames.append({
            "t": round(float(h.t[k]), 2), "period": h.period[k],
            "remaining": fr.get("remaining"),
            "zones": {zn: r((fr.get("zones") or {}).get(zn, {}).get("mass"), 3)
                      for zn in core.ZONES},
            "d": _density_b64(fr, nx, ny),
            "clusters": [_cluster(cl) for cl in fr.get("clusters") or []],
            "pieces": [[round(float(pc["x"]), 2), round(float(pc["y"]), 2)]
                       for pc in fr.get("pieces") or [] if "x" in pc and "y" in pc],
            "robots": robots,
        })
    rows = core.team_match_rows(md, h)
    totals = {}
    for team, s in rows.items():
        totals[str(team)] = {
            "intake_balls": r(s["intake_balls"], 1), "auto_balls": r(s["auto_balls"], 1),
            "teleop_balls": r(s["teleop_balls"], 1), "own_balls": r(s["own_balls"], 1),
            "neutral_balls": r(s["neutral_balls"], 1), "steal_balls": r(s["steal_balls"], 1),
            "density_targeting": r(s["density_targeting"], 3),
            "dense_share": r(s["dense_share"], 3), "path_m": r(s["path_m"], 1),
            "balls_per_10m": r(s["balls_per_10m"], 2), "balls_per_min": r(s["balls_per_min"], 2),
            "n_pickups": s["n_pickups"]}
    return {
        "event_key": md.event_key, "match_key": md.match_key,
        "grid": {"nx": nx, "ny": ny, "cell_m": h.cell_m,
                 "field_m": [round(h.field_m[0], 3), round(h.field_m[1], 3)],
                 "alliance_zone_x": round(h.alliance_zone_x, 4),
                 "density_scale": int(g.get("density_scale") or 255),
                 "encoding": "base64 uint8, ny*nx row-major (iy then ix)"},
        "sample_hz": doc.get("sample_hz"),
        "ball_area_m2": h.ball_area_m2,
        "alliances": {a: list(md.alliances.get(a) or []) for a in ("red", "blue")},
        "phases": core.phases([frames[i] for i in h.frame_idx.tolist()]),
        "frames": out_frames,
        "pickups": core.pickup_events(h),
        "team_totals": totals,
        "source": {"floor_fuel_path": str(path), "replay_id": md.replay_id},
    }


def playback(md, params: dict) -> tuple:
    """(json bytes, gzipped json bytes) of ``build_playback``, behind a small
    LRU keyed on the doc's path + mtime (serialised once: the payload is
    ~3 MB, FastAPI's encoder takes ~0.7 s over it)."""
    path = getattr(md, "floor_fuel_path", None)
    p = core.harvest_params(params)
    try:
        st = Path(path).stat() if path else None
    except OSError:
        st = None
    key = (md.match_key, md.replay_id, str(path), st.st_mtime_ns if st else 0,
           st.st_size if st else 0, tuple(sorted(p.items())))
    with _LOCK:
        hit = _CACHE.get(key)
        if hit is not None:
            _CACHE.move_to_end(key)
            return hit
    body = json.dumps(build_playback(md, p), separators=(",", ":")).encode("utf-8")
    out = (body, gzip.compress(body, compresslevel=5))
    with _LOCK:
        _CACHE[key] = out
        _CACHE.move_to_end(key)
        while len(_CACHE) > _CACHE_MAX:
            _CACHE.popitem(last=False)
    return out
