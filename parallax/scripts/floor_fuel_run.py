#!/usr/bin/env python3
"""Standalone floor-fuel runner for any existing completed replay.

Decodes the replay's source video at ~10 fps bursts around 2 Hz emit ticks,
reuses the replay's stored camera calibrations and draw.jsonl.gz robot boxes,
optionally runs yolo26n.pt person detection to mask foreground staff/refs,
writes ``floor_fuel.json.gz``, and optionally exports visual diagnostic PNGs.

Example:
    .venv/bin/python scripts/floor_fuel_run.py \
        --replay 36bb5d6d-215c-4b5f-ae70-21bfb824ea61 \
        --diag-dir data/eval/floor_fuel/real_qm8_v1
"""
from __future__ import annotations

import argparse
import gzip
import json
import sqlite3
import sys
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from web import hud_labels, match13
from web.field import store as field_store
from web.field.airborne_ball_tracker import AirborneBallTracker, AirborneTrackerConfig
from web.field.field_model import FieldModel
from web.field.floor_fuel import (
    FloorFuelConfig,
    FloorFuelTracker,
    ViewSpec,
    save_floor_fuel,
    score_yellow_fuel,
)
from web.field.fuel_launch import FuelLaunchConfig, FuelLaunchDetector, extract_volleys, pick_motion_prev
from web.field.score_attribution import attribute_match_points, enrich_volleys_with_balls
from web.field.match_order import select_epoch
from web.field.occlusion import hub_prisms
from web.field.radar import Radar, RadarTrack
from web.scouting import field_rules
from web.scouting.clock import MatchClock


def _load_replay_context(replay_id: str, db_path: Path) -> dict:
    """Load event_key, match_key, alliance rosters, and TBA hub scores from DB / local cache."""
    out: dict = {
        "event_key": "", "match_key": "",
        "alliances": {"blue": [], "red": []},
        "tba_hub_scores": None,
    }
    if not db_path.is_file():
        return out
    try:
        conn = sqlite3.connect(str(db_path))
        conn.row_factory = sqlite3.Row
        row = conn.execute(
            "SELECT event_key, match_key, blue_teams, red_teams FROM replays WHERE id = ?",
            (replay_id,),
        ).fetchone()
        if row:
            out["event_key"] = str(row["event_key"] or "")
            out["match_key"] = str(row["match_key"] or "")
            for al, col in (("blue", "blue_teams"), ("red", "red_teams")):
                raw = row[col]
                if raw:
                    try:
                        vals = json.loads(raw) if isinstance(raw, str) and raw.startswith("[") else str(raw).split(",")
                    except ValueError:
                        vals = str(raw).split(",")
                    out["alliances"][al] = [
                        hud_labels.norm_team(v) for v in vals if hud_labels.norm_team(v)
                    ]
            if out["match_key"]:
                m = conn.execute(
                    "SELECT id, tba_blue_hub_total, tba_red_hub_total, tba_blue_hub_auto, "
                    "tba_red_hub_auto, tba_blue_hub_teleop, tba_red_hub_teleop "
                    "FROM matches WHERE tba_match_key = ?",
                    (out["match_key"],),
                ).fetchone()
                if m:
                    # Prefer authoritative TBA match_robots lineup when replays.blue_teams is null/empty
                    mr_rows = conn.execute(
                        "SELECT alliance, position, team_number FROM match_robots "
                        "WHERE match_id = ? ORDER BY position",
                        (m["id"],),
                    ).fetchall()
                    if mr_rows:
                        by_al = {"blue": [], "red": []}
                        for mr in mr_rows:
                            tn = hud_labels.norm_team(mr["team_number"])
                            if mr["alliance"] in by_al and tn:
                                by_al[mr["alliance"]].append(tn)
                        for al in ("blue", "red"):
                            if by_al[al] and (len(by_al[al]) >= len(out["alliances"][al])):
                                out["alliances"][al] = by_al[al]
                    if m["tba_blue_hub_total"] is not None or m["tba_red_hub_total"] is not None:
                        out["tba_hub_scores"] = {
                            "blue": {
                                "totalCount": m["tba_blue_hub_total"],
                                "autoCount": m["tba_blue_hub_auto"],
                                "teleopCount": m["tba_blue_hub_teleop"],
                            },
                            "red": {
                                "totalCount": m["tba_red_hub_total"],
                                "autoCount": m["tba_red_hub_auto"],
                                "teleopCount": m["tba_red_hub_teleop"],
                            },
                        }
        conn.close()
    except Exception:
        pass
    # Enrich with full per-shift TBA breakdown if cached locally
    ev = out["event_key"]
    mk = out["match_key"]
    if ev and mk:
        for cand in (
            REPO / "data" / "tba_cache" / f"tba_matches_{ev}.json",
            REPO / "docs" / "blog" / "cmp" / "data" / f"tba_matches_{ev}.json",
        ):
            if cand.is_file():
                try:
                    ms = json.loads(cand.read_text())
                    hit = next((m for m in ms if m.get("key") == mk), None)
                    if hit:
                        # Authoritative 3-robot TBA alliances if DB lineup was incomplete
                        tba_als = hit.get("alliances") or {}
                        for al in ("blue", "red"):
                            tkeys = (tba_als.get(al) or {}).get("team_keys") or ()
                            parsed = [hud_labels.norm_team(k) for k in tkeys]
                            parsed = [t for t in parsed if t]
                            if len(parsed) >= 3 and len(out["alliances"][al]) < 3:
                                out["alliances"][al] = parsed
                        if isinstance(hit.get("score_breakdown"), dict):
                            bd = hit["score_breakdown"]
                            if "blue" in bd and "red" in bd:
                                out["tba_hub_scores"] = {
                                    "blue": dict(bd["blue"].get("hubScore") or {}),
                                    "red": dict(bd["red"].get("hubScore") or {}),
                                }
                        break
                except Exception:
                    pass
    return out


def _resolve_continuous_slot_teams(
    meta_by_fn: dict[int, dict],
    roster_alliance: dict[str, str],
    vid_fps: float,
    max_gap_s: float = 2.5,
    max_jump_m: float = 2.2,
) -> dict[tuple[int, str], str]:
    """Fill missing/off-roster ``team_number`` labels on continuous slot tracklets
    from the nearest labelled frame on the same slot (forward + backward pass)."""
    import math
    by_slot: dict[str, list[tuple[int, float, float, str | None]]] = {}
    for fn in sorted(meta_by_fn):
        for r in meta_by_fn[fn].get("robots") or ():
            s = r.get("slot")
            fp = r.get("field_pos")
            if not s or not fp:
                continue
            tn = hud_labels.norm_team(r.get("team_number"))
            if roster_alliance and tn not in roster_alliance:
                tn = None
            by_slot.setdefault(str(s), []).append((fn, float(fp[0]), float(fp[1]), tn))

    max_gap_f = max(1.0, max_gap_s * vid_fps)

    def _propagate_segments(seed: dict[tuple[int, str], str]) -> dict[tuple[int, str], str]:
        out: dict[tuple[int, str], str] = dict(seed)
        for slot, rows in by_slot.items():
            n = len(rows)
            seg_start = 0
            while seg_start < n:
                seg_end = seg_start + 1
                while seg_end < n:
                    f0, x0, y0, _ = rows[seg_end - 1]
                    f1, x1, y1, _ = rows[seg_end]
                    df = f1 - f0
                    if df > max_gap_f:
                        break
                    # Scale jump gate with elapsed dt so fast swerve robots (~5.5 m/s) stay
                    # linked across brief 0.3–0.8 s tracker dropouts without snapping across field.
                    dt_seg = df / max(1.0, vid_fps)
                    dyn_jump = max(max_jump_m, min(5.5, 1.5 + 5.8 * dt_seg))
                    if math.hypot(x1 - x0, y1 - y0) > dyn_jump:
                        break
                    seg_end += 1
                seg = rows[seg_start:seg_end]
                labelled = [
                    (i, out.get((r[0], slot)) or r[3])
                    for i, r in enumerate(seg)
                    if (out.get((r[0], slot)) or r[3]) is not None
                ]
                if labelled:
                    for i, (fn, _x, _y, tn) in enumerate(seg):
                        cur = out.get((fn, slot)) or tn
                        if cur is not None:
                            out[(fn, slot)] = cur
                        else:
                            _best_j, best_t = min(labelled, key=lambda p: abs(p[0] - i))
                            out[(fn, slot)] = best_t
                seg_start = seg_end
        return out

    resolved = _propagate_segments({})

    # Pigeonhole alliance elimination: when 2 of 3 alliance roster teams are already
    # assigned on other slots in a frame, the 3rd unresolved alliance slot MUST be the
    # remaining roster team. Then propagate newly recovered labels along continuous segments.
    al_roster = {
        "blue": sorted(t for t, a in roster_alliance.items() if a == "blue"),
        "red": sorted(t for t, a in roster_alliance.items() if a == "red"),
    }
    added_pigeonhole = False
    for fn, mrec in meta_by_fn.items():
        for al, r_teams in al_roster.items():
            if len(r_teams) != 3:
                continue
            pref = "B" if al == "blue" else "R"
            al_slots = []
            for r in mrec.get("robots") or ():
                s = str(r.get("slot") or "")
                if s.upper().startswith(pref) and r.get("field_pos"):
                    al_slots.append(s)
            if not al_slots:
                continue
            assigned = {s: resolved.get((fn, s)) for s in al_slots}
            known_teams = {t for t in assigned.values() if t in r_teams}
            unassigned_slots = [s for s in al_slots if assigned[s] is None]
            if len(known_teams) == 2 and len(unassigned_slots) == 1:
                rem_team = next(t for t in r_teams if t not in known_teams)
                resolved[(fn, unassigned_slots[0])] = rem_team
                added_pigeonhole = True

    if added_pigeonhole:
        resolved = _propagate_segments(resolved)
    return resolved


def _load_roster_alliance(replay_id: str, db_path: Path) -> dict[str, str]:
    if not db_path.is_file():
        return {}
    try:
        conn = sqlite3.connect(str(db_path))
        row = conn.execute(
            "SELECT blue_teams, red_teams FROM replays WHERE id = ?",
            (replay_id,),
        ).fetchone()
        conn.close()
        if row:
            return hud_labels.roster_alliance_map(row[0], row[1])
    except Exception:
        pass
    return {}


def _resolve_video(replay_id: str, db_path: Path, override: str | None) -> Path:
    if override:
        p = Path(override)
        if not p.is_file():
            raise FileNotFoundError(f"Video not found: {p}")
        return p
    conn = sqlite3.connect(str(db_path))
    row = conn.execute(
        "SELECT source_video_path, match_key, event_key FROM replays WHERE id = ?",
        (replay_id,),
    ).fetchone()
    conn.close()
    if not row:
        raise RuntimeError(f"Replay {replay_id} not in {db_path}")
    src = row[0]
    if src and Path(src).is_file():
        return Path(src)
    # Fallback: check web/uploads/<basename>
    if src:
        cand = REPO / "web" / "uploads" / Path(src).name
        if cand.is_file():
            return cand
    raise FileNotFoundError(f"Source video missing for replay {replay_id}: {src}")


def _load_replay_views(meta: dict, main_only: bool = False) -> list[ViewSpec]:
    summary = meta.get("summary") or {}
    hs = summary.get("hud_static") or {}
    ev = hs.get("event_key")
    match_key = summary.get("match_label") or ""
    main_vid = hs.get("calibration_version") or summary.get("calibration_version")

    def pick_cal(cam: str, vid: str | None):
        vers = field_store.load_versions(ev, cam)
        chosen = next((v for v in vers if v["version_id"] == vid), None) if vid else None
        if chosen is None:
            chosen = select_epoch(vers, match_key)
        return chosen["calibration"] if chosen else None

    main_cal = pick_cal(hs.get("camera") or "main", main_vid)
    if main_cal is None:
        raise RuntimeError(f"No main calibration found for event={ev} version={main_vid}")

    mw, mh = main_cal.image_size
    main_crop = tuple(main_cal.crop_region) if main_cal.crop_region else (0, 0, int(mw), int(mh))
    # Mask only the animated center clock/score digits + corner counters
    # (keep upper-left/right sky directly above Blue & Red hoppers unmasked for high-arc shots!)
    main_masks = list(main_cal.masks or ()) + [
        (int(round(mw * 0.35)), 0, int(round(mw * 0.30)), int(round(mh * 0.18))),
        (0, 0, int(round(mw * 0.14)), int(round(mh * 0.14))),
        (int(round(mw * 0.86)), 0, int(round(mw * 0.14)), int(round(mh * 0.14))),
    ]
    views = [ViewSpec(name="main", cal=main_cal, crop=main_crop, masks=main_masks, is_corner=False)]

    if not main_only:
        cc_meta = summary.get("corner_calibration") or {}
        for vrec in hs.get("views") or ():
            vname = vrec["name"]
            if vname == "main":
                continue
            vid = (cc_meta.get(vname) or {}).get("version_id")
            ccal = pick_cal(vname, vid)
            if ccal is None:
                continue
            crop = tuple(int(c) for c in vrec["crop"])
            masks = [tuple(int(c) for c in m) for m in (vrec.get("masks") or ())]
            views.append(ViewSpec(name=vname, cal=ccal, crop=crop, masks=masks, is_corner=True))
    return views


def _load_draw_by_frame(draw_path: Path) -> dict[int, dict]:
    out = {}
    if not draw_path.is_file():
        return out
    with gzip.open(draw_path, "rt", encoding="utf-8") as fh:
        for raw in fh:
            raw = raw.strip()
            if not raw:
                continue
            try:
                d = json.loads(raw)
            except ValueError:
                break
            fn = d.get("frame_num")
            if fn is not None:
                out[int(fn)] = d
    return out


def run_replay(args) -> dict:
    t0 = time.perf_counter()
    replay_dir = Path(args.replay_dir) if args.replay_dir else (REPO / "web" / "replays" / args.replay)
    from web.field.output_push import unpush_meta
    # raw positions, as the live floor-fuel / launch path sees them
    meta = unpush_meta(json.loads((replay_dir / "meta.json").read_text()))
    summary = meta.get("summary") or {}
    video_path = _resolve_video(args.replay, Path(args.db), args.video)
    ctx = _load_replay_context(args.replay, Path(args.db))
    # Authoritative alliance map from match_robots/TBA first, filling any gaps from replays table
    roster_alliance = {
        **{t: "blue" for t in ctx["alliances"].get("blue") or ()},
        **{t: "red" for t in ctx["alliances"].get("red") or ()},
    }
    if len(roster_alliance) < 6:
        for t, al in _load_roster_alliance(args.replay, Path(args.db)).items():
            roster_alliance.setdefault(t, al)
    views = _load_replay_views(meta, main_only=args.main_only)

    season_stem = (summary.get("hud_static") or {}).get("field_season") or "2026-rebuilt-welded"
    fm = FieldModel.load(season_stem)
    prisms = hub_prisms(fm)
    rules = field_rules.auto_rules(2026)
    az = rules.alliance_zone_x if rules else fm.length_m / 3.0

    cfg = FloorFuelConfig(
        cell_m=args.cell_m,
        sample_hz=args.sample_hz,
        burst_frames=args.burst_frames,
        burst_quantile=args.burst_quantile,
        grazing_exp=args.grazing_exp,
        ema_tau_s=args.ema_tau_s,
        yolo_piece_weights=(None if args.no_yolo_pieces else "models/fuel_yolo26s.pt"),
    )
    tracker = FloorFuelTracker((fm.length_m, fm.width_m), views, config=cfg,
                               prisms=prisms, alliance_zone_x=az)
    launch_det = (
        FuelLaunchDetector((fm.length_m, fm.width_m), views, cfg=FuelLaunchConfig(),
                           prisms=prisms, alliance_zone_x=az)
        if not args.no_launches else None
    )
    airborne = (
        AirborneBallTracker((fm.length_m, fm.width_m), views,
                            cfg=AirborneTrackerConfig(main_only_high_hz=not args.corners,
                                                      stream_floor=args.stream_floor,
                                                      pass_gate=getattr(args, "pass_gate", True),
                                                      roi_alliance_wide=args.roi_wide,
                                                      hidden_shooter=args.hidden_shooter,
                                                      zone_visitor_rule=getattr(args, "zone_visitor", True)),
                            prisms=prisms, alliance_zone_x=az)
        if (launch_det is not None and not getattr(args, "no_high_hz", False)) else None
    )
    m13_xp = (
        match13.get_match_team_xp(ctx["event_key"], ctx["match_key"], allow_network=False)
        if ctx["event_key"] else {}
    )

    draw_by_fn = _load_draw_by_frame(replay_dir / "draw.jsonl.gz")
    meta_by_fn = {int(f["frame_num"]): f for f in (meta.get("frames") or ()) if "frame_num" in f}
    clock = MatchClock(summary.get("periods") or [])

    person_model = None
    if args.persons:
        from ultralytics import YOLO
        person_model = YOLO(str(REPO / "yolo26n.pt"))

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video {video_path}")
    vid_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    if airborne is not None:
        airborne.set_video_fps(vid_fps)

    # Walk the meta frames (usually ~10 fps or ~5 fps)
    meta_fns = sorted(meta_by_fn)
    if not meta_fns:
        raise RuntimeError("No frames in meta.json")
    slot_team_fill = _resolve_continuous_slot_teams(meta_by_fn, roster_alliance, vid_fps)

    radar = Radar(fm.length_m, fm.width_m, px_per_m=56, field_model=fm) if args.diag_dir else None
    diag_dir = Path(args.diag_dir) if args.diag_dir else None
    diag_times = [float(x) for x in args.diag_times.split(",") if x.strip()] if diag_dir else []
    saved_diags = set()

    # Sub-select frames: emit every ~1/sample_hz s, plus preceding burst_frames meta frames.
    # When launch detection is enabled, visit all meta_fns (~5-10 Hz) so volleys have crisp timing.
    period_frames = max(1, int(round(vid_fps / cfg.sample_hz)))
    emit_fns = []
    last_ef = None
    for fn in meta_fns:
        if last_ef is None or (fn - last_ef) >= period_frames:
            emit_fns.append(fn)
            last_ef = fn
    emit_set = set(emit_fns)

    fn_to_idx = {fn: i for i, fn in enumerate(meta_fns)}
    floor_needed = set()
    for ef in emit_fns:
        idx = fn_to_idx[ef]
        for k in range(cfg.burst_frames):
            j = max(0, idx - k)
            floor_needed.add(meta_fns[j])
    needed_set = set(meta_fns) if launch_det is not None else floor_needed

    start_fn = max(0, min(needed_set) - 1)
    end_fn = max(needed_set)
    if start_fn > 0:
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_fn)

    periods = summary.get("periods") or []
    auto_p = next((p for p in periods if str(p.get("label") or "").lower() == "auto"), None)
    tele_p = next((p for p in periods if str(p.get("label") or "").lower() == "teleop"), None)
    auto_end_fn = int(auto_p["end_frame"]) if (auto_p and auto_p.get("end_frame") is not None) else None
    tele_start_fn = int(tele_p["start_frame"]) if (tele_p and tele_p.get("start_frame") is not None) else None

    snapshots = []
    launch_timeline = []
    launch_video_timeline = []
    score_timeline = []
    cached_pboxes: dict[str, list] = {}
    last_p_t = -1e9
    prev_full_bgr = None
    prev_full_fi = -999
    prev2_full_bgr = None      # fi-2: the launch detector's fallback when fi-1 is an H.264 copy of fi
    prev2_full_fi = -999
    high_hz_ring: deque = deque(maxlen=(airborne.lookback_frames if airborne is not None else 15))
    high_hz_was_active = False
    fi = start_fn
    while fi <= end_fn:
        if fi not in needed_set:
            t_raw = float(fi) / vid_fps
            need_high = airborne is not None and airborne.is_high_hz_active(t_raw)
            need_prev = (fi + 1) in needed_set or (fi + 2) in needed_set
            if need_high or need_prev:
                ok_p, full_p = cap.read()
                if not ok_p:
                    break
                if need_high:
                    if airborne.cfg.main_only_high_hz:
                        v_main = next((v for v in views if v.name == "main"), views[0])
                        vf_raw = {
                            v_main.name: full_p[
                                v_main.crop[1]:v_main.crop[1] + v_main.crop[3],
                                v_main.crop[0]:v_main.crop[0] + v_main.crop[2],
                            ]
                        }
                    else:
                        vf_raw = {
                            v.name: full_p[v.crop[1]:v.crop[1] + v.crop[3], v.crop[0]:v.crop[0] + v.crop[2]]
                            for v in views
                        }
                    airborne.step_raw_frame(t_raw, vf_raw)
                if need_prev:
                    prev2_full_bgr, prev2_full_fi = prev_full_bgr, prev_full_fi
                    prev_full_bgr = full_p
                    prev_full_fi = fi
                fi += 1
                continue
            if not cap.grab():
                break
            fi += 1
            continue
        ok, full_bgr = cap.read()
        if not ok:
            break

        view_frames = {}
        prev_view_frames = {}
        p1 = prev_full_bgr if prev_full_fi == fi - 1 else None
        p2 = prev2_full_bgr if prev2_full_fi == fi - 2 else None
        for v in views:
            cx, cy, cw, ch = v.crop
            view_frames[v.name] = full_bgr[cy:cy + ch, cx:cx + cw]
            # Per view: broadcast graphics animate at 60p while the cameras repeat frames
            mp = pick_motion_prev(
                view_frames[v.name],
                p1[cy:cy + ch, cx:cx + cw] if p1 is not None else None,
                p2[cy:cy + ch, cx:cx + cw] if p2 is not None else None,
            )
            if mp is not None:
                prev_view_frames[v.name] = mp
        has_adj_prev = bool(prev_view_frames)
        prev2_full_bgr, prev2_full_fi = prev_full_bgr, prev_full_fi
        prev_full_bgr = full_bgr
        prev_full_fi = fi

        t_s = float(fi) / vid_fps
        mrec = meta_by_fn.get(fi) or {}
        drec = draw_by_fn.get(fi) or {}

        # Robot boxes from draw.jsonl.gz (non-ghost boxes) + field positions from meta.json
        slot_info = {}
        team_info = {}
        for r in (mrec.get("robots") or ()):
            if not (r.get("slot") and r.get("field_pos")):
                continue
            tn = hud_labels.norm_team(r.get("team_number"))
            if roster_alliance and tn not in roster_alliance:
                tn = slot_team_fill.get((fi, str(r["slot"])))
            elif tn is None:
                tn = slot_team_fill.get((fi, str(r["slot"])))
            al = (roster_alliance.get(tn) if tn else None) or str(r.get("alliance") or "blue")
            info = (
                str(tn or r["slot"]),
                al,
                float(r["field_pos"][0]), float(r["field_pos"][1]),
            )
            slot_info[r["slot"]] = info
            team_info[info[0]] = info
        rboxes = {v.name: [] for v in views}
        robots_by_view = {v.name: [] for v in views}
        seen_main = set()
        for e in drec.get("main") or ():
            if e.get("box") and not e.get("ghost"):
                rboxes["main"].append(e["box"])
                info = slot_info.get(e.get("slot"))
                if info:
                    seen_main.add(info[0])
                    robots_by_view["main"].append({
                        "key": info[0], "alliance": info[1], "x": info[2], "y": info[3], "box": e["box"],
                    })
        # Include occluded/ghosted robots with box=None so FuelLaunchDetector projects fallback boxes
        for rk, (_rk, al, rx, ry) in team_info.items():
            if rk not in seen_main:
                robots_by_view["main"].append({
                    "key": rk, "alliance": al, "x": rx, "y": ry, "box": None,
                })
        for cname, entries in (drec.get("corners") or {}).items():
            if cname in rboxes:
                for e in entries or ():
                    if e.get("box"):
                        rboxes[cname].append(e["box"])
                        info = slot_info.get(e.get("slot"))
                        if info:
                            robots_by_view[cname].append({
                                "key": info[0], "alliance": info[1], "x": info[2], "y": info[3], "box": e["box"],
                            })

        if person_model is not None and view_frames and (t_s - last_p_t) >= 0.45:
            # Run person masking on ALL views (main + corners) every 0.5 s so yellow-shirted
            # foreground staff don't leak through main OR corner cameras.
            vnames = list(view_frames.keys())
            vimgs = [view_frames[n] for n in vnames]
            res_list = person_model(vimgs, classes=[0], conf=0.30, verbose=False)
            cached_pboxes = {
                n: (res.boxes.xyxy.cpu().numpy().tolist() if res is not None and res.boxes is not None else [])
                for n, res in zip(vnames, res_list or ())
            }
            last_p_t = t_s
        pboxes = cached_pboxes

        rpos = [r["field_pos"] for r in (mrec.get("robots") or ())
                if r.get("field_pos") and r.get("state") == "visible"]

        clk = clock.at(fi) if clock.ok else None
        period = clk[0] if clk else None
        t_match = clk[1] if clk else None
        remaining = clk[2] if clk else None
        if period is None and auto_end_fn is not None and fi > auto_end_fn:
            if (tele_start_fn is not None and fi < tele_start_fn) or (
                tele_start_fn is None and fi <= auto_end_fn + int(round(4.0 * vid_fps))
            ):
                period = "auto_pause"
                remaining = 0.0

        active_launches = []
        if launch_det is not None:
            lstates = launch_det.update(
                t_s, view_frames, robots_by_view,
                person_boxes=pboxes, all_robot_boxes=rboxes,
                prev_view_frames=(prev_view_frames if has_adj_prev else None),
                prev_dt_s=(1.0 / vid_fps if has_adj_prev else None),
            )
            launch_timeline.append((float(t_match) if t_match is not None else t_s, lstates))
            launch_video_timeline.append((float(t_s), lstates))
            if mrec.get("scores"):
                score_timeline.append((float(t_s), dict(mrec["scores"]), period, remaining))
            active_launches = launch_det.active_radar_actions()

            if airborne is not None:
                now_active = airborne.update_launch_state(
                    t_s, lstates, robots_by_view,
                    person_boxes=pboxes, all_robot_boxes=rboxes,
                )
                if now_active and not high_hz_was_active and high_hz_ring:
                    for b_ts, b_vf in list(high_hz_ring):
                        airborne.step_raw_frame(b_ts, b_vf)
                    high_hz_ring.clear()
                if now_active:
                    airborne.step_raw_frame(
                        t_s, view_frames,
                        robots_by_view=robots_by_view,
                        person_boxes=pboxes, all_robot_boxes=rboxes,
                    )
                else:
                    high_hz_ring.append((t_s, {k: im.copy() for k, im in view_frames.items()}))
                high_hz_was_active = now_active

        if fi not in floor_needed:
            fi += 1
            continue

        is_emit = fi in emit_set
        snap = tracker.update(
            frame_num=fi, t_s=t_s, view_frames=view_frames,
            robot_boxes=rboxes, person_boxes=pboxes, robot_positions_m=rpos,
            t_match=t_match, period=period, remaining=remaining,
            force_emit=is_emit,
        )
        if is_emit and snap is not None:
            snap["launches"] = active_launches
            snapshots.append(snap)
            if diag_dir is not None and t_match is not None:
                for dt_target in diag_times:
                    if dt_target not in saved_diags and t_match >= dt_target:
                        saved_diags.add(dt_target)
                        rtracks = [
                            RadarTrack(
                                pos=tuple(r["field_pos"]),
                                alliance=(
                                    roster_alliance.get(hud_labels.norm_team(r.get("team_number")) or "")
                                    or r.get("alliance")
                                ),
                                team=str(r["team_number"]) if r.get("team_number") else None,
                                state=r.get("state", "visible"),
                            )
                            for r in (mrec.get("robots") or ()) if r.get("field_pos")
                        ]
                        rad_img = radar.render(
                            rtracks,
                            floor_fuel={"density": tracker.density, "clusters": snap["clusters"]},
                            pieces=snap.get("pieces"),
                            launches=active_launches,
                        )
                        vis_main = view_frames["main"].copy()
                        py = score_yellow_fuel(vis_main, cfg)
                        tint = np.zeros_like(vis_main); tint[:, :, 1] = 255
                        vis_main = np.where((py > 0.35)[:, :, None],
                                            (vis_main * 0.65 + tint * 0.35).astype(np.uint8), vis_main)
                        if launch_det is not None:
                            for u0, v0, du, dv in launch_det._last_tracklets.get("main", ()):
                                cv2.arrowedLine(vis_main, (int(u0), int(v0)),
                                                (int(u0 + du * 2.5), int(v0 + dv * 2.5)),
                                                (0, 255, 255), 2, tipLength=0.35)
                        for b in rboxes.get("main", ()):
                            cv2.rectangle(vis_main, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), (255, 200, 0), 2)
                        for b in pboxes.get("main", ()):
                            cv2.rectangle(vis_main, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), (255, 0, 255), 2)
                        w_out = max(rad_img.shape[1], 1100)
                        top_h = int(round(vis_main.shape[0] * w_out / vis_main.shape[1]))
                        bot_h = int(round(rad_img.shape[0] * w_out / rad_img.shape[1]))
                        out = np.vstack([
                            cv2.resize(vis_main, (w_out, top_h), interpolation=cv2.INTER_AREA),
                            cv2.resize(rad_img, (w_out, bot_h), interpolation=cv2.INTER_AREA),
                        ])
                        act_txt = " ".join(f"{ln['robot']}:{ln['action'][0].upper()}" for ln in active_launches)
                        cv2.putText(out, f"t_match={t_match:.1f}s  zones: B={snap['zones']['blue_alliance']['mass']:.2f} "
                                         f"N={snap['zones']['neutral']['mass']:.2f} R={snap['zones']['red_alliance']['mass']:.2f} m2  "
                                         f"pieces={len(snap.get('pieces') or ())}  {act_txt}",
                                    (12, top_h + 24), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 255), 2, cv2.LINE_AA)
                        diag_dir.mkdir(parents=True, exist_ok=True)
                        cv2.imwrite(str(diag_dir / f"real_t{int(round(dt_target)):03d}s.png"), out)
        fi += 1

    cap.release()
    elapsed = time.perf_counter() - t0
    out_path = Path(args.out) if args.out else (replay_dir / "floor_fuel.json.gz")
    doc = tracker.build_document(
        snapshots, season=season_stem,
        meta={"replay_id": args.replay, "video_path": str(video_path),
              "event_key": ctx["event_key"], "match_key": ctx["match_key"]},
    )
    ball_summary = None
    ball_events = ()
    air_samples = ()
    if airborne is not None:
        airborne.flush()
        ball_summary = airborne.summary()
        ball_events = airborne.events
        air_samples = airborne.air_samples
        doc["ball_tracking"] = ball_summary

    attribution = None
    if launch_video_timeline and score_timeline:
        attribution = attribute_match_points(
            launch_video_timeline, score_timeline,
            ball_events=ball_events,
            air_samples=air_samples,
            tba_hub_scores=ctx["tba_hub_scores"],
            match13_xp=m13_xp,
            alliances=ctx["alliances"],
        )
        doc["point_attribution"] = attribution

    volleys = extract_volleys(launch_timeline) if launch_det is not None else []
    if volleys and (ball_events or attribution):
        t_off = float(launch_video_timeline[0][0]) - float(launch_timeline[0][0]) if (launch_video_timeline and launch_timeline) else 0.0
        shifted_events = [
            {**ev.to_dict(), "t_launch": ev.t_launch - t_off, "t_end": ev.t_end - t_off}
            for ev in ball_events
        ]
        shifted_attr = (
            {**attribution, "events": [{**ae, "t": float(ae["t"]) - t_off} for ae in attribution.get("events", ())]}
            if attribution else None
        )
        volleys = enrich_volleys_with_balls(volleys, shifted_events, shifted_attr)
    doc["volleys"] = volleys
    save_floor_fuel(out_path, doc)
    res = {
        "replay_id": args.replay,
        "out_path": str(out_path),
        "n_snapshots": len(snapshots),
        "n_volleys": len(volleys),
        "elapsed_s": round(elapsed, 2),
        "file_kb": round(out_path.stat().st_size / 1024.0, 1),
    }
    if ball_summary is not None:
        res["high_hz_steps"] = ball_summary["high_hz_steps"]
        res["hub_balls_60hz"] = ball_summary["hub_balls_by_alliance"]
    if attribution is not None:
        res["point_attribution"] = attribution["robots"]
        res["attribution_methods"] = attribution["method_totals"]
    return res


def main():
    ap = argparse.ArgumentParser(description="Run FloorFuelTracker standalone on a replay")
    ap.add_argument("--replay", required=True, help="Replay UUID")
    ap.add_argument("--replay-dir", default=None)
    ap.add_argument("--db", default=str(REPO / "frc_scorer.db"))
    ap.add_argument("--video", default=None)
    ap.add_argument("--out", default=None, help="Output .json.gz path (default: inside replay dir)")
    ap.add_argument("--diag-dir", default=None, help="Save visual diagnostic PNGs here")
    ap.add_argument("--diag-times", default="2,18,50,95,135")
    ap.add_argument("--sample-hz", type=float, default=2.0)
    ap.add_argument("--cell-m", type=float, default=0.25)
    ap.add_argument("--burst-frames", type=int, default=3)
    ap.add_argument("--burst-quantile", type=float, default=0.0)
    ap.add_argument("--grazing-exp", type=float, default=0.75)
    ap.add_argument("--ema-tau-s", type=float, default=0.60)
    ap.add_argument("--main-only", action="store_true")
    ap.add_argument("--persons", action="store_true", help="Run yolo26n.pt person masking")
    ap.add_argument("--corners", action=argparse.BooleanOptionalAction, default=True,
                    help="Also track airborne balls on the corner views and fuse them into the "
                         "main view's shooter attribution (knob airborne_corner_views, default "
                         "on; --no-corners = main view only)")
    ap.add_argument("--roi-wide", action=argparse.BooleanOptionalAction, default=False,
                    help="60 Hz search region covers every robot of a launching alliance")
    ap.add_argument("--stream-floor", action=argparse.BooleanOptionalAction, default=False,
                    help="Shooter can't be above the lowest rising ball of the stream "
                         "(knob airborne_stream_floor)")
    ap.add_argument("--pass-gate", action=argparse.BooleanOptionalAction, default=True,
                    help="A passing ball must fly: free-flight arc from its robot into its own "
                         "alliance zone, else it counts as neither pass nor shot "
                         "(knob airborne_pass_gate, default on)")
    ap.add_argument("--hidden-shooter", action=argparse.BooleanOptionalAction, default=False,
                    help="Credit balls rising over a hub to the robot behind it "
                         "(knob airborne_hidden_shooter)")
    ap.add_argument("--zone-visitor", action=argparse.BooleanOptionalAction, default=True,
                    help="A robot in the opponent's zone keeps only balls that leave it; one that "
                         "flies at that zone's hub goes to a home robot "
                         "(knob airborne_zone_visitor, default on)")
    ap.add_argument("--no-launches", action="store_true", help="Disable shooting/passing detector")
    ap.add_argument("--no-high-hz", action="store_true", help="Disable adaptive 60 Hz airborne ball tracker")
    ap.add_argument("--no-yolo-pieces", action="store_true", help="Use BEV peaks instead of models/fuel_yolo26s.pt")
    args = ap.parse_args()

    res = run_replay(args)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
