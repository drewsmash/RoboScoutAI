#!/usr/bin/env python3
"""Fast parallel shooting/passing, 60 Hz ball-tracking, and point-attribution
batch runner (analysis only — no HUD video rendering).

Processes every complete match replay in an event, extracts shooting & passing
volleys with robot field locations, runs adaptive 60 Hz ballistic airborne ball
tracking, attributes actual match scores (OCR + official TBA hubScore + Match13
teleop xP), and writes:

  data/fuel_attribution/<event>/matches/<match_key>.json
  data/fuel_attribution/<event>/<event>_fuel_attribution_summary.json

Example:
    .venv/bin/python scripts/fuel_attribution_batch.py 2026cur --workers 5 --resume
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import sqlite3
import sys
import time
import traceback
from collections import defaultdict, deque
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from scripts import floor_fuel_run as ffr
from web import hud_labels, match13
from web.field.airborne_ball_tracker import AirborneBallTracker, AirborneTrackerConfig
from web.field.field_model import FieldModel
from web.field.fuel_launch import FuelLaunchConfig, FuelLaunchDetector, extract_volleys, pick_motion_prev
from web.field.occlusion import hub_prisms
from web.field.score_attribution import attribute_match_points, enrich_volleys_with_balls
from web.scouting import field_rules, loader
from web.scouting.clock import MatchClock


def _match_sort_key(mk: str) -> tuple[int, int, int]:
    lvl, set_no, num = loader.parse_match_key(mk)
    order = {"qm": 0, "ef": 1, "qf": 2, "sf": 3, "f": 4}.get(lvl, 9)
    return (order, set_no, num)


def select_event_replays(db_path: Path, event_key: str) -> list[tuple[str, dict]]:
    """Return sorted ``[(match_key, replay_row), ...]`` matching scouting loader's pick."""
    conn = sqlite3.connect(str(db_path))
    try:
        cands = loader.candidate_replays(conn, event_key)
    finally:
        conn.close()

    picked: list[tuple[str, dict]] = []
    for mk in sorted(cands.keys(), key=_match_sort_key):
        row, _meta, _legacy = loader.pick_replay(cands[mk])
        if not row:
            continue
        vp = row.get("source_video_path") or ""
        if not vp:
            continue
        if not (Path(vp).is_file() or (REPO / "web" / "uploads" / Path(vp).name).is_file()):
            continue
        rd = REPO / "web" / "replays" / str(row["id"])
        if not (rd / "meta.json").is_file():
            continue
        picked.append((mk, row))
    return picked


def analyze_match(
    event_key: str,
    match_key: str,
    replay_id: str,
    db_path: Path,
    out_path: Path,
    include_ball_events: bool = True,
) -> dict:
    """Run fast main-view LaunchNet + adaptive 60 Hz ball tracking + point attribution."""
    t0 = time.perf_counter()
    replay_dir = REPO / "web" / "replays" / replay_id
    from web.field.output_push import unpush_meta
    # raw positions: the live fuel path joins launches with raw tracker rows
    meta = unpush_meta(json.loads((replay_dir / "meta.json").read_text()))
    summary = meta.get("summary") or {}
    video_path = ffr._resolve_video(replay_id, db_path, None)
    ctx = ffr._load_replay_context(replay_id, db_path)
    if not ctx["event_key"]:
        ctx["event_key"] = event_key
    if not ctx["match_key"]:
        ctx["match_key"] = match_key
    roster_alliance = {
        **{t: "blue" for t in ctx["alliances"].get("blue") or ()},
        **{t: "red" for t in ctx["alliances"].get("red") or ()},
    }
    if len(roster_alliance) < 6:
        for t, al in ffr._load_roster_alliance(replay_id, db_path).items():
            roster_alliance.setdefault(t, al)

    # Load main + corner views: 60 Hz airborne tracker stays main-only (fast, zero multi-cam
    # double counts), while corner_left/corner_right assist LaunchNet during Auto to catch
    # shooters occluded behind the opaque Hub prism.
    views = ffr._load_replay_views(meta, main_only=False)
    v_main = views[0]
    corner_views = [v for v in views[1:] if v.name in ("corner_left", "corner_right")]

    season_stem = (summary.get("hud_static") or {}).get("field_season") or "2026-rebuilt-welded"
    fm = FieldModel.load(season_stem)
    prisms = hub_prisms(fm)
    rules = field_rules.auto_rules(2026)
    az = rules.alliance_zone_x if rules else fm.length_m / 3.0

    launch_det = FuelLaunchDetector(
        (fm.length_m, fm.width_m), views, cfg=FuelLaunchConfig(),
        prisms=prisms, alliance_zone_x=az,
    )
    airborne = AirborneBallTracker(
        (fm.length_m, fm.width_m), [v_main],
        # AIRBORNE_ZONE_VISITOR=0: A/B the zone visitor rule (default on)
        cfg=AirborneTrackerConfig(
            zone_visitor_rule=os.environ.get("AIRBORNE_ZONE_VISITOR", "1") != "0"),
        prisms=prisms, alliance_zone_x=az,
    )
    m13_xp = match13.get_match_team_xp(ctx["event_key"], ctx["match_key"], allow_network=False)

    draw_by_fn = ffr._load_draw_by_frame(replay_dir / "draw.jsonl.gz")
    meta_by_fn = {int(f["frame_num"]): f for f in (meta.get("frames") or ()) if "frame_num" in f}
    periods = summary.get("periods") or []
    clock = MatchClock(periods)
    auto_p = next((p for p in periods if str(p.get("label") or "").lower() == "auto"), None)
    tele_p = next((p for p in periods if str(p.get("label") or "").lower() == "teleop"), None)
    auto_end_fn = int(auto_p["end_frame"]) if (auto_p and auto_p.get("end_frame") is not None) else None
    tele_start_fn = int(tele_p["start_frame"]) if (tele_p and tele_p.get("start_frame") is not None) else None

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video {video_path}")
    vid_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    airborne.set_video_fps(vid_fps)

    meta_fns = sorted(meta_by_fn)
    if not meta_fns:
        cap.release()
        raise RuntimeError(f"No frames in meta.json for {match_key}")
    slot_team_fill = ffr._resolve_continuous_slot_teams(meta_by_fn, roster_alliance, vid_fps)

    needed_set = set(meta_fns)
    start_fn = max(0, min(needed_set) - 1)
    end_fn = max(needed_set)
    if start_fn > 0:
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_fn)

    cx, cy, cw, ch = v_main.crop
    launch_timeline = []
    launch_video_timeline = []
    score_timeline = []
    # Full source frames fi-1 / fi-2 for the launch detector's frame difference
    # (fi-2 replaces a fi-1 that repeats fi's camera image: see pick_motion_prev).
    prev_full = prev2_full = None
    prev_full_fi = prev2_full_fi = -999
    high_hz_ring: deque = deque(maxlen=airborne.lookback_frames)
    high_hz_was_active = False
    auto_corner_end_fn = (auto_end_fn + int(round(2.5 * vid_fps))) if auto_end_fn is not None else -1
    al_roster_lists = {
        al: [str(t) for t in (ctx["alliances"].get(al) or ())]
        for al in ("blue", "red")
    }

    fi = start_fn
    while fi <= end_fn:
        if fi not in needed_set:
            t_raw = float(fi) / vid_fps
            need_high = airborne.is_high_hz_active(t_raw)
            need_prev = (fi + 1) in needed_set or (fi + 2) in needed_set
            if need_high or need_prev:
                ok_p, full_p = cap.read()
                if not ok_p:
                    break
                if need_high:
                    airborne.step_raw_frame(t_raw, {"main": full_p[cy:cy + ch, cx:cx + cw]})
                if need_prev:
                    prev2_full, prev2_full_fi = prev_full, prev_full_fi
                    prev_full, prev_full_fi = full_p, fi
                fi += 1
                continue
            if not cap.grab():
                break
            fi += 1
            continue

        ok, full_bgr = cap.read()
        if not ok:
            break
        main_bgr = full_bgr[cy:cy + ch, cx:cx + cw]
        p1 = prev_full if prev_full_fi == fi - 1 else None
        p2 = prev2_full if prev2_full_fi == fi - 2 else None
        has_adj_prev = p1 is not None

        def _motion_prev(cur, x, y, w, h):
            return pick_motion_prev(cur, p1[y:y + h, x:x + w],
                                    p2[y:y + h, x:x + w] if p2 is not None else None)

        vf_launch: dict[str, np.ndarray] = {"main": main_bgr}
        prev_vf: Optional[dict[str, np.ndarray]] = (
            {"main": _motion_prev(main_bgr, cx, cy, cw, ch)} if has_adj_prev else None
        )
        prev2_full, prev2_full_fi = prev_full, prev_full_fi
        prev_full, prev_full_fi = full_bgr, fi

        t_s = float(fi) / vid_fps
        mrec = meta_by_fn.get(fi) or {}
        drec = draw_by_fn.get(fi) or {}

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

        rboxes: dict[str, list] = {"main": []}
        robots_by_view: dict[str, list[dict]] = {"main": []}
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
        for rk, (_rk, al, rx, ry) in team_info.items():
            if rk not in seen_main:
                robots_by_view["main"].append({
                    "key": rk, "alliance": al, "x": rx, "y": ry, "box": None,
                })

        # During Auto (+ Auto->Teleop pause), also feed calibrated corner_left/corner_right
        # views so shooters occluded behind the opaque Hub prism are seen & separated.
        if corner_views and fi <= auto_corner_end_fn:
            corners_drec = drec.get("corners") or {}
            for vc in corner_views:
                vx, vy, vw, vh = vc.crop
                cbgr = full_bgr[vy:vy + vh, vx:vx + vw]
                vf_launch[vc.name] = cbgr
                if prev_vf is not None:
                    prev_vf[vc.name] = _motion_prev(cbgr, vx, vy, vw, vh)
                rboxes[vc.name] = []
                robots_by_view[vc.name] = []
                seen_corner = set()
                for ce in corners_drec.get(vc.name) or ():
                    cbox = ce.get("box")
                    if not cbox or ce.get("ghost"):
                        continue
                    rboxes[vc.name].append(cbox)
                    c_slot = ce.get("slot")
                    info = slot_info.get(c_slot) if c_slot else None
                    if info:
                        rk_c, al_c, rx_c, ry_c = info
                    else:
                        al_c = str(ce.get("alliance") or "")
                        if al_c not in ("blue", "red"):
                            continue
                        # Try parsing team number from corner live_text, else pigeonhole
                        # when exactly 1 alliance roster teammate is missing from main.
                        rk_c = None
                        ltxt = str(ce.get("live_text") or "").strip()
                        if ltxt:
                            tok = ltxt.split()[0].rstrip("?")
                            tn_c = hud_labels.norm_team(tok)
                            if tn_c and roster_alliance.get(tn_c) == al_c:
                                rk_c = tn_c
                        if rk_c is None:
                            missing_al = [
                                t for t in al_roster_lists[al_c]
                                if t not in seen_main and t not in seen_corner
                            ]
                            if len(missing_al) == 1:
                                rk_c = missing_al[0]
                        if rk_c is None:
                            continue
                        u_foot = 0.5 * (float(cbox[0]) + float(cbox[2]))
                        v_foot = float(cbox[3])
                        xy_c = vc.cal.image_to_field((u_foot, v_foot))
                        if xy_c is None:
                            continue
                        rx_c = max(0.0, min(fm.length_m, float(xy_c[0])))
                        ry_c = max(0.0, min(fm.width_m, float(xy_c[1])))
                    if rk_c in seen_corner:
                        continue
                    seen_corner.add(rk_c)
                    robots_by_view[vc.name].append({
                        "key": rk_c, "alliance": al_c, "x": rx_c, "y": ry_c, "box": cbox,
                    })

        clk = clock.at(fi) if clock.ok else None
        period = clk[0] if clk else None
        t_match = clk[1] if clk else None
        remaining = clk[2] if clk else None
        # Reclaim the 3-second Auto->Teleop pause into Auto (late-Auto volleys land & register
        # on the broadcast scoreboard during this pause; previously dropped into shift='teleop').
        if period is None and auto_end_fn is not None and fi > auto_end_fn:
            if (tele_start_fn is not None and fi < tele_start_fn) or (
                tele_start_fn is None and fi <= auto_end_fn + int(round(4.0 * vid_fps))
            ):
                period = "auto_pause"
                remaining = 0.0

        lstates = launch_det.update(
            t_s, vf_launch, robots_by_view,
            all_robot_boxes=rboxes,
            prev_view_frames=prev_vf,
            prev_dt_s=(1.0 / vid_fps if has_adj_prev else None),
        )
        launch_timeline.append((float(t_match) if t_match is not None else t_s, lstates))
        launch_video_timeline.append((float(t_s), lstates))
        if mrec.get("scores"):
            score_timeline.append((float(t_s), dict(mrec["scores"]), period, remaining))

        now_active = airborne.update_launch_state(
            t_s, lstates, robots_by_view, all_robot_boxes=rboxes,
        )
        if now_active and not high_hz_was_active and high_hz_ring:
            for b_ts, b_bgr in list(high_hz_ring):
                airborne.step_raw_frame(b_ts, {"main": b_bgr})
            high_hz_ring.clear()
        if now_active:
            airborne.step_raw_frame(
                t_s, {"main": main_bgr},
                robots_by_view=robots_by_view, all_robot_boxes=rboxes,
            )
        else:
            high_hz_ring.append((t_s, main_bgr.copy()))
        high_hz_was_active = now_active
        fi += 1

    cap.release()
    airborne.flush()

    ball_summary = airborne.summary()
    # Keep JSON lean: drop pixel trail polylines (`pts`) and dense `air_samples`
    if include_ball_events:
        ball_summary["events"] = [
            {k: v for k, v in ev.items() if k != "pts"}
            for ev in ball_summary.get("events") or ()
        ]
    else:
        ball_summary.pop("events", None)
    ball_summary.pop("air_samples", None)

    attribution = attribute_match_points(
        launch_video_timeline, score_timeline,
        ball_events=airborne.events,
        air_samples=airborne.air_samples,
        tba_hub_scores=ctx["tba_hub_scores"],
        match13_xp=m13_xp,
        alliances=ctx["alliances"],
    )

    volleys = extract_volleys(launch_timeline, field_dims=(fm.length_m, fm.width_m))
    t_off = (
        float(launch_video_timeline[0][0]) - float(launch_timeline[0][0])
        if (launch_video_timeline and launch_timeline) else 0.0
    )
    shifted_events = [
        {**ev.to_dict(), "t_launch": ev.t_launch - t_off, "t_end": ev.t_end - t_off}
        for ev in airborne.events
    ]
    shifted_attr = {
        **attribution,
        "events": [{**ae, "t": float(ae["t"]) - t_off} for ae in attribution.get("events", ())],
    }
    volleys = enrich_volleys_with_balls(volleys, shifted_events, shifted_attr)

    # Also align shooting_positions timestamps to match time `t_match`
    for rk, rec in (attribution.get("robots") or {}).items():
        for p in rec.get("shooting_positions") or ():
            p["t_match"] = round(max(0.0, float(p["t"]) - t_off), 2)

    comp_level, set_no, match_no = loader.parse_match_key(match_key)
    elapsed = time.perf_counter() - t0
    doc = {
        "schema_version": 1,
        "event_key": event_key,
        "match_key": match_key,
        "comp_level": comp_level,
        "set_number": set_no,
        "match_number": match_no,
        "replay_id": replay_id,
        "field_dims_m": [round(fm.length_m, 3), round(fm.width_m, 3)],
        "alliances": ctx["alliances"],
        "tba_hub_scores": ctx["tba_hub_scores"],
        "point_attribution": attribution,
        "volleys": volleys,
        "ball_tracking": ball_summary,
        "elapsed_s": round(elapsed, 2),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(doc, indent=1), encoding="utf-8")
    os.replace(tmp, out_path)

    return {
        "match_key": match_key,
        "replay_id": replay_id,
        "elapsed_s": round(elapsed, 2),
        "n_volleys": len(volleys),
        "high_hz_steps": ball_summary["high_hz_steps"],
        "hub_balls_60hz": ball_summary["hub_balls_by_alliance"],
        "reconciled_with_tba": attribution["reconciled_with_tba"],
        "alliance_totals": attribution["alliance_totals"],
    }


def _worker_task(payload: tuple) -> dict:
    event_key, match_key, replay_id, db_str, out_str = payload
    try:
        # Limit per-process OpenCV / PyTorch CPU threads when running multi-worker
        cv2.setNumThreads(2)
        import torch
        torch.set_num_threads(2)
        return {"ok": True, **analyze_match(event_key, match_key, replay_id, Path(db_str), Path(out_str))}
    except Exception as e:
        return {
            "ok": False,
            "match_key": match_key,
            "replay_id": replay_id,
            "error": f"{type(e).__name__}: {e}",
            "traceback": traceback.format_exc(limit=4),
        }


def build_event_summary(event_key: str, matches_dir: Path, out_summary: Path) -> dict:
    """Aggregate all per-match attribution JSONs into an event-wide team & match summary."""
    match_files = sorted(matches_dir.glob("*.json"), key=lambda p: _match_sort_key(p.stem))
    team_matches: dict[str, list[dict]] = defaultdict(list)
    team_shoot_locs: dict[str, list[dict]] = defaultdict(list)
    match_rows: list[dict] = []
    method_totals: dict[str, float] = defaultdict(float)

    for mf in match_files:
        doc = json.loads(mf.read_text(encoding="utf-8"))
        mk = doc["match_key"]
        pa = doc.get("point_attribution") or {}
        bt = doc.get("ball_tracking") or {}
        for m_name, pts in (pa.get("method_totals") or {}).items():
            method_totals[m_name] += float(pts)

        match_rows.append({
            "match_key": mk,
            "comp_level": doc.get("comp_level"),
            "set_number": doc.get("set_number"),
            "match_number": doc.get("match_number"),
            "replay_id": doc.get("replay_id"),
            "alliances": doc.get("alliances"),
            "reconciled_with_tba": pa.get("reconciled_with_tba"),
            "used_match13": pa.get("used_match13"),
            "alliance_totals": pa.get("alliance_totals"),
            "hub_balls_60hz": bt.get("hub_balls_by_alliance"),
            "high_hz_steps": bt.get("high_hz_steps"),
            "n_volleys": len(doc.get("volleys") or ()),
        })

        for rk, rec in (pa.get("robots") or {}).items():
            if not str(rk).isdigit():
                continue
            locs = rec.get("shooting_positions") or []
            team_matches[rk].append({
                "match_key": mk,
                "comp_level": doc.get("comp_level"),
                "match_number": doc.get("match_number"),
                "alliance": rec.get("alliance"),
                "auto_points": rec.get("auto_points"),
                "teleop_points": rec.get("teleop_points"),
                "total_points": rec.get("total_points"),
                "shots_counted_60hz": rec.get("shots_counted_60hz"),
                "clean_shots_60hz": rec.get("clean_shots_60hz"),
                "passes_counted_60hz": rec.get("passes_counted_60hz"),
                "shooting_s": rec.get("shooting_s"),
                "passing_s": rec.get("passing_s"),
                "estimated_fire_rate_bps": rec.get("estimated_fire_rate_bps"),
                "mean_shooting_pos_alliance": rec.get("mean_shooting_pos_alliance"),
                "shooting_dist_to_hub_m": rec.get("shooting_dist_to_hub_m"),
            })
            for p in locs:
                team_shoot_locs[rk].append({
                    "match_key": mk,
                    "t_match": p.get("t_match", p.get("t")),
                    "period": p.get("period"),
                    "x": p["x"], "y": p["y"],
                    "ax": p["ax"], "ay": p["ay"],
                    "dist_to_hub_m": p["dist_to_hub_m"],
                })

    teams_out = {}
    for rk in sorted(team_matches.keys(), key=lambda x: int(x)):
        rows = team_matches[rk]
        # Prefer qual matches for summary averages if available, else all matches
        qual_rows = [r for r in rows if r.get("comp_level") == "qm"] or rows
        locs = team_shoot_locs.get(rk) or []
        rates = [r["estimated_fire_rate_bps"] for r in qual_rows if r.get("estimated_fire_rate_bps") is not None]
        dists = [p["dist_to_hub_m"] for p in locs]
        teams_out[rk] = {
            "team_number": int(rk),
            "n_matches_total": len(rows),
            "n_matches_qual": len([r for r in rows if r.get("comp_level") == "qm"]),
            "auto_points_per_match": round(float(np.mean([r["auto_points"] for r in qual_rows])), 1),
            "teleop_points_per_match": round(float(np.mean([r["teleop_points"] for r in qual_rows])), 1),
            "total_points_per_match": round(float(np.mean([r["total_points"] for r in qual_rows])), 1),
            "shots_60hz_per_match": round(float(np.mean([r["shots_counted_60hz"] for r in qual_rows])), 1),
            "passes_60hz_per_match": round(float(np.mean([r["passes_counted_60hz"] for r in qual_rows])), 1),
            "shooting_s_per_match": round(float(np.mean([r["shooting_s"] for r in qual_rows])), 1),
            "passing_s_per_match": round(float(np.mean([r["passing_s"] for r in qual_rows])), 1),
            "estimated_fire_rate_bps": round(float(np.mean(rates)), 2) if rates else None,
            "mean_shooting_pos_alliance": (
                [round(float(np.mean([p["ax"] for p in locs])), 2),
                 round(float(np.mean([p["ay"] for p in locs])), 2)]
                if locs else None
            ),
            "shooting_dist_to_hub_m": (
                {"mean": round(float(np.mean(dists)), 2),
                 "min": round(float(np.min(dists)), 2),
                 "max": round(float(np.max(dists)), 2)}
                if dists else None
            ),
            "n_shooting_location_samples": len(locs),
            "shooting_locations": locs,
            "matches": rows,
        }

    summary = {
        "schema_version": 1,
        "event_key": event_key,
        "n_matches": len(match_rows),
        "n_teams": len(teams_out),
        "coordinate_frame": {
            "units": "m",
            "field_m": [16.541, 8.069],
            "absolute": "x, y in WPILib meters (blue-right origin, +x toward red)",
            "alliance": "ax, ay in alliance-perspective meters (own alliance wall at ax=0, own hub at ax~4.625, ay~4.035)",
        },
        "method_totals": {k: round(v, 1) for k, v in sorted(method_totals.items())},
        "teams": teams_out,
        "matches": match_rows,
    }
    out_summary.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_summary.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(summary, indent=1), encoding="utf-8")
    os.replace(tmp, out_summary)
    return summary


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("event_key")
    ap.add_argument("--db", default=str(REPO / "frc_scorer.db"))
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--match", action="append", default=[], help="Only run specific match(es)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--resume", action="store_true", help="Skip matches already written in out-dir/matches")
    ap.add_argument("--summary-only", action="store_true", help="Only rebuild event summary JSON")
    args = ap.parse_args()

    out_dir = Path(args.out_dir) if args.out_dir else (REPO / "data" / "fuel_attribution" / args.event_key)
    matches_dir = out_dir / "matches"
    matches_dir.mkdir(parents=True, exist_ok=True)
    out_summary = out_dir / f"{args.event_key}_fuel_attribution_summary.json"

    if not args.summary_only:
        picked = select_event_replays(Path(args.db), args.event_key)
        if args.match:
            want = set(args.match)
            picked = [(mk, r) for mk, r in picked if mk in want]

        tasks = []
        skipped = 0
        for mk, r in picked:
            out_p = matches_dir / f"{mk}.json"
            if args.resume and out_p.is_file() and out_p.stat().st_size > 100:
                skipped += 1
                continue
            tasks.append((args.event_key, mk, str(r["id"]), str(args.db), str(out_p)))

        print(
            f"[fuel-attr] {args.event_key}: {len(picked)} matches total, "
            f"{skipped} skipped (resume), {len(tasks)} to run with {args.workers} workers",
            flush=True,
        )
        t_all = time.perf_counter()
        ok_cnt = fail_cnt = 0
        if args.workers <= 1:
            for idx, task in enumerate(tasks, 1):
                res = _worker_task(task)
                if res["ok"]:
                    ok_cnt += 1
                    print(
                        f"  [{idx}/{len(tasks)}] OK   {res['match_key']:14s} "
                        f"{res['elapsed_s']:5.1f}s  60Hz={res['hub_balls_60hz']}  volleys={res['n_volleys']}",
                        flush=True,
                    )
                else:
                    fail_cnt += 1
                    print(f"  [{idx}/{len(tasks)}] FAIL {res['match_key']:14s}: {res['error']}", flush=True)
        else:
            with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as pool:
                futs = [pool.submit(_worker_task, t) for t in tasks]
                for idx, fut in enumerate(concurrent.futures.as_completed(futs), 1):
                    res = fut.result()
                    if res["ok"]:
                        ok_cnt += 1
                        print(
                            f"  [{idx}/{len(tasks)}] OK   {res['match_key']:14s} "
                            f"{res['elapsed_s']:5.1f}s  60Hz={res['hub_balls_60hz']}  volleys={res['n_volleys']}",
                            flush=True,
                        )
                    else:
                        fail_cnt += 1
                        print(f"  [{idx}/{len(tasks)}] FAIL {res['match_key']:14s}: {res['error']}", flush=True)
        print(
            f"[fuel-attr] batch finished in {time.perf_counter() - t_all:.1f}s: "
            f"{ok_cnt} ok, {fail_cnt} failed, {skipped} skipped",
            flush=True,
        )

    summ = build_event_summary(args.event_key, matches_dir, out_summary)
    print(
        f"[fuel-attr] wrote summary ({summ['n_matches']} matches, {summ['n_teams']} teams) -> {out_summary}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
