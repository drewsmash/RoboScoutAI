#!/usr/bin/env python3
"""Robot-height sidecars: tight whole-robot boxes for sampled replay frames.

The archetype metric's image height (web/scouting/robot_height.py) needs TIGHT
robot boxes. Replays made before 2026-11-28 store bumper-expanded boxes in their
draw log (median h/w ~1.45: useless for height), newer ones store tight boxes
(median h/w ~0.8-0.95). Per match this picks replay frames >= --step-frames apart
that have labelled robots (team + field position), gets a box for each labelled
robot and writes the boxes that pass the pixel filters, with their geometry, to

    data/robot_height/{event}/{match}.json

Box sources (--source):
  draw      the replay's draw.jsonl.gz main boxes, if the match's median box
            h/w <= 1.1 (tight); a match whose boxes are not tight is skipped;
  detector  re-run the unified detector (det_v5, else det_v4) on the main view
            of the source video, matching each labelled robot to the detection
            whose ground point is nearest its field position (< 1 m, mutual);
  auto      draw when tight, else detector (default).

  .venv/bin/python scripts/robot_height_backfill.py --event 2026cur
  .venv/bin/python scripts/robot_height_backfill.py --event 2026cur --matches 2026cur_qm8,2026cur_qm11 --force
  .venv/bin/python scripts/robot_height_backfill.py --event 2026cascmp --source draw --workers 8

Existing sidecars are kept unless --force. GPU: one model per worker (detector).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from web.scouting import robot_height as rh  # noqa: E402

MODELS = ("runs/train/det_v5_yolo26l_1280/weights/best.pt",
          "runs/train/det_v4_yolo26l_synth/weights/best.pt")
DET_CONF = 0.3
DET_IMGSZ = 960
MATCH_DIST_M = 1.0

_MODEL = None
_MODEL_PATH = None


def _load_model():
    global _MODEL, _MODEL_PATH
    if _MODEL is None:
        from ultralytics import YOLO
        for m in MODELS:
            if (REPO / m).is_file():
                _MODEL, _MODEL_PATH = YOLO(str(REPO / m)), m
                break
        else:
            raise FileNotFoundError("no detector weights: " + ", ".join(MODELS))
    return _MODEL


def _from_detector(cal, video_path: str, want: dict):
    import cv2
    model = _load_model()
    robot_c = [k for k, v in model.names.items() if v == "robot"]
    if not robot_c:
        return None, "detector has no 'robot' class"
    robot_c = robot_c[0]
    w, h = cal.image_size
    cx, cy, cw, ch = (int(v) for v in (cal.crop_region or (0, 0, w, h)))
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return None, f"cannot open video {video_path}"
    rows: dict = {}
    n, end = 0, max(want)
    try:
        while n <= end:                 # sequential decode: seeking is not frame-accurate
            if not cap.grab():
                break
            if n in want:
                ok, img = cap.retrieve()
                if ok:
                    res = model(img[cy:cy + ch, cx:cx + cw], conf=DET_CONF, imgsz=DET_IMGSZ,
                                verbose=False)[0]
                    b = res.boxes
                    xyxy = b.xyxy.cpu().numpy()
                    cls = b.cls.cpu().numpy().astype(int)
                    conf = b.conf.cpu().numpy()
                    dets = [(xyxy[i].tolist(), float(conf[i])) for i in range(len(cls))
                            if cls[i] == robot_c]
                    pts = [cal.image_to_field(((bx[0] + bx[2]) / 2, bx[3]), z=0.0) for bx, _ in dets]
                    robots = want[n]
                    pairs = []
                    for r in robots:
                        fx, fy = r["field_pos"][:2]
                        best, bd = None, MATCH_DIST_M
                        for i, pt in enumerate(pts):
                            if pt is None:
                                continue
                            d = math.hypot(pt[0] - fx, pt[1] - fy)
                            if d < bd:
                                best, bd = i, d
                        if best is None:
                            continue
                        pt = pts[best]
                        if any(o is not r and math.hypot(pt[0] - o["field_pos"][0],
                                                         pt[1] - o["field_pos"][1]) < bd
                               for o in robots):
                            continue        # another labelled robot is nearer this detection
                        team = rh.team_of(r)
                        if team is not None:
                            pairs.append((team, dets[best][0], dets[best][1]))
                    rh.rows_for(cal, n, pairs, [bx for bx, _ in dets], rows)
            n += 1
    finally:
        cap.release()
    return rows, None


def work(job: dict) -> tuple:
    """(match_key, message) for one match; writes its sidecar."""
    mk, event = job["match_key"], job["event"]
    try:
        if not job["force"] and rh.sidecar_path(event, mk).is_file():
            return mk, "exists (skip; --force to redo)"
        replay_dir = Path(job["replay_dir"]) if job["replay_dir"] else None
        if replay_dir is None or not (replay_dir / "meta.json").is_file():
            return mk, "SKIP no replay meta.json"
        meta = json.loads((replay_dir / "meta.json").read_text())
        vid = (meta.get("summary") or {}).get("calibration_version")
        cal = rh.calibration_for(event, vid)
        if cal is None:
            return mk, f"SKIP main calibration version {vid!r} not found"
        if cal.camera_center is None:
            return mk, f"SKIP calibration {vid} has no camera pose"
        want = rh.wanted_frames(meta.get("frames") or [], job["step"])
        if not want:
            return mk, "SKIP no labelled frames"
        source, rows, why = job["source"], None, None
        if source in ("auto", "draw"):
            rows, why = rh.rows_from_draw(cal, replay_dir, want)
            if rows is not None:
                source = "draw"
            elif source == "draw":
                return mk, f"SKIP {why}"
        if rows is None:
            vp = job.get("video_path")
            if not vp or not Path(vp).is_file():
                return mk, f"SKIP no source video ({why or 'detector'})"
            rows, why2 = _from_detector(cal, vp, want)
            if rows is None:
                return mk, f"SKIP {why2}"
            source = "detector"
        doc = rh.sidecar_doc(event, mk, job["replay_id"], cal, vid, source, rows, job["step"],
                             model=_MODEL_PATH if source == "detector" else None)
        rh.write_sidecar(event, mk, doc)
        n = sum(len(v) for v in rows.values())
        return mk, f"ok {source}: {n} boxes, {len(rows)} teams, {len(want)} frames"
    except Exception as e:      # one bad match must not stop the batch
        return mk, f"ERROR {type(e).__name__}: {e}"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--event", required=True, help="event key, e.g. 2026cur")
    ap.add_argument("--matches", default="", help="comma-separated match keys (default: all)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--step-frames", type=int, default=rh.STEP_FRAMES, help="min video frames between samples")
    ap.add_argument("--source", choices=("auto", "detector", "draw"), default="auto")
    ap.add_argument("--force", action="store_true", help="rewrite existing sidecars")
    a = ap.parse_args(argv)

    from web.scouting.loader import load_event
    t0 = time.time()
    matches, skipped = load_event(a.event)
    only = {m.strip() for m in a.matches.split(",") if m.strip()}
    jobs = [{"event": a.event, "match_key": m.match_key, "replay_dir": m.replay_dir,
             "video_path": m.video_path, "replay_id": m.replay_id, "step": a.step_frames,
             "source": a.source, "force": a.force}
            for m in matches if not only or m.match_key in only]
    missing = only - {j["match_key"] for j in jobs}
    print(f"{a.event}: {len(jobs)} matches ({len(skipped)} skipped by the loader"
          + (f", not found: {', '.join(sorted(missing))}" if missing else "")
          + f"), loaded in {time.time() - t0:.0f}s", flush=True)
    if not jobs:
        return 1
    if a.workers <= 1:
        results = map(work, jobs)
        for mk, msg in results:
            print(f"{time.time() - t0:6.0f}s {mk} {msg}", flush=True)
        return 0
    import multiprocessing as mp
    with mp.get_context("spawn").Pool(a.workers) as pool:
        for mk, msg in pool.imap_unordered(work, jobs):
            print(f"{time.time() - t0:6.0f}s {mk} {msg}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
