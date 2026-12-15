#!/usr/bin/env python
"""Offline evaluation of web.field.camera_segments on real broadcast footage.

For each match: resolve the source video (data/test_footage/<match>.mp4, else the
newest replay's ``source_video_path``), the active-play frame range (the newest
replay's ``summary.processing_ranges`` on that video; else the whole video), the
event's camera crops/masks (``camera_view.load_views``) and the prior single-split
detections (``calibration_permatch_<event>_<cam>.json`` -> metrics.moved_mid_match).
Runs ``find_camera_segments`` on all cameras, compares with the prior detections,
writes before/after crop strips per move and a summary JSON.

Reads (never writes) the main checkout's DB / uploads / footage; ``--repo`` points
at it (default: the parent checkout of a .worktrees/<name> worktree, else this one).

    python scripts/eval_camera_segments.py 2026cur_qm9 2026cur_qm41 ...
    python scripts/eval_camera_segments.py --preset default
"""
from __future__ import annotations

import argparse
import json
import sqlite3
import sys
import time
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))

from web.field import camera_segments as cs  # noqa: E402

PRESETS = {
    "default": [
        # prior single-split detections (corner_left unless noted)
        "2026cur_qm9", "2026cur_qm41", "2026cur_qm78", "2026cur_qm4",
        # controls: kept with no moved_mid_match
        "2026cur_qm11", "2026cur_qm22", "2026cur_qm1", "2026cur_qm7",
        # cascmp corner_left moves + main post-match swings (test footage)
        "2026cascmp_qm2", "2026cascmp_qm22", "2026cascmp_qm31",
        "2026cascmp_qm45", "2026cascmp_qm46", "2026cascmp_qm47", "2026cascmp_qm48",
        # hop corner_right creep
        "2026hop_qm1", "2026hop_qm2", "2026hop_qm3", "2026hop_qm4",
    ],
}


def default_repo() -> Path:
    p = HERE
    if p.parent.name == ".worktrees":
        return p.parent.parent
    return p


def event_of(match_key: str) -> str:
    return match_key.rsplit("_", 1)[0]


def resolve_video(repo: Path, db, match_key: str):
    """(video path, replay summary or None). The summary is only used when it was
    produced from the same video file."""
    rows = db.execute("SELECT source_video_path, meta_path FROM replays WHERE match_key=? "
                      "ORDER BY created_at DESC", (match_key,)).fetchall()
    tf = repo / "data/test_footage" / f"{match_key}.mp4"

    def _abs(p):
        if not p:
            return None
        q = Path(p)
        return q if q.is_absolute() else repo / q

    video = tf if tf.exists() else None
    if video is None:
        for src, _ in rows:
            q = _abs(src)
            if q is not None and q.exists():
                video = q
                break
    if video is None:
        return None, None
    vsize = video.stat().st_size
    for src, meta in rows:
        q, m = _abs(src), _abs(meta)
        if q is None or m is None or not q.exists() or not m.exists():
            continue
        if q.resolve() != video.resolve() and q.stat().st_size != vsize:
            continue
        try:
            summ = json.loads(m.read_text()).get("summary") or {}
        except (OSError, ValueError):
            continue
        if summ.get("processing_ranges"):
            return video, summ
    return video, None


def prior_moves(repo: Path, event: str, cam: str, match_key: str):
    p = repo / "web/uploads" / f"calibration_permatch_{event}_{cam}.json"
    if not p.exists():
        return None
    try:
        e = (json.loads(p.read_text()) or {}).get(match_key)
    except (OSError, ValueError):
        return None
    if e is None:
        return None
    mv = (e.get("metrics") or {}).get("moved_mid_match")
    return {"status": e.get("status"), "moved": mv}


def crop_img(frame, crop):
    x, y, w, h = crop
    return frame[y:y + h, x:x + w]


def save_strip(video, crop, f_before, f_after, out, label):
    cap = cv2.VideoCapture(str(video))
    tiles = []
    for f in (f_before, f_after):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(f))
        ok, fr = cap.read()
        c = crop_img(fr, crop).copy() if ok else np.zeros((crop[3], crop[2], 3), np.uint8)
        c = cv2.resize(c, (640, int(round(c.shape[0] * 640 / c.shape[1]))))
        tiles.append(c)
    cap.release()
    img = np.hstack([tiles[0], np.full((tiles[0].shape[0], 6, 3), 255, np.uint8), tiles[1]])
    cv2.putText(img, label, (8, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), img, [cv2.IMWRITE_JPEG_QUALITY, 80])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("matches", nargs="*")
    ap.add_argument("--preset", choices=sorted(PRESETS))
    ap.add_argument("--repo", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=HERE / "data/eval/camera_segments")
    ap.add_argument("--whole", action="store_true", help="whole video, not the active range")
    ap.add_argument("--post", action="store_true",
                    help="also scan MAIN after the active range to the video end")
    ap.add_argument("--orb-only", action="store_true")
    args = ap.parse_args(argv)
    repo = (args.repo or default_repo()).resolve()
    matches = list(args.matches) + (PRESETS[args.preset] if args.preset else [])
    if not matches:
        ap.error("no matches")

    from web.field import store
    store.UPLOAD_DIR = repo / "web/uploads"        # read layouts / calibrations there
    from web.field.camera_view import load_views

    db = sqlite3.connect(f"file:{repo / 'frc_scorer.db'}?mode=ro", uri=True)
    summary = {"repo": str(repo), "config": {k: v for k, v in vars(cs.SegmentConfig()).items()
                                            if k != "reg"}, "matches": {}}
    for mk in matches:
        ev = event_of(mk)
        video, summ = resolve_video(repo, db, mk)
        if video is None:
            print(f"{mk}: no video")
            summary["matches"][mk] = {"error": "no video"}
            continue
        cap = cv2.VideoCapture(str(video))
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
        nfr = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
        if summ and summ.get("processing_ranges") and not args.whole:
            pr = summ["processing_ranges"]
            frange = (int(pr[0][0]), min(nfr - 1, int(pr[-1][1])))
            rsrc = "processing_ranges"
        else:
            frange = (0, nfr - 1)
            rsrc = "whole"
        views = load_views(ev)
        cams = {v.name: (tuple(v.crop), tuple(tuple(m) for m in v.masks)) for v in views}
        t0 = time.perf_counter()
        res = cs.find_camera_segments(video, cams, frange, fps,
                                      detect_fn=False if args.orb_only else None)
        wall = time.perf_counter() - t0
        print(f"\n== {mk}  video={video.name} range={frange[0] / fps:.1f}-{frange[1] / fps:.1f} s "
              f"({rsrc})  {wall:.1f} s wall  decoder={next(iter(res.values())).diag['decoder']}")
        entry = {"video": str(video), "fps": fps, "frame_range": frange, "range_source": rsrc,
                 "seconds": round(wall, 2), "cams": {}}
        for name, seg in res.items():
            pri = prior_moves(repo, ev, name, mk) if name != "main" else None
            print("  " + cs.describe(seg))
            if pri is not None:
                mv = pri["moved"]
                print(f"     prior: {pri['status']}"
                      + (f", moved at {mv['t_s']} s {mv['shift_px']} px" if mv else ""))
            for k, m in enumerate(seg.moves):
                g0, g1 = m.get("gap", (m["f_move_start"], m["f_move_end"]))
                fb, fa = max(frange[0], g0 - 1), min(frange[1], g1 + 1)
                lbl = (f"{mk} {name} move{k}: {m['f_move_start'] / fps:.1f}->{m['f_move_end'] / fps:.1f} s "
                       f"{m['shift_px']} px {m['method']}{' returned' if m['returned'] else ''}")
                p = args.out / f"{mk}_{name}_m{k}.jpg"
                save_strip(video, cams[name][0], fb, fa, p, lbl)
                m["strip"] = str(p)
            entry["cams"][name] = {
                "segments_s": [[round(a / fps, 2), round(b / fps, 2)] for a, b in seg.segments],
                "gaps_s": [[round(a / fps, 2), round(b / fps, 2)] for a, b in seg.gaps],
                "segments": seg.segments, "gaps": seg.gaps, "moves": seg.moves,
                "samples": seg.samples, "fine_seconds": seg.diag.get("fine_seconds"),
                "prior": pri,
                "trace": seg.diag.get("trace"),
            }
        if args.post and "main" in cams and frange[1] < nfr - 1:
            post = cs.find_camera_segments(video, {"main": cams["main"]}, (frange[1], nfr - 1),
                                           fps, detect_fn=False if args.orb_only else None)
            print("  post-match " + cs.describe(post["main"]))
            entry["post_main"] = {"moves": post["main"].moves,
                                  "range_s": [frange[1] / fps, (nfr - 1) / fps]}
        summary["matches"][mk] = entry
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / "summary.json").write_text(json.dumps(summary, indent=1, default=str))
    print_table(summary)
    print(f"\nsummary -> {args.out / 'summary.json'}")


def print_table(summary):
    """One row per match x camera: prior single-split detection vs these moves.
    ``agree``: the prior split time falls inside (+-3 s) one of our moves."""
    print("\nmatch            cam           prior            ours (start-end s, px, flags)        agree  wall")
    for mk, e in summary["matches"].items():
        if "cams" not in e:
            continue
        fps = e["fps"]
        for cam, c in e["cams"].items():
            pri = (c.get("prior") or {}).get("moved")
            ours = []
            for m in c["moves"]:
                fl = ("R" if m.get("returned") else "") + ("A" if m.get("all_cams") else "") \
                    + ("U" if not m.get("settled", True) else "")
                sh = "?" if m.get("shift_px") is None else f"{m['shift_px']:.0f}"
                ours.append(f"{m['f_move_start'] / fps:.1f}-{m['f_move_end'] / fps:.1f}/{sh}{fl and ' ' + fl}")
            agree = ""
            if pri:
                agree = "yes" if any(m["f_move_start"] / fps - 3 <= pri["t_s"] <= m["f_move_end"] / fps + 3
                                     for m in c["moves"]) else "NO"
            elif c.get("prior") is not None:
                agree = "ctrl-ok" if not [m for m in c["moves"] if not m.get("all_cams")] else "ctrl-FP?"
            ptxt = f"{pri['t_s']:.1f}s/{pri['shift_px']:.0f}" if pri else ("-" if c.get("prior") is None
                                                                            else c["prior"]["status"])
            print(f"{mk:16s} {cam:13s} {ptxt:16s} {'; '.join(ours) or 'steady':36s} {agree:7s} {e['seconds']:.1f}")


if __name__ == "__main__":
    main()
