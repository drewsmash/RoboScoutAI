"""Offline check of camera_segments step 2: segment a real match, then run the
per-segment corner calibration exactly as the job's ``_segment_corner`` does
(``corner_per_match.corner_step`` per steady segment, motion detection off,
epoch = ``select_start_epoch``). Pure: nothing is saved to the calibration store;
each segment's wireframe overlay is written as a JPEG for visual checks.

    .venv/bin/python scripts/eval_segment_calibration.py 2026cur_qm41 2026cur_qm78
"""
from __future__ import annotations

import argparse
import json
import sqlite3
import sys
import time
from pathlib import Path

import cv2

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
from scripts.eval_camera_segments import default_repo, event_of, resolve_video  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("matches", nargs="+")
    ap.add_argument("--out", type=Path, default=HERE / "data/eval/segment_calibration")
    ap.add_argument("--transfer", action="store_true",
                    help="registration transfer from the previous used segment first")
    a = ap.parse_args(argv)
    repo = default_repo().resolve()
    from web.field import store
    store.UPLOAD_DIR = repo / "web/uploads"
    from web.field import corner_per_match as cpm
    from web.field import auto_calibrate as ac
    from web.field.camera_segments import find_camera_segments, describe
    from web.field.camera_view import load_views
    from web.field.field_model import FieldModel
    from web.field.match_order import select_start_epoch, select_epoch
    from web.field.season import layout_for_event

    a.out.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(f"file:{repo / 'frc_scorer.db'}?mode=ro", uri=True)
    report = {}
    for mk in a.matches:
        ev = event_of(mk)
        video, summ = resolve_video(repo, db, mk)
        if video is None:
            print(f"{mk}: no video")
            continue
        cap = cv2.VideoCapture(str(video))
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
        nfr = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
        pr = (summ or {}).get("processing_ranges")
        frange = (int(pr[0][0]), min(nfr - 1, int(pr[-1][1]))) if pr else (0, nfr - 1)
        views = load_views(ev)
        fm = FieldModel.load(layout_for_event(ev))
        segs = find_camera_segments(str(video), {v.name: (v.crop, v.masks) for v in views},
                                    frange, fps)
        report[mk] = {}
        for v in views:
            cs = segs[v.name]
            print(f"{mk} {describe(cs)}")
            if v.name == "main" or not cs.moved or not cs.segments:
                continue
            versions = store.load_versions(ev, v.name)
            epoch = select_start_epoch(versions, mk)
            base = select_epoch([x for x in versions if (x.get("source") or {}).get("method")
                                 != "auto_per_match"], mk)
            alts = [base] if base and base["version_id"] != epoch["version_id"] else []
            ccfg = cpm.CornerStepConfig(check_max_m=0.10, detect_motion=False,
                                        auto_full_solve=True, transfer=a.transfer)
            rows, prev_ref = [], None
            for k, seg in enumerate(cs.segments):
                t0 = time.time()
                out = cpm.corner_step(str(video), mk, v.name, v.crop, v.masks, fm, epoch,
                                      seg, fps, ccfg, judge=None, alt_epochs=alts,
                                      transfer_ref=prev_ref)
                if out.status in ("kept", "adopted"):
                    pcal = out.calibration if out.status == "adopted" else epoch["calibration"]
                    prev_ref = {"calibration": pcal, "label": f"segment {k}",
                                "image": ac.median_frame(str(video), v.crop, seg[0] / fps,
                                                         seg[1] / fps, 31)}
                row = {"k": k, "seg_s": [round(seg[0] / fps, 1), round(seg[1] / fps, 1)],
                       "status": out.status, "reason": out.reason,
                       "metrics": {m: out.metrics.get(m) for m in
                                   ("check_best_m", "check_tags", "val_m", "resolve_val_m",
                                    "validation_m", "method", "transfer_reason",
                                   "transfer_fit_p90_px", "transfer_zoom",
                                   "transfer_rotation_deg", "transfer_check_m",
                                   "transfer_match_n", "transfer_match_inliers",
                                   "transfer_inliers", "transfer_fit_median_px")
                                 if m in (out.metrics or {})},
                       "seconds": round(time.time() - t0, 1)}
                if out.overlay is not None:
                    p = a.out / f"{mk}_{v.name}_seg{k}_{out.status}.jpg"
                    cv2.imwrite(str(p), out.overlay)
                    row["overlay"] = str(p)
                rows.append(row)
                print(f"   seg{k} {row['seg_s']}: {out.status.upper()} ({row['seconds']}s) "
                      f"— {out.reason[:260]}")
                tm = {kk[9:]: vv for kk, vv in (out.metrics or {}).items() if kk.startswith("transfer_") and kk[9:] in ("inliers", "match_n", "match_inliers", "fit_median_px", "fit_p90_px", "zoom", "rotation_deg", "check_m")}
                if tm:
                    print(f"      transfer metrics: {tm}")
                if a.transfer and out.metrics.get("transfer_reason"):
                    print(f"      transfer refused: {out.metrics['transfer_reason']}")
            report[mk][v.name] = rows
    (a.out / "report.json").write_text(json.dumps(report, indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
