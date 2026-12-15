"""Splice a synthetic mid-match camera move into a match video.

One camera tile of the broadcast composite is warped from ``--t-start`` on: a
smooth ramp (``--pan-s``, cosine eased) from identity to a zoom-in about the
tile centre plus a translation, then held for the rest of the match (or until
``--t-back``, where it ramps back). A zoom-in >= 1 + 2*|shift|/size keeps the
warped tile fully covered by source pixels (no black borders).

Frame count and timing are unchanged, so ground truth (field metres, video
frames) still applies: score with ``scripts/score_ground_truth.py --force``
(fingerprint differs, frames are identical).

    .venv/bin/python scripts/make_synthetic_camera_move.py \\
        --video web/uploads/video_x.mp4 --event 2026cur --camera corner_left \\
        --t-start 70 --pan-s 1.5 --zoom 1.2 --dx 30 --dy -15 --out /tmp/out.mp4
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def tile_warp(w: int, h: int, zoom: float, dx: float, dy: float) -> np.ndarray:
    """3x3 map from SOURCE tile pixels to WARPED tile pixels: zoom about the
    centre, then shift by (dx, dy)."""
    cx, cy = (w - 1) / 2.0, (h - 1) / 2.0
    return np.array([[zoom, 0, cx - zoom * cx + dx],
                     [0, zoom, cy - zoom * cy + dy],
                     [0, 0, 1]], float)


def ramp(t: float, t0: float, dur: float) -> float:
    if t <= t0:
        return 0.0
    if dur <= 0 or t >= t0 + dur:
        return 1.0
    return 0.5 - 0.5 * math.cos(math.pi * (t - t0) / dur)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--video", required=True)
    ap.add_argument("--event", required=True, help="event key (composite layout)")
    ap.add_argument("--camera", required=True, help="camera name in the layout")
    ap.add_argument("--t-start", type=float, required=True, help="move start (video s)")
    ap.add_argument("--pan-s", type=float, default=1.5, help="ramp duration (s)")
    ap.add_argument("--zoom", type=float, default=1.15)
    ap.add_argument("--dx", type=float, default=0.0, help="final shift x (tile px)")
    ap.add_argument("--dy", type=float, default=0.0, help="final shift y (tile px)")
    ap.add_argument("--t-back", type=float, default=None,
                    help="optional: start ramping back to the original framing here")
    ap.add_argument("--blur", type=float, default=0.0,
                    help="peak motion-blur kernel length (px) during the ramp (bump)")
    ap.add_argument("--crf", type=int, default=16)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)

    # Crop + overlay masks exactly as the job builds the view (per-event layout,
    # calibration masks). Masked regions are broadcast graphics (score bug,
    # borders): a real camera move leaves them in place, so they are restored.
    from web.field.camera_view import load_views
    views = {v.name: v for v in load_views(a.event)}
    if a.camera not in views:
        raise SystemExit(f"camera {a.camera!r} not among calibrated views {sorted(views)}")
    x, y, w, h = (int(c) for c in views[a.camera].crop)
    keep = [tuple(int(c) for c in m) for m in views[a.camera].masks]
    need = 1.0 + 2.0 * max(abs(a.dx) / w, abs(a.dy) / h)
    if a.zoom < need:
        print(f"WARNING: zoom {a.zoom} < {need:.3f}: warped tile will show border fill")

    cap = cv2.VideoCapture(a.video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    ff = subprocess.Popen(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
         "-s", f"{W}x{H}", "-r", f"{fps:.6f}", "-i", "-", "-an", "-c:v", "libx264",
         "-preset", "veryfast", "-crf", str(a.crf), "-pix_fmt", "yuv420p", str(out)],
        stdin=subprocess.PIPE)
    i = 0
    try:
        while True:
            ok, fr = cap.read()
            if not ok:
                break
            t = i / fps
            s = ramp(t, a.t_start, a.pan_s)
            if a.t_back is not None:
                s *= 1.0 - ramp(t, a.t_back, a.pan_s)
            if s > 0:
                M = tile_warp(w, h, 1.0 + s * (a.zoom - 1.0), s * a.dx, s * a.dy)
                tile = fr[y:y + h, x:x + w]
                warped = cv2.warpPerspective(tile, M, (w, h), flags=cv2.INTER_LINEAR,
                                             borderMode=cv2.BORDER_REPLICATE)
                if a.blur > 0 and 0.0 < s < 1.0:
                    # bump: motion blur along the shift direction, peaking mid-ramp
                    k = max(3, int(a.blur * math.sin(math.pi * s)) | 1)
                    ang = math.atan2(a.dy, a.dx) if (a.dx or a.dy) else 0.0
                    ker = np.zeros((k, k), np.float32)
                    c0 = k // 2
                    for j in range(k):
                        r = j - c0
                        ker[int(round(c0 + r * math.sin(ang))),
                            int(round(c0 + r * math.cos(ang)))] = 1.0
                    warped = cv2.filter2D(warped, -1, ker / ker.sum())
                for (mx, my, mw, mh) in keep:
                    warped[my:my + mh, mx:mx + mw] = tile[my:my + mh, mx:mx + mw]
                fr[y:y + h, x:x + w] = warped
            ff.stdin.write(fr.tobytes())
            i += 1
    finally:
        cap.release()
        ff.stdin.close()
        ff.wait()
    truth = {"video": str(a.video), "out": str(out), "event": a.event, "camera": a.camera,
             "crop": [x, y, w, h], "masks": keep, "fps": fps, "frames": i, "frames_in": n,
             "t_start": a.t_start, "pan_s": a.pan_s, "t_back": a.t_back,
             "zoom": a.zoom, "dx": a.dx, "dy": a.dy,
             "f_move_start": int(round(a.t_start * fps)),
             "f_move_end": int(round((a.t_start + a.pan_s) * fps))}
    out.with_suffix(".truth.json").write_text(json.dumps(truth, indent=1))
    print(json.dumps(truth))
    return 0


if __name__ == "__main__":
    sys.exit(main())
