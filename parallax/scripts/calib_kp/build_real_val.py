#!/usr/bin/env python3
"""Build the real-world 2026 field-keypoint validation & test benchmark.

Extracts temporal-median frames (plus 3 live active-match frames per camera) from
our verified calibrated 2026 events using their stored calibrations in web/uploads/
and local match videos in data/test_footage/ & data/videos/.

Strict event split (no venue overlap):
  - TEST (5 held-out real venues, never touched during training):
      2026cur, 2026hop, 2026casnd, 2026cabl, 2026utwv
  - VAL  (4 real venues for sim-to-real eval / optional light adaptation):
      2026cascmp, 2026casgv, 2026cass, 2026cc

Usage:
    .venv/bin/python scripts/calib_kp/build_real_val.py
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from web.field import store  # noqa: E402
from web.field.keypoints_2026 import keypoints_2026, project_keypoints  # noqa: E402
from web.field.match_order import select_epoch  # noqa: E402

TEST_EVENTS = ("2026cur", "2026hop", "2026casnd", "2026cabl", "2026utwv")
VAL_EVENTS = ("2026cascmp", "2026casgv", "2026cass", "2026cc")
CAMERAS = ("main", "corner_left", "corner_right")


def find_event_videos(event_key: str) -> List[Path]:
    dirs = [REPO / "data" / "test_footage", REPO / "data" / "videos"]
    found: Dict[str, Path] = {}
    for d in dirs:
        if not d.is_dir():
            continue
        for p in sorted(d.glob(f"{event_key}_*.mp4")):
            if p.stat().st_size > 1_000_000:
                found.setdefault(p.stem, p)
    return [found[k] for k in sorted(found)]


def load_layout_crops(event_key: str) -> Dict[str, Tuple[int, int, int, int]]:
    p = store.UPLOAD_DIR / f"composite_layout_{event_key}.json"
    if not p.exists():
        p = REPO / "data" / "field" / "composite_layout.json"
    layout = json.loads(p.read_text())
    return {k: tuple(int(v) for v in info["crop"]) for k, info in layout["cameras"].items()}


def extract_median_and_live(
    video: Path,
    crop: Tuple[int, int, int, int],
    n_median: int = 25,
    n_live: int = 3,
) -> Tuple[Optional[np.ndarray], List[Tuple[int, np.ndarray]]]:
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        return None, []
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    if total < 60:
        cap.release()
        return None, []
    # Sample from active match window [25s, duration - 15s]
    start_f = min(int(25.0 * fps), total // 4)
    end_f = max(start_f + 30, min(total - int(15.0 * fps), int(140.0 * fps)))
    idxs = np.linspace(start_f, end_f, n_median, dtype=int)
    x, y, w, h = crop
    stack = []
    for fidx in idxs:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(fidx))
        ok, frame = cap.read()
        if not ok or frame is None:
            continue
        sub = frame[y:y + h, x:x + w]
        if sub.shape[0] == h and sub.shape[1] == w:
            stack.append(sub)
    cap.release()
    if len(stack) < 5:
        return None, []
    med = np.median(np.stack(stack, axis=0), axis=0).astype(np.uint8)
    live_picks = np.linspace(0, len(stack) - 1, min(n_live, len(stack)), dtype=int)
    live = [(int(idxs[i]), stack[i]) for i in live_picks]
    return med, live


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(REPO / "data" / "calib_kp" / "real_val"))
    ap.add_argument("--matches-per-event", type=int, default=2)
    ap.add_argument("--live-per-match", type=int, default=2)
    a = ap.parse_args()

    out = Path(a.out)
    img_dir = out / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    records = []
    all_events = [(ev, "test") for ev in TEST_EVENTS] + [(ev, "val") for ev in VAL_EVENTS]
    for ev, split in all_events:
        vids = find_event_videos(ev)
        if not vids:
            print(f"[skip] {ev}: no local videos")
            continue
        crops = load_layout_crops(ev)
        # Pick evenly spaced matches
        pick_idxs = np.linspace(0, len(vids) - 1, min(a.matches_per_event, len(vids)), dtype=int)
        picked = [vids[i] for i in sorted(set(pick_idxs))]
        for cam in CAMERAS:
            versions = store.load_versions(ev, cam)
            if not versions or cam not in crops:
                continue
            crop = crops[cam]
            for vid in picked:
                mk = vid.stem
                v = select_epoch(versions, mk)
                cal = v["calibration"] if isinstance(v, dict) else v
                if cal is None:
                    continue
                j = cal.to_json()
                cw, ch = j["image_size"]
                if (cw, ch) != (crop[2], crop[3]):
                    # Ensure crop size matches calibrated image_size
                    crop_use = (crop[0], crop[1], cw, ch)
                else:
                    crop_use = crop
                K = np.array(j["K"], dtype=np.float64)
                D = np.array(j["D"], dtype=np.float64).reshape(-1)
                rvec = np.array(j["rvec"], dtype=np.float64).reshape(3, 1)
                tvec = np.array(j["tvec"], dtype=np.float64).reshape(3, 1)
                uv, vis = project_keypoints(K, D, rvec, tvec, (cw, ch))
                if int(vis.sum()) < 6:
                    continue

                med, live = extract_median_and_live(vid, crop_use, n_median=21, n_live=a.live_per_match)
                if med is None:
                    continue

                def _save(tag: str, img: np.ndarray, is_median: bool, frame_idx: int) -> None:
                    fname = f"{split}_{ev}_{mk}_{cam}_{tag}.jpg"
                    cv2.imwrite(str(img_dir / fname), img, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
                    records.append({
                        "image": f"images/{fname}",
                        "split": split,
                        "event": ev,
                        "match_key": mk,
                        "camera": cam,
                        "is_median": is_median,
                        "frame_idx": frame_idx,
                        "width": cw,
                        "height": ch,
                        "K": K.tolist(),
                        "D": D.tolist(),
                        "rvec": rvec.reshape(3).tolist(),
                        "tvec": tvec.reshape(3).tolist(),
                        "rms_error": float(j.get("rms_error") or 0.0),
                        "uv": np.round(uv, 2).tolist(),
                        "visible": vis.astype(int).tolist(),
                        "n_visible": int(vis.sum()),
                    })

                _save("median", med, True, -1)
                for fidx, limg in live:
                    _save(f"f{fidx:05d}", limg, False, fidx)
                print(f"  {split:4s} {ev:10s} {mk:16s} {cam:12s} {cw}x{ch} vis={int(vis.sum()):2d} (+{len(live)} live)")

    manifest = {
        "season": "2026-rebuilt-welded",
        "keypoint_names": [kp.name for kp in keypoints_2026()],
        "n_records": len(records),
        "test_events": list(TEST_EVENTS),
        "val_events": list(VAL_EVENTS),
        "records": records,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1))
    n_test = sum(1 for r in records if r["split"] == "test")
    n_val = sum(1 for r in records if r["split"] == "val")
    n_med = sum(1 for r in records if r["is_median"])
    print(f"\nDone: {len(records)} real frames ({n_med} medians, test={n_test}, val={n_val}) -> {out / 'manifest.json'}")


if __name__ == "__main__":
    main()
