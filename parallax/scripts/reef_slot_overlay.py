#!/usr/bin/env python3
"""Draw the 2025 REEF CORAL slots (web/field/reef_geometry.py) on a frame.

A visual check of the slot geometry against a calibrated view. Slots on faces
turned away from the camera are drawn thin.

  .venv/bin/python scripts/reef_slot_overlay.py \\
      --calib web/uploads/calibration_2025hop_main__20261111-230036-747550.json \\
      --frame web/uploads/calibration_auto_2025hop_main_frame.jpg --out /tmp/x.jpg

``--frame`` is the calibration's own image (crop-local pixels); pass a full
broadcast frame with ``--full-frame`` to cut the calibration's crop_region out
of it first.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from web.field import reef_geometry as rgeo  # noqa: E402
from web.field.calibration import CameraCalibration  # noqa: E402
from web.field.field_model import FieldModel  # noqa: E402

LEVEL_BGR = {"L2": (80, 200, 80), "L3": (0, 200, 255), "L4": (255, 120, 0)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--calib", required=True)
    ap.add_argument("--frame", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--full-frame", action="store_true")
    ap.add_argument("--season", default="2025-reefscape-welded")
    args = ap.parse_args()

    d = json.loads(Path(args.calib).read_text())
    calib = CameraCalibration.from_json(d.get("calibration") or d)
    img = cv2.imread(args.frame)
    if args.full_frame and calib.crop_region:
        x, y, w, h = (int(v) for v in calib.crop_region)
        img = img[y:y + h, x:x + w].copy()
    field = FieldModel.load(args.season)
    cam = rgeo.camera_position(calib)

    face_by_tag = {f.tag_id: f for f in rgeo.reef_faces(field)}
    for z in rgeo.trough_zones(field):
        if cam is not None and rgeo.facing(face_by_tag[z.tag_id], cam) <= 0:
            continue
        uv, ok = calib.project_checked(z.corners, margin_px=None)
        if ok.all():
            hull = cv2.convexHull(uv.astype(np.float32)).astype(np.int32)
            cv2.polylines(img, [hull], True, (200, 200, 200), 1, cv2.LINE_AA)

    n_drawn = 0
    for s in rgeo.coral_slots(field):
        front = cam is None or rgeo.facing(s, cam) > 0.0
        box = rgeo.image_box(calib, s.coral_points(), pad_px=2)
        if box is None:
            continue
        x0, y0, x1, y1 = (int(round(v)) for v in box)
        col = LEVEL_BGR[s.level]
        cv2.rectangle(img, (x0, y0), (x1, y1), col, 2 if front else 1, cv2.LINE_AA)
        uv, ok = calib.project_checked(s.tip[None], margin_px=None)
        if ok[0]:
            cv2.circle(img, tuple(int(v) for v in uv[0]), 2, (255, 255, 255), -1)
        if front and s.level == "L4":
            cv2.putText(img, s.branch, (x0, y0 - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                        (255, 255, 255), 1, cv2.LINE_AA)
        n_drawn += 1
    cv2.imwrite(args.out, img)
    print(f"{n_drawn} slots drawn -> {args.out} (camera at {np.round(cam, 2) if cam is not None else '?'})")


if __name__ == "__main__":
    main()
