---
license: agpl-3.0
library_name: ultralytics
pipeline_tag: object-detection
tags:
- frc
- first-robotics
- yolo
- yolo26
- rt-detr
- parallax
---

# Parallax det_v5 detectors (FRC 2026)

Parallax's default detectors for the 2026 FRC game (REBUILT) in broadcast video, one per view. Five classes:
`0: fuel_ball`, `1: robot`, `2: hub_opening`, `3: blue_bumper`, `4: red_bumper`.

| File | View | Architecture | Inference size |
|---|---|---|---|
| `det_v5_main_yolo26l.pt` | Main (wide) camera | YOLO26l, trained at 1280 | 960 |
| `det_v5_corner_rtdetrl.pt` | Corner cameras | RT-DETR-L | 1024 |

det_v5 was built for the cases that broke tracking with det_v4: fast, motion-blurred robots, robots half hidden by the
rail or trench, and robots close to the corner cameras.

## Use

```python
from huggingface_hub import hf_hub_download
from ultralytics import RTDETR, YOLO

main = YOLO(hf_hub_download("TeamParadox/parallax-det-v5", "det_v5_main_yolo26l.pt"))
corner = RTDETR(hf_hub_download("TeamParadox/parallax-det-v5", "det_v5_corner_rtdetrl.pt"))
dets = main(frame, imgsz=960, conf=0.25)
```

## Evaluation

**Shared validation split** (1,065 images, the same split as det_v4): no gain over det_v4. Main mAP50-95 0.691
(det_v4 0.729); corners 0.688 (det_v4 0.693). Per-class numbers are in the `*_summary.json` files.

**Held-out hard cases**, four 2026 Curie matches with team 254 that were never trained on
(`scripts/det_v5/eval_254_hard.py`):

| Test | det_v4 | det_v5 |
|---|---|---|
| 8 hand-checked hard main-view frames, robot found at conf >= 0.35 | 4/8 | 7/8 |
| Mean confidence on those frames | 0.34 | 0.61 |
| Robots per main-view frame (60 frames per match) | 4.16 | 4.44 |
| Blurred sprint across a corner camera, best robot confidence | 0.17 | 0.77 |

## Training

About 12,000 frames: the [det_v5 dataset](https://huggingface.co/datasets/TeamParadox/parallax-det-v5) plus frames
from a simulated match provided by FRC team 3128 (2,500 Blender renders, and 18 frames of its simulated broadcast
video with 10 augmented copies). The team 3128 frames are not in the published dataset. Scripts: `scripts/det_v5/build_det_v5.py`, `scripts/det_v5/train_det_v5.py`.

## About Parallax

[Parallax](https://github.com/Paradox2102/frc-vision-scorer) is FRC Team 2102 (Team Paradox)'s open-source vision
scouting system: it tracks every robot on the field from the event livestream and reads bumpers to name them. The same
weights ship in that repository (`runs/train/det_v5_*/weights/best.pt`, Git LFS). License: AGPL-3.0 (Ultralytics).
