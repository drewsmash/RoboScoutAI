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

# Parallax det_v4 detectors (FRC 2026)

The previous generation of Parallax's unified detectors, still its fallback when det_v5 is absent. Five classes:
`0: fuel_ball`, `1: robot`, `2: hub_opening`, `3: blue_bumper`, `4: red_bumper`.

| File | View | Architecture | Inference size | Val mAP50 / mAP50-95 |
|---|---|---|---|---|
| `det_v4_main_yolo26l_synth.pt` | Main camera | YOLO26l, trained at 1280 | 960 | 0.894 / 0.729 |
| `det_v4_corner_rtdetrl.pt` | Corner cameras | RT-DETR-L | 1024 | 0.872 / 0.693 |

For fast, blurred, rail-occluded and close-corner robots,
[det_v5](https://huggingface.co/TeamParadox/parallax-det-v5) is clearly better; on the shared validation split the two
are about even.

## Use

```python
from huggingface_hub import hf_hub_download
from ultralytics import RTDETR, YOLO

main = YOLO(hf_hub_download("TeamParadox/parallax-det-v4", "det_v4_main_yolo26l_synth.pt"))
corner = RTDETR(hf_hub_download("TeamParadox/parallax-det-v4", "det_v4_corner_rtdetrl.pt"))
```

## Training

Multi-venue 2025 and 2026 broadcast frames (main and corner views), curated bumper and field sets, and two Roboflow
Universe sets ([frc](https://universe.roboflow.com/2006-sk-abtcw/frc-1a4zk), MIT;
[frc-bumpers-red-blue](https://universe.roboflow.com/2102frcrobots/frc-bumpers-red-blue-e2g7g), CC BY 4.0), with missing
classes filled in by a teacher ensemble. Both models' training sets include 18 frames of a simulated match video
provided by FRC team 3128, and the main model also trained on Blender renders of that match. Scripts: `scripts/det_v4/`.

## About Parallax

[Parallax](https://github.com/Paradox2102/frc-vision-scorer) is FRC Team 2102 (Team Paradox)'s open-source vision
scouting system: it tracks every robot on the field from the event livestream and reads bumpers to name them. The same
weights ship in that repository (`runs/train/det_v4_*/weights/best.pt`, Git LFS). License: AGPL-3.0 (Ultralytics).
