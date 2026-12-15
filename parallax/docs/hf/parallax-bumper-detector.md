---
license: agpl-3.0
library_name: ultralytics
pipeline_tag: object-detection
tags:
- frc
- first-robotics
- yolo
- yolov8
- parallax
---

# Parallax bumper detector

YOLOv8m detectors for FRC robot bumpers, with the alliance colour as the class: `0: blue_bumper`, `1: red_bumper`.
Input size 640.

| File | Used for | Val mAP50 / mAP50-95 |
|---|---|---|
| `frc_bumpers_2026cur_v3.pt` | Finding bumpers for the [team-number reader](https://huggingface.co/TeamParadox/parallax-team-number-reader) | 0.975 / 0.763 |
| `frc_bumpers_equipment_hardneg.pt` | Bumper half of Parallax's two-model fallback when the unified detector is missing | 0.967 / 0.733 |

The two were validated on different splits, so their numbers aren't directly comparable.

## Use

```python
from huggingface_hub import hf_hub_download
from ultralytics import YOLO

model = YOLO(hf_hub_download("TeamParadox/parallax-bumper-detector", "frc_bumpers_2026cur_v3.pt"))
results = model(frame, conf=0.25)
```

## Training

Each model is fine-tuned from the one before it:

1. Base: [frc-bumpers](https://universe.roboflow.com/benjamins-workspace-h5vao/frc-bumpers-h0p1g) by Benjamin on
   Roboflow Universe (CC BY 4.0), 382 training images.
2. `frc_bumpers_hardneg`: plus hard negatives from 2026 broadcast video.
3. `frc_bumpers_equipment_hardneg`: plus field equipment that used to fire as bumpers.
4. `frc_bumpers_2026cur_v3`: plus hard negatives from the 2026 Curie division.

Script: `scripts/train_bumper_model.py`. Training data: [datasets/TeamParadox/parallax-bumper-detector](https://huggingface.co/datasets/TeamParadox/parallax-bumper-detector).

## Limitations

Off-palette bumpers (teal, very dark navy) are often missed or get the wrong colour; Parallax adds an HSV colour check
on top. Trained on 2026 broadcast angles.

## About Parallax

[Parallax](https://github.com/Paradox2102/frc-vision-scorer) is FRC Team 2102 (Team Paradox)'s open-source vision
scouting system: it tracks every robot on the field from the event livestream and reads bumpers to name them. The same
weights ship in that repository (`runs/train/<name>/weights/best.pt`, Git LFS). License: AGPL-3.0 (Ultralytics);
the base dataset is CC BY 4.0, credited above.
