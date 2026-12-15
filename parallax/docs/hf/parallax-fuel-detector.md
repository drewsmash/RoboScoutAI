---
license: agpl-3.0
library_name: ultralytics
pipeline_tag: object-detection
tags:
- frc
- first-robotics
- yolo
- yolo26
- parallax
---

# Parallax fuel detector (FRC 2026)

A YOLO26s detector for individual FUEL balls (the 2026 game piece) on the floor and in the air, in broadcast video.
Parallax uses it inside its floor-fuel tracker (`web/field/floor_fuel.py`) to locate pieces in a tight region around
the field.

Validation: mAP50 0.842, mAP50-95 0.678, precision 0.902, recall 0.781 (186 images, 30,922 balls).

## Use

```python
from huggingface_hub import hf_hub_download
from ultralytics import YOLO

model = YOLO(hf_hub_download("TeamParadox/parallax-fuel-detector", "fuel_yolo26s.pt"))
```

## Training

1,001 training images (142,435 ball boxes): frames rendered in Blender from a simulated 2026 match provided by FRC
team 3128, with exact 3-D ball positions as labels, across all three broadcast cameras, plus 80 ball-free crops from
real 2026 broadcasts (yellow shirts, referees, banners) as hard negatives. Validation is a later, unseen part of the
same simulated match (t >= 138 s). It is used zero-shot on real video. Script: `scripts/build_fuel_yolo_dataset.py`.

## Limitations

Validated on simulated frames only. In the simulation it finds 69% of visible floor balls at 96% precision, and 68% of airborne balls.

## About Parallax

[Parallax](https://github.com/Paradox2102/frc-vision-scorer) is FRC Team 2102 (Team Paradox)'s open-source vision
scouting system: it tracks every robot on the field from the event livestream and reads bumpers to name them. The same
weights ship in that repository (`models/fuel_yolo26s.pt`, Git LFS). License: AGPL-3.0 (Ultralytics).
