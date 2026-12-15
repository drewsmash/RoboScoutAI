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

# Parallax field detector (2026)

A YOLO26s detector for the 2026 FRC game (REBUILT) in broadcast video. Classes: `0: fuel_ball`, `1: robot`,
`2: hub_opening`. Input size 640.

This was Parallax's main detector before the unified 5-class detectors; it is now the robot/fuel/hub half of the
two-model fallback (paired with
[parallax-bumper-detector](https://huggingface.co/TeamParadox/parallax-bumper-detector)).

Validation (its own split): mAP50 0.864, mAP50-95 0.678, precision 0.770, recall 0.840.

## Use

```python
from huggingface_hub import hf_hub_download
from ultralytics import YOLO

model = YOLO(hf_hub_download("TeamParadox/parallax-field-detector", "hub_zone_yolo26s_2026cur_v2.pt"))
results = model(frame, conf=0.25)
```

## Training

Fine-tuned from Parallax's first YOLO26s field model (spring 2026) for 40 epochs at 640 px on 1,024 broadcast frames
from 13 events of the 2026 season (294 of them from Curie), labelled by distillation:
[datasets/TeamParadox/parallax-field-detector](https://huggingface.co/datasets/TeamParadox/parallax-field-detector).

## Limitations

Tuned for the 2026 Curie broadcast; other venues work but with lower recall on robots near the rail and on fast,
blurred robots.

## About Parallax

[Parallax](https://github.com/Paradox2102/frc-vision-scorer) is FRC Team 2102 (Team Paradox)'s open-source vision
scouting system: it tracks every robot on the field from the event livestream and reads bumpers to name them. The same
weights ship in that repository (`runs/train/hub_zone_yolo26s_2026cur_v2/weights/best.pt`, Git LFS).
License: AGPL-3.0 (Ultralytics).
