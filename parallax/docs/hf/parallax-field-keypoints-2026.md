---
license: agpl-3.0
library_name: pytorch
pipeline_tag: keypoint-detection
tags:
- frc
- first-robotics
- camera-calibration
- keypoints
- convnext
- parallax
---

# Parallax field keypoints (FRC 2026)

Finds 55 known points of the 2026 FRC field (REBUILT) in a broadcast camera view: 32 AprilTag centres, 7 carpet
landmarks and 16 hub corners, each with a visibility probability. Parallax solves the camera pose and lens from them,
so a new event's cameras calibrate without clicking.

- **Architecture:** ConvNeXt-S backbone (`convnext_small.fb_in22k_ft_in1k_384`), FPN decoder to stride 4, heatmaps
  decoded with DSNT for sub-pixel positions, plus a visibility head. A 512x1024 input gives 128x256 heatmaps.
- **Code:** `web/students/field_keypoints.py` (model), `web/field/auto_calibrate.py` (calibration).

## Use

```python
from huggingface_hub import hf_hub_download
ckpt = hf_hub_download("TeamParadox/parallax-field-keypoints-2026", "field_keypoints_2026.pt")
# Parallax loads it through web/students/field_keypoints.py (see web/field/auto_calibrate.py).
```

## Evaluation

Held-out real frames from five events (2026cur, 2026hop, 2026casnd, 2026cabl, 2026utwv; 28 frames, main and corner
cameras):

| Metric | Median |
|---|---|
| Keypoint error | 12.0 px |
| Visibility F1 | 0.90 |
| Pose solved | 24/28 frames |
| Camera position error | 0.41 m |

On the 24 real frames from four other events used to pick the checkpoint (2026cascmp, 2026casgv, 2026cass, 2026cc)
the median keypoint error is 1.8 px, so expect accuracy to vary a lot from venue to venue.

## Training

Synthetic Blender views of the 2026 field only, with heavy broadcast-style augmentation (blur, compression, crops,
occluders) to bridge to real video; real frames are used only to pick the checkpoint. The renders use a Blender scene
of a simulated match provided by FRC team 3128. Scripts: `scripts/calib_kp/`.

## About Parallax

[Parallax](https://github.com/Paradox2102/frc-vision-scorer) is FRC Team 2102 (Team Paradox)'s open-source vision
scouting system: it tracks every robot on the field from the event livestream and reads bumpers to name them. The same
checkpoint ships in that repository (`data/teacher/models/field_keypoints_2026.pt`, Git LFS). License: AGPL-3.0.
