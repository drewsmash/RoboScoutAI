---
license: agpl-3.0
library_name: pytorch
tags:
- frc
- first-robotics
- action-detection
- parallax
---

# Parallax fuel launch detector (FRC 2026)

A small spatiotemporal CNN that says, for one robot over about 0.8 s of broadcast video, whether it is launching FUEL
toward its target. Parallax uses it to count shots and passes per robot.

- **Input:** an 18-channel 96x96 crop over 5 frames centred on the robot (moving-yellow masks, frame differences,
  the robot's box, other robots' boxes, static yellow context), mirrored so every launch arc rises left to right, plus
  8 scalars (field position, zone, box size, classical shot/pass cues).
- **Output:** one logit, P(launching). Shooting vs passing is decided by the 2026 rules from the robot's zone.
- **Code:** `web/field/fuel_launch_net.py` (model), `web/field/fuel_launch.py` (detector).

## Use

```python
from huggingface_hub import hf_hub_download
weights = hf_hub_download("TeamParadox/parallax-fuel-launch", "fuel_launch_net.pt")
# Parallax loads it through web/field/fuel_launch.py (FuelLaunchConfig.net_weights).
```

## Training

2,938 clips from a simulated 2026 match rendered in Blender (provided by FRC team 3128, with exact launch
truth), two hand-labelled 2026 Curie matches (qm22, qm84), and Qwen3-VL-32B pseudo-labels on 923 clips from other
2026cur, 2026cascmp and 2026cabl matches. Scripts: `scripts/fuel_launch_train.py`, `scripts/distill_launch_net.py`.

## Evaluation

The published checkpoint trains on both hand-labelled matches. Trained the same way with one of them held out, scored
per tracked robot-second (average precision; launching robot-seconds in brackets):

| Held-out match | Shooting AP | Passing AP |
|---|---|---|
| 2026cur_qm84 | 0.80 (167) | 0.30 (41) |
| 2026cur_qm22 | 0.78 (97) | no passes |

Shooting is reliable; passing is not yet.

## About Parallax

[Parallax](https://github.com/Paradox2102/frc-vision-scorer) is FRC Team 2102 (Team Paradox)'s open-source vision
scouting system: it tracks every robot on the field from the event livestream and reads bumpers to name them. The same
weights ship in that repository (`models/fuel_launch_net.pt`, Git LFS). License: AGPL-3.0.
