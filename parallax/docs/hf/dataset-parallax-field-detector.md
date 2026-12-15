---
license: other
license_name: mixed
pretty_name: Parallax field detector training set (FRC 2026)
task_categories:
- object-detection
tags:
- frc
- first-robotics
- yolo
- parallax
size_categories:
- 1K<n<10K
---

# Parallax field detector training set (FRC 2026)

The training set behind the [Parallax field detector](https://huggingface.co/TeamParadox/parallax-field-detector):
FRC 2026 (REBUILT) main-camera broadcast frames in YOLO format, three classes.

```
0: fuel_ball   1: robot   2: hub_opening
```

| Split | Images | robot | fuel_ball | hub_opening |
|---|---|---|---|---|
| train | 876 | 2,504 | 881 | 616 |
| val | 148 | 418 | 164 | 108 |

## What's in it

Frames from 13 events of the 2026 season:

- **294 from 2026 Curie** (the files with no event in their name): matches qm8, qm10 and qm11, including the
  `qm8_dense_` and `qm11_dense_` frame sets and 34 `bg_qm11_` background frames.
- **About 60 from each of 12 other events** (file names start with the event key): 2026alhu, 2026bcvi, 2026cascmp,
  2026casgv, 2026casnd, 2026hiho, 2026hop, 2026incmp, 2026mose, 2026mosl, 2026paben, 2026txama.

Labels come from distillation (teacher-model predictions), so expect some noise.

## Use

```bash
hf download TeamParadox/parallax-field-detector --repo-type dataset --local-dir field
cd field && unzip -q train.zip && unzip -q val.zip
yolo train data=dataset.yaml model=yolo26s.pt imgsz=640
```

The published model (`hub_zone_yolo26s_2026cur_v2.pt`) is Parallax's first YOLO26s field model fine-tuned on this set
for 40 epochs at 640 px.

## License and content

- **Annotations** by FRC Team 2102: CC BY 4.0.
- **Frames** come from FIRST Robotics Competition event livestreams; FIRST and the event broadcasters own that
  footage. They are shared here for non-commercial research and scouting.
- Frames can show drive teams, referees, volunteers and spectators. To have a frame removed, open an issue on the
  [Parallax repo](https://github.com/Paradox2102/frc-vision-scorer/issues).

## About Parallax

[Parallax](https://github.com/Paradox2102/frc-vision-scorer) is FRC Team 2102 (Team Paradox)'s open-source vision
scouting system: it tracks every robot on the field from the event livestream and reads bumpers to name them.
