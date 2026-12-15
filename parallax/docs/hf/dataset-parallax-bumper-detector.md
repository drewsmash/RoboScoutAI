---
license: cc-by-4.0
pretty_name: Parallax bumper detector training set (FRC)
task_categories:
- object-detection
tags:
- frc
- first-robotics
- yolo
- parallax
size_categories:
- n<1K
---

# Parallax bumper detector training set (FRC)

The training set behind the [Parallax bumper detectors](https://huggingface.co/TeamParadox/parallax-bumper-detector):
FRC robot bumpers in YOLO format, two classes.

```
0: blue_bumper   1: red_bumper
```

| Split | Images | Bumper boxes | Hard negatives (no boxes) |
|---|---|---|---|
| train | 574 | 2,162 | 192 |
| val | 131 | 639 | 22 |
| test | 54 | 304 | 0 |

## What's in it

- **545 bumper images** with their labels from
  [frc-bumpers](https://universe.roboflow.com/benjamins-workspace-h5vao/frc-bumpers-h0p1g) on Roboflow Universe
  (CC BY 4.0). Every bumper box in the set comes from these. File names end in `.rf.<hash>`.
- **214 hard negatives** from 2026 FRC broadcasts across 13 events, with empty label files, so the model learns what
  is not a bumper: field equipment (tablets, radios), hub and outpost structures, and 2026 Curie frames. File names
  start with `neg`.

`frc_bumpers_2026cur_v3.pt` trained on all of it. `frc_bumpers_equipment_hardneg.pt` trained on the same set without
the 62 `neg2026cur_*` negatives (2026 Curie), which were added for v3.

## Use

```bash
hf download TeamParadox/parallax-bumper-detector --repo-type dataset --local-dir bumpers
cd bumpers && for z in train val test; do unzip -q $z.zip; done
yolo train data=dataset.yaml model=yolov8m.pt imgsz=640
```

The published models were fine-tuned in steps from YOLOv8m at 640 px (`scripts/train_bumper_model.py` in the
[Parallax repo](https://github.com/Paradox2102/frc-vision-scorer)).

## License and content

- **Roboflow Universe images and labels:** CC BY 4.0, by the frc-bumpers authors, linked above.
- **Hard negatives** by FRC Team 2102: CC BY 4.0. They are frames from FIRST Robotics Competition event livestreams;
  FIRST and the event broadcasters own that footage. Shared here for non-commercial research and scouting.
- Frames can show drive teams, referees, volunteers and spectators. To have a frame removed, open an issue on the
  [Parallax repo](https://github.com/Paradox2102/frc-vision-scorer/issues).

## About Parallax

[Parallax](https://github.com/Paradox2102/frc-vision-scorer) is FRC Team 2102 (Team Paradox)'s open-source vision
scouting system: it tracks every robot on the field from the event livestream and reads bumpers to name them.
