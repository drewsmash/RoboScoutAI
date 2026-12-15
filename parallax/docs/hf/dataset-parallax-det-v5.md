---
license: other
license_name: mixed
pretty_name: Parallax det_v5 (FRC 2026 broadcast detection)
task_categories:
- object-detection
tags:
- frc
- first-robotics
- yolo
- parallax
size_categories:
- 10K<n<100K
---

# Parallax det_v5 detection dataset (FRC 2026)

The training set behind Parallax's det_v5 detectors: FRC 2026 (REBUILT) broadcast frames, main view and corner views,
in YOLO format with five classes:

```
0: fuel_ball   1: robot   2: hub_opening   3: blue_bumper   4: red_bumper
```

9,369 training and 1,059 validation images.

**Differences from our training run:** det_v5 also trained on frames from a partner team's simulated match: 2,500
Blender renders, 18 frames of its simulated broadcast video and 10 augmented copies of them. Those aren't ours to
publish, so they're left out, along with 6 more of those video frames from the validation split. Training on this
release won't reproduce det_v5 exactly, and the val numbers on the det_v4 and det_v5 model cards come from the
1,065-image split, not this one.

## Use

```bash
hf download TeamParadox/parallax-det-v5 --repo-type dataset --local-dir det_v5
cd det_v5 && unzip -q train.zip && unzip -q val.zip
yolo train data=dataset.yaml model=yolo26l.pt imgsz=1280
```

Training script used for det_v5: `scripts/det_v5/train_det_v5.py` in the
[Parallax repo](https://github.com/Paradox2102/frc-vision-scorer); the dataset builder is
`scripts/det_v5/build_det_v5.py`.

## What's in it

File names start with their source.

| Prefix | Train | Val | Source |
|---|---|---|---|
| `hz_` | 2,818 | 279 | 2026 broadcast frames labelled for fuel, robots and hub openings, bumpers verified |
| `aug_comb_` | 1,593 | | Real training frames with simulated 60i interlace combing and motion blur |
| `aug_occ_` | 1,097 | | Real training frames with robots' lower edges occluded (rail, trench); bumper labels removed |
| `mine_main_`, `mine_corner_` | 1,370 | | Hard frames (fast, blurred, near-rail, close-up robots) mined from 2026 Curie matches |
| `ch_corner_` | 661 | 613 | Corner-view frames harvested across events |
| `mv_` | 498 | 38 | Main-view frames harvested across 2025 and 2026 events |
| `bumper_equip_` | 637 | 60 | Bumper set with field-equipment hard negatives; its Roboflow-named frames are [frc-bumpers](https://universe.roboflow.com/benjamins-workspace-h5vao/frc-bumpers-h0p1g) on Roboflow Universe (CC BY 4.0) |
| `bumper_offpal_` | 270 | 28 | Off-palette (teal, dark navy) bumpers |
| `rf_frc_` | 308 | 30 | [frc](https://universe.roboflow.com/2006-sk-abtcw/frc-1a4zk) on Roboflow Universe (MIT) |
| `bumper_karthik_` | 117 | 11 | [frc-bumpers-red-blue](https://universe.roboflow.com/2102frcrobots/frc-bumpers-red-blue-e2g7g) on Roboflow Universe (CC BY 4.0) |

Each source's missing classes were filled in by a teacher ensemble of earlier Parallax models, with the curated labels
kept authoritative, so expect some label noise outside each source's own classes.

**det_v4's training set** is this release without the `mine_` and `aug_` frames, with the same validation split.

**Held out:** no frame comes from the hand-tracked test matches (2026cur_qm8, 2026hop_qm45, 2026casnd_qm14,
2025hop_qm2) or the four 254 evaluation matches (2026cur_qm59, qm90, qm119, sf3m1).

## License and content

- **Annotations and augmentations** by FRC Team 2102: CC BY 4.0.
- **Roboflow Universe subsets** (`rf_frc_`, `bumper_karthik_`, and the Roboflow-named `bumper_equip_` frames): their
  own licenses, linked above.
- **Broadcast frames** come from FIRST Robotics Competition event livestreams; FIRST and the event broadcasters own
  that footage. They are shared here for non-commercial research and scouting.
- Frames can show drive teams, referees, volunteers and spectators. To have a frame removed, open an issue on the
  [Parallax repo](https://github.com/Paradox2102/frc-vision-scorer/issues).

## About Parallax

[Parallax](https://github.com/Paradox2102/frc-vision-scorer) is FRC Team 2102 (Team Paradox)'s open-source vision
scouting system: it tracks every robot on the field from the event livestream and reads bumpers to name them.
