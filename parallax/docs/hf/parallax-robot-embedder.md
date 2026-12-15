---
license: other
license_name: dinov3-license
license_link: LICENSE.md
library_name: pytorch
pipeline_tag: image-feature-extraction
base_model: timm/vit_small_patch16_dinov3.lvd1689m
tags:
- frc
- first-robotics
- re-identification
- dinov3
- parallax
---

# Parallax robot embedder (S4)

Turns a crop of an FRC robot into a 128-d L2-normalised vector so that crops of the same robot are close, across
matches and camera views. Parallax uses it to keep identities straight when bumpers can't be read.

- **Architecture:** DINOv3 ViT-S/16 fine-tuned end to end (12 blocks, layer-wise LR decay), upper/lower part attention
  pooling, BNNeck head, 128-d output. Trained with SupCon + sub-centre ArcFace + KoLeo, with bumper-erasing and
  alliance-flip augmentation.
- **Input:** the robot box padded 10% per side, letterboxed onto a grey square, 256x256, ImageNet-normalised.
- **Speed:** about 0.5 ms per crop on an RTX 3090 (batch 64).

## Use

The checkpoint is a plain `torch.save` dict. Inference code is `web/students/s4_embedder.py` in the
[Parallax repo](https://github.com/Paradox2102/frc-vision-scorer):

```python
from huggingface_hub import hf_hub_download
from web.students.s4_embedder import S4Embedder

emb = S4Embedder(hf_hub_download("TeamParadox/parallax-robot-embedder", "s4_embedder.pt"))
vecs = emb.embed_boxes(frame_bgr, robot_boxes_xyxy)   # [N, 128]
```

## Training

(event, team) identities from about 128k robot crops harvested from 13 training events (2024-2026 seasons), with team
labels propagated along verified tracklets. Script: `scripts/teacher/students/embedder.py`.

## Evaluation

Held-out events 2025casd and 2026alhu: 9,040 crops, 28 matches, 85 robots.

| Metric | Frozen DINOv3 ViT-S | This model | This model, bumpers erased |
|---|---|---|---|
| Same robot across matches, AUC | 0.617 | 0.896 | 0.782 |
| Same robot within a match, AUC | 0.703 | 0.947 | 0.825 |
| Pick the robot out of a 6-robot lineup, top-1 | 0.669 | 0.938 | 0.836 |

## Limitations

Robots that look alike (common kit-bot designs) stay hard, and a robot rebuilt between matches is a new robot to the
model. Trained on 2024-2026 robots.

## License

This model is a derivative of DINOv3 and is distributed under the [DINOv3 License](LICENSE.md) (a copy is in this
repo), including its trade-control and use restrictions.

## About Parallax

[Parallax](https://github.com/Paradox2102/frc-vision-scorer) is FRC Team 2102 (Team Paradox)'s open-source vision
scouting system: it tracks every robot on the field from the event livestream and reads bumpers to name them. The same
checkpoint ships in that repository (`data/teacher/models/s4_embedder.pt`, Git LFS).
