---
license: agpl-3.0
base_model: google/gemma-4-E4B-it
library_name: peft
pipeline_tag: image-text-to-text
tags:
- base_model:adapter:google/gemma-4-E4B-it
- lora
- frc
- first-robotics
- scouting
- parallax
---

# Parallax FRC Judge (Gemma 4 E4B LoRA)

A LoRA adapter for [google/gemma-4-E4B-it](https://huggingface.co/google/gemma-4-E4B-it) that answers the multiple-choice
visual questions [Parallax](https://github.com/Paradox2102/frc-vision-scorer) asks while it identifies FRC robots in
match video. It runs locally and replaces a hosted vision model for these calls.

It answers four kinds of question, always by picking an option letter:

| Task | Question |
|---|---|
| `bumper` | Which roster team number is on this bumper crop? (or "can't read" / "not a bumper") |
| `lineup` | Which row of a lineup card (one robot per row) matches the robot in this 2x2 query grid? (or "none") |
| `audit` | Which team is the tick-marked robot in these 1-3 camera views of a replay frame? (or escape) |
| `classify` | Is this detection a robot, field equipment, a person, or unclear? |

Parallax reads the answer from the option letters' token probabilities, so every answer comes with a confidence.

## Use

In Parallax this adapter is served by `web/frc_judge/server.py` (`web/start_judge.sh`); the prompts are built by
`web/frc_judge/prompt.py`. Loading it directly:

```python
from transformers import AutoModelForMultimodalLM, AutoProcessor
from peft import PeftModel

base_id = "google/gemma-4-E4B-it"
processor = AutoProcessor.from_pretrained(base_id)
model = AutoModelForMultimodalLM.from_pretrained(base_id, device_map="auto")
model = PeftModel.from_pretrained(model, "TeamParadox/parallax-frc-judge-gemma4-e4b")
```

Prompts must follow `build_choice_messages` in `web/frc_judge/prompt.py`; the adapter was trained only on that format.

## Training

- **Data:** 19,192 examples from 2024-2026 FRC match video: bumper 10,585, lineup 5,600, audit 1,800, classify 1,207.
  Labels come from a hosted vision model, Parallax's own verified tracklets, and hand-judged gold sets.
- **Held out:** the test events 2025casd and 2026alhu, the hand-tracked ground-truth matches, and the 26 matches of the
  bumper-crop benchmark never appear in training or validation.
- **Recipe:** QLoRA (4-bit base), LoRA r 16, alpha 32, dropout 0.05 on the language model (vision tower frozen), three
  rounds (v1, then two polish passes of 600 steps at lr 2.5e-5). Script: `scripts/frc_judge/train.py`.

## Validation

On a 600-item validation subsample (RTX 3090, 4-bit):

| Task | n | Accuracy | Notes | Median latency |
|---|---|---|---|---|
| bumper | 316 | 81.7% | legible crops: 89.3% right, 2.4% wrong | 176 ms |
| lineup | 196 | 89.8% | 7.3% false matches on "none" items | 437 ms |
| audit | 54 | 85.2% | legible: 91.7% right, 0% wrong | 184 ms |
| classify | 34 | 79.4% | | 131 ms |

## Limitations

Trained on 2024-2026 FRC broadcast video; other games, camera setups or bumper styles are untested. It is one vote among
several in Parallax (geometry, tracking and roster constraints decide the final team), not a standalone identifier.

## About Parallax

[Parallax](https://github.com/Paradox2102/frc-vision-scorer) is FRC Team 2102 (Team Paradox)'s open-source vision
scouting system: it tracks every robot on the field from the event livestream and reads bumpers to name them. The same
adapter ships in that repository (`data/teacher/models/frc_judge_e4b_v3.tar`, Git LFS). License: AGPL-3.0; the Gemma 4
base model is Apache-2.0.
