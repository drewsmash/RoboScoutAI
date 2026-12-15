---
license: agpl-3.0
library_name: pytorch
pipeline_tag: image-to-text
tags:
- frc
- first-robotics
- ocr
- scene-text-recognition
- parseq
- parallax
---

# Parallax team-number reader (S1)

Reads the team number on an FRC robot's bumper from a bumper crop. It does not free-read: it scores each team on the
match roster (from The Blue Alliance) and picks one or abstains, which keeps wrong reads rare.

- **Architecture:** PARSeq-base (ViT encoder, 12 layers, 384-d; 1-layer decoder), digits-only vocabulary,
  32x128 input. Fine-tuned from the PARSeq pretrained checkpoint (Apache-2.0).
- **Decision:** log P(team digits | crop) for each roster team, minus 0.625 x the reader's own prior for that number
  (see below), softmax over the roster with abstain thresholds, and an optional bumper-colour prior that down-weights
  the other alliance's teams.
- **Input:** a bumper box padded 25% per side (BGR), e.g. from
  [parallax-bumper-detector](https://huggingface.co/TeamParadox/parallax-bumper-detector).
- **Speed:** about 0.2 ms per crop on an RTX 3090.

## Use

The checkpoint is a plain `torch.save` dict (loads with `weights_only=True`). Inference code is
`web/students/digit_reader.py` in the [Parallax repo](https://github.com/Paradox2102/frc-vision-scorer):

```python
from huggingface_hub import hf_hub_download
from web.students.digit_reader import DigitReader

reader = DigitReader(hf_hub_download("TeamParadox/parallax-team-number-reader", "s1_digits.pt"))
roster = {"red": ["254", "59", "2357"], "blue": ["11167", "8725", "5166"]}   # this match's teams, from TBA
out = reader.read(bumper_crops_bgr, [roster] * len(bumper_crops_bgr), colours=bumper_colours)  # "red"/"blue" per crop
# out[i]["team"] is a roster team, or None when the reader abstains; out[i]["p"] is its probability.
```

## Training

40,436 bumper crops from 13 events across the 2024, 2025 and 2026 seasons, labelled by a hosted vision model and
checked against a hand-judged gold set; 30% synthetic bumpers mixed in. Script: `scripts/teacher/students/digits.py`.

## Number-prior correction

Trained on real crops of 439 teams, the decoder learned a prior over those team numbers: on a crop with no digits it
scores a training team's number about 2 nats above an equally plausible team it never saw. In roster mode this
could name a training team when an unseen team's roster holds a training team whose number is one digit away. The
checkpoint therefore carries a `prior` block:

- a bank of 256 digit-free bumper crops (training split);
- the strength `lam` = 0.625, chosen on validation data as the value at which a crop's one-digit-off training-team
  numbers stop out-scoring its other one-digit-off numbers;
- decision rules re-tuned on validation data with the correction on, each no looser than the rule it replaces.

`DigitReader` subtracts `lam` x mean log P(number | bank) from every roster number's score; it costs about 16 ms per
new roster. Pass `use_prior=False` for the uncorrected reader.

## Evaluation

Held-out events 2025casd and 2026alhu (never trained on), with the colour prior:

| Test set | Crops | Right | Wrong (of named) | Abstain |
|---|---|---|---|---|
| Crops the labelling model could read | 7,845 | 92.5% | 0.36% | 7.1% |
| Hand-judged gold crops | 123 | 118 | 0 | 5 |

Without the prior correction the same sets score 92.3% / 0.41% / 7.3% and 115 / 0 / 8. On those events, for teams with
no training crops (6,841 crops of 77 teams), the correction lowers the share of a one-digit-off training team beating
another one-digit-off number for the same crop from 65% to 53%.

## Limitations

Needs the match roster. Small, blurred or interlaced crops are where it abstains most. Trained on 2024-2026 bumpers
(white or black digits on red/blue).

## About Parallax

[Parallax](https://github.com/Paradox2102/frc-vision-scorer) is FRC Team 2102 (Team Paradox)'s open-source vision
scouting system: it tracks every robot on the field from the event livestream and reads bumpers to name them. The same
checkpoint ships in that repository (`data/teacher/models/s1_digits.pt`, Git LFS). License: AGPL-3.0.
