# RoboScout Vision (Parallax engine)

Product name: **RoboScout Vision**. Upstream engine: [Paradox2102/frc-vision-scorer](https://github.com/Paradox2102/frc-vision-scorer) (**Parallax**, Team 2102), vendored under `parallax/` and restyled to RoboScoutAI.

Pinned upstream: see `parallax/UPSTREAM_SHA.txt`.

License: **AGPL-3.0-only** (see `parallax/LICENSE` and `NOTICE`). If you modify the engine and run it as a network service, you must offer the complete corresponding source under AGPL.

Docker (preferred for your setup): [`docs/DOCKER.md`](DOCKER.md) — set free `ROBOSCOUT_PORT` / `PARALLAX_PORT` in `.env.docker`.

## What you get

| Layer | RoboScoutAI (`ramscout/`) | Parallax (`parallax/`) |
| --- | --- | --- |
| Input | Single YouTube / uploaded VOD | TBA event → every match video |
| Cameras | Overview crop (+ optional side panes) | Main + two corners fused in field meters |
| Calibration | Manual quad / BEV depth | AprilTags + field keypoints, auto re-solve |
| Identity | Color / cloud / OCR heuristics | Bumper YOLO + PARSeq + Jev + hindsight relabel |
| Tracking | OpenCV / YOLO / cloud ensemble | Multi-cam fusion + selective SAM 3 |
| Scouting | Path heatmaps, pick list, play-by-play | Auto paths, shift heatmaps, event rankings, JSON export |
| Hardware | Laptop-friendly | ~24 GB GPU recommended |

Use RoboScoutAI for fast single-match analysis on modest hardware. Start Parallax when you want event-scale, meter-accurate tracking.

## Run Parallax

```bash
# 1) Keys
cp parallax/.env.example parallax/.env
# fill TBA_API_KEY, HF_TOKEN (facebook/sam3), JEV_TYPESAFE_API_TOKEN

# 2) Weights (essential detectors / digit reader / embedder / keypoints)
pip install huggingface_hub
python scripts/fetch_parallax_weights.py

# 3) Python env (GPU recipe — see parallax/README.md)
#    or: start from RoboScoutAI Settings → Parallax engine → Start
#    UI: http://127.0.0.1:8100/
```

API from RoboScoutAI:

- `GET /api/parallax/status`
- `POST /api/parallax/start` / `POST /api/parallax/stop`
- `GET /api/parallax/seasons`
- `GET /api/game/new-season?year=2027`

## Make it ours (done / next)

Done in this repo:

1. **Brand** — Vision UI uses RoboScout wordmark + Liquid Glass (Syne / DM Sans, lime accents); AGPL credit footer kept.
2. **Local reader default** — Docker `TEAM_READER=local`; Jev/HF optional.
3. **Scoutbook bridge** — `POST /api/parallax/import` merges Vision envelopes into Scoutbook / Sheets.
4. **Docker ports** — you supply free ports via `.env.docker` (see `docs/DOCKER.md`).

Still on you when ready:

5. **Ground truth** — Hand-track a few district matches with `parallax/scripts/gt_annotator_server.py` before changing tracker defaults.
6. **Metric tuning** — Correlate defense/cycles against your human scout sheets.
7. **Hosted service** — AGPL source offer; don’t bake secrets into images.

## Improve it

1. **Per-robot scoring** — Parallax tracks and names robots well; game-specific scoring is the open gap (their README says the same for 2027).
2. **CPU / pit mode** — Keep RoboScoutAI’s potato path as the no-GPU fallback; optionally drive Parallax with Kalman-only when `HF_TOKEN` / SAM 3 is absent.
3. **Game-piece class** — Add a YOLO class when the new piece is visually distinct; robot/bumper classes usually carry over.
4. **Human scout fusion** — Rank correlation vs Manta / Match13 style sheets (Parallax already compared on Curie).
5. **Live quals** — `parallax/deploy/runpod/` swarm live mode: home PC downloads YouTube, GPU workers process.
6. **Identity** — Thin bumper fonts and interlacing remain the hard cases; invest in de-interlace + student digit data for your district’s fonts.

## New game year (Kickoff playbook)

Detection, location, and identity **carry across seasons**. You mainly swap field geometry and scoring rules.

| Step | Action | Path |
| --- | --- | --- |
| 1 | Copy WPILib AprilTag layout | `parallax/data/field/YYYY-<game>-welded.json` |
| 2 | Register season | `parallax/web/field/season.py` → `SEASONS` |
| 3 | Train field keypoints (~2.5 h / ~$3) | `parallax/docs/2027-kickoff-calibration-retrain.md` → `field_keypoints_YYYY.pt` |
| 4 | RoboScoutAI field pack | Copy `ramscout/games/_template_2027.json` → `YYYY.json` + `web/fields/YYYY.png` |
| 5 | Scoring metrics | `parallax/web/scouting/games/<game>YYYY.py` + `@register` metrics with `years=(YYYY,)` |
| 6 | Optional piece detector | Retrain field YOLO with the new class once you have footage |

RoboScoutAI helper: `GET /api/game/new-season?year=2027` returns the same checklist as JSON.

## Layout

```
parallax/                 # vendored Parallax (AGPL)
  web/                    # FastAPI app, field/, scouting/, students/
  data/field/             # AprilTag layouts 2023–2026
  deploy/runpod/          # cloud + swarm
  docs/                   # design notes + kickoff runbook
  scripts/                # training, GT, audits
ramscout/parallax_bridge.py
scripts/fetch_parallax_weights.py
docs/PARALLAX.md          # this file
```

## Syncing upstream

```bash
git clone --depth 1 https://github.com/Paradox2102/frc-vision-scorer.git /tmp/frc-vision-scorer
# review diff, then copy carefully into parallax/ and update UPSTREAM_SHA.txt
```

Do not strip the AGPL license or copyright notices when syncing.
