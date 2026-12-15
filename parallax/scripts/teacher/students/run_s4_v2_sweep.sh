#!/usr/bin/env bash
# Controlled S4 DINOv3-S v2 ablation sweep on held-out val events (2026bcvi, 2024mimil).
# ~10-12 min per arm on RTX 3090. Never touches TEST_EVENTS until you pick a winner and run `report`.
set -euo pipefail

PY="${PY:-.venv/bin/python}"

echo "=== 0. Baseline v1 checkpoint on val (full + no-bumper + color-flip + rank) ==="
"$PY" -m scripts.teacher.students.embedder eval --ckpt data/teacher/models/s4_embedder.pt --split val

echo "=== 1. v2 cls_parts + BNNeck + SupCon + SubCenterArcFace + KoLeo (robot-only, 256px) ==="
"$PY" -m scripts.teacher.students.embedder train \
  --name s4_v2_parts_arc \
  --detectors robot --bumper-frac 0.0 \
  --size 256 --pool cls_parts --head bnneck \
  --train-blocks 12 --llrd 0.80 --drop-path 0.1 --head-dropout 0.1 \
  --lr-backbone 8e-5 --lr-head 1e-3 --head-warmup 50 --warmup 100 \
  --steps 1500 --eval-every 250 --ema-decay 0.99 \
  --tau 0.07 --w-supcon 1.0 --w-arcface 0.5 --w-koleo 0.05 \
  --bumper-erase-p 0.35 --erase-p 0.30 --bumper-swap-rb-p 0.25 --rot-deg 8.0 \
  --select-metric balanced

echo "=== 2. v2 cls_attn (global CLS + patch attention) ablation ==="
"$PY" -m scripts.teacher.students.embedder train \
  --name s4_v2_attn_arc \
  --detectors robot --bumper-frac 0.0 \
  --size 256 --pool cls_attn --head bnneck \
  --train-blocks 12 --llrd 0.80 --drop-path 0.1 --head-dropout 0.1 \
  --lr-backbone 8e-5 --lr-head 1e-3 --head-warmup 50 --warmup 100 \
  --steps 1500 --eval-every 250 --ema-decay 0.99 \
  --tau 0.07 --w-supcon 1.0 --w-arcface 0.5 --w-koleo 0.05 \
  --bumper-erase-p 0.35 --erase-p 0.30 --bumper-swap-rb-p 0.25 --rot-deg 8.0 \
  --select-metric balanced

echo "=== 3. v2 cls_parts + Multi-Similarity + ArcFace + KoLeo ablation ==="
"$PY" -m scripts.teacher.students.embedder train \
  --name s4_v2_parts_ms \
  --detectors robot --bumper-frac 0.0 \
  --size 256 --pool cls_parts --head bnneck \
  --train-blocks 12 --llrd 0.80 --drop-path 0.1 --head-dropout 0.1 \
  --lr-backbone 8e-5 --lr-head 1e-3 --head-warmup 50 --warmup 100 \
  --steps 1500 --eval-every 250 --ema-decay 0.99 \
  --w-supcon 0.5 --w-ms 0.5 --w-arcface 0.5 --w-koleo 0.05 \
  --bumper-erase-p 0.35 --erase-p 0.30 --bumper-swap-rb-p 0.25 --rot-deg 8.0 \
  --select-metric balanced

echo "=== 4. v2 LoRA rank-16 ablation (all 12 blocks, higher LR) ==="
"$PY" -m scripts.teacher.students.embedder train \
  --name s4_v2_parts_lora16 \
  --detectors robot --bumper-frac 0.0 \
  --size 256 --pool cls_parts --head bnneck \
  --train-blocks 12 --lora-rank 16 --llrd 1.0 --drop-path 0.1 --head-dropout 0.1 \
  --lr-backbone 2e-4 --lr-head 1e-3 --head-warmup 50 --warmup 100 \
  --steps 1500 --eval-every 250 --ema-decay 0.99 \
  --tau 0.07 --w-supcon 1.0 --w-arcface 0.5 --w-koleo 0.05 \
  --bumper-erase-p 0.35 --erase-p 0.30 --bumper-swap-rb-p 0.25 --rot-deg 8.0 \
  --select-metric balanced

echo "=== Done! Pick the best val arm, then run report (once on test) & s4_thresholds.py ==="
echo "  $PY -m scripts.teacher.students.embedder report --ckpt data/teacher/models/<winner>.pt --out data/teacher/models/<winner>_report.json"
echo "  $PY -m scripts.teacher.students.s4_thresholds --ckpt data/teacher/models/<winner>.pt --out data/teacher/models/<winner>_thresholds.json"
