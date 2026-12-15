#!/usr/bin/env bash
# Pod B (RTX PRO 6000 Blackwell / L40S / RTX 6000 Ada): Unified 1280px Detector Sweep (det_v4)
set -euo pipefail

cd /workspace/frc
mkdir -p /workspace/logs /workspace/det_v4_runs

echo "[pod_b] GPU info:"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv

pip install --break-system-packages -q --upgrade "ultralytics>=8.4.0" opencv-python-headless

DATA_YAML=/workspace/det_v4/dataset.yaml
SYNTH_ARG=""
if [ -d /workspace/synth_det_yolo/images ]; then
  SYNTH_ARG="--synth-yolo /workspace/synth_det_yolo --max-synth 5000"
fi

# Arm 1: YOLO26l @ 1280px (flagship high-res end-to-end NMS-free unified 5-class detector)
echo "[pod_b] Arm 1: YOLO26l @ 1280px..."
python3 scripts/det_v4/train_det.py \
  --data "$DATA_YAML" $SYNTH_ARG \
  --arch yolo26l --imgsz 1280 --epochs 75 --batch 16 --workers 8 \
  --out /workspace/det_v4_runs --name det_v4_yolo26l_1280 2>&1 | tee /workspace/logs/train_yolo26l.log

# Arm 2: YOLO26m @ 1280px (faster high-res deployment option for 3090 latency/accuracy Pareto)
echo "[pod_b] Arm 2: YOLO26m @ 1280px..."
python3 scripts/det_v4/train_det.py \
  --data "$DATA_YAML" \
  --arch yolo26m --imgsz 1280 --epochs 75 --batch 24 --workers 8 \
  --out /workspace/det_v4_runs --name det_v4_yolo26m_1280 2>&1 | tee /workspace/logs/train_yolo26m.log

# Arm 3: RT-DETR-l @ 1024px (transformer encoder-decoder baseline for crowded/occluded robots)
echo "[pod_b] Arm 3: RT-DETR-l @ 1024px..."
python3 scripts/det_v4/train_det.py \
  --data "$DATA_YAML" \
  --arch rtdetr-l --imgsz 1024 --epochs 65 --batch 16 --workers 8 \
  --out /workspace/det_v4_runs --name det_v4_rtdetrl_1024 2>&1 | tee /workspace/logs/train_rtdetrl.log

echo "[pod_b] ALL DONE!"
touch /workspace/POD_B_DONE
