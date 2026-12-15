#!/usr/bin/env bash
# Pod A (RTX 6000 Ada / L40S): Blender OptiX synthetic render + FieldKeypointNet training
set -euo pipefail

cd /workspace/frc
mkdir -p /workspace/logs /workspace/synth_data /workspace/calib_kp_runs

echo "[pod_a] GPU info:"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv

# 1. Install Python deps (fast on RunPod PyTorch image)
pip install --break-system-packages -q --upgrade timm opencv-python-headless scipy

# 2. Install Blender headless (match .blend version cleanly — try 5.1/5.0/4.3)
if [ ! -x /opt/blender/blender ]; then
  echo "[pod_a] Installing Blender headless..."
  apt-get update -qq && apt-get install -y -qq libxi6 libxrender1 libxkbcommon0 libsm6 libgl1 libegl1 xz-utils wget >/dev/null 2>&1 || true
  mkdir -p /opt/blender
  BL_URL="${BLENDER_URL:-}"
  if [ -z "$BL_URL" ]; then
    # Auto-detect Blender 5.3+ release tarball dynamically from download.blender.org
    BL_URL=$(python3 -c "
import re, urllib.request
for ver in ('5.3', '5.2', '5.1', '5.0'):
    try:
        html = urllib.request.urlopen(f'https://download.blender.org/release/Blender{ver}/', timeout=10).read().decode()
        m = sorted(set(re.findall(r'blender-' + re.escape(ver) + r'\.\d+-linux-x64\.tar\.xz', html)))
        if m:
            print(f'https://download.blender.org/release/Blender{ver}/{m[-1]}')
            break
    except Exception:
        pass
")
  fi
  if [ -z "$BL_URL" ]; then
    echo "[pod_a] Checking Blender daily builds for 5.3..."
    BL_URL=$(python3 -c "
import re, urllib.request
html = urllib.request.urlopen('https://builder.blender.org/download/daily/', timeout=15).read().decode()
m = re.findall(r'https://builder\.blender\.org/download/daily/blender-5\.3[^\"]+linux\.x86_64-release\.tar\.xz', html)
if m: print(m[0])
")
  fi
  echo "[pod_a] Downloading $BL_URL"
  wget -q "$BL_URL" -O /tmp/blender.tar.xz
  tar -xf /tmp/blender.tar.xz -C /opt/blender --strip-components=1
  rm -f /tmp/blender.tar.xz
fi

/opt/blender/blender --version
# Ensure Blender's bundled python has cv2 (opencv-python-headless)
BL_PY=$(find /opt/blender -path "*/python/bin/python3*" -type f -executable | head -n 1)
echo "[pod_a] Blender python: $BL_PY"
"$BL_PY" -m pip install -q opencv-python-headless

BL_BIN="${BL_BIN:-/opt/blender45/blender}"
BLEND_FILE="${BLEND_FILE:-/workspace/manta_qm8_bl45.blend}"

# 4. Launch full synthetic render (12,000 diverse views across 3 parallel OptiX workers on 48GB RTX 6000 Ada!)
SYNTH_COUNT="${SYNTH_COUNT:-12000}"
SYNTH_SAMPLES="${SYNTH_SAMPLES:-10}"
SYNTH_DEVICE="${SYNTH_DEVICE:-OPTIX}"
SYNTH_DENOISER="${SYNTH_DENOISER:-OPTIX}"
echo "[pod_a] Starting full render: $SYNTH_COUNT frames ($SYNTH_SAMPLES spp, device=$SYNTH_DEVICE) with 3 parallel workers..."
PIDS=()
for S in 0 1 2; do
  SYNTH_DEVICE="$SYNTH_DEVICE" SYNTH_DENOISER="$SYNTH_DENOISER" SYNTH_OUT=/workspace/synth_data \
    SYNTH_COUNT="$SYNTH_COUNT" SYNTH_SAMPLES="$SYNTH_SAMPLES" \
    SYNTH_SHARD_IDX=$S SYNTH_SHARD_TOTAL=3 SYNTH_DET_FRAC=0.35 \
    "$BL_BIN" -b "$BLEND_FILE" \
    -P scripts/calib_kp/render_synth.py > /workspace/logs/render_s${S}.log 2>&1 &
  PIDS+=($!)
done

for PID in "${PIDS[@]}"; do
  wait "$PID"
done
echo "[pod_a] Render complete! Total synth frames:"
cat /workspace/synth_data/manifest_shard*.jsonl | wc -l
ls /workspace/synth_data/det_yolo/images/ | wc -l

# 5. Train Stage 1: Pure Zero-Shot Synthetic -> Real FieldKeypointNet (ConvNeXt-S + FPN + DSNT)
echo "[pod_a] Training Stage 1 (pure synthetic -> zero-shot real eval)..."
python3 scripts/calib_kp/train_keypoints.py \
  --synth-dir /workspace/synth_data \
  --real-manifest data/calib_kp/real_val/manifest.json \
  --out /workspace/calib_kp_runs/v1_zeroshot \
  --epochs 25 --batch 32 --workers 8 2>&1 | tee /workspace/logs/train_v1.log

# 6. Train Stage 2: Sim-to-Real fine-tune adding the 4 real VAL venues (5 TEST venues remain strictly untouched!)
echo "[pod_a] Training Stage 2 (sim-to-real w/ 4 real VAL venues -> 5 unseen TEST venues)..."
python3 scripts/calib_kp/train_keypoints.py \
  --synth-dir /workspace/synth_data \
  --real-manifest data/calib_kp/real_val/manifest.json \
  --init-ckpt /workspace/calib_kp_runs/v1_zeroshot/best.pt \
  --mix-real-val \
  --out /workspace/calib_kp_runs/v2_sim2real \
  --epochs 10 --batch 32 --lr 1e-4 --workers 8 2>&1 | tee /workspace/logs/train_v2.log

echo "[pod_a] ALL DONE!"
touch /workspace/POD_A_DONE
