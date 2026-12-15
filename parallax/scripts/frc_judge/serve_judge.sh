#!/usr/bin/env bash
# Foreground launcher for the fine-tuned Gemma 4 E4B FRC Judge (/v1/systemone).
#
# Usage:
#   scripts/frc_judge/serve_judge.sh [--4bit] [--port 8105] [--adapter PATH]
#
# Defaults:
#   - Model:   google/gemma-4-E4B-it
#   - Adapter: data/teacher/models/frc_judge_e4b_v3.tar (or
#              checkpoints/frc_judge_e4b_v3_polish/last)
#   - With --4bit: ~8.8 GiB VRAM, ~220 ms/crop (fits alongside YOLO + SAM 3 on a 3090)
set -euo pipefail

REPO="$(cd "$(dirname "$0")/../.." && pwd)"
PORT=8105
EXTRA=()

while [[ $# -gt 0 ]]; do
    case "$1" in
        --4bit|--load-in-4bit) EXTRA+=(--4bit); shift ;;
        --port) PORT="$2"; shift 2 ;;
        --adapter) EXTRA+=(--adapter "$2"); shift 2 ;;
        *) EXTRA+=("$1"); shift ;;
    esac
done

cd "$REPO"
exec "$REPO/.venv-gemma4/bin/python" -m web.frc_judge.server --port "$PORT" "${EXTRA[@]}"
