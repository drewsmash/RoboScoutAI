#!/bin/bash
# Start the app with the local fine-tuned Gemma 4 E4B FRC Judge configured
# (phase-exclusive by default on 24 GB cards; stops before SAM 3 tracking,
# starts on demand for bumper reads / window_labels, stops after the job).
#
#   web/start_all.sh   — starts the app (FRC Judge comes up on demand)
#   web/stop_all.sh    — stops the app, FRC Judge, and any running vLLM
#
# TEAM_READER=jev routes bumper reads + window_labels lineup matching through
# JEV_URL (default: local Gemma 4 E4B FRC Judge at http://127.0.0.1:8105/v1/systemone,
# $0 API cost). Export JEV_URL="" before running this to use hosted TypeSafe Jev
# instead (requires JEV_TYPESAFE_API_TOKEN in .env), or TEAM_READER=vllm for Qwen.

cd "$(dirname "$0")/.."
PROJECT_ROOT="$(pwd)"

export TEAM_READER="${TEAM_READER:-jev}"
export JEV_URL="${JEV_URL:-http://127.0.0.1:8105/v1/systemone}"
export WINDOW_LABELS_LINEUP_MIN_P="${WINDOW_LABELS_LINEUP_MIN_P:-0.90}"
export JUDGE_PHASE_EXCLUSIVE="${JUDGE_PHASE_EXCLUSIVE:-1}"

# Dark re-anchor / dark eviction run on their job_config defaults again
# (June 11 2026 OOM containment lifted Nov 14 2026: the cause was the
# per-job VRAM leak fixed Nov 13; live A/B peak 12.7 GB on a 24 GB card).

"$PROJECT_ROOT/web/start.sh"
