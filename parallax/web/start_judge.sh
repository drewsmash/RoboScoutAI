#!/bin/bash
# Start the local Gemma 4 E4B FRC Judge server (SystemOne /v1/systemone).
#
#   web/start_judge.sh
#
# Env knobs:
#   FRC_JUDGE_PORT    (default 8105)
#   FRC_JUDGE_MODEL   (default google/gemma-4-E4B-it)
#   FRC_JUDGE_ADAPTER (default data/teacher/models/frc_judge_e4b_v3.tar, else
#                      checkpoints/frc_judge_e4b_v3_polish/last)
#   FRC_JUDGE_4BIT    (0 = bf16 14.8 GiB [default], 1 = 4-bit 8.8 GiB)
#   FRC_JUDGE_VENV    (default $PROJECT_ROOT/.venv-gemma4)
set -euo pipefail

cd "$(dirname "$0")/.."
PROJECT_ROOT="$(pwd)"

PORT="${FRC_JUDGE_PORT:-8105}"
LOG_DIR="${FRC_LOGS:-/tmp}"
mkdir -p "$LOG_DIR"
LOG="${FRC_JUDGE_LOG:-$LOG_DIR/frc-judge.log}"
PIDF="${FRC_JUDGE_PID:-$LOG_DIR/frc-judge.pid}"
VENV="${FRC_JUDGE_VENV:-$PROJECT_ROOT/.venv-gemma4}"
PY="$VENV/bin/python"

if [ ! -x "$PY" ]; then
  echo "ERROR: Gemma 4 venv not found at $PY" >&2
  exit 1
fi

if [ -f "$PIDF" ] && kill -0 "$(cat "$PIDF")" 2>/dev/null; then
  echo "FRC Judge already running (pid $(cat "$PIDF"))"
  exit 0
fi

# Also catch a judge already serving on $PORT without our pid file.
if curl -sf "http://127.0.0.1:$PORT/healthz" >/dev/null 2>&1; then
  echo "FRC Judge already answering on :$PORT"
  exit 0
fi

ARGS=(--port "$PORT")
if [ -n "${FRC_JUDGE_MODEL:-}" ]; then
  ARGS+=(--model "$FRC_JUDGE_MODEL")
fi
if [ -n "${FRC_JUDGE_ADAPTER:-}" ]; then
  ARGS+=(--adapter "$FRC_JUDGE_ADAPTER")
fi
if [ "${FRC_JUDGE_4BIT:-0}" = "1" ]; then
  ARGS+=(--4bit)
fi

echo "=== start $(date -Is) port=$PORT 4bit=${FRC_JUDGE_4BIT:-0}" >> "$LOG"
setsid nohup "$PY" -m web.frc_judge.server "${ARGS[@]}" >> "$LOG" 2>&1 < /dev/null &
echo $! > "$PIDF"
echo "Started FRC Judge pid $(cat "$PIDF") on :$PORT (log: $LOG)"
