#!/bin/bash
# Stop the local Gemma 4 E4B FRC Judge server and release its GPU memory.
set -uo pipefail

LOG_DIR="${FRC_LOGS:-/tmp}"
PIDF="${FRC_JUDGE_PID:-$LOG_DIR/frc-judge.pid}"

if [ -f "$PIDF" ]; then
  pid="$(cat "$PIDF" 2>/dev/null || true)"
  if [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null; then
    echo "Stopping FRC Judge pid $pid"
    kill "$pid" 2>/dev/null || true
    for _ in $(seq 1 15); do
      kill -0 "$pid" 2>/dev/null || break
      sleep 1
    done
    kill -9 "$pid" 2>/dev/null || true
  fi
  rm -f "$PIDF"
fi

# Clean up any stray server process started without a pid file.
pkill -f "web\.frc_judge\.server" 2>/dev/null || true
exit 0
