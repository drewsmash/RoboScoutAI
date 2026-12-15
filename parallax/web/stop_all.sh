#!/bin/bash
# Stop the full stack: main app + local FRC Judge + vLLM team reader.
cd "$(dirname "$0")"
./stop.sh
./stop_judge.sh
./stop_vllm.sh
