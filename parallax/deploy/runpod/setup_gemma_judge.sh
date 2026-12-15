#!/bin/bash
# Pod-side: isolated Gemma 4 E4B FRC Judge venv (/workspace/frc/.venv-gemma4),
# ungated base model weights (google/gemma-4-E4B-it -> $HF_HOME), the Whisper
# weights the judge's /v1/transcribe loads (openai/whisper-large-v3-turbo), and
# packed v3 LoRA adapter extraction (data/teacher/models/frc_judge_e4b_v3.tar).
#
# Idempotent: hash-caches pip installs and skips already-downloaded HF snapshots.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=pod_env.sh
source "$HERE/pod_env.sh"

VENV="$FRC_APP/.venv-gemma4"
REQ="$HERE/requirements-gemma-judge.txt"
MODEL="${FRC_JUDGE_MODEL:-google/gemma-4-E4B-it}"
ASR_MODEL="${FRC_JUDGE_ASR_MODEL:-openai/whisper-large-v3-turbo}"

want_hash="$(sha256sum "$REQ" | cut -c1-16)"
have_hash="$(cat "$VENV/.frc-req-hash" 2>/dev/null || true)"
if [ ! -x "$VENV/bin/python" ]; then
  uv venv --managed-python --python 3.12 "$VENV"
  have_hash=""
fi
if [ "$want_hash" != "$have_hash" ]; then
  uv pip install --python "$VENV/bin/python" --index-strategy unsafe-best-match -r "$REQ"
  echo "$want_hash" > "$VENV/.frc-req-hash"
else
  echo "gemma4 venv up to date ($want_hash)"
fi

"$VENV/bin/python" - <<PYEOF
import os, sys
sys.path.insert(0, os.environ["FRC_APP"])
import torch, transformers, peft
from huggingface_hub import snapshot_download
from web.frc_judge.server import resolve_adapter_dir

print(f"gemma4 runtime: torch {torch.__version__} transformers {transformers.__version__} peft {peft.__version__}")
repo = ${MODEL@Q}
path = snapshot_download(repo)
print(f"  ok   base model {repo} -> {path}")
asr = ${ASR_MODEL@Q}
asr_path = snapshot_download(asr)
print(f"  ok   ASR model {asr} -> {asr_path}")
ad = resolve_adapter_dir(os.environ.get("FRC_JUDGE_ADAPTER") or None)
print(f"  ok   LoRA adapter -> {ad}")
PYEOF
