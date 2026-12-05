#!/usr/bin/env bash
# Phase 3 – draw one planned canvas with the student LoRA in the background (docs/runpod.md).
#   bash /workspace/runpod/draw.sh /workspace/draw/wollishofen_az036_v1 /workspace/lora/zrhpx_train_v2.safetensors [draw.py args]
# e.g. --max-blocks 1 --no-decode for a first test. Log: /workspace/logs/draw_<run>.log.
# A stopped run resumes where it was (per block and step) when started again.
set -euo pipefail

ROOT=${ROOT:-/workspace}
AITK_DIR=${AITK_DIR:-/root/ai-toolkit}
export HF_HOME=${HF_HOME:-$ROOT/hf}   # the model cache from training
RUN=$(realpath "$1")
LORA=$(realpath "$2")
shift 2
[ -f "$RUN/run.json" ] && [ -f "$RUN/control.png" ] || { echo "no planned run in $RUN"; exit 1; }
[ -f "$LORA" ] || { echo "no LoRA $LORA"; exit 1; }

mkdir -p "$ROOT/logs"
LOG="$ROOT/logs/draw_$(basename "$RUN").log"
# shellcheck disable=SC1091
source "$AITK_DIR/venv/bin/activate"
cd "$AITK_DIR"
nohup python "$ROOT/pipeline/draw.py" draw --run "$RUN" --lora "$LORA" --aitk "$AITK_DIR" "$@" \
  >> "$LOG" 2>&1 &
echo "started pid $! -> $LOG"
echo "follow with: tail -f $LOG"
