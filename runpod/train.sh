#!/usr/bin/env bash
# Phase 3 – run one ai-toolkit job in the background (docs/runpod.md).
#   bash /workspace/runpod/train.sh /workspace/datasets/train_v1/smoke.yaml
# Log: /workspace/logs/<job>.log; LoRA checkpoints and samples: /workspace/output/<name>/.
set -euo pipefail

ROOT=${ROOT:-/workspace}
AITK_DIR=${AITK_DIR:-/root/ai-toolkit}  # container disk: the network volume refuses chmod
export HF_HOME=${HF_HOME:-$ROOT/hf}
JOB=$(realpath "$1")
[ -f "$JOB" ] || { echo "no job file $JOB"; exit 1; }

# refuse to train on a dataset whose files are missing
DS=$(dirname "$JOB")
n_ctrl=$(find "$DS/train/control" -name '*.png' | wc -l)
n_tgt=$(find "$DS/train/target" -name '*.png' | wc -l)
n_txt=$(find "$DS/train/target" -name '*.txt' | wc -l)
echo "dataset: $n_ctrl controls, $n_tgt targets, $n_txt captions"
if [ "$n_ctrl" != "$n_tgt" ] || [ "$n_tgt" != "$n_txt" ] || [ "$n_ctrl" = 0 ]; then
  echo "dataset incomplete"; exit 1
fi

mkdir -p "$ROOT/logs"
LOG="$ROOT/logs/$(basename "$JOB" .yaml).log"
cd "$AITK_DIR"
# shellcheck disable=SC1091
source venv/bin/activate
nohup python run.py "$JOB" > "$LOG" 2>&1 &
echo "started pid $! -> $LOG"
echo "follow with: tail -f $LOG"
