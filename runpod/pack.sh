#!/usr/bin/env bash
# Phase 3 – pack one training run for download (docs/runpod.md, step 6).
#   bash /workspace/runpod/pack.sh zrhpx_train_v1
# -> /workspace/<name>_result.tar with <name>/ (LoRA checkpoints, samples, job config),
#    plus the log and the ai-toolkit commit; optimizer state is left out.
set -euo pipefail

ROOT=${ROOT:-/workspace}
NAME=$1
RUN="$ROOT/output/$NAME"
[ -d "$RUN" ] || { echo "no run folder $RUN"; exit 1; }
cp -f "$ROOT/aitk_commit.txt" "$RUN/" 2>/dev/null || true
cp -f "$ROOT/logs/$NAME.log" "$RUN/train.log" 2>/dev/null || true
OUT="$ROOT/${NAME}_result.tar"
# Exit code 1 = "file changed as we read it": a network volume reports changed
# metadata even when nothing writes anymore; the archive is still complete.
tar -cf "$OUT" -C "$ROOT/output" --exclude='optimizer.pt' --exclude='*.pt' "$NAME" || [ $? -eq 1 ]
ls -lh "$OUT"
echo "checkpoints: $(find "$RUN" -name '*.safetensors' | wc -l)"
