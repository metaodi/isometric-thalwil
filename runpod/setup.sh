#!/usr/bin/env bash
# Phase 3 – prepare a RunPod GPU pod for the student LoRA (docs/runpod.md).
#   bash /workspace/runpod/setup.sh
# Installs ai-toolkit and its venv on the container disk (/root; a RunPod network
# volume refuses chmod, which git and venv need) unless
# AITK_DIR points to an existing install (e.g. the official ai-toolkit template), and
# checks that this ai-toolkit knows the Qwen-Image-2 arch and the training-adapter key
# before anything expensive runs.
set -euo pipefail

ROOT=${ROOT:-/workspace}
AITK_DIR=${AITK_DIR:-/root/ai-toolkit}  # container disk: the network volume refuses chmod
export HF_HOME=${HF_HOME:-$ROOT/hf}   # model downloads stay on the volume

nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
df -h "$ROOT" | tail -1

if [ ! -d "$AITK_DIR" ]; then
  git clone https://github.com/ostris/ai-toolkit.git "$AITK_DIR"
fi
cd "$AITK_DIR"
echo "ai-toolkit commit: $(git rev-parse HEAD)" | tee "$ROOT/aitk_commit.txt"

if [ ! -d venv ]; then
  python3 -m venv venv
  # shellcheck disable=SC1091
  source venv/bin/activate
  # versions as in the ai-toolkit README (install torch first)
  pip3 install --no-cache-dir torch==2.13.0 torchvision==0.28.0 torchaudio==2.11.0 \
    --index-url https://download.pytorch.org/whl/cu130
  pip3 install -r requirements.txt
else
  # shellcheck disable=SC1091
  source venv/bin/activate
fi
python -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"

# The job YAML (pipeline/student_config.py) uses these keys; stop if this ai-toolkit
# doesn't know them, instead of failing after the model download.
ok=1
grep -rqs --include=*.py "qwen_image_2" . || { echo "MISSING: arch qwen_image_2"; ok=0; }
grep -rqs --include=*.py "assistant_lora_path" . || { echo "MISSING: assistant_lora_path"; ok=0; }
grep -rqs --include=*.py "control_path" . || { echo "MISSING: control_path"; ok=0; }
# An interrupted download can leave 0-byte files in the HF cache on the network
# volume ("header too small" when loading); remove such files so they are fetched again.
for HUB in "$HF_HOME/hub" "$ROOT/hf/hub" "$ROOT/.cache/huggingface/hub"; do
  [ -d "$HUB" ] || continue
  # any type: an empty config.json fails too ("not a valid JSON file"); remove the
  # snapshot link and its blob, so huggingface_hub fetches the file again
  find -L "$HUB" -path '*/snapshots/*' -type f -size 0 -print |
    while read -r f; do
      echo "removing empty cached file: $f"
      b=$(readlink -f "$f")
      rm -f "$f" "$b"
    done
done
if [ "$ok" = 1 ]; then echo "setup ok"; else echo "setup: ai-toolkit lacks a key, see above"; exit 1; fi
