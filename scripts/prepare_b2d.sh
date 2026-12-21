#!/usr/bin/env bash
set -euo pipefail
repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root"
PYTHON_BIN="${PYTHON_BIN:-python}"
ACCELERATE_BIN="${ACCELERATE_BIN:-accelerate}"
export PYTHONPATH="$repo_root:$repo_root/starVLA/eval${PYTHONPATH:+:$PYTHONPATH}"

output="${OUTPUT_DIR:-data/datasets/bench2drive_vjepa_12f_command7}"
"$PYTHON_BIN" tools/bench2drive/process_bench2drive.py \
  --source "${B2D_DATA_ROOT:-data/datasets/bench2drive/v1}" --output "$output" \
  --split "${SPLIT_PATH:-tools/bench2drive/bench2drive_base_train_val_split.json}" \
  --workers "${WORKERS:-8}" "$@"
if [[ "${VERIFY:-1}" == 1 ]]; then
  "$PYTHON_BIN" tools/bench2drive/verify_bench2drive.py --output "$output"
fi
