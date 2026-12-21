#!/usr/bin/env bash
set -euo pipefail
repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root"
PYTHON_BIN="${PYTHON_BIN:-python}"
ACCELERATE_BIN="${ACCELERATE_BIN:-accelerate}"
export PYTHONPATH="$repo_root:$repo_root/starVLA/eval${PYTHONPATH:+:$PYTHONPATH}"

root="${OPENSCENE_DATA_ROOT:-data/datasets/openscene}"
exec "$PYTHON_BIN" tools/process_navsim_official.py \
  --metadata-root "${METADATA_ROOT:-$root/meta_datas/trainval}" \
  --sensor-root "${SENSOR_ROOT:-$root/sensor_blobs/trainval}" \
  --output-samples-dir "${OUTPUT_DIR:-data/datasets/vjepa_processed/samples/navsim}" \
  --num-workers "${WORKERS:-8}" "$@"
