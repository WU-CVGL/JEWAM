#!/usr/bin/env bash
set -euo pipefail
repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root"
PYTHON_BIN="${PYTHON_BIN:-python}"
ACCELERATE_BIN="${ACCELERATE_BIN:-accelerate}"
export PYTHONPATH="$repo_root:$repo_root/starVLA/eval${PYTHONPATH:+:$PYTHONPATH}"

export NUPLAN_MAPS_ROOT="${NUPLAN_MAPS_ROOT:-$repo_root/data/maps}"
exec "$ACCELERATE_BIN" launch --config_file configs/deepspeed/deepspeed_zero3.yaml \
  --num_processes "${NUM_PROCESSES:-8}" starVLA/training/train_starvla.py \
  --config_yaml "${CONFIG_YAML:-configs/train/jewam_navsim_1b.yaml}" \
  "logging_backend=${LOGGING_BACKEND:-none}" "$@"
