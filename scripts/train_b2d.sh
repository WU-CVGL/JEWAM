#!/usr/bin/env bash
set -euo pipefail
repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root"
PYTHON_BIN="${PYTHON_BIN:-python}"
ACCELERATE_BIN="${ACCELERATE_BIN:-accelerate}"
export PYTHONPATH="$repo_root:$repo_root/starVLA/eval${PYTHONPATH:+:$PYTHONPATH}"

ckpt="${PRETRAINED_CKPT:-ckpts/navsim/steps_20000_pytorch_model.pt}"
[[ -f "$ckpt" ]] || { echo "Missing NAVSIM checkpoint $ckpt" >&2; exit 1; }
set -- "trainer.pretrained_checkpoint=$ckpt" "$@"
exec "$ACCELERATE_BIN" launch --config_file configs/deepspeed/deepspeed_zero2.yaml \
  --num_processes "${NUM_PROCESSES:-8}" starVLA/training/train_starvla.py \
  --config_yaml "${CONFIG_YAML:-configs/train/jewam_b2d_ft3k.yaml}" \
  "logging_backend=${LOGGING_BACKEND:-none}" "$@"
