#!/usr/bin/env bash
set -euo pipefail
repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root"
PYTHON_BIN="${PYTHON_BIN:-python}"
ACCELERATE_BIN="${ACCELERATE_BIN:-accelerate}"
export PYTHONPATH="$repo_root:$repo_root/starVLA/eval${PYTHONPATH:+:$PYTHONPATH}"

export OPENSCENE_DATA_ROOT="${OPENSCENE_DATA_ROOT:-$repo_root/data/datasets/openscene}"
export NUPLAN_MAPS_ROOT="${NUPLAN_MAPS_ROOT:-$repo_root/data/maps}"
export NAVSIM_EXP_ROOT="${NAVSIM_EXP_ROOT:-$repo_root/outputs/navsim_exp}"
export NUPLAN_MAP_VERSION="${NUPLAN_MAP_VERSION:-nuplan-maps-v1.0}"
runner=starVLA/eval/navsim/planning/script
split=navtest
cache="${METRIC_CACHE_PATH:-$NAVSIM_EXP_ROOT/metric_cache_${split}_fi1}"
common=("train_test_split=$split" "metric_cache_path=$cache" train_test_split.scene_filter.frame_interval=1)
if [[ "${FORCE_METRIC_CACHE:-0}" == 1 ]] || ! compgen -G "$cache/metadata/*.csv" >/dev/null; then
  "$PYTHON_BIN" "$runner/run_metric_caching.py" "${common[@]}" "worker=${CACHE_WORKER:-single_machine_process_pool}"
fi
if [[ "${CACHE_ONLY:-0}" == 1 ]]; then exit 0; fi
exec "$PYTHON_BIN" "$runner/run_pdms_score_one_stage.py" "${common[@]}" \
  "experiment_name=${EXPERIMENT_NAME:-jewam_v1}" "worker=${EVAL_WORKER:-ray_distributed}" \
  "num_gpus_per_worker=${EVAL_GPUS_PER_WORKER:-1}" "agent_batch_size=${BATCH_SIZE:-1}" \
  agent=vjepa_ac_agent "agent.config_yaml=${CONFIG_YAML:-configs/eval/jewam_navsim_inference.yaml}" \
  "agent.ckpt_path=${CKPT_PATH:-ckpts/navsim/steps_20000_pytorch_model.pt}" \
  agent.predict_future_latents_at_inference=false scorer.config.human_penalty_filter=false "$@"
