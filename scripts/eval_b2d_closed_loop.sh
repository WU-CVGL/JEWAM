#!/usr/bin/env bash
set -euo pipefail
repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root"
PYTHON_BIN="${PYTHON_BIN:-python}"
ACCELERATE_BIN="${ACCELERATE_BIN:-accelerate}"
export PYTHONPATH="$repo_root:$repo_root/starVLA/eval${PYTHONPATH:+:$PYTHONPATH}"

B2D_ROOT="$(cd "${B2D_ROOT:-Bench2Drive}" && pwd)"
CARLA_ROOT="$(cd "${CARLA_ROOT:-CARLA_0.9.15}" && pwd)"
export CARLA_ROOT
export LEADERBOARD_ROOT="$B2D_ROOT/leaderboard"
export SCENARIO_RUNNER_ROOT="$B2D_ROOT/scenario_runner"
export IS_BENCH2DRIVE=1
agent_dir="$repo_root/tools/bench2drive"
export PYTHONPATH="$agent_dir:$LEADERBOARD_ROOT:$SCENARIO_RUNNER_ROOT:$CARLA_ROOT/PythonAPI:$CARLA_ROOT/PythonAPI/carla:$PYTHONPATH"
port="${PORT:-8765}"
export JEWAM_INFER_URL="http://127.0.0.1:$port"
result="${RESULT_PATH:-outputs/b2d/results.json}"
[[ "$result" = /* ]] || result="$repo_root/$result"
mkdir -p "$(dirname "$result")"
[[ ! -e "$result" ]] || { echo "Choose a new RESULT_PATH to preserve $result" >&2; exit 1; }
"$PYTHON_BIN" "$agent_dir/serve_bench2drive_wam.py" \
  --checkpoint "${CKPT_PATH:-ckpts/b2d/final_model/pytorch_model.pt}" \
  --config "${CONFIG_YAML:-configs/eval/jewam_b2d_inference.yaml}" \
  --device "${DEVICE:-cuda:0}" --port "$port" &
server_pid=$!
cleanup() {
  kill "$server_pid" 2>/dev/null || true
  wait "$server_pid" 2>/dev/null || true
}
trap cleanup EXIT
for ((i=0; i<600; i++)); do
  kill -0 "$server_pid" || exit 1
  if curl -fsS --max-time 2 "$JEWAM_INFER_URL/health" >/dev/null 2>&1; then break; fi
  sleep 1
done
((i < 600)) || { echo "Inference server timed out" >&2; exit 1; }
if [[ -n "${ROUTES_SUBSET:-}" ]]; then set -- "--routes-subset=$ROUTES_SUBSET" "$@"; fi
client_python="$(command -v "${B2D_PYTHON_BIN:-$PYTHON_BIN}")"
[[ "$client_python" = /* ]] || client_python="$repo_root/$client_python"
cd "$B2D_ROOT"
"$client_python" leaderboard/leaderboard/leaderboard_evaluator.py \
  --routes=leaderboard/data/bench2drive220.xml --repetitions=1 --track=SENSORS \
  --agent="$agent_dir/bench2drive_wam_orion_agent.py" --checkpoint="$result" \
  --debug-checkpoint="$result.live.txt" --port="${CARLA_PORT:-2000}" \
  --traffic-manager-port="${TM_PORT:-8000}" --gpu-rank="${GPU_RANK:-0}" "$@"
