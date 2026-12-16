# Shared by the CoIN and InstanceNav launchers.
configure_eval_vlm() {
  unset PSGNAV_OPENAI_COMPAT
  case "$1" in
    qwen3.5-flash|deepseek-v4.1-flash|gpt-4o) export QWEN_MODEL_NAME="$1" PSGNAV_MODEL_BACKEND=openai ;;
    gemini-2.5-flash) export QWEN_MODEL_NAME=google/gemini-2.5-flash PSGNAV_MODEL_BACKEND=openrouter ;;
    qwen3-vl-8b-instruct) export QWEN_MODEL_NAME=Qwen/Qwen3-VL-8B-Instruct PSGNAV_MODEL_BACKEND=siliconflow ;;
    claude-opus-5.5) export QWEN_MODEL_NAME=anthropic/claude-opus-5.5 PSGNAV_MODEL_BACKEND=openai ;;
    *) echo "Unsupported VLM: $1 (see --help for model names)" >&2; return 2 ;;
  esac
}

# Poe accepts the same OpenAI-compatible request body as Qwen Flash. Bind the
# endpoint and its own credential together in the selected launcher's environment.
configure_poe_api() {
  {
    IFS= read -r DASHSCOPE_BASE_URL && IFS= read -r DASHSCOPE_API_KEY
  } < <("$1" - "$2" <<'PY'
import os
import sys
from dotenv import load_dotenv

load_dotenv(sys.argv[1], override=False)
key = os.environ.get('POE_API_KEY', '')
if not key:
    sys.exit('Set POE_API_KEY in the environment or project .env')
base = os.environ.get('POE_BASE_URL', 'https://api.poe.com').rstrip('/')
if not base or any(c in base or c in key for c in '\r\n'):
    sys.exit('Invalid Poe endpoint or credential')
print(base if base.endswith('/v1') else base + '/v1')
print(key)
PY
  ) || return 2
  export DASHSCOPE_BASE_URL DASHSCOPE_API_KEY
}

# Same OpenAI-compatible override as Poe, aimed at OpenRouter. The backend stays
# openai so multi-image checks keep working; the client omits DashScope's thinking switch.
configure_openrouter_proxy() {
  {
    IFS= read -r DASHSCOPE_BASE_URL && IFS= read -r DASHSCOPE_API_KEY
  } < <("$1" - "$2" <<'PY'
import os
import sys
from dotenv import load_dotenv

load_dotenv(sys.argv[1], override=False)
key = os.environ.get('OPENROUTER_API_KEY', '')
if not key:
    sys.exit('Set OPENROUTER_API_KEY in the environment or project .env')
base = os.environ.get('OPENROUTER_BASE_URL', 'https://openrouter.ai/api/v1').rstrip('/')
if not base or any(c in base or c in key for c in '\r\n'):
    sys.exit('Invalid OpenRouter endpoint or credential')
print(base if base.endswith('/v1') else base + '/v1')
print(key)
PY
  ) || return 2
  export DASHSCOPE_BASE_URL DASHSCOPE_API_KEY PSGNAV_OPENAI_COMPAT=openrouter
}

# Queue slots identify logs and results; several slots can render on the same physical GPU.
configure_queue_workers() {
  local single_or_worker="$1"
  if [[ -n "$shared_gpu" ]]; then
    if [[ ! "$shared_gpu" =~ ^[0-9]+$ || -n "$worker_devices" ]]; then
      echo '--two-workers-on-gpu expects one GPU and is exclusive with --worker-devices' >&2
      return 2
    fi
    worker_devices="$shared_gpu,$shared_gpu"
  fi
  if [[ -n "$single_or_worker" ]]; then
    if [[ -n "$worker_devices$gpu_list" ]]; then
      echo 'Single-worker and queue device options cannot be combined' >&2
      return 2
    fi
    return 0
  fi
  if [[ -n "$worker_devices" ]]; then
    if [[ -n "$gpu_list" || ! "$worker_devices" =~ ^[0-9]+(,[0-9]+)*$ ]]; then
      echo '--worker-devices expects physical GPU IDs, one per slot, and is exclusive with --gpus' >&2
      return 2
    fi
    IFS=, read -ra queue_devices <<<"$worker_devices"
    queue_slots=("${!queue_devices[@]}")
    local IFS=,
    gpu_list="${queue_slots[*]}"
  else
    gpu_list="${gpu_list:-0,1}"
    if [[ ! "$gpu_list" =~ ^[0-9]+(,[0-9]+)*$ ]]; then
      echo '--gpus expects comma-separated GPU IDs' >&2
      return 2
    fi
    IFS=, read -ra queue_devices <<<"$gpu_list"
    if (( $(printf '%s\n' "${queue_devices[@]}" | sort -u | wc -l) != ${#queue_devices[@]} )); then
      echo '--gpus ids must differ' >&2
      return 2
    fi
    queue_slots=("${queue_devices[@]}")
  fi
}

# A per-device port list overrides the inherited VLFM endpoints in this shell.
use_vlfm_ports() {
  local key="VLFM_PORTS_GPU_$1"
  [[ -n "${!key:-}" ]] || return 0
  if [[ ! "${!key}" =~ ^[0-9]+(,[0-9]+){3}$ ]]; then
    echo "$key expects four ports for GroundingDINO, BLIP2ITM, SAM and YOLOv7" >&2
    return 2
  fi
  IFS=, read -r GROUNDING_DINO_PORT BLIP2ITM_PORT SAM_PORT YOLOV7_PORT <<<"${!key}"
  export GROUNDING_DINO_PORT BLIP2ITM_PORT SAM_PORT YOLOV7_PORT
}

run_queue_workers() {
  local script="$1" index pid code failed=0 interrupted=0
  shift
  local -A pending=()
  trap 'interrupted=1; if (( ${#pending[@]} )); then kill "${!pending[@]}" 2>/dev/null || true; fi' INT TERM
  for index in "${!queue_slots[@]}"; do
    (
      export CUDA_VISIBLE_DEVICES="${queue_devices[index]}"
      if [[ "$NAV_BASE" == vlfm ]]; then use_vlfm_ports "$CUDA_VISIBLE_DEVICES" || exit $?; fi
      exec bash "$script" --worker-gpu "${queue_slots[index]}" "$@"
    ) &
    pending[$!]="${queue_slots[index]}"
    if (( interrupted )); then kill "$!" 2>/dev/null || true; break; fi
  done
  while (( ${#pending[@]} )); do
    # Reap every finished child, including simultaneous exits. Waiting for
    # one particular slot could leave its siblings running after a failure.
    for pid in "${!pending[@]}"; do
      if kill -0 "$pid" 2>/dev/null; then continue; fi
      wait "$pid"; code=$?
      echo "gpu${pending[$pid]} exit $code"
      unset 'pending[$pid]'
      if (( code != 0 && ! failed )); then
        failed=1
        if (( ${#pending[@]} )); then
          echo 'A worker failed; stopping the other workers of this evaluation. See the GPU logs.' >&2
          kill "${!pending[@]}" 2>/dev/null || true
        fi
      fi
    done
    if (( ${#pending[@]} )); then sleep 0.25; fi
  done
  trap - INT TERM
  (( ! failed && ! interrupted ))
}
