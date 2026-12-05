#!/usr/bin/env bash
# VLFM + AsymNav：依次用 DeepSeek 和 GPT-4o 测评 CoIN 已见及已见同义词全集。
set -e
if (( $# )); then
  echo "用法：bash scripts/run_continuous_evaluation_local.sh" >&2
  exit 2
fi
cd "$(dirname "$0")/.."
# 本机队列跟随当前激活的 conda 环境，覆盖终端里遗留的旧解释器路径。
if [[ -n "${CONDA_PREFIX:-}" ]]; then
  export PSGNAV_PYTHON="$CONDA_PREFIX/bin/python"
fi
trap 'exit 130' INT
mkdir -p outputs
exec 9>outputs/run_continuous_evaluation_local.lock
if ! flock -n 9; then
  echo "本地评测队列已在运行" >&2
  exit 1
fi

# 已合并完整的组直接跳过。其余组沿用原时间戳，有进度就续跑。
run_group() {
  local results=$1 marker=$2
  shift 2
  local report="$results/experiment_0/merge_status.json"
  local -a resume=()
  if [[ -f "$report" ]] && "${PSGNAV_PYTHON:-python}" - "$report" <<'PY'
import json, sys
with open(sys.argv[1]) as f:
    result = json.load(f)
complete = result["completed"] == result["total"] and not result["missing_indices"] and not result["duplicate_indices"]
sys.exit(0 if complete else 1)
PY
  then
    echo "已完成，跳过 $results"
    return 0
  fi
  if [[ -f "$marker" ]]; then
    resume=(--resume)
  fi
  "$@" "${resume[@]}" || incomplete+=("$results")
}

# VLFM 各组共用两套感知服务，每个导航进程连接所在 GPU 的服务。
run_with_vlfm() {
  local gpu
  for gpu in 0 1; do
    if (( ! vlfm_ready[gpu] )); then
      ( use_vlfm_ports "$gpu" && bash scripts/launch_perception_servers.sh \
          --gpu "$gpu" --session "${vlfm_session}_gpu${gpu}" ) || return $?
      vlfm_ready[gpu]=1
    fi
  done
  "$@"
}

stop_vlfm_services() {
  local gpu
  for gpu in 0 1; do
    if (( vlfm_ready[gpu] )); then
      bash scripts/launch_perception_servers.sh --stop --session "${vlfm_session}_gpu${gpu}" || echo "停止 GPU $gpu 感知服务失败" >&2
    fi
  done
}

run_vlfm_coin_full() {
  local model=$1 split=$2 devices=$3
  local run="coin_${split}_full_vlfm_A0_visible_${model//[.-]/_}_local_r1"
  local results="data/results_coin_$run"
  EVAL_FAIL_ON_IMAGE_REJECTION=1 INSTANCE_ABLATION_ID=A0 run_group "$results" "$results/schedule.json" \
    run_with_vlfm bash scripts/run_coin_e0.sh \
    --full --split "$split" --nav-base vlfm --worker-devices "$devices" --vlm "$model" \
    --instance-verification-prompt match_visible_evidence --timestamp "$run"
}

run_vlfm_groups() {
  local pass results report model split
  local devices=0,0,0,1,1,1,1,1
  local -a incomplete
  for pass in 1 2; do
    incomplete=()
    if (( pass == 2 )); then echo "开始统一补跑"; fi
    for model in deepseek-v4.1-flash gpt-4o; do
      for split in val_seen val_seen_synonyms; do
        run_vlfm_coin_full "$model" "$split" "$devices"
      done
    done
    if (( ${#incomplete[@]} == 0 )); then return 0; fi
  done
  for results in "${incomplete[@]}"; do
    echo "补跑后仍未完成 $results"
    report="$results/experiment_0/merge_status.json"
    if [[ -f "$report" ]]; then cat "$report"; echo; fi
  done
  return 1
}

source scripts/eval_workers.sh
vlfm_session=asymnav_vlm_local
vlfm_ready=(0 0)
export VLFM_PORTS_GPU_0="${VLFM_PORTS_GPU_0:-${GROUNDING_DINO_PORT:-24181},${BLIP2ITM_PORT:-24182},${SAM_PORT:-24183},${YOLOV7_PORT:-24184}}"
export VLFM_PORTS_GPU_1="${VLFM_PORTS_GPU_1:-24281,24282,24283,24284}"
trap stop_vlfm_services EXIT
run_vlfm_groups
