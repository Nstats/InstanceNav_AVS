#!/usr/bin/env bash
# VLFM + 8B，A0E5-View：先跑 InstanceNav val，再跑 CoIN val_unseen。
# 首次 yes 后，相对首票位移达到 0.5 m 或朝向改变 30° 才重查该候选。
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
# 两套感知服务和 9 个导航进程共享 CPU，限制各进程的内部并行和空转等待。
export OMP_WAIT_POLICY=PASSIVE KMP_BLOCKTIME=0
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 OPENCV_FOR_THREADS_NUM=1
# 本机 i7-13700K 每个性能核取一个逻辑 CPU。仅绑定感知服务，显式设为空可取消绑定。
server_cpu=()
VLFM_SERVER_CPUS="${VLFM_SERVER_CPUS-0,2,4,6,8,10,12,14}"
if [[ -n "$VLFM_SERVER_CPUS" ]]; then
  server_cpu=(taskset -c "$VLFM_SERVER_CPUS")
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
      ( use_vlfm_ports "$gpu" && "${server_cpu[@]}" bash scripts/launch_perception_servers.sh \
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

run_vlfm_groups() {
  local pass results report
  local suite=vlfm_view_vote_8b
  local inst=inst_val_full_vlfm_A0E5_view_8b_r1
  local coin=coin_val_unseen_full_vlfm_A0E5_view_8b_r1
  # 共用两套常驻感知服务。RTX 4080 四路，TITAN RTX 五路。
  local -a common=(--full --nav-base vlfm --worker-devices 0,0,0,0,1,1,1,1,1
                   --vlm qwen3-vl-8b-instruct --instance-verification-prompt match_visible_evidence
                   --vlfm-view-gated-vote true)
  local -a incomplete
  for pass in 1 2; do
    incomplete=()
    if (( pass == 2 )); then echo "开始统一补跑"; fi
    run_group "data/results_instancenav_$inst" "outputs/instance_ablation_runs/$suite/$inst/manifest.json" \
      run_with_vlfm bash scripts/run_instance_ablation.sh A0E5 "${common[@]}" \
      --suite "$suite" --timestamp "$inst"
    results="data/results_coin_$coin"
    INSTANCE_ABLATION_ID=A0E5 run_group "$results" "$results/schedule.json" \
      run_with_vlfm bash scripts/run_coin.sh "${common[@]}" --split val_unseen \
      --enable-candidate-approach false --instance-confirmation-threshold 2 \
      --instance-confirmation-count-unit frame --timestamp "$coin"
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
