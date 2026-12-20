#!/usr/bin/env bash
# AsymNav 第 2 轮。每个配置各跑一次 InstanceNav val 和 CoIN val_unseen 全集。
# 无参数启动或断点续跑，--status 只读查看进度，--check-only 只检查配置。
# --exclude-two 只跑表 2 缺少的组合，独立存放，不计入第二轮。
set -e
# 参数实验入口提供独立的配置清单和执行函数，共用排队、续跑和结果核验。
if [[ ${BASH_SOURCE[0]} == "$0" ]]; then
  variants=(base both no two onlydefer stop)
  round=r2
  variant_runner=run_variant
  if [[ ${1:-} == --exclude-two ]]; then
    variants=(exclude_two)
    round=r1
    shift
  fi
fi
if (( $# > 1 )) || [[ $# == 1 && $1 != --status && $1 != --check-only ]]; then
  echo "用法：bash $0 [--status | --check-only]" >&2
  exit 2
fi
cd "$(dirname "${BASH_SOURCE[0]}")/.."
mode=${1:-run}
if [[ $mode == --status ]]; then
  python - "$round" "${variants[@]}" <<'PY'
import json, sys
from pathlib import Path

total = finished = expected = groups = 0
run, *variants = sys.argv[1:]
print(f'{"AsymNav " + run:<18} {"InstanceNav":<20} CoIN unseen')
for variant in variants:
    variant, _, coin_host = variant.partition(':')
    key = variant if variant.startswith('8b_') else f'flash_{variant}'
    cells = []
    for ds, size in [('instancenav', 1000), ('coin', 459)]:
        if ds == 'coin' and coin_host == 'H20':
            cells.append('H20')
            continue
        groups += 1
        expected += size
        path = Path(f'data/results_{ds}_study_{ds}_full_{key}_{run}')
        schedule = path / 'schedule.json'
        report = path / 'experiment_0/merge_status.json'
        n, state = 0, 'pending'
        if schedule.exists():
            q = json.loads(schedule.read_text())
            n = len({r['dataset_index'] for r in q['assignments'] if r['status'] == 'done'})
            state = 'partial'
        if report.exists():
            r = json.loads(report.read_text())
            if n == size == r['total'] == r['completed'] and not (r['missing_indices'] or r['duplicate_indices']):
                state = 'OK'
                finished += 1
        cells.append(f'{n}/{size} {state}')
        total += n
    print(f'{variant:<18} {cells[0]:<20} {cells[1]}')
print(f'{total}/{expected} episodes, {finished}/{groups} groups verified')
PY
  exit
fi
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

# 仅补齐缺失的题，不重跑已合并的组。
run_group() {
  local results=$1 expected=$2
  shift 2
  local report="$results/experiment_0/merge_status.json"
  local -a resume=()
  if [[ $mode == --check-only ]]; then
    "$@" --check-only
    return
  fi
  if [[ -f "$report" ]] && "${PSGNAV_PYTHON:-python}" - "$report" "$expected" <<'PY'
import json, sys
with open(sys.argv[1]) as f:
    result = json.load(f)
complete = result["completed"] == result["total"] == int(sys.argv[2]) and not result["missing_indices"] and not result["duplicate_indices"]
sys.exit(0 if complete else 1)
PY
  then
    echo "已完成，跳过 $results"
    return 0
  fi
  if [[ -f "$results/schedule.json" ]]; then
    resume=(--resume)
  fi
  echo "[$(date '+%F %T')] $results  defer=$VLFM_DEFER_DISPUTED  recall=$VLFM_EVIDENCE_RECALL"
  if ! run_with_vlfm "$@" "${resume[@]}"; then
    incomplete+=("$results")
  fi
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

run_benchmarks() {
  local model
  case "$VLM" in
    qwen3.5-flash) model=flash ;;
    qwen3-vl-8b-instruct) model=8b ;;
    *) echo "未配置测评结果目录的模型: $VLM" >&2; return 2 ;;
  esac
  local inst=study_instancenav_full_${model}_${1}_${round} coin=study_coin_full_${model}_${1}_${round}
  shift
  local -a common=(--full --nav-base vlfm --worker-devices 0,0,0,0,1,1,1,1,1
                   --instance-verification-prompt match_visible_evidence --enable-candidate-approach false "$@")
  run_group "data/results_instancenav_$inst" 1000 bash scripts/run_instance100.sh \
    "${common[@]}" --timestamp "$inst"
  if [[ ${COIN_ON_H20:-0} != 1 ]]; then
    run_group "data/results_coin_$coin" 459 bash scripts/run_coin.sh \
      "${common[@]}" --instance-confirmation-count-unit frame --timestamp "$coin"
  fi
}

run_variant() {
  local variant=$1
  local -x VLFM_DEFER_DISPUTED=false VLFM_EVIDENCE_RECALL=false
  local -a common=()
  case "$variant" in
    base)      ;; # AsymNav−
    both)      VLFM_DEFER_DISPUTED=true; VLFM_EVIDENCE_RECALL=stop ;; # AsymNav
    no)        common+=(--instance-rejection-policy no) ;;
    two)       common+=(--instance-confirmation-threshold 2) ;;
    exclude_two) common+=(--instance-rejection-policy no --instance-confirmation-threshold 2) ;;
    onlydefer) VLFM_DEFER_DISPUTED=true ;;
    stop)      VLFM_EVIDENCE_RECALL=stop ;;
    *) return 2 ;;
  esac
  run_benchmarks "$variant" "${common[@]}"
}

run_vlfm_groups() {
  local pass results report variant
  export VLM=qwen3.5-flash COIN_SPLIT=val_unseen
  export INSTANCE_CONFIRMATION_THRESHOLD=1 INSTANCE_REJECTION_POLICY=none VLFM_VIEW_GATED_VOTE=false
  local -a incomplete
  for pass in 1 2; do
    incomplete=()
    if (( pass == 2 )); then echo "开始统一补跑"; fi
    for variant in "${variants[@]}"; do
      "$variant_runner" "$variant"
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
vlfm_session=asymnav_flash_${round}
vlfm_ready=(0 0)
export VLFM_PORTS_GPU_0="${VLFM_PORTS_GPU_0:-${GROUNDING_DINO_PORT:-24181},${BLIP2ITM_PORT:-24182},${SAM_PORT:-24183},${YOLOV7_PORT:-24184}}"
export VLFM_PORTS_GPU_1="${VLFM_PORTS_GPU_1:-24281,24282,24283,24284}"
trap stop_vlfm_services EXIT
run_vlfm_groups
if [[ $mode == run ]]; then
  echo "[$(date '+%F %T')] AsymNav $round 队列结束"
  if [[ $round == r1 ]]; then
    bash scripts/run_continuous_evaluation_local.sh --exclude-two --status
  else
    bash "scripts/$(basename "$0")" --status
  fi
fi
