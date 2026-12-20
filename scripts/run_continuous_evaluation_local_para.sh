#!/usr/bin/env bash
# 无参数时常驻。每条命令默认依次跑 InstanceNav 和 CoIN unseen，空闲时释放 GPU。
set -e
round=para_r1
queue_file=$(realpath "$0")
driver="$(dirname "$queue_file")/run_continuous_evaluation_local.sh"
variant_runner=run_queue
variants=(queue)

run_sensitivity() {
  local radius=${1:?缺少核验半径} iou=${2:?缺少 IoU 阈值}
  [[ -z ${seen[$VLM,$radius,$iou]+x} ]] || return 0
  seen[$VLM,$radius,$iou]=1
  local -x VLFM_DEFER_DISPUTED=true VLFM_EVIDENCE_RECALL=stop VLFM_DEFER_IOU=$iou
  run_benchmarks "r${radius}_iou${iou}" --vlfm-verification-radius-m "$radius"
}

read_commands() {
  mapfile -t lines < <(sed '1,/^# 测评命令$/d' "$queue_file")
}

run_queue() {
  local -A seen=()
  source <(printf '%s\n' "${lines[@]:offset}")
}

# 每批在子进程内执行，结束即释放感知服务和测评锁。常驻进程只等新增命令。
watch_queue() {
  cd "$(dirname "$queue_file")/.."
  mkdir -p outputs
  exec 8>outputs/continuous_para_watch.lock
  flock -n 8 || { echo "本机超参数队列已在监听" >&2; exit 1; }
  while :; do
    read_commands
    if (( ${#lines[@]} > offset )) && bash -n "$queue_file"; then
      if ! flock -n outputs/run_continuous_evaluation_local.lock true; then sleep 5; continue; fi
      set +e
      ( source "$driver" )
      rc=$?
      set -e
      if (( rc )); then echo "本批测评未完成，退出码 $rc" >&2; fi
      offset=${#lines[@]}
      echo "[$(date -Is)] 等待文件末尾追加测评命令"
    fi
    sleep 5
  done
}

offset=0
if (( $# == 0 )); then
  watch_queue
elif [[ $1 == --status || $1 == --list ]]; then
  mapfile -t variants < <(awk '
    { host = sub(/^COIN_ON_H20=1[[:space:]]+/, "") ? ":H20" : "" }
    $1 == "run_sensitivity" && !seen["flash",$2,$3]++ { print "r" $2 "_iou" $3 host }
    $1 == "VLM=qwen3-vl-8b-instruct" && $2 == "run_sensitivity" && !seen["8b",$3,$4]++ { print "8b_r" $3 "_iou" $4 host }
  ' "$queue_file")
  if [[ $1 == --list ]]; then
    (( ${#variants[@]} )) || exit 0
    printf '%s\n' "${variants[@]}"
    exit
  fi
else
  read_commands
fi
{ source "$driver"; exit; }

# 直接在末尾追加 run_sensitivity 半径（米） IoU，保存即可。
# 测评命令
run_sensitivity 4 0.15
COIN_ON_H20=1 VLM=qwen3-vl-8b-instruct run_sensitivity 4 0.10
