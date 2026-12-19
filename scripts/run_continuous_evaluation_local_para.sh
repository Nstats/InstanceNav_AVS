#!/usr/bin/env bash
# 本机 AsymNav 单因素实验。每一行依次运行 InstanceNav val 1000 题和 CoIN unseen 459 题。
# 直接运行可断点续跑，--status 只看进度，--check-only 检查全部 8 组配置。
# 复用主实验 r=4 m、IoU=0.10 的结果。两项机制均开启，Flash 关闭推理，GPU0/1 分配 4+5。
set -e
round=para_r1
variant_runner=run_sensitivity
variants=(
  r3_iou0.10
  r5_iou0.10
  r4_iou0.05
  r4_iou0.20
)

run_sensitivity() {
  local variant=$1 radius=${1%%_*}
  local -x VLFM_DEFER_DISPUTED=true VLFM_EVIDENCE_RECALL=stop
  local -x VLFM_DEFER_IOU=${variant##*iou}
  echo "[$(date '+%F %T')] AsymNav  r=${radius#r} m  IoU=$VLFM_DEFER_IOU  VLM=$VLM"
  run_benchmarks "$variant" --vlfm-verification-radius-m "${radius#r}"
}

source "$(dirname "${BASH_SOURCE[0]}")/run_continuous_evaluation_local.sh"
