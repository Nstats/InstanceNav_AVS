#!/usr/bin/env bash
# L20 GPU 0 单进程测评 CoIN val_unseen 全集。
set -e
cd "$(dirname "$0")/.." || exit 1

# 启动或复用 L20 的 VLFM 感知服务。
export GROUNDING_DINO_PORT="${GROUNDING_DINO_PORT:-22181}"
export BLIP2ITM_PORT="${BLIP2ITM_PORT:-22182}"
export SAM_PORT="${SAM_PORT:-22183}"
export YOLOV7_PORT="${YOLOV7_PORT:-22184}"
bash scripts/launch_vlfm_servers.sh --gpu 0 --session instancenav_l20

# B · 主动接近，4 米内一次 yes 即接纳。已有结果时续跑同一实验。
timestamp=coin_val_unseen_full_vlfm_B_8b_l20_r1
resume=()
if [[ -f "data/results_coin_${timestamp}/experiment_0/results.txt" ]]; then
  resume=(--resume)
fi

INSTANCE_ABLATION_ID=B bash scripts/run_coin.sh \
  --split val_unseen \
  --full \
  --gpu 0 \
  --nav-base vlfm \
  --vlm qwen3-vl-8b-instruct \
  --enable-candidate-approach true \
  --enable-instance-confirmation true \
  --instance-confirmation-threshold 1 \
  --instance-verification-scope instance \
  --instance-verification-prompt match_visible_evidence \
  --timestamp "$timestamp" \
  "${resume[@]}"
