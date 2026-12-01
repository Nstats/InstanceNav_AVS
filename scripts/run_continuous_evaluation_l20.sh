#!/usr/bin/env bash
# L20 GPU 0：单路测评 PSG-Nav + AsymNav（A0），CoIN val_unseen 全集。
set -e
cd "$(dirname "$0")/.." || exit 1

# 释放旧 L20 队列启动的 VLFM 服务。
bash scripts/launch_perception_servers.sh --stop --session instancenav_l20

timestamp=coin_val_unseen_full_psgnav_A0_8b_l20_r1
results="data/results_coin_${timestamp}"
resume=()
if [[ -f "$results/schedule.json" || -f "$results/experiment_0/results.txt" ]]; then
  resume=(--resume)
fi

# 4 米内按实例描述核验，一次 yes 即接纳。
INSTANCE_ABLATION_ID=A0 bash scripts/run_coin_e0.sh \
  --split val_unseen --full \
  --worker-devices 0 \
  --nav-base psgnav \
  --vlm qwen3-vl-8b-instruct \
  --instance-verification-prompt match_visible_evidence \
  --timestamp "$timestamp" "${resume[@]}"
