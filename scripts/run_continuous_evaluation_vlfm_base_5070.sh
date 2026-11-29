#!/usr/bin/env bash
# RTX 5070：CoIN val_unseen 全集，感知服务和导航共用 GPU 0。
cd "$(dirname "$0")/.." || exit 1
bash scripts/launch_vlfm_servers.sh --gpu 0 --session vlfm_5070 || exit $?

# 单卡测评按已写入的逐题结果续跑。
coin_resume() {
  if [[ -f "data/results_coin_$1/experiment_0/results.txt" ]]; then
    echo --resume
  fi
}
status=0

# A0E3：模型明确答 no 后，本轮永久排除该候选。
run=coin_val_unseen_full_vlfm_A0E3_8b_r1
INSTANCE_ABLATION_ID=A0E3 bash scripts/run_coin_e0.sh \
  --split val_unseen --full \
  --gpu 0 \
  --nav-base vlfm \
  --vlm qwen3-vl-8b-instruct \
  --instance-verification-prompt match_visible_evidence \
  --instance-rejection-policy no \
  --timestamp "$run" $(coin_resume "$run") || status=$?

# A0E4：模型答 no 或 unknown 后，本轮永久排除该候选。
run=coin_val_unseen_full_vlfm_A0E4_8b_r1
INSTANCE_ABLATION_ID=A0E4 bash scripts/run_coin_e0.sh \
  --split val_unseen --full \
  --gpu 0 \
  --nav-base vlfm \
  --vlm qwen3-vl-8b-instruct \
  --instance-verification-prompt match_visible_evidence \
  --instance-rejection-policy non_yes \
  --timestamp "$run" $(coin_resume "$run") || status=$?

# A0E5：同一实例在不同导航步两次得到 yes 才接纳。
run=coin_val_unseen_full_vlfm_A0E5_8b_r1
INSTANCE_ABLATION_ID=A0E5 bash scripts/run_coin_e0.sh \
  --split val_unseen --full \
  --gpu 0 \
  --nav-base vlfm \
  --vlm qwen3-vl-8b-instruct \
  --instance-verification-prompt match_visible_evidence \
  --instance-confirmation-threshold 2 \
  --instance-confirmation-count-unit frame \
  --timestamp "$run" $(coin_resume "$run") || status=$?

exit "$status"
