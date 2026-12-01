#!/usr/bin/env bash
# RTX 5070 Ti GPU 0：VLFM + AsymNav（8B）核验半径实验，单卡三路，4 米沿用已有主配置。
cd "$(dirname "$0")/.." || exit 1
# 旧脚本启动的服务仍占用相同端口时，沿用原会话。
session=vlfm_5070ti
if [[ ! -f "outputs/vlfm_servers/$session/state.json" && -f outputs/vlfm_servers/vlfm_5070/state.json ]]; then
  session=vlfm_5070
fi
bash scripts/launch_perception_servers.sh --gpu 0 --session "$session" || exit $?

status=0

# CoIN val_unseen 全集（459 题）：按描述核验，分别测试 2、3、5 米。
for radius in 2 3 5; do
  run="coin_val_unseen_full_vlfm_A0_radius_${radius}m_8b_5070ti_r1"
  resume=()
  if [[ -f "data/results_coin_$run/schedule.json" ]]; then
    resume=(--resume)
  fi
  INSTANCE_ABLATION_ID=A0 bash scripts/run_coin_e0.sh \
    --split val_unseen --full --worker-devices 0,0,0 \
    --nav-base vlfm --vlm qwen3-vl-8b-instruct \
    --instance-verification-prompt match_visible_evidence \
    --vlfm-verification-radius-m "$radius" \
    --timestamp "$run" "${resume[@]}" || status=$?
done

# InstanceNav val 全集（1,000 题）：相同的三个半径。
suite=vlfm_full_radius_8b
for radius in 2 3 5; do
  run="inst_val_full_vlfm_A0_radius_${radius}m_8b_5070ti_r1"
  resume=()
  if [[ -f "outputs/instance_ablation_runs/$suite/$run/manifest.json" ]]; then
    resume=(--resume)
  fi
  bash scripts/run_instance_ablation.sh A0VisibleEvidence \
    --full --worker-devices 0,0,0 \
    --nav-base vlfm --vlm qwen3-vl-8b-instruct \
    --vlfm-verification-radius-m "$radius" \
    --suite "$suite" --timestamp "$run" "${resume[@]}" || status=$?
done

bash scripts/launch_perception_servers.sh --stop --session "$session" || exit $?
exit "$status"
