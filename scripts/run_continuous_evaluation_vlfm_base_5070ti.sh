#!/usr/bin/env bash
# RTX 5070 Ti GPU 0：前四组 VLFM 测评各跑三路，最后一组 PSG-Nav 测评跑一路。
cd "$(dirname "$0")/.." || exit 1
# 旧脚本启动的服务仍占用相同端口时，沿用原会话。
session=vlfm_5070ti
if [[ ! -f "outputs/vlfm_servers/$session/state.json" && -f outputs/vlfm_servers/vlfm_5070/state.json ]]; then
  session=vlfm_5070
fi
bash scripts/launch_vlfm_servers.sh --gpu 0 --session "$session" || exit $?

# 有队列时续跑队列；首次切换到三进程时导入单进程已完成的题目。
coin_resume() {
  local root="data/results_coin_$1"
  if [[ -f "$root/schedule.json" || -f "$root/experiment_0/results.txt" ]]; then
    echo --resume
  fi
}
status=0

# A0E3：模型明确答 no 后，本轮永久排除该候选。
run=coin_val_unseen_full_vlfm_A0E3_8b_r1
INSTANCE_ABLATION_ID=A0E3 bash scripts/run_coin_e0.sh \
  --split val_unseen --full \
  --worker-devices 0,0,0 \
  --nav-base vlfm \
  --vlm qwen3-vl-8b-instruct \
  --instance-verification-prompt match_visible_evidence \
  --instance-rejection-policy no \
  --timestamp "$run" $(coin_resume "$run") || status=$?

# A0E4：模型答 no 或 unknown 后，本轮永久排除该候选。
run=coin_val_unseen_full_vlfm_A0E4_8b_r1
INSTANCE_ABLATION_ID=A0E4 bash scripts/run_coin_e0.sh \
  --split val_unseen --full \
  --worker-devices 0,0,0 \
  --nav-base vlfm \
  --vlm qwen3-vl-8b-instruct \
  --instance-verification-prompt match_visible_evidence \
  --instance-rejection-policy non_yes \
  --timestamp "$run" $(coin_resume "$run") || status=$?

# A0E5：同一实例在不同导航步两次得到 yes 才接纳。
run=coin_val_unseen_full_vlfm_A0E5_8b_r1
INSTANCE_ABLATION_ID=A0E5 bash scripts/run_coin_e0.sh \
  --split val_unseen --full \
  --worker-devices 0,0,0 \
  --nav-base vlfm \
  --vlm qwen3-vl-8b-instruct \
  --instance-verification-prompt match_visible_evidence \
  --instance-confirmation-threshold 2 \
  --instance-confirmation-count-unit frame \
  --timestamp "$run" $(coin_resume "$run") || status=$?

# B · InstanceNav val 全集：主动接近候选，4 米内核验实例描述，一次 yes 即接纳。
suite=vlfm_full_complexity_8b
run=inst_val_full_vlfm_B_8b_5070ti_r1
resume=()
if [[ -f "outputs/instance_ablation_runs/$suite/$run/manifest.json" ]]; then
  resume=(--resume)
fi

bash scripts/run_instance_ablation.sh B \
  --full \
  --worker-devices 0,0,0 \
  --nav-base vlfm \
  --vlm qwen3-vl-8b-instruct \
  --enable-candidate-approach true \
  --enable-instance-confirmation true \
  --instance-confirmation-threshold 1 \
  --instance-verification-scope instance \
  --instance-verification-prompt match_visible_evidence \
  --suite "$suite" --timestamp "$run" "${resume[@]}" || status=$?

# 前四组 VLFM 测评结束，释放 GPU 0 的显存供 PSG-Nav 使用。
bash scripts/launch_vlfm_servers.sh --stop --session "$session" || exit $?

# A0 · PSG-Nav + AsymNav：CoIN val_unseen 全集，8B，按实例描述核验，一次 yes 即接纳。
run=coin_val_unseen_full_psgnav_A0_8b_5070ti_r1
INSTANCE_ABLATION_ID=A0 bash scripts/run_coin_e0.sh \
  --split val_unseen --full \
  --worker-devices 0 \
  --nav-base psgnav \
  --vlm qwen3-vl-8b-instruct \
  --instance-verification-prompt match_visible_evidence \
  --timestamp "$run" $(coin_resume "$run") || status=$?

exit "$status"
