#!/usr/bin/env bash
# 本机 AsymNav 环境。四组全集依次运行，每组在 GPU 0、1 上各开三个进程，共六路分题。
set -e
cd "$(dirname "$0")/.."

# 本机队列跟随当前激活的 conda 环境，覆盖终端里遗留的旧解释器路径。
if [[ -n "${CONDA_PREFIX:-}" ]]; then
  export PSGNAV_PYTHON="$CONDA_PREFIX/bin/python"
fi

resume_if_started() {
  resume=()
  if [[ -f "$1" ]]; then
    resume=(--resume)
  fi
}

# 1. InstanceNav val 全集（1,000 题），原版 CoW。
suite=cow_8b_full
run=inst_val_full_cow_E1_original_local_r1
resume_if_started "outputs/instance_ablation_runs/$suite/$run/manifest.json"
bash scripts/run_instance_ablation.sh E1 \
  --full --nav-base cow \
  --worker-devices 0,0,0,1,1,1 \
  --vlm qwen3-vl-8b-instruct \
  --suite "$suite" --timestamp "$run" "${resume[@]}"

# 2. InstanceNav val 全集，CoW + AsymNav。4 米内按完整描述核验，一次 yes 即接纳。
run=inst_val_full_cow_A0_asymnav_8b_local_r1
resume_if_started "outputs/instance_ablation_runs/$suite/$run/manifest.json"
bash scripts/run_instance_ablation.sh A0VisibleEvidence \
  --full --nav-base cow \
  --worker-devices 0,0,0,1,1,1 \
  --vlm qwen3-vl-8b-instruct \
  --suite "$suite" --timestamp "$run" "${resume[@]}"

# 3. CoIN val_unseen 全集（459 题），原版 CoW。
run=coin_val_unseen_full_cow_E1_original_local_r1
resume_if_started "data/results_coin_${run}/schedule.json"
INSTANCE_ABLATION_ID=E1 bash scripts/run_coin.sh \
  --split val_unseen --full --nav-base cow \
  --worker-devices 0,0,0,1,1,1 \
  --enable-instance-confirmation false \
  --vlm qwen3-vl-8b-instruct \
  --timestamp "$run" "${resume[@]}"

# 4. CoIN val_unseen 全集，CoW + AsymNav。同样使用 8B 和提示词④。
run=coin_val_unseen_full_cow_A0_asymnav_8b_local_r1
resume_if_started "data/results_coin_${run}/schedule.json"
INSTANCE_ABLATION_ID=A0 bash scripts/run_coin_e0.sh \
  --split val_unseen --full --nav-base cow \
  --worker-devices 0,0,0,1,1,1 \
  --vlm qwen3-vl-8b-instruct \
  --instance-verification-prompt match_visible_evidence \
  --timestamp "$run" "${resume[@]}"
