#!/usr/bin/env bash
# L20 GPU 0：依次跑 CoIN val_unseen 和 InstanceNav val 全集的 8B 主动接近实验。
set +e
cd "$(dirname "$0")/.." || exit 1

# 启动或复用 L20 的 VLFM 感知服务。
export GROUNDING_DINO_PORT="${GROUNDING_DINO_PORT:-22181}"
export BLIP2ITM_PORT="${BLIP2ITM_PORT:-22182}"
export SAM_PORT="${SAM_PORT:-22183}"
export YOLOV7_PORT="${YOLOV7_PORT:-22184}"
bash scripts/launch_vlfm_servers.sh --gpu 0 --session instancenav_l20 || exit $?

# 单项失败后继续下一项，脚本最后返回失败状态。
status=0

# 1. CoIN val_unseen 全集 · B · 主动接近，4 米内一次 yes 即接纳。
# 两组 B 首次从头跑，有对应记录时自动续跑。
coin_resume=()
if [[ -f data/results_coin_coin_val_unseen_full_vlfm_B_8b_l20_r1/experiment_0/results.txt ]]; then
  coin_resume=(--resume)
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
  --timestamp coin_val_unseen_full_vlfm_B_8b_l20_r1 \
  "${coin_resume[@]}" || status=$?

# 2. InstanceNav val 全集 · B · 主动接近，4 米内一次 yes 即接纳。
inst_resume=()
if [[ -f outputs/instance_ablation_runs/vlfm_full_complexity_8b/inst_val_full_vlfm_B_8b_l20_r1/manifest.json ]]; then
  inst_resume=(--resume)
fi

bash scripts/run_instance_ablation.sh B \
  --full \
  --gpus 0 \
  --nav-base vlfm \
  --vlm qwen3-vl-8b-instruct \
  --enable-candidate-approach true \
  --enable-instance-confirmation true \
  --instance-confirmation-threshold 1 \
  --instance-verification-scope instance \
  --instance-verification-prompt match_visible_evidence \
  --suite vlfm_full_complexity_8b \
  --timestamp inst_val_full_vlfm_B_8b_l20_r1 \
  "${inst_resume[@]}" || status=$?

exit "$status"
