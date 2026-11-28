#!/usr/bin/env bash
cd "$(dirname "$0")/.." || exit 1
bash scripts/launch_vlfm_servers.sh || exit $?

# 已有运行记录时自动续跑。
coin_resume() { [[ -f "data/results_coin_$1/schedule.json" ]] && echo --resume; }
inst_resume() { [[ -f "outputs/instance_ablation_runs/$1/$2/manifest.json" ]] && echo --resume; }
status=0

# CoIN unseen 全集：4 米内直接接纳。
run=coin_val_unseen_full_vlfm_gate_only_r1
bash scripts/run_coin_e0.sh --full --nav-base vlfm \
  --vlfm-gate-only true \
  --instance-verification-prompt match_visible_evidence \
  --timestamp "$run" $(coin_resume "$run") || status=$?

# InstanceNav val 全集：4 米内直接接纳。
run=inst_val_full_vlfm_gate_only_r1
suite=vlfm_full_gate_content
bash scripts/run_instance_ablation.sh A0VisibleEvidence --full --nav-base vlfm \
  --vlfm-gate-only true \
  --suite "$suite" --timestamp "$run" $(inst_resume "$suite" "$run") || status=$?

# CoIN unseen 全集：4 米内用 8B 只核验类别。
run=coin_val_unseen_full_vlfm_category_only_8b_r1
bash scripts/run_coin_e0.sh --full --nav-base vlfm \
  --vlm qwen3-vl-8b-instruct --instance-verification-scope category \
  --instance-verification-prompt match_visible_evidence \
  --timestamp "$run" $(coin_resume "$run") || status=$?

# InstanceNav val 全集：4 米内用 8B 只核验类别。
run=inst_val_full_vlfm_category_only_8b_r1
suite=vlfm_full_gate_content_8b
bash scripts/run_instance_ablation.sh A0VisibleEvidence --full --nav-base vlfm \
  --vlm qwen3-vl-8b-instruct --instance-verification-scope category \
  --suite "$suite" --timestamp "$run" $(inst_resume "$suite" "$run") || status=$?

exit "$status"
