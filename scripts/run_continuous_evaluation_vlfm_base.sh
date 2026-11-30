#!/usr/bin/env bash
# 本机：PSG-Nav + AsymNav（A0），8B，InstanceNav val 全集。GPU 0、1 各跑一个进程。
cd "$(dirname "$0")/.." || exit 1

suite=psgnav_full_visible_8b
run=inst_val_full_psgnav_A0_8b_local_r1
resume=()
if [[ -f "outputs/instance_ablation_runs/$suite/$run/manifest.json" ]]; then
  resume=(--resume)
fi

bash scripts/run_instance_ablation.sh A0 \
  --full \
  --vlm qwen3-vl-8b-instruct \
  --instance-verification-prompt match_visible_evidence \
  --suite "$suite" --timestamp "$run" "${resume[@]}"
