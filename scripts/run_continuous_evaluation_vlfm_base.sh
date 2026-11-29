#!/usr/bin/env bash
# 本机：InstanceNav val 全集，依次跑 A0E3、A0E4、A0E5。
cd "$(dirname "$0")/.." || exit 1
# GPU 0 跑 3 个测评进程，GPU 1 跑 5 个；两张卡分别使用本卡的四个感知服务。
source scripts/eval_workers.sh || exit 1
worker_devices=0,0,0,1,1,1,1,1
export VLFM_PORTS_GPU_1="${VLFM_PORTS_GPU_1:-12281,12282,12283,12284}"
(use_vlfm_ports 0 && bash scripts/launch_vlfm_servers.sh --gpu 0) || exit $?
(use_vlfm_ports 1 && bash scripts/launch_vlfm_servers.sh --gpu 1 --session vlfm_gpu1) || exit $?

# 已有运行记录时自动续跑。
inst_resume() { [[ -f "outputs/instance_ablation_runs/$1/$2/manifest.json" ]] && echo --resume; }
status=0

suite=vlfm_full_complexity_8b

# A0E3 · InstanceNav val 全集：明确答 no 后，本轮永久排除该候选。
run=inst_val_full_vlfm_A0E3_8b_r1
bash scripts/run_instance_ablation.sh A0E3 --full --worker-devices "$worker_devices" --nav-base vlfm \
  --vlm qwen3-vl-8b-instruct --instance-verification-prompt match_visible_evidence \
  --suite "$suite" --timestamp "$run" $(inst_resume "$suite" "$run") || status=$?

# A0E4 · InstanceNav val 全集：答 no 或 unknown 后，本轮永久排除该候选。
run=inst_val_full_vlfm_A0E4_8b_r1
bash scripts/run_instance_ablation.sh A0E4 --full --worker-devices "$worker_devices" --nav-base vlfm \
  --vlm qwen3-vl-8b-instruct --instance-verification-prompt match_visible_evidence \
  --suite "$suite" --timestamp "$run" $(inst_resume "$suite" "$run") || status=$?

# A0E5 · InstanceNav val 全集：同一实例在不同导航步两次得到 yes 才接纳。
run=inst_val_full_vlfm_A0E5_8b_r1
bash scripts/run_instance_ablation.sh A0E5 --full --worker-devices "$worker_devices" --nav-base vlfm \
  --vlm qwen3-vl-8b-instruct --instance-verification-prompt match_visible_evidence \
  --suite "$suite" --timestamp "$run" $(inst_resume "$suite" "$run") || status=$?

exit "$status"
