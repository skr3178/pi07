#!/usr/bin/env bash
# The remaining gap runs on this PC's GPU (free, no cloud): three text-base arms, then the SmolVLM2 base.
# The GPU is shared with the user's other work (minerva runs), so every run here
#   - stays under about 10 GB: each batch of 32 is computed in pieces (train.py --accum; same gradient, checked), and
#   - steps aside: while another program computes on the GPU, train.py moves its state to CPU memory and waits (--yield-gpu);
#     the gates and the simulator test start only when no other program is on the GPU.
# After each arm: offline gates and the 280-episode simulator test (test_arms.sh). Resumable: finished steps are skipped.
cd "$(dirname "$0")/.."; PY=/media/skr/storage/envs/pi07-lerobot/bin/python
export MUJOCO_GL=egl TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
CK=/media/skr/storage/checkpoints/pi1_unit; L=artifacts/pi1_unit/logs
say() { echo "$(date '+%F %T') $*"; }
gpu_idle() { [ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]; }
declare -A CMD=([full_vit7_novideo]="--off video --vit-init $CK/vit7.pt --accum 4" [full_vit7_s1]="--seed 1 --vit-init $CK/vit7.pt --accum 4"
                [full_vit2x]="--vit-init $CK/vit2x.pt --accum 4" [full_vlm]="--base vlm --accum 8")
for n in full_vit7_novideo full_vit7_s1 full_vit2x full_vlm; do
  if [ "$(cat $CK/$n/EXIT 2>/dev/null)" != 0 ]; then
    say "train $n"; $PY pi1_unit/train.py --name $n --steps 20000 --rollouts collect_r2 --yield-gpu ${CMD[$n]} > $L/local_$n.log 2>&1; s=$?
    mkdir -p $CK/$n; echo $s > $CK/$n/EXIT; say "trained $n (exit $s)"; grep -v -i warn $L/local_$n.log | tail -2
  fi
  w=0; until gpu_idle; do [ $w = 0 ] && say "waiting until no other program is on the GPU before testing"; w=1; sleep 120; done
  bash pi1_unit/test_arms.sh
done
say "all four done"
