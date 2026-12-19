#!/usr/bin/env bash
# Runs on the Nebius H100 machine (same paths as the local PC). Three 20k-step arms train at the same time on the one
# 80 GB GPU, then a short timing run of the SmolVLM2 base so its full cost can be priced before it is started.
#   full_vit7_novideo  seven-goal ViT, trained without video prediction  (video ablation on the stronger encoder)
#   full_vit7_s1       seven-goal ViT, second seed                        (seed spread)
#   full_vit2x         ViT pre-trained 3000 steps on actions and depth only (compute control for the seven goals)
# Log: ~/pi07_code/artifacts/pi1_unit/logs/nebius_<name>.log. Resumable: arms whose EXIT file holds 0 are skipped; EXIT marks the end of a run.
set -uo pipefail
cd ~/pi07_code/pi1_unit; export TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1; PY=~/env/bin/python
CK=/media/skr/storage/checkpoints/pi1_unit; L=../artifacts/pi1_unit/logs; mkdir -p $L
COMMON="--steps 20000 --rollouts collect_r2 --workers 5"
declare -A CMD=(
  [full_vit7_novideo]="--off video --vit-init $CK/vit7.pt"
  [full_vit7_s1]="--seed 1 --vit-init $CK/vit7.pt"
  [full_vit2x]="--vit-init $CK/vit2x.pt"
)
for n in full_vit7_novideo full_vit7_s1 full_vit2x; do
  [ "$(cat $CK/$n/EXIT 2>/dev/null)" = 0 ] && { echo "done already: $n"; continue; }
  ( $PY train.py --name $n $COMMON ${CMD[$n]} > $L/nebius_$n.log 2>&1; s=$?; mkdir -p $CK/$n; echo $s > $CK/$n/EXIT ) &
  echo "started $n (pid $!)"; sleep 30
done
wait
echo "three arms finished $(date '+%F %T')"
# SmolVLM2 base: 300 steps only, to measure seconds per step at batch 32 and peak memory. Not a result.
$PY train.py --name vlm_timing --steps 300 --eval-every 100000 --base vlm --rollouts collect_r2 --workers 12 > $L/nebius_vlm_timing.log 2>&1
nvidia-smi --query-gpu=memory.used --format=csv >> $L/nebius_vlm_timing.log
echo "all done $(date '+%F %T')"
