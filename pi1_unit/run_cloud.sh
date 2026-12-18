#!/usr/bin/env bash
# Assembled test with cloud training: every arm trains in parallel on Modal H100s, this PC runs the offline checks and the
# 280-episode simulator tests as each model comes back. Resumable. Log: artifacts/pi1_unit/logs/run_cloud.log
set -uo pipefail
cd "$(dirname "$0")/.."; PY=/media/skr/storage/envs/pi07-lerobot/bin/python; export MUJOCO_GL=egl
G=artifacts/pi1_unit/gates; CK=/media/skr/storage/checkpoints/pi1_unit; RO=artifacts/pi1_unit/rollouts; A=artifacts/pi1_unit
say() { echo "$(date '+%F %T') $*"; }
run() { say "START $1"; shift; "$@" 2>&1 | grep --line-buffered -v -i "warn\|robosuite\|^\s*$" | tail -25; local s=${PIPESTATUS[0]}; [ $s -eq 0 ] || say "CRASH (exit $s) in that step"; return $s; }
COMMON="--steps 20000 --rollouts collect_r2"
declare -A CMD=(
  [full]="train.py --name full $COMMON"
  [full_s1]="train.py --name full_s1 $COMMON --seed 1"
  [full_novideo]="train.py --name full_novideo $COMMON --off video"
  [full_vlm]="train.py --name full_vlm $COMMON --base vlm"
  [full_vit7]="vision7.py train --steps 3000 \&\& python train.py --name full_vit7 $COMMON --vit-init /media/skr/storage/checkpoints/pi1_unit/vit7.pt"
)
ORDER="full full_novideo full_s1 full_vit7 full_vlm"

say "=== launch cloud training"
for n in $ORDER; do
  [ -e $A/logs/cloud_launch_$n.log ] && { say "already launched: $n"; continue; }
  setsid nohup modal run --detach pi1_unit/modal_train.py --cmd "${CMD[$n]//\\/}" > $A/logs/cloud_launch_$n.log 2>&1 < /dev/null &
  say "launched $n"; sleep 20
done

fetch() {  # wait for <name>/model.pt on the cloud volume, then copy model, report and log here
  local n=$1
  until [ -e $CK/$n/model.pt ]; do
    if modal volume ls pi1-ckpt /$n 2>/dev/null | grep -q "model.pt"; then
      mkdir -p $CK/$n $A/$n; modal volume get --force pi1-ckpt /$n/model.pt $CK/$n/model.pt >/dev/null && say "fetched $n"
      for f in report.json cloud.log; do modal volume get --force pi1-ckpt /$n/$n/$f $A/$n/$f >/dev/null 2>&1 || modal volume get --force pi1-ckpt /$n/$f $A/$n/$f >/dev/null 2>&1; done
      modal volume get --force pi1-ckpt /$n/gates/G2plus.json $G/G2plus.json >/dev/null 2>&1 || true
    else sleep 120; fi
  done
}

test_arm() {  # offline gates (recorded, not blocking) + simulator test on the 280 test starts
  local n=$1; shift
  [ -e $G/R_$n.json ] || run "offline $n" $PY pi1_unit/gates.py R --run $n --ref gate_r2
  [ -e $RO/${n}_test/report.json ] || run "sim test: $n" $PY pi1_unit/rollout.py --name ${n}_test --checkpoint $CK/$n/model.pt --split test --videos 1
}

for n in $ORDER; do
  fetch $n; test_arm $n
  if [ $n = full ]; then
    [ -e $RO/full_test_noreason/report.json ] || run "sim test: no reasoning" $PY pi1_unit/rollout.py --name full_test_noreason --checkpoint $CK/full/model.pt --split test --reason 0
    [ -e $RO/full_test_q0/report.json ] || run "sim test: no advantage" $PY pi1_unit/rollout.py --name full_test_q0 --checkpoint $CK/full/model.pt --split test --q 0
  fi
done

$PY - <<'EOF'
import json, math, os
rows = [("full", "full_test"), ("second seed", "full_s1_test"), ("no reasoning", "full_test_noreason"), ("no advantage (q = 0)", "full_test_q0"),
        ("no video", "full_novideo_test"), ("7 vision goals", "full_vit7_test"), ("pretrained VLM base (SmolVLM2)", "full_vlm_test")]
for label, n in rows:
    p = f"artifacts/pi1_unit/rollouts/{n}/report.json"
    if not os.path.exists(p): print(f"{label:32s} missing"); continue
    r = json.load(open(p)); s, t = r["successes"], r["total"]; q = s / t; ci = 1.96 * math.sqrt(q * (1 - q) / t)
    print(f"{label:32s} success {s:3d}/{t} = {q:.3f} ± {ci:.3f}   progress {r['progress']:.3f}")
EOF
say "ALL DONE"
