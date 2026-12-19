#!/usr/bin/env bash
# Test every arm that trained (its EXIT file says 0): offline gates with the deployment prompt (recorded, not blocking)
# and the 280-episode simulator test, then the results table against full_vit7. Resumable: finished tests are skipped.
set -uo pipefail
cd "$(dirname "$0")/.."; PY=/media/skr/storage/envs/pi07-lerobot/bin/python; export MUJOCO_GL=egl
G=artifacts/pi1_unit/gates; CK=/media/skr/storage/checkpoints/pi1_unit; RO=artifacts/pi1_unit/rollouts
say() { echo "$(date '+%F %T') $*"; }
run() { say "START $1"; shift; "$@" 2>&1 | grep --line-buffered -v -i "warn\|robosuite\|^\s*$" | tail -25; local s=${PIPESTATUS[0]}; [ $s -eq 0 ] || say "CRASH (exit $s) in that step"; return $s; }
ARMS="full_vit7_novideo full_vit7_s1 full_vit2x full_vlm"
for n in $ARMS; do
  [ "$(cat $CK/$n/EXIT 2>/dev/null)" = 0 ] || { say "skip $n: not trained"; continue; }
  [ -e $G/R_${n}_deploy.json ] || run "offline $n" $PY pi1_unit/gates.py R --run $n --ref gate_r2 --q 90 --speed fast --tag _deploy
  [ -e $RO/${n}_test/report.json ] || run "sim test: $n" $PY pi1_unit/rollout.py --name ${n}_test --checkpoint $CK/$n/model.pt --split test
done
ok=""; for n in $ARMS; do [ -e $RO/${n}_test/report.json ] && ok="$ok ${n}_test"; done
[ -n "$ok" ] && $PY pi1_unit/results.py full_vit7_test $ok
say "all tested"
