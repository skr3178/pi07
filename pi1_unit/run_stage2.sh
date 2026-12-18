#!/usr/bin/env bash
# After run_gates.sh: the 7-goal vision encoder (gate G2+), then the full model started from it, tested on the same 280 starts.
set -uo pipefail
cd "$(dirname "$0")/.."; PY=/media/skr/storage/envs/pi07-lerobot/bin/python; export MUJOCO_GL=egl PYTHONPATH=/media/skr/storage/envs/pi1_parity_deps
G=artifacts/pi1_unit/gates; CK=/media/skr/storage/checkpoints/pi1_unit; RO=artifacts/pi1_unit/rollouts
source <(sed -n '/^say()/,/^done_()/p' pi1_unit/run_gates.sh)
say "=== stage 2: seven vision goals"
run "vision7 prep" bash -c "cd pi1_unit && $PY vision7.py prep"
done_ $G/G2plus.json || run "vision7 train + G2+" bash -c "cd pi1_unit && $PY vision7.py train --steps 3000"; check $G/G2plus.json
done_ $CK/full_vit7/model.pt || run "train full_vit7" $PY pi1_unit/train.py --name full_vit7 --steps 20000 --rollouts collect_r2 --vit-init $CK/vit7.pt
done_ $G/R_full_vit7_deploy.json || run "offline full_vit7" $PY pi1_unit/gates.py R --run full_vit7 --ref gate_r2 --q 90 --speed fast --tag _deploy; check $G/R_full_vit7_deploy.json
done_ $RO/full_vit7_test/report.json || run "sim test: full_vit7" $PY pi1_unit/rollout.py --name full_vit7_test --checkpoint $CK/full_vit7/model.pt --split test
say "STAGE 2 DONE"
