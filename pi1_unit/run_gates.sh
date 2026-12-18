#!/usr/bin/env bash
# Every gate in GATES.md in order, then the assembled test. Stops at the first failed blocking gate or crash.
# Resumable: a stage whose result file exists is skipped. Log: artifacts/pi1_unit/logs/run_gates.log
set -uo pipefail
cd "$(dirname "$0")/.."; PY=/media/skr/storage/envs/pi07-lerobot/bin/python; export MUJOCO_GL=egl
G=artifacts/pi1_unit/gates; CK=/media/skr/storage/checkpoints/pi1_unit; RO=artifacts/pi1_unit/rollouts; RD=/media/skr/storage/datasets/pi1_unit/rollouts; mkdir -p $G
say() { echo "$(date '+%F %T') $*"; }
run() { say "START $1"; shift; "$@" 2>&1 | grep --line-buffered -v -i "warn\|robosuite\|^\s*$" | tail -25; local s=${PIPESTATUS[0]}; [ $s -eq 0 ] || { say "CRASH (exit $s), stopping"; exit 1; }; }
check() {  # stop if any blocking gate in $1 failed
  $PY - "$1" <<'EOF' || { say "BLOCKING GATE FAILED in $1, stopping"; exit 1; }
import json, sys; r = json.load(open(sys.argv[1])); bad = [k for k, v in r.items() if not k.startswith("_") and v["blocking"] and not v["passed"]]
print("gates:", ", ".join(f"{k}={'pass' if v['passed'] else 'FAIL'}" for k, v in r.items() if not k.startswith("_"))); sys.exit(1 if bad else 0)
EOF
  say "PASSED $1"; }
done_() { [ -e "$1" ] && say "skip, exists: $1"; }

say "=== initial: code checks"
run "tests.py" $PY pi1_unit/tests.py
run "parity.py" $PY pi1_unit/parity.py
done_ $G/G1.json || run "G1" $PY pi1_unit/gates.py G1; check $G/G1.json
done_ $G/G2.json || run "G2" $PY pi1_unit/gates.py G2 --steps 3000; check $G/G2.json

say "=== r1: backbone + action expert"
done_ $CK/gate_r1/model.pt || run "train r1" $PY pi1_unit/train.py --name gate_r1 --steps 6000 --off video,value --eval-every 3000
done_ $G/R_gate_r1.json || run "gates r1" $PY pi1_unit/gates.py R --run gate_r1; check $G/R_gate_r1.json

say "=== r2: + video"
done_ $CK/gate_r2/model.pt || run "train r2" $PY pi1_unit/train.py --name gate_r2 --steps 6000 --off value --eval-every 3000
done_ $G/R_gate_r2.json || run "gates r2" $PY pi1_unit/gates.py R --run gate_r2 --ref gate_r1; check $G/R_gate_r2.json

say "=== record attempts with r2"
for s in collect valuecheck; do
  done_ $RD/${s}_r2/meta.npz || run "record $s" $PY pi1_unit/rollout.py --name ${s}_r2 --checkpoint $CK/gate_r2/model.pt --split $s --record --q -1 --envs 20
  done_ $RD/${s}_r2/main_latent.npy || run "targets $s" $PY pi1_unit/add_targets.py ${s}_r2
done

say "=== r3: + value"
done_ $CK/gate_r3/model.pt || run "train r3" $PY pi1_unit/train.py --name gate_r3 --steps 6000 --rollouts collect_r2 --value-warmup 2000 --eval-every 3000
done_ $G/G7_gate_r3.json || run "G7" $PY pi1_unit/gates.py G7 --run gate_r3 --rollouts valuecheck_r2; check $G/G7_gate_r3.json

say "=== ASSEMBLED: full model"
done_ $CK/full/model.pt || run "train full" $PY pi1_unit/train.py --name full --steps 20000 --rollouts collect_r2
done_ $G/R_full_deploy.json || run "offline full" $PY pi1_unit/gates.py R --run full --ref gate_r2 --q 90 --speed fast --tag _deploy; check $G/R_full_deploy.json   # deployment prompt; see GATES.md 2026-12-18
done_ $RO/full_dev/report.json || run "sim dev" $PY pi1_unit/rollout.py --name full_dev --checkpoint $CK/full/model.pt --split dev --videos 2
done_ $RO/full_test/report.json || run "sim test: full" $PY pi1_unit/rollout.py --name full_test --checkpoint $CK/full/model.pt --split test --videos 1
done_ $RO/full_test_noreason/report.json || run "sim test: no reasoning" $PY pi1_unit/rollout.py --name full_test_noreason --checkpoint $CK/full/model.pt --split test --reason 0
done_ $RO/full_test_q0/report.json || run "sim test: no advantage" $PY pi1_unit/rollout.py --name full_test_q0 --checkpoint $CK/full/model.pt --split test --q 0
done_ $CK/full_novideo/model.pt || run "train no video" $PY pi1_unit/train.py --name full_novideo --steps 20000 --rollouts collect_r2 --off video
done_ $RO/full_test_novideo/report.json || run "sim test: no video" $PY pi1_unit/rollout.py --name full_test_novideo --checkpoint $CK/full_novideo/model.pt --split test

$PY - <<'EOF'
import json
for n in ("full_test", "full_test_noreason", "full_test_q0", "full_test_novideo"):
    r = json.load(open(f"artifacts/pi1_unit/rollouts/{n}/report.json")); print(f"{n:22s} success {r['successes']}/{r['total']} = {r['successes'] / r['total']:.3f}  progress {r['progress']:.3f}")
EOF
say "ALL DONE"
