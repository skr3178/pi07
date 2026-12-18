#!/usr/bin/env bash
# Run a GPU side job only while no training run holds the GPU; kill it the moment train.py starts. Exit 3 if killed.
"$@" & pid=$!
while kill -0 $pid 2>/dev/null; do
  if pgrep -f "pi1_unit/train.py" >/dev/null; then pkill -P $pid 2>/dev/null; kill $pid 2>/dev/null; sleep 2; kill -9 $pid 2>/dev/null; echo "guarded: killed, a training run started"; exit 3; fi
  sleep 2
done
wait $pid
