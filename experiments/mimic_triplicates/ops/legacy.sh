#!/bin/bash
# Single in-flight handoff only, independent of the laptop or the Val queue.
set -euo pipefail
umask 077
job="$(cd "$(dirname "$0")/.." && pwd)"
base="$(cd "$job/../.." && pwd)"
py="$base/releases/rgcn-as212-val-progress-31eef904/venv/bin/python"
qa="$base/releases/n18-final-4p7-exp02/qa"
work="$base/runs/n18_mimicraw_4p7_rgcn/exp02"
cd "$job/offline"
exec 9>"$job/legacy.lock"
flock -n 9
exec >>"$job/logs/n18-4p7.r2.test.log" 2>&1
trap 'code=$?; echo "$code" >"$job/logs/n18-4p7.r2.test.exit"; date -Is' EXIT
date -Is
while [ ! -s "$qa/exit.code" ]; do
    test -e "/proc/$(cat "$work/val.pid")" || { sleep 6; test -s "$qa/exit.code"; }
    sleep 12
done
test "$(cat "$qa/exit.code")" = 0
test -s "$qa/ended_at"
test ! -e "$work/test" && test ! -e "$work/val/host/test_reservation.json"
env -i HOME="$HOME" USER="$USER" LANG=C.UTF-8 TZ=Asia/Shanghai PATH="$(dirname "$py"):/usr/local/bin:/usr/bin:/bin" \
    PYTHONPATH="$PWD" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 TMPDIR="$job/tmp" \
    DCA_SKIP_LOCAL_MODEL_CONFIG=1 DCA_LEGACY_ONLY=1 CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 \
    OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
    "$py" -Bu "$job/ops/replay.py" n18-4p7.r2

