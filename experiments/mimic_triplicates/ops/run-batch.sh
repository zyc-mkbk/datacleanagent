#!/bin/bash
# One finite research batch. An existing run is never reproduced on resume.
set -euo pipefail
umask 077
job="$(cd "$(dirname "$0")/.." && pwd)"
base="$(cd "$job/../.." && pwd)"
py="$base/releases/rgcn-as212-val-progress-31eef904/venv/bin/python"
cd "$job/app"
test -f "$job/manager.sha256"
exec >>"$job/logs/driver.log" 2>&1
trap 'code=$?; echo "$code" >"$job/logs/driver.$$.exit"; date -Is' EXIT
env -i HOME="$HOME" USER="$USER" LANG=C.UTF-8 TZ=Asia/Shanghai PATH="$(dirname "$py"):/usr/local/bin:/usr/bin:/bin" \
    PYTHONPATH="$PWD" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 TMPDIR="$job/tmp" \
    DCA_MODEL_CONFIG="$base/app/model_config.local.yaml" DCA_PLAN_GUARD=1 CUDA_VISIBLE_DEVICES="" \
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
    "$py" -Bu "$job/ops/runner.py"

