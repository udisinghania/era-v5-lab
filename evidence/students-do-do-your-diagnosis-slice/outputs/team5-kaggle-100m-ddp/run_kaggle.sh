#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTHONHASHSEED=1234
export OMP_NUM_THREADS=1
: "${TRAIN_PATH:?Set TRAIN_PATH to train.jsonl or train.jsonl.gz}"
: "${VAL_PATH:?Set VAL_PATH to the separate validation.jsonl or validation.jsonl.gz}"
PYTHON_BIN="${PYTHON_BIN:-python}"
RUN_ROOT="${RUN_ROOT:-/kaggle/working/runs}"
CONFIG_OVERRIDE="${CONFIG_OVERRIDE:-configs/kaggle_100m.yaml}"
common=("$PYTHON_BIN" -m torch.distributed.run --standalone --nproc_per_node=2 harness/train_ddp.py
        --override "$CONFIG_OVERRIDE" --device cuda --seed 1234 --data-path "$TRAIN_PATH" --validation-data-path "$VAL_PATH")
case "${1:-check}" in
  check)
    "$PYTHON_BIN" harness/check_config.py --override "$CONFIG_OVERRIDE"
    "$PYTHON_BIN" harness/inspect_pilot.py --override "$CONFIG_OVERRIDE" --data-path "$TRAIN_PATH" --validation-data-path "$VAL_PATH"
    ;;
  smoke)
    "${common[@]}" --out "$RUN_ROOT/smoke_a" --stop-after 5
    ;;
  repeat)
    "${common[@]}" --out "$RUN_ROOT/smoke_b" --stop-after 5
    diff -u "$RUN_ROOT/smoke_a/loss.txt" "$RUN_ROOT/smoke_b/loss.txt"
    diff -u "$RUN_ROOT/smoke_a/total_loss.txt" "$RUN_ROOT/smoke_b/total_loss.txt"
    echo "Both traces: EMPTY DIFF"
    ;;
  resume)
    "${common[@]}" --resume "$RUN_ROOT/smoke_a/checkpoint.pt" --out "$RUN_ROOT/pilot_200"
    ;;
  *) echo 'Usage: bash run_kaggle.sh {check|smoke|repeat|resume}' >&2; exit 2 ;;
esac
