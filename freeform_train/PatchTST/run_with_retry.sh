#!/usr/bin/env bash
# Retry trian.py until it succeeds. Passes all args through.
set -u
cd "$(dirname "$0")"

MAX_TRIES=${MAX_TRIES:-50}
PY=${PY:-/home/yuxiao/miniconda3/envs/pytorch/bin/python}
# Pin away from the unstable P-cores (logical 8-11) on this i9-14900K; running
# on them core-dumps at random points inside CUDA/Adam/torch internals.
CPU_LIST=${CPU_LIST:-0-7,12-31}

if command -v taskset >/dev/null 2>&1; then
    RUN=(taskset -c "$CPU_LIST" "$PY")
    echo "[retry] pinned to CPUs $CPU_LIST"
else
    RUN=("$PY")
    echo "[retry][WARN] taskset not found; running unpinned (expect random crashes)"
fi

for i in $(seq 1 "$MAX_TRIES"); do
    echo "============================================================"
    echo "[retry] attempt $i/$MAX_TRIES  $(date '+%F %T')"
    echo "============================================================"
    "${RUN[@]}" trian.py "$@"
    rc=$?
    if [ "$rc" -eq 0 ]; then
        echo "[retry] success on attempt $i"
        exit 0
    fi
    echo "[retry] attempt $i failed with exit code $rc, retrying..."
    sleep 2
done

echo "[retry] gave up after $MAX_TRIES attempts"
exit 1
