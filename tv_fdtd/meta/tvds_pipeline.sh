#!/bin/bash
# Train and evaluate every model once half of the tvds runs exist (suffix _A) and again when all
# 960 exist (_B). Start detached:  setsid nohup bash tvds_pipeline.sh > runs/tvds/pipeline.log 2>&1 &
cd "$(dirname "$(readlink -f "$0")")"
PY=/home/yuxiao/miniconda3/envs/pytorch/bin/python
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
PIN="taskset -c 0-7,12-31"
nruns() { ls runs/tvds/ | grep -c '^r[0-9]*\.npz$'; }

stage() {
    local need=$1 sfx=$2
    shift 2
    while [ "$(nruns)" -lt "$need" ]; do sleep 600; done
    echo "[$(date '+%F %T')] stage $sfx: $(nruns) runs"
    $PIN $PY tvds_prep.py
    OMP_NUM_THREADS=1 $PIN $PY tvds_mpm.py
    $PIN $PY tvml.py baselines --tag "$sfx"
    for sp in "$@"; do
        tag="$(echo "$sp" | sed 's/ --/_/g; s/-/_/g')$sfx"
        echo "[$(date '+%F %T')] train $tag"
        $PIN $PY tvml.py train --model $sp --epochs 300 --tag "$tag" > "runs/tvds/ml_$tag.log" 2>&1
        tail -2 "runs/tvds/ml_$tag.log"
    done
    $PY tvml_table.py --filter "$sfx" > "runs/tvds/ml/table$sfx.md"
    cat "runs/tvds/ml/table$sfx.md"
}

stage 480 _A "modal2" "tcn --resid" "gru --resid" "tf --resid" "tcn" "gru" "tf"
stage 960 _B "modal2" "tcn --resid" "gru --resid" "tf --resid" "tcn" "gru" "tf" \
    "modal2 --no-geo" "tcn --resid --no-geo"
echo "[$(date '+%F %T')] pipeline done"
