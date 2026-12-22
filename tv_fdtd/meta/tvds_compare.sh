#!/bin/bash
# After each stage of tvds_pipeline.sh: calibrated TCMT on the test geometries that have static
# runs, and every trained model of that stage evaluated on the same runs.
# Start detached:  setsid nohup bash tvds_compare.sh > runs/tvds/compare.log 2>&1 &
cd "$(dirname "$(readlink -f "$0")")"
PY=/home/yuxiao/miniconda3/envs/pytorch/bin/python
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
PIN="taskset -c 0-7,12-31"
for sfx in _A _B; do
    while [ ! -f "runs/tvds/ml/table$sfx.md" ]; do sleep 600; done
    echo "[$(date '+%F %T')] compare $sfx"
    $PIN $PY tvds_tcmt.py modes > "runs/tvds/tcmt_modes$sfx.log" 2>&1
    $PIN $PY tvds_tcmt.py eval
    cp runs/tvds/ml/tcmt.json "runs/tvds/ml/tcmt$sfx.json"
    for f in runs/tvds/ml/*"$sfx".json; do
        tag=$(basename "$f" .json)
        case "$tag" in baselines*|*_sub|tcmt*) continue ;; esac
        $PIN $PY tvml.py train --load "$tag" 2>&1 | grep -v Warning | tail -1
    done
    $PY tvml_table.py --sub --filter "$sfx" > "runs/tvds/ml/table_sub$sfx.md"
    cat "runs/tvds/ml/table_sub$sfx.md"
done
