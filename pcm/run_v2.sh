#!/usr/bin/env bash
# Experiments on dataset v2 (train_v2.py). At most four trainings share the GPU (six ran out of memory).
#   ./run_v2.sh design    surrogate: anchored vs free map head, then held-out width, kinetics, BOX,
#                         drive family and initial-state splits (anchored head)
#   ./run_v2.sh early     early decision: plan only, current, 1550 nm reflectance, both
#   ./run_v2.sh observe   observability and inversion with five sensor sets
# Results go to results/runs_v2.jsonl, one log per run to results/logs_v2/.
set -euo pipefail
cd "$(dirname "$0")"
PY=${PY:-$HOME/miniconda3/envs/pytorch/bin/python}
PAR=${PAR:-4}
export OMP_NUM_THREADS=4
RUN="taskset -c 0-7,12-31 $PY -u train_v2.py --steps 20000 --tag v2a"
todo=()
case "${1:-design}" in
  design)
    todo+=("--task design --head anchored --save" "--task design --head free --save")
    for k in width kinetics box family init; do todo+=("--task design --head anchored --ood $k"); done ;;
  early)
    for o in "" I R1550 I,R1550; do todo+=("--task early --obs=$o --save"); done ;;
  observe)
    for o in I R1550 I,R1550 I,Rband I,R1550,Rband; do todo+=("--task observe --obs=$o --save"); done ;;
  *) echo "unknown stage $1"; exit 1 ;;
esac
mkdir -p results/logs_v2
for j in "${todo[@]}"; do
  while (( $(jobs -rp | wc -l) >= PAR )); do wait -n || true; done
  name=$(echo "$j" | sed 's/--save//; s/--//g; s/[^A-Za-z0-9,]/_/g; s/__*/_/g; s/_$//')
  echo "start $name"
  $RUN $j > "results/logs_v2/v2a_$name.log" 2>&1 &
done
wait
