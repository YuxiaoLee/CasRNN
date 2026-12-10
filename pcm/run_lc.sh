#!/usr/bin/env bash
# Experiments on the PCM-switching dataset. Three trainings share the GPU at a time.
#   ./run_lc.sh lc        learning curve (emulator task): GRU and GRU+ridge-residual vs training size
#   ./run_lc.sh compare   all models on the full training set, emulator and forecast tasks
#   ./run_lc.sh pst       channel-independent PatchTST (repo design; with the drive as exogenous
#                         input) and fp32 controls for tf (compare trained tf/tcn under bf16 autocast)
#   ./run_lc.sh scale     Transformer-family data scaling: tf, pstx, pstca at 16k and 32k events,
#                         36k steps (40k data, v1 test set), against the GRU runs lc2_16k36 / lc2_40k
#   ./run_lc.sh ood       out-of-distribution splits (width, pulses, mixed) for gru and tf, 40k data
# Sizes count events, i.e. whole chains of 4. The test set is fixed (chain % 10 == 9).
# No early stopping: patience 1000, the one-cycle schedule runs to the end, and the best-val
# checkpoint is kept. Early stopping mid-schedule, while the LR was still high, cost 2.6x
# in heater-T error at 16k events.
set -euo pipefail
cd "$(dirname "$0")"
PY=${PY:-$HOME/miniconda3/envs/pytorch/bin/python}
PAR=${PAR:-3}
export OMP_NUM_THREADS=4
RUN="taskset -c 0-7,12-31 $PY -u train_pcm.py --patience 1000"
D40=data/v1b/pcm_switch_v1_40k.npz
jobs=()

if [ "${1:-lc}" = "lc" ]; then
  $RUN --task emu --tag lc2 --model persist
  $RUN --task emu --tag lc2 --model ridge
  for n in 16000 8000 4000 2000 1000 500; do
    steps=16000; [ "$n" -ge 8000 ] && steps=24000
    seeds="0"; [ "$n" -le 2000 ] && seeds="0 1"
    for seed in $seeds; do
      for res in "" "--residual"; do
        jobs+=("--task emu --tag lc2 --model gru $res --n_train $n --seed $seed --steps $steps")
      done
    done
  done
elif [ "$1" = "scale" ]; then
  for n in 16000 32000; do
    jobs+=("--task emu --tag scale1 --model tf --n_train $n --steps 36000 --data $D40 --eval_chain_max 5000")
    jobs+=("--task emu --tag scale1 --model pstx --lr 1e-3 --n_train $n --steps 36000 --data $D40 --eval_chain_max 5000")
    jobs+=("--task emu --tag scale1 --model pstca --lr 1e-3 --n_train $n --steps 36000 --data $D40 --eval_chain_max 5000")
  done
elif [ "$1" = "ood" ]; then
  for kind in width pulses mixed; do
    jobs+=("--task emu --tag ood1 --model gru --ood $kind --steps 24000 --data $D40 --save --save_tag ood_$kind")
    jobs+=("--task emu --tag ood1 --model tf --ood $kind --steps 24000 --data $D40 --save --save_tag ood_$kind")
  done
elif [ "$1" = "pst" ]; then
  jobs+=("--task fc --tag pst1 --model pst --lr 5e-4 --steps 24000 --save --save_tag pst1")
  for task in emu fc; do
    jobs+=("--task $task --tag pst1 --model pstx --lr 1e-3 --steps 24000 --save --save_tag pst1")
    jobs+=("--task $task --tag pst1 --model tf --fp32 --steps 24000 --save --save_tag pst1")
  done
else
  for task in emu fc; do
    $RUN --task $task --tag cmp2 --model persist
    $RUN --task $task --tag cmp2 --model ridge
    for m in gru tcn tf; do
      jobs+=("--task $task --tag cmp2 --model $m --steps 24000 --save")
    done
  done
  jobs+=("--task fc --tag cmp2 --model gru --residual --steps 24000 --save")
fi
printf '%s\n' "${jobs[@]}" | xargs -P "$PAR" -I{} sh -c "$RUN {}"
