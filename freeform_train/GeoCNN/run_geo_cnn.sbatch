#!/bin/bash -l
# Geometry model on Explorer's gpu-short partition: a job array, one task per training seed. From the repo root:
#     sbatch freeform_train/GeoCNN/run_geo_cnn.sbatch
# Each task, with its own training seed (the split stays the baselines' in all of them):
# 1. three cross-fitted CNNs from the 64x64 images to S(f), on the de-embedded file DEEMBED (train.py);
# 2. FD-PINN + geometry and the Gaussian fusion on that file (sweep.py): seed 42 at every window of
#    utils/window_sweep.py, the other seeds at the error-bar windows, where the FD-PINN without geometry is
#    trained too, with the same seed;
# 3. the same at the report benchmark, freeform_data.mat, y[0:400] -> y[400:1200].
# Then, on the login node: python freeform_train/GeoCNN/seeds.py
# Folds and runs saved with the same arguments are reused: if a task reaches its time limit, submit it again.
#SBATCH --job-name=geo_cnn
#SBATCH --partition=gpu-short
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --array=0-2
#SBATCH --output=freeform_train/GeoCNN/slurm_%A_%a.out

set -eo pipefail
SEEDS=(42 43 44)
S=${SEEDS[$SLURM_ARRAY_TASK_ID]}
DEEMBED=${DEEMBED:-freeform_data_deembed20fs}
BARS=50,100,200,400
PRED=freeform_train/GeoCNN/predictions/${DEEMBED}_geo_cnn_s${S}.npz
if [ "$S" = 42 ]; then WINDOWS=$(seq -s, 50 25 400); else WINDOWS=$BARS; fi
module load anaconda3/2024.06
source ~/envs/casrnn/bin/activate
cd "$SLURM_SUBMIT_DIR"
echo "training seed $S, windows $WINDOWS"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
python -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"

python freeform_train/GeoCNN/train.py --mat dataset/$DEEMBED.mat --train_seed $S
python freeform_train/GeoCNN/sweep.py --mat dataset/$DEEMBED.mat --pred $PRED --train_seed $S --prefixes $WINDOWS --nogeo_prefixes $BARS
python freeform_train/GeoCNN/sweep.py --mat dataset/freeform_data.mat --pred $PRED --train_seed $S --prefixes 400 --nogeo_prefixes 400
