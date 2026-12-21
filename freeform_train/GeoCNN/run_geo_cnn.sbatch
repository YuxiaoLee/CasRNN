#!/bin/bash -l
# Geometry model on Explorer's gpu-short partition. From the repo root:
#     sbatch freeform_train/GeoCNN/run_geo_cnn.sbatch
# 1. three cross-fitted CNNs from the 64x64 images to S(f), on the de-embedded file DEEMBED (train.py);
# 2. FD-PINN + geometry and the Gaussian fusion at every window of utils/window_sweep.py on that file,
#    next to truncation, ridge and the FD-PINN (sweep.py);
# 3. the same on the report benchmark, freeform_data.mat, y[0:400] -> y[400:1200].
# Folds and windows already saved are skipped: if the job reaches its time limit, submit it again.
#SBATCH --job-name=geo_cnn
#SBATCH --partition=gpu-short
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=freeform_train/GeoCNN/slurm_%j.out

set -eo pipefail
DEEMBED=${DEEMBED:-freeform_data_deembed20fs}
PRED=freeform_train/GeoCNN/predictions/${DEEMBED}_geo_cnn.npz
module load anaconda3/2024.06
source ~/envs/casrnn/bin/activate
cd "$SLURM_SUBMIT_DIR"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
python -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"

python freeform_train/GeoCNN/train.py --mat dataset/$DEEMBED.mat
python freeform_train/GeoCNN/sweep.py --mat dataset/$DEEMBED.mat --pred $PRED
python freeform_train/GeoCNN/sweep.py --mat dataset/freeform_data.mat --prefixes 400 --pred $PRED
