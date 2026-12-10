#!/bin/bash -l
# Frequency-domain PINN on Explorer's gpu-short partition. From the repo root:
#     sbatch freeform_train/FD_PINN/run_fd_pinn.sbatch
#     sbatch --export=ALL,DEEMBED=freeform_data_deembed27fs freeform_train/FD_PINN/run_fd_pinn.sbatch
# Checks the operator on both files, then trains the pole model and the no-pole ablation:
#   1. on the report benchmark, freeform_data.mat, y[0:400] -> y[400:1200];
#   2. at every window of utils/window_sweep.py (5 to 40 fs) on the de-embedded file DEEMBED,
#      scored as window_sweep.py scores ridge and truncation.
# A run already saved is skipped: if the job reaches its time limit, submit it again to carry on.
#SBATCH --job-name=fd_pinn
#SBATCH --partition=gpu-short
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=freeform_train/FD_PINN/slurm_%j.out

set -eo pipefail
DEEMBED=${DEEMBED:-freeform_data_deembed20fs}
module load anaconda3/2024.06
source ~/envs/casrnn/bin/activate
cd "$SLURM_SUBMIT_DIR"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
python -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"

python freeform_train/FD_PINN/check_operator.py --mat dataset/freeform_data.mat
python freeform_train/FD_PINN/check_operator.py --mat dataset/$DEEMBED.mat
python freeform_train/FD_PINN/sweep.py --mat dataset/freeform_data.mat --prefixes 400
python freeform_train/FD_PINN/sweep.py --mat dataset/$DEEMBED.mat
