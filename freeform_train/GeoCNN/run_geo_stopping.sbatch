#!/bin/bash -l
# Per-structure stopping rule from the Gaussian fusion's uncertainty (stopping.py), on a CPU node. It reads the
# seed-42 CNN predictions and the sweep's choices that run_geo_cnn.sbatch saved, so run it after that job.
# From the repo root:
#     sbatch freeform_train/GeoCNN/run_geo_stopping.sbatch
#SBATCH --job-name=geo_stopping
#SBATCH --partition=short
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=01:00:00
#SBATCH --output=freeform_train/GeoCNN/slurm_stop_%j.out

set -eo pipefail
DEEMBED=${DEEMBED:-freeform_data_deembed20fs}
module load anaconda3/2024.06
source ~/envs/casrnn/bin/activate
cd "$SLURM_SUBMIT_DIR"
python freeform_train/GeoCNN/stopping.py --mat dataset/$DEEMBED.mat --pred freeform_train/GeoCNN/predictions/${DEEMBED}_geo_cnn_s42.npz --train_seed 42
