#!/bin/bash -l
# What the geometry model and the FD-PINN lose when an operator built from the data replaces the exact one
# (model/operators.py), on Explorer's gpu-short: a job array, one task per estimated operator, training
# seed 42. Run it after run_geo_cnn.sbatch, whose seed-42 results are the exact operator's. From the repo root:
#     sbatch freeform_train/GeoCNN/run_geo_operator.sbatch
# Each task trains the three cross-fitted CNNs with its operator, then runs FD-PINN + geometry, the Gaussian
# fusion and the FD-PINN without geometry at 5, 10, 20 and 40 fs, and at the report benchmark.
# Then, on the login node: python freeform_train/GeoCNN/compare_operators.py
# Folds and runs saved with the same arguments are reused: if a task reaches its time limit, submit it again.
#SBATCH --job-name=geo_operator
#SBATCH --partition=gpu-short
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --array=0-1
#SBATCH --output=freeform_train/GeoCNN/slurm_op_%A_%a.out

set -eo pipefail
OPS=(excitation dft)
OP=${OPS[$SLURM_ARRAY_TASK_ID]}
S=42
DEEMBED=${DEEMBED:-freeform_data_deembed20fs}
BARS=50,100,200,400
PRED=freeform_train/GeoCNN/predictions/${DEEMBED}_geo_cnn_${OP}_s${S}.npz
module load anaconda3/2024.06
source ~/envs/casrnn/bin/activate
cd "$SLURM_SUBMIT_DIR"
echo "operator $OP, training seed $S"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

python freeform_train/GeoCNN/train.py --mat dataset/$DEEMBED.mat --train_seed $S --operator $OP
python freeform_train/GeoCNN/sweep.py --mat dataset/$DEEMBED.mat --pred $PRED --train_seed $S --operator $OP --prefixes $BARS --nogeo_prefixes $BARS
python freeform_train/GeoCNN/sweep.py --mat dataset/freeform_data.mat --pred $PRED --train_seed $S --operator $OP --prefixes 400 --nogeo_prefixes 400
