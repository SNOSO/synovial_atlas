#!/bin/bash
#SBATCH --job-name=synatlas_p1_totalvi
#SBATCH --partition=aa100
#SBATCH --qos=gpu-normal
#SBATCH --time=6:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:a100-40gb:1
#SBATCH --mem=64G
#SBATCH --output=synatlas_p1_totalvi_%A_%a.out
#SBATCH --error=synatlas_p1_totalvi_%A_%a.err
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=samantha.reynoso@cuanschutz.edu
#SBATCH --export=ALL
# One fold per array task: train totalVI on the training donors, map and impute the held out donors.
set -euo pipefail
source "${REPO:-/projects/$USER/synovial_atlas}/slurm/config.sh"
activate_env
echo "TRAIN_ARGS: ${TRAIN_ARGS:-(none; defaults)}"
nvidia-smi --query-gpu=name,memory.total --format=csv
python phase1/train_fold.py --work "$WORK" --scheme "$SCHEME" --fold "$SLURM_ARRAY_TASK_ID" \
    --accelerator gpu $TRAIN_ARGS
