#!/bin/bash
#SBATCH --job-name=p1_totalvi
#SBATCH --partition=aa100
#SBATCH --qos=normal
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=8
#SBATCH --mem=80G
#SBATCH --time=16:00:00
#SBATCH --output=logs/%x_%A_%a.out
# One fold per array task: train totalVI on the training donors, map and impute the held out donors.
set -euo pipefail
source slurm/config.sh
activate_env
nvidia-smi --query-gpu=name,memory.total --format=csv
python phase1/train_fold.py --work "$WORK" --scheme "$SCHEME" --fold "$SLURM_ARRAY_TASK_ID" \
    --accelerator gpu $TRAIN_ARGS
