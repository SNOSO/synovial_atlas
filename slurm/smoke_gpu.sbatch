#!/bin/bash
#SBATCH --job-name=p1_smoke
#SBATCH --partition=atesting_a100
#SBATCH --qos=testing
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=4
#SBATCH --mem=32G
#SBATCH --time=00:45:00
#SBATCH --output=logs/%x_%j.out
# Quick check that the environment sees the GPU and the whole pipeline runs:
# 8% of cells, 2,000 stand in genes, 3 epochs, all folds, then evaluation.
set -euo pipefail
source slurm/config.sh
activate_env
SMOKE="$WORK/smoke"
python phase1/prepare.py --ref "$REF" --standin-top 2000 --subsample 0.08 --out "$SMOKE"
for k in 0 1 2 3 4; do
    python phase1/train_fold.py --work "$SMOKE" --scheme donor_k5 --fold $k --max-epochs 3 \
        --query-epochs 3 --n-samples 5 --accelerator gpu
done
python phase1/evaluate.py --work "$SMOKE" --scheme donor_k5 --n-boot 20
