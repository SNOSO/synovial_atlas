#!/bin/bash
#SBATCH --job-name=synatlas_p1_smoke
#SBATCH --partition=aa100
#SBATCH --qos=gpu-testing
#SBATCH --time=0:45:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:a100_3g.20gb:1
#SBATCH --mem=32G
#SBATCH --output=synatlas_p1_smoke_%j.out
#SBATCH --error=synatlas_p1_smoke_%j.err
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=samantha.reynoso@cuanschutz.edu
# Quick check that the environment sees the GPU and the whole pipeline runs:
# 8% of cells, 2,000 stand in genes, 3 epochs, all folds, then evaluation.
set -euo pipefail
source "${REPO:-/projects/$USER/synovial_atlas}/slurm/config.sh"
activate_env
SMOKE="$WORK/smoke"
python phase1/prepare.py --ref "$REF" --standin-top 2000 --subsample 0.08 --out "$SMOKE"
for k in 0 1 2 3 4; do
    python phase1/train_fold.py --work "$SMOKE" --scheme donor_k5 --fold $k --max-epochs 3 \
        --query-epochs 3 --n-samples 5 --accelerator gpu
done
python phase1/evaluate.py --work "$SMOKE" --scheme donor_k5 --n-boot 20
