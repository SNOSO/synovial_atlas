#!/bin/bash
#SBATCH --job-name=p1_evaluate
#SBATCH --partition=amilan
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=8
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x_%j.out
# Score every fold against the baselines; writes $WORK/$SCHEME/eval/summary.md and figures.
set -euo pipefail
source slurm/config.sh
activate_env
python phase1/evaluate.py --work "$WORK" --scheme "$SCHEME" $EVAL_ARGS
