#!/bin/bash
#SBATCH --job-name=synatlas_p1_evaluate
#SBATCH --partition=acpu
#SBATCH --qos=cpu-normal
#SBATCH --time=6:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=4
#SBATCH --mem=64G
#SBATCH --output=synatlas_p1_evaluate_%j.out
#SBATCH --error=synatlas_p1_evaluate_%j.err
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=samantha.reynoso@cuanschutz.edu
# Score every fold against the baselines; writes $WORK/$SCHEME/eval/summary.md and figures.
set -euo pipefail
source "${REPO:-/projects/$USER/synovial_atlas}/slurm/config.sh"
activate_env
python phase1/evaluate.py --work "$WORK" --scheme "$SCHEME" $EVAL_ARGS
