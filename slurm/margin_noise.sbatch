#!/bin/bash
#SBATCH --job-name=synatlas_p1_margin
#SBATCH --partition=acpu
#SBATCH --qos=cpu-normal
#SBATCH --time=6:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --output=results/phase1_cvae/logs/synatlas_p1_margin_%j.out
#SBATCH --error=results/phase1_cvae/logs/synatlas_p1_margin_%j.err
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=samantha.reynoso@cuanschutz.edu
#SBATCH --export=ALL
# Stage A margin: the pooled pass test's noise on phase 1's own predictions (totalVI against knn_mean and
# against state_mean_pred), before any run of the model; prints the margin the agreed rule picks.
set -euo pipefail
source "${REPO:-/projects/$USER/synovial_atlas}/slurm/config.sh"
activate_env
python phase1/margin_noise.py --work "$WORK"
