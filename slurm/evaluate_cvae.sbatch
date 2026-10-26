#!/bin/bash
#SBATCH --job-name=synatlas_p1_cvae_eval
#SBATCH --partition=acpu
#SBATCH --qos=cpu-normal
#SBATCH --time=1:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=3
#SBATCH --mem=8G
#SBATCH --output=results/phase1_cvae/logs/synatlas_p1_cvae_eval_%j.out
#SBATCH --error=results/phase1_cvae/logs/synatlas_p1_cvae_eval_%j.err
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=samantha.reynoso@cuanschutz.edu
#SBATCH --export=ALL
# Stage A summaries (phase1/evaluate_cvae.py): calibration, the prior gap, the choice of settings, seeds, the
# stress test and L_own. Settings go after the file name, e.g.
#   sbatch slurm/evaluate_cvae.sbatch --out results/phase1_cvae/grid --runs cvae_d10_w256 cvae_d10_w512
# Sized from Alpine's measurement (2026-10-26, seff): 6 minutes and 2.3 GB at the peak for six settings.
set -euo pipefail
source "${REPO:-/projects/$USER/synovial_atlas}/slurm/config.sh"
activate_env
echo "arguments: $*"
python phase1/evaluate_cvae.py --work "$WORK" "$@"
