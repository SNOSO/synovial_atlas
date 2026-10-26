#!/bin/bash
#SBATCH --job-name=synatlas_p1_poolbg
#SBATCH --partition=acpu
#SBATCH --qos=cpu-normal
#SBATCH --time=0:30:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=3
#SBATCH --mem=8G
#SBATCH --output=results/phase1_cvae/logs/synatlas_p1_poolbg_%j.out
#SBATCH --error=results/phase1_cvae/logs/synatlas_p1_poolbg_%j.err
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=samantha.reynoso@cuanschutz.edu
#SBATCH --export=ALL
# The pool background in the data and in a finished run's trained models, against its held out donors
# (phase1/pool_background.py; no training). Settings go after the file name, e.g.
#   sbatch slurm/pool_background.sbatch --run cvae_d20_w256
# Sized from a run on the Mac (2026-10-26): 21 seconds and 4.3 GB at the peak.
set -euo pipefail
source "${REPO:-/projects/$USER/synovial_atlas}/slurm/config.sh"
activate_env
echo "arguments: $*"
python phase1/pool_background.py --work "$WORK" --scheme "$SCHEME" "$@"
