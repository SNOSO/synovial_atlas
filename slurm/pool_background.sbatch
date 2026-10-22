#!/bin/bash
#SBATCH --job-name=synatlas_p1_poolbg
#SBATCH --partition=acpu
#SBATCH --qos=cpu-normal
#SBATCH --time=1:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=4
#SBATCH --mem=48G
#SBATCH --output=results/phase1_cvae/logs/synatlas_p1_poolbg_%j.out
#SBATCH --error=results/phase1_cvae/logs/synatlas_p1_poolbg_%j.err
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=samantha.reynoso@cuanschutz.edu
#SBATCH --export=ALL
# The pool background in the data and in a finished run's trained models, against its held out donors
# (phase1/pool_background.py; no training). Settings go after the file name, e.g.
#   sbatch slurm/pool_background.sbatch --run cvae_d20_w256
set -euo pipefail
source "${REPO:-/projects/$USER/synovial_atlas}/slurm/config.sh"
activate_env
echo "arguments: $*"
python phase1/pool_background.py --work "$WORK" --scheme "$SCHEME" "$@"
