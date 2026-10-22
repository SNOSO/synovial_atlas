#!/bin/bash
#SBATCH --job-name=synatlas_p1_cvae_folds
#SBATCH --partition=acpu
#SBATCH --qos=cpu-normal
#SBATCH --time=2:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=4
#SBATCH --mem=64G
#SBATCH --output=results/phase1_cvae/logs/synatlas_p1_cvae_folds_%j.out
#SBATCH --error=results/phase1_cvae/logs/synatlas_p1_cvae_folds_%j.err
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=samantha.reynoso@cuanschutz.edu
#SBATCH --export=ALL
# Per fold inputs for the fixed background (phase1/prepare_cvae_folds.py): each fold's depth factors, floor types
# and fixed backgrounds, from its training cells only. Run after slurm/prepare_cvae.sbatch.
set -euo pipefail
source "${REPO:-/projects/$USER/synovial_atlas}/slurm/config.sh"
activate_env
echo "arguments: $*"
python phase1/prepare_cvae_folds.py --ref "$REF" --work "$WORK" --scheme "$SCHEME" "$@"
