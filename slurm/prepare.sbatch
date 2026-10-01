#!/bin/bash
#SBATCH --job-name=synatlas_p1_prepare
#SBATCH --partition=acpu
#SBATCH --qos=cpu-normal
#SBATCH --time=2:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=4
#SBATCH --mem=64G
#SBATCH --output=synatlas_p1_prepare_%j.out
#SBATCH --error=synatlas_p1_prepare_%j.err
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=samantha.reynoso@cuanschutz.edu
# Restrict the reference to the Xenium panel and write the donor splits.
set -euo pipefail
source "${REPO:-/projects/$USER/synovial_atlas}/slurm/config.sh"
activate_env
python phase1/prepare.py --ref "$REF" --panel "$PANEL" --out "$WORK" $PREPARE_ARGS
