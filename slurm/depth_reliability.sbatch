#!/bin/bash
#SBATCH --job-name=synatlas_p1_depthrel
#SBATCH --partition=acpu
#SBATCH --qos=cpu-normal
#SBATCH --time=2:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=3
#SBATCH --mem=8G
#SBATCH --output=results/phase1_cvae/logs/synatlas_p1_depthrel_%j.out
#SBATCH --error=results/phase1_cvae/logs/synatlas_p1_depthrel_%j.err
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=samantha.reynoso@cuanschutz.edu
#SBATCH --export=ALL
# Step 0 before a calibration fix: the reliability of each cell's depth factor from its own antibodies split in two,
# per fold from its training cells (phase1/depth_reliability.py; data only, no model). Settings go after the file name.
# Sized from the Mac (2026-10-29): about 14 minutes per fold on one core, the folds one after another here.
set -euo pipefail
source "${REPO:-/projects/$USER/synovial_atlas}/slurm/config.sh"
activate_env
echo "arguments: $*"
python phase1/depth_reliability.py --ref "$REF" --work "$WORK" --scheme "$SCHEME" "$@"
