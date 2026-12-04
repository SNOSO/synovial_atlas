#!/bin/bash
#SBATCH --job-name=synatlas_p1_reliability_left_out
#SBATCH --partition=acpu
#SBATCH --qos=cpu-normal
#SBATCH --time=2:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=4
#SBATCH --mem=64G
#SBATCH --output=results/phase1_cvae/logs/synatlas_p1_reliability_left_out_%j.out
#SBATCH --error=results/phase1_cvae/logs/synatlas_p1_reliability_left_out_%j.err
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=samantha.reynoso@cuanschutz.edu
#SBATCH --export=ALL
# The split half reliability of the measured protein for the 12 antibodies left out of the model, as information for a
# possible next model version (phase1/protein_reliability_left_out.py; the rule of results/phase1_cvae/README.md,
# 2026-12-02, by the plan of 2026-12-03). CPU only, no model: from $WORK/ref_panel.h5ad, $WORK/splits_$SCHEME.csv and
# AMP's h5ad ($REF), all 58 antibodies in one pass, whose rows for the 46 must equal job 36734622's reliability.csv,
# which protein_reliability.sbatch wrote into this checkout (its SHA256 goes into summary.json). Writes
# results/phase1_cvae/protein_reliability_left_out/. Settings go after the script name, e.g.
#   sbatch slurm/protein_reliability_left_out.sbatch
set -euo pipefail
source "${REPO:-/projects/$USER/synovial_atlas}/slurm/config.sh"
activate_env
if [ $# -eq 0 ]; then echo "arguments: (none; defaults)"; else echo "arguments: $*"; fi
python phase1/protein_reliability_left_out.py --work "$WORK" --amp "$REF" --scheme "$SCHEME" \
    --check-reliability results/phase1_cvae/protein_reliability/reliability.csv "$@"
