#!/bin/bash
#SBATCH --job-name=synatlas_p1_reliability
#SBATCH --partition=acpu
#SBATCH --qos=cpu-normal
#SBATCH --time=2:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=4
#SBATCH --mem=64G
#SBATCH --output=results/phase1_cvae/logs/synatlas_p1_reliability_%j.out
#SBATCH --error=results/phase1_cvae/logs/synatlas_p1_reliability_%j.err
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=samantha.reynoso@cuanschutz.edu
#SBATCH --export=ALL
# The split half reliability of the measured protein for every cell type and protein pair, and own gene RNA from AMP's
# full transcriptome for the five model proteins whose genes the Xenium panel lacks (phase1/protein_reliability.py; the
# rule of results/phase1_cvae/README.md, 2026-12-02). CPU only, no model: from $WORK/ref_panel.h5ad,
# $WORK/splits_$SCHEME.csv and AMP's h5ad ($REF), checked first against the stage A comparison's
# spearman_by_type.csv, which evaluate.sbatch wrote into this checkout (its SHA256 goes into summary.json). Writes
# results/phase1_cvae/protein_reliability/. Settings go after the script name, e.g.
#   sbatch slurm/protein_reliability.sbatch
set -euo pipefail
source "${REPO:-/projects/$USER/synovial_atlas}/slurm/config.sh"
activate_env
if [ $# -eq 0 ]; then echo "arguments: (none; defaults)"; else echo "arguments: $*"; fi
python phase1/protein_reliability.py --work "$WORK" --amp "$REF" --scheme "$SCHEME" \
    --check-table results/phase1_cvae/compare_cvae_fixbg_combc_d24_w256_own0.1/spearman_by_type.csv "$@"
