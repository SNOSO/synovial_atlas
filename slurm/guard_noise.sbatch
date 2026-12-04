#!/bin/bash
#SBATCH --job-name=synatlas_p1_guard_noise
#SBATCH --partition=acpu
#SBATCH --qos=cpu-normal
#SBATCH --time=3:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --output=results/phase1_cvae/logs/synatlas_p1_guard_noise_%j.out
#SBATCH --error=results/phase1_cvae/logs/synatlas_p1_guard_noise_%j.err
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=samantha.reynoso@cuanschutz.edu
#SBATCH --export=ALL
# The robustness check's guard against chance (phase1/guard_noise.py), then against either version of totalVI from
# the same resamplings (phase1/guard_noise_either.py), on Alpine for goal 5's record (the user's decision of 2026-12-03,
# addition c). CPU only, nothing trained or predicted: from the stress test's thinned predictions in $WORK
# (donor_k5_<run>_thin_<slide>, donor_k5_inner_e1000_thin_<slide>, donor_k5_thin_<slide>) with $WORK's ref_panel.h5ad,
# splits_$SCHEME_inner.csv and the slides' profiles. guard_noise.py's check reads
# results/phase1_cvae/depth_bins_<run>/depth_bins.csv in this checkout, uploaded from the repo (its SHA256 is printed
# first). Writes results/phase1_cvae/guard_noise_<run>/ and results/phase1_cvae/guard_noise_either_<run>/. Settings for
# guard_noise.py go after the script name, e.g.
#   sbatch slurm/guard_noise.sbatch
set -euo pipefail
source "${REPO:-/projects/$USER/synovial_atlas}/slurm/config.sh"
activate_env
RUN=cvae_fixbg_combc_d24_w256_own0.1
if [ $# -eq 0 ]; then echo "arguments: (none; defaults)"; else echo "arguments: $*"; fi
sha256sum "results/phase1_cvae/depth_bins_$RUN/depth_bins.csv"
python phase1/guard_noise.py --work "$WORK" --scheme "$SCHEME" --run "$RUN" --threads "${SLURM_CPUS_PER_TASK:-8}" \
    --out "results/phase1_cvae/guard_noise_$RUN" "$@"
python phase1/guard_noise_either.py --draws "results/phase1_cvae/guard_noise_$RUN" \
    --out "results/phase1_cvae/guard_noise_either_$RUN"
