#!/bin/bash
#SBATCH --job-name=synatlas_p1_mixing_calibration
#SBATCH --partition=acpu
#SBATCH --qos=cpu-normal
#SBATCH --time=4:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --output=results/phase1_cvae/logs/synatlas_p1_mixing_calibration_%j.out
#SBATCH --error=results/phase1_cvae/logs/synatlas_p1_mixing_calibration_%j.err
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=samantha.reynoso@cuanschutz.edu
#SBATCH --export=ALL
# Stage B's round 2, step 1 (notes/stage_b_simulator.md, "Round 2's design"): round 2's efficiencies and σ, the
# whole cell calibration of the mixed share and the neighbor frequencies, slide by slide
# (phase1/mixing_calibration.py). CPU only, nothing trained or predicted. Each slide's Xenium output folder in
# $XENIUM_DIR (transcripts.parquet, cells.parquet, cell_boundaries.parquet and cell_feature_matrix.h5, as
# slurm/config.sh's SLIDES names them), its final label table in $STAGE_B_LABELS (as slurm/stage_b_profile.sbatch
# reads it), $WORK's ref_panel.h5ad (all of AMP's reference cells are read) and the stage B profiles in $WORK, which
# the profile job wrote: the slide's .npz with its .json beside it, and both slides' .npz for σ. Writes
# results/phase1_cvae/mixing_calibration/<slide>/.
#   sbatch slurm/mixing_calibration.sbatch
set -euo pipefail
source "${REPO:-/projects/$USER/synovial_atlas}/slurm/config.sh"
activate_env
: "${STAGE_B_LABELS:?set STAGE_B_LABELS, the folder holding <slide>/imputed_totalvi.parquet, in slurm/config.local.sh}"
profiles=()
for pair in $SLIDES; do
    profiles+=("$WORK/profile_stageb_${pair%%:*}.npz")
done
for pair in $SLIDES; do
    name=${pair%%:*}
    run=${pair#*:}
    python phase1/mixing_calibration.py --name "$name" --xenium "$XENIUM_DIR/$run" \
        --labels "$STAGE_B_LABELS/$name/imputed_totalvi.parquet" --ref "$WORK/ref_panel.h5ad" \
        --profile "$WORK/profile_stageb_${name}.npz" --sigma-profiles "${profiles[@]}" \
        --out "results/phase1_cvae/mixing_calibration/$name"
done
