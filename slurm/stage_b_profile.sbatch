#!/bin/bash
#SBATCH --job-name=synatlas_p1_profile_b
#SBATCH --partition=acpu
#SBATCH --qos=cpu-normal
#SBATCH --time=1:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=4
#SBATCH --mem=64G
#SBATCH --output=results/phase1_cvae/logs/synatlas_p1_profile_b_%j.out
#SBATCH --error=results/phase1_cvae/logs/synatlas_p1_profile_b_%j.err
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=samantha.reynoso@cuanschutz.edu
#SBATCH --export=ALL
# Stage B's profiles for round 1's training draw (notes/stage_b_simulator.md; phase1/xenium_profile.py --stage-b), one
# per slide in SLIDES, from each slide's cell_feature_matrix.h5 and its final label table,
# $STAGE_B_LABELS/<slide>/imputed_totalvi.parquet (its cell_id and xenium_cell_type columns only; set STAGE_B_LABELS in
# slurm/config.local.sh). Then the jitter size's rule recomputed from the two profiles and all reference cells
# (--sigma-check), which the note settled as 0.22 from the Mac's numbers; the log says whether it rounds to that. Writes
# $WORK/profile_stageb_<slide>.npz and .json, and $WORK/profile_stageb_sigma.json.
#   sbatch slurm/stage_b_profile.sbatch
set -euo pipefail
source "${REPO:-/projects/$USER/synovial_atlas}/slurm/config.sh"
activate_env
: "${STAGE_B_LABELS:?set STAGE_B_LABELS, the folder holding <slide>/imputed_totalvi.parquet, in slurm/config.local.sh}"
names=()
for entry in $SLIDES; do
    name=${entry%%:*}; run=${entry#*:}
    python phase1/xenium_profile.py --stage-b --xenium "$XENIUM_DIR/$run" --ref "$WORK/ref_panel.h5ad" --name "$name" \
        --labels-table "$STAGE_B_LABELS/$name/imputed_totalvi.parquet" --out "$WORK/profile_stageb_${name}.npz"
    names+=("$WORK/profile_stageb_${name}.npz")
done
python phase1/xenium_profile.py --sigma-check "${names[@]}" --ref "$WORK/ref_panel.h5ad" \
    --out "$WORK/profile_stageb_sigma.json"
