#!/bin/bash
#SBATCH --job-name=synatlas_p1_profile
#SBATCH --partition=acpu
#SBATCH --qos=cpu-normal
#SBATCH --time=2:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=4
#SBATCH --mem=64G
#SBATCH --output=synatlas_p1_profile_%j.out
#SBATCH --error=synatlas_p1_profile_%j.err
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=samantha.reynoso@cuanschutz.edu
# Build a thinning profile (depth and per gene detection) for each slide in SLIDES.
set -euo pipefail
source "${REPO:-/projects/$USER/synovial_atlas}/slurm/config.sh"
activate_env
for entry in $SLIDES; do
    name=${entry%%:*}; run=${entry#*:}
    dir="$XENIUM_DIR/$run"
    qc="$dir/processed/anndata/${run}_qc_filtered.h5ad"
    ann="$dir/processed/anndata/${run}_annotated.h5ad"              # fixed 04 script
    [ -f "$ann" ] || ann="$dir/processed/anndata/processed/anndata/${run}_annotated.h5ad"  # older runs
    extra=()
    [ -f "$qc" ] && extra+=(--cells "$qc")
    if [ -n "$LABEL_KEY" ]; then
        extra+=(--label-key "$LABEL_KEY" --labels "$ann" --label-map "$LABEL_MAP")
    fi
    python phase1/xenium_profile.py --xenium "$dir" --ref "$WORK/ref_panel.h5ad" --name "$name" \
        --out "$WORK/profile_${name}.npz" "${extra[@]}"
done
