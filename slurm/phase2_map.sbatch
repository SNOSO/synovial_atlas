#!/bin/bash
#SBATCH --job-name=synatlas_p2_map
#SBATCH --partition=aa100
#SBATCH --qos=gpu-normal
#SBATCH --time=8:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:a100-40gb:1
#SBATCH --mem=96G
#SBATCH --output=synatlas_p2_map_%j.out
#SBATCH --error=synatlas_p2_map_%j.err
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=samantha.reynoso@cuanschutz.edu
# Map one slide (SLIDE=name:run folder) onto the Phase 2 reference and impute protein.
set -euo pipefail
source "${REPO:-/projects/$USER/synovial_atlas}/slurm/config.sh"
activate_env
name=${SLIDE%%:*}; run=${SLIDE#*:}
# prefer the annotated file (raw counts plus the slide's own cell type labels)
in="$PSA_OUT/$run/processed/anndata/${run}_annotated.h5ad"
[ -f "$in" ] || in="$PSA_OUT/$run/processed/anndata/${run}_qc_filtered.h5ad"
[ -f "$in" ] || { echo "no preprocessed file for $name under $PSA_OUT/$run; run slurm/psa_preprocess.sbatch"; exit 1; }
echo "input $in"
python phase2/map_xenium.py --reference "$PHASE2/reference" --xenium "$in" \
    --name "$name" --out "$PHASE2/$name" --accelerator gpu ${P2_MAP_ARGS:-}
