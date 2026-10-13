#!/bin/bash
#SBATCH --job-name=synatlas_p2_preprocess
#SBATCH --partition=acpu
#SBATCH --qos=cpu-normal
#SBATCH --time=12:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=120G
#SBATCH --output=synatlas_p2_preprocess_%j.out
#SBATCH --error=synatlas_p2_preprocess_%j.err
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=samantha.reynoso@cuanschutz.edu
# Run the PsA preprocessing scripts (01 load, 02 QC, 03 figures, 04 clustering) on the
# scratch copy of the slides, writing to $PSA_OUT (the Xenium run folders are only read).
# SLIDE_NAMES limits it to some slides (e.g. "100153F1S"); STEPS to some scripts (e.g. "04").
set -euo pipefail
source "${REPO:-/projects/$USER/synovial_atlas}/slurm/config.sh"
activate_env
[ -n "$XENIUM_DIR" ] || { echo "no Xenium folder found; set XENIUM_DIR"; exit 1; }
export PSA_XENIUM_DIR="$XENIUM_DIR" PSA_OUTPUT_DIR="$PSA_OUT" MPLBACKEND=Agg
cd "$PSA_SCRIPTS"
# STEPS limits which scripts run, by number (e.g. STEPS="04" to redo only the clustering)
for s in 01_load_xenium.py 02_qc_xenium.py 03_xenium_data_viz.py 04_clustering_annotation_synovium.py; do
    case " ${STEPS:-01 02 03 04} " in *" ${s:0:2} "*) ;; *) continue ;; esac
    echo "######## $s $(date +%T)"
    python "$s" ${SLIDE_NAMES:-}
done
