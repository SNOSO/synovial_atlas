#!/bin/bash
# Submit the Phase 1 chain: prepare, then one GPU job per fold, then evaluate.
#   bash slurm/submit_phase1.sh                  # donor_k5 (default)
#   SCHEME=lo_ctap bash slurm/submit_phase1.sh   # leave one CTAP out
# prepare is skipped when $WORK/ref_panel.h5ad exists, unless FORCE_PREPARE=1.
set -euo pipefail
cd "$(dirname "$0")/.."
source slurm/config.sh
mkdir -p "$WORK"
common=(--export=ALL,SCHEME="$SCHEME")
[ -n "$ALPINE_ACCOUNT" ] && common+=(--account "$ALPINE_ACCOUNT")

dep=()
if [ ! -f "$WORK/ref_panel.h5ad" ] || [ "${FORCE_PREPARE:-0}" = 1 ]; then
    prep=$(sbatch --parsable "${common[@]}" --partition "$CPU_PARTITION" --qos "$CPU_QOS" slurm/prepare.sbatch)
    echo "prepare   $prep"
    dep=(--dependency=afterok:$prep)
    n_folds=$([ "$SCHEME" = lo_ctap ] && echo 6 || echo "${SCHEME#donor_k}")
else
    n_folds=$(python3 -c "import csv;print(1+max(int(r['fold']) for r in csv.DictReader(open('$WORK/splits_$SCHEME.csv'))))")
    echo "using existing $WORK/ref_panel.h5ad (FORCE_PREPARE=1 to rebuild it after changing the panel or splits)"
fi

train=$(sbatch --parsable "${common[@]}" "${dep[@]}" --partition "$GPU_PARTITION" --qos "$GPU_QOS" --array=0-$((n_folds - 1)) slurm/train_fold.sbatch)
echo "train     $train  (folds 0-$((n_folds - 1)))"
ev=$(sbatch --parsable "${common[@]}" --partition "$CPU_PARTITION" --qos "$CPU_QOS" --dependency=afterok:$train slurm/evaluate.sbatch)
echo "evaluate  $ev"
echo "watch with: squeue -u $USER   results: $WORK/$SCHEME/eval/summary.md"
