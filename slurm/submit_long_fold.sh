#!/bin/bash
# Convergence follow up: retrain one fold of donor_k5 with more epochs and score it
# against the same fold of the main run.
#   bash slurm/submit_long_fold.sh            # fold 0, 300 epochs
#   FOLD=2 EPOCHS=400 bash slurm/submit_long_fold.sh
# Then compare:  python phase1/compare_runs.py results/phase1_fold0 results/phase1_donor_k5_e300_fold0
set -euo pipefail
cd "$(dirname "$0")/.."
source slurm/config.sh
FOLD=${FOLD:-0}; EPOCHS=${EPOCHS:-300}; NAME=e${EPOCHS}
acct=(); [ -n "$ALPINE_ACCOUNT" ] && acct=(--account "$ALPINE_ACCOUNT")
train=$(TRAIN_ARGS="--max-epochs $EPOCHS --query-epochs $EPOCHS --run-name $NAME" \
    sbatch --parsable "${acct[@]}" --export=ALL --array=$FOLD --time=12:00:00 slurm/train_fold.sbatch)
echo "train     $train  (fold $FOLD, $EPOCHS epochs, run $NAME)"
ev1=$(EVAL_ARGS="--run $NAME --folds $FOLD" sbatch --parsable "${acct[@]}" --export=ALL \
    --dependency=afterok:$train slurm/evaluate.sbatch)
ev0=$(EVAL_ARGS="--folds $FOLD" sbatch --parsable "${acct[@]}" --export=ALL slurm/evaluate.sbatch)
cv=$(RUN=$NAME sbatch --parsable "${acct[@]}" --export=ALL --dependency=afterok:$train slurm/convergence.sbatch)
echo "evaluate  $ev1 (rerun) and $ev0 (same fold, main run); convergence $cv"
echo "then: python phase1/compare_runs.py results/phase1_fold$FOLD results/phase1_${SCHEME}_${NAME}_fold$FOLD"
