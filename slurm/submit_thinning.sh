#!/bin/bash
# Simulated Xenium test: thin the held out RNA to each PsA slide's depth and gene
# detection, map it with the already trained donor_k5 reference models, and score it.
#   bash slurm/submit_thinning.sh
# Needs the donor_k5 run (model_ref in every fold). Results: results/phase1_donor_k5_thin_<slide>/
set -euo pipefail
cd "$(dirname "$0")/.."
source slurm/config.sh
acct=(); [ -n "$ALPINE_ACCOUNT" ] && acct=(--account "$ALPINE_ACCOUNT")
n_folds=$(python3 -c "import csv;print(1+max(int(r['fold']) for r in csv.DictReader(open('$WORK/splits_$SCHEME.csv'))))")
prof=$(sbatch --parsable "${acct[@]}" --export=ALL slurm/xenium_profile.sbatch)
echo "profiles  $prof"
for entry in $SLIDES; do
    name=${entry%%:*}
    train=$(TRAIN_ARGS="--ref-model-from $SCHEME --thin-profile $WORK/profile_${name}.npz --run-name thin_${name}" \
        sbatch --parsable "${acct[@]}" --export=ALL --dependency=afterok:$prof --array=0-$((n_folds - 1)) \
        slurm/train_fold.sbatch)
    ev=$(EVAL_ARGS="--run thin_${name}" sbatch --parsable "${acct[@]}" --export=ALL \
        --dependency=afterok:$train slurm/evaluate.sbatch)
    echo "$name: map $train, evaluate $ev  -> results/phase1_${SCHEME}_thin_${name}/"
done
