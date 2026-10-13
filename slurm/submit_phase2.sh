#!/bin/bash
# Phase 2: preprocess the PsA slides, train the full reference, map each slide.
#   bash slurm/submit_phase2.sh                       # all slides in SLIDES
#   ONLY=100153F1S bash slurm/submit_phase2.sh        # one slide
#   SKIP_PREPROCESS=1 bash slurm/submit_phase2.sh     # QC filtered files already made
# Needs $WORK/ref_panel.h5ad from phase1/prepare.py. Preprocessed slides go to
# $PSA_OUT (the Xenium run folders are not modified); results: $PHASE2/<slide>/
set -euo pipefail
cd "$(dirname "$0")/.."
source slurm/config.sh
acct=(); [ -n "$ALPINE_ACCOUNT" ] && acct=(--account "$ALPINE_ACCOUNT")
slides=""
for entry in $SLIDES; do
    [ -z "${ONLY:-}" ] || [ "${entry%%:*}" = "$ONLY" ] && slides="$slides $entry"
done
[ -n "$slides" ] || { echo "no slide matches ONLY=$ONLY"; exit 1; }
names=$(for e in $slides; do printf '%s ' "${e%%:*}"; done)

# a job of this name already queued or running? (prevents duplicates when this script is run twice)
active() { command -v squeue >/dev/null && squeue -u "$USER" -h -n "$1" -o %A | head -1; }

dep_pre=()
pre=""
if [ "${SKIP_PREPROCESS:-0}" != 1 ] && [ -n "$(active synatlas_p2_preprocess)" ]; then
    pre=$(active synatlas_p2_preprocess)
    echo "preprocess  $pre  (already queued or running; reusing it)"
elif [ "${SKIP_PREPROCESS:-0}" != 1 ]; then
    pre=$(SLIDE_NAMES="$names" sbatch --parsable ${acct[@]+"${acct[@]}"} --export=ALL slurm/psa_preprocess.sbatch)
    echo "preprocess  $pre  ($names)"
    dep_pre=(--dependency=afterok:$pre)
fi
if [ -n "$(active synatlas_p2_reference)" ]; then
    ref=$(active synatlas_p2_reference)
    echo "reference   $ref  (already queued or running; reusing it, not training a second one)"
    dep_ref=($ref)
elif [ -f "$PHASE2/reference/proteins.json" ] && [ "${FORCE_TRAIN:-0}" != 1 ]; then
    echo "reference   exists at $PHASE2/reference (FORCE_TRAIN=1 to retrain)"
    dep_ref=()
else
    ref=$(sbatch --parsable ${acct[@]+"${acct[@]}"} --export=ALL slurm/phase2_train.sbatch)
    echo "reference   $ref"
    dep_ref=($ref)
fi
for e in $slides; do
    deps=""
    for j in ${dep_ref[@]+"${dep_ref[@]}"} ${pre:-}; do deps="$deps:$j"; done
    d=(); [ -n "$deps" ] && d=(--dependency=afterok$deps)
    m=$(SLIDE="$e" sbatch --parsable ${acct[@]+"${acct[@]}"} --export=ALL ${d[@]+"${d[@]}"} slurm/phase2_map.sbatch)
    echo "map         $m  (${e%%:*} -> $PHASE2/${e%%:*}/)"
done
