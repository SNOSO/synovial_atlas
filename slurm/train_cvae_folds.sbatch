#!/bin/bash
#SBATCH --job-name=synatlas_p1_cvae5
#SBATCH --partition=aa100
#SBATCH --qos=gpu-normal
#SBATCH --time=2:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --gres=gpu:a100-40gb:1
#SBATCH --mem=40G
#SBATCH --output=results/phase1_cvae/logs/synatlas_p1_cvae5_%j.out
#SBATCH --error=results/phase1_cvae/logs/synatlas_p1_cvae5_%j.err
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=samantha.reynoso@cuanschutz.edu
#SBATCH --export=ALL
# All five folds of one setting at once on one GPU: each fold is its own process running exactly what one array
# task of slurm/train_cvae.sbatch runs, so a fold's results do not depend on which of the two ran it; one GPU
# request instead of five. Each fold logs to results/phase1_cvae/logs/synatlas_p1_cvae5_<job>_fold<k>.out and .err.
# Settings go after the script name, as for train_cvae.sbatch, e.g.
#   sbatch slurm/train_cvae_folds.sbatch --run-name cvae_fixbg_d20_w256_own0.1 --d 20 --width 256 --lambda-own 0.1 --background fixed
# The job fails if any fold fails, so a job queued behind it with afterok does not start; a fold that failed is
# rerun alone with sbatch --array=<k> slurm/train_cvae.sbatch and the same settings. Sized from Alpine's
# measurements (2026-10-26): a fold peaked at 5.4 GB of memory (seff), and with the reference on the GPU a fold
# should hold about 3 GB of GPU memory (its 1.9 GB copy plus the 0.9 GB a fold held before; the GPU log measures
# it), so five fit in 40 GB and one 40 GB A100.
set -euo pipefail
source "${REPO:-/projects/$USER/synovial_atlas}/slurm/config.sh"
activate_env
if [ $# -eq 0 ]; then echo "arguments: (none; defaults)"; else echo "arguments: $*"; fi
nvidia-smi --query-gpu=name,memory.total --format=csv
gpu_usage "results/phase1_cvae/logs/synatlas_p1_cvae5_${SLURM_JOB_ID}_gpu.csv"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
logs="results/phase1_cvae/logs/synatlas_p1_cvae5_${SLURM_JOB_ID}"
pids=()
for k in 0 1 2 3 4; do
    python phase1/train_cvae.py --work "$WORK" --scheme "$SCHEME" --fold "$k" --device cuda "$@" \
        > "${logs}_fold$k.out" 2> "${logs}_fold$k.err" &
    pids+=($!)
done
failed=""
for k in 0 1 2 3 4; do
    if wait "${pids[$k]}"; then
        echo "fold $k done: $(grep 'held out:' "${logs}_fold$k.out" | tail -n 1)"
    else
        echo "fold $k FAILED (exit $?): $(tail -n 1 "${logs}_fold$k.err")"
        failed="$failed $k"
    fi
done
[ -z "$failed" ] || { echo "folds that failed:$failed"; exit 1; }
