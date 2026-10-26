#!/bin/bash
#SBATCH --job-name=synatlas_p1_cvae
#SBATCH --partition=aa100
#SBATCH --qos=gpu-normal
#SBATCH --time=2:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:a100-40gb:1
#SBATCH --mem=14G
#SBATCH --output=results/phase1_cvae/logs/synatlas_p1_cvae_%A_%a.out
#SBATCH --error=results/phase1_cvae/logs/synatlas_p1_cvae_%A_%a.err
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=samantha.reynoso@cuanschutz.edu
#SBATCH --export=ALL
# One fold per array task: train the conditional VAE (stage A) on the fold's training donors, stop on
# its inner validation donors, predict the held out donors from RNA alone. Settings go after the script
# name, which sbatch passes to the script whatever the cluster does with environment variables, e.g.
#   sbatch --array=0-4 slurm/train_cvae.sbatch --run-name cvae_d10_w256 --d 10 --width 256
# (CVAE_ARGS still works where the submitting shell's variables reach the job). slurm/train_cvae_folds.sbatch
# runs all five folds at once on one GPU. Sized from Alpine's measurements (2026-10-26, seff): a fold peaked at
# 5.4 GB of memory and under 1 GB of GPU memory and took 6 to 13 minutes, nearly all of it waiting on batches
# built on the CPU, which the reference copied to the GPU (cvae.Data, since 2026-10-26) removes.
set -euo pipefail
source "${REPO:-/projects/$USER/synovial_atlas}/slurm/config.sh"
activate_env
args="${CVAE_ARGS:-} $*"
if [ -z "${args// /}" ]; then echo "arguments: (none; defaults)"; else echo "arguments:${args}"; fi
nvidia-smi --query-gpu=name,memory.total --format=csv
gpu_usage "results/phase1_cvae/logs/synatlas_p1_cvae_${SLURM_ARRAY_JOB_ID:-$SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID:-0}_gpu.csv"
python phase1/train_cvae.py --work "$WORK" --scheme "$SCHEME" --fold "$SLURM_ARRAY_TASK_ID" \
    --device cuda ${CVAE_ARGS:-} "$@"
