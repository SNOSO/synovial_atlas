#!/bin/bash
#SBATCH --job-name=synatlas_p1_totalvi
#SBATCH --partition=aa100
#SBATCH --qos=gpu-normal
#SBATCH --time=6:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:a100-40gb:1
#SBATCH --mem=64G
#SBATCH --output=synatlas_p1_totalvi_%A_%a.out
#SBATCH --error=synatlas_p1_totalvi_%A_%a.err
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=samantha.reynoso@cuanschutz.edu
#SBATCH --export=ALL
# One fold per array task: train totalVI on the training donors, map and impute the held out donors.
# Settings go after the script name (or in TRAIN_ARGS where the submitting shell's variables reach the job):
#   sbatch --array=0-4 slurm/train_fold.sbatch --run-name inner --inner-split splits_donor_k5_inner.csv
set -euo pipefail
source "${REPO:-/projects/$USER/synovial_atlas}/slurm/config.sh"
activate_env
args="${TRAIN_ARGS:-} $*"
if [ -z "${args// /}" ]; then echo "arguments: (none; defaults)"; else echo "arguments:${args}"; fi
nvidia-smi --query-gpu=name,memory.total --format=csv
python phase1/train_fold.py --work "$WORK" --scheme "$SCHEME" --fold "$SLURM_ARRAY_TASK_ID" \
    --accelerator gpu $TRAIN_ARGS "$@"
