#!/bin/bash
#SBATCH --job-name=synatlas_p1_inner
#SBATCH --partition=aa100
#SBATCH --qos=gpu-normal
#SBATCH --time=1:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:a100-40gb:1
#SBATCH --mem=14G
#SBATCH --output=results/phase1_cvae/logs/synatlas_p1_inner_%j.out
#SBATCH --error=results/phase1_cvae/logs/synatlas_p1_inner_%j.err
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=samantha.reynoso@cuanschutz.edu
#SBATCH --export=ALL
# Stage A checks on the inner validation donors from a finished run's trained models (no retraining): their
# calibration, the clustering of extreme PITs and the share of negative own gene slopes (phase1/inner_checks.py).
# Settings go after the script name, e.g.
#   sbatch slurm/inner_checks.sbatch --run cvae_d16_w256
set -euo pipefail
source "${REPO:-/projects/$USER/synovial_atlas}/slurm/config.sh"
activate_env
if [ $# -eq 0 ]; then echo "arguments: (none; give --run)"; else echo "arguments: $*"; fi
nvidia-smi --query-gpu=name,memory.total --format=csv
gpu_usage "results/phase1_cvae/logs/synatlas_p1_inner_${SLURM_JOB_ID}_gpu.csv"
python phase1/inner_checks.py --work "$WORK" --scheme "$SCHEME" --device cuda "$@"
