#!/bin/bash
#SBATCH --job-name=synatlas_p1_conformal
#SBATCH --partition=aa100
#SBATCH --qos=gpu-normal
#SBATCH --time=3:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:a100_80gb:1
#SBATCH --mem=32G
#SBATCH --output=results/phase1_cvae/logs/synatlas_p1_conformal_%j.out
#SBATCH --error=results/phase1_cvae/logs/synatlas_p1_conformal_%j.err
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=samantha.reynoso@cuanschutz.edu
#SBATCH --export=ALL
# Conformal calibration of new donors' ranges from a finished run's trained models, no retraining
# (phase1/conformal_check.py; notes/conformal_calibration.md). The contest reads only the inner validation donors. The
# held out stage runs once, after the README records the method, the pick, the held out pass line and the SHA256 of
# the contest's calibration.csv and summary.json (--recorded names that commit; the code pack must hold it), and then
# also writes goal 3 as written (phase1/goal3_report.py). On cuda either stage stops unless every stored output comes
# out identical. The exact PITs' CDF runs on the CPUs (cvae.mixture_cdf, up to 8 threads). Settings go after the
# script name, e.g.
#   sbatch slurm/conformal_check.sbatch --run cvae_fixbg_combc_d24_w256_own0.1 --stage contest
#   sbatch slurm/conformal_check.sbatch --run cvae_fixbg_combc_d24_w256_own0.1 --stage heldout --recorded <commit>
set -euo pipefail
source "${REPO:-/projects/$USER/synovial_atlas}/slurm/config.sh"
activate_env
if [ $# -eq 0 ]; then echo "arguments: (none; give --run)"; else echo "arguments: $*"; fi
nvidia-smi --query-gpu=name,memory.total --format=csv
gpu_usage "results/phase1_cvae/logs/synatlas_p1_conformal_${SLURM_JOB_ID}_gpu.csv"
python phase1/conformal_check.py --work "$WORK" --scheme "$SCHEME" --device cuda "$@"
run="" stage="contest"
args=("$@")
for ((i = 0; i < ${#args[@]}; i++)); do
  case "${args[i]}" in
    --run) run="${args[i+1]:-}" ;;
    --stage) stage="${args[i+1]:-}" ;;
  esac
done
if [ "$stage" = "heldout" ]; then
  python phase1/goal3_report.py --work "$WORK" --scheme "$SCHEME" --run "$run"
fi
