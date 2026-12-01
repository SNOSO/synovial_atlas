#!/bin/bash
#SBATCH --job-name=synatlas_p1_inner_cmp
#SBATCH --partition=aa100
#SBATCH --qos=gpu-normal
#SBATCH --time=3:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:a100_80gb:1
#SBATCH --mem=48G
#SBATCH --output=results/phase1_cvae/logs/synatlas_p1_inner_cmp_%j.out
#SBATCH --error=results/phase1_cvae/logs/synatlas_p1_inner_cmp_%j.err
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=samantha.reynoso@cuanschutz.edu
#SBATCH --export=ALL
# Stage B's round 1 against stage A's model on the inner validation donors (phase1/compare_inner_models.py;
# notes/stage_b_simulator.md): both runs' fold models predict each fold's inner validation donors at full depth and
# thinned to each slide with stage A's profiles. No held out donor and no totalVI. On cuda the script stops, with
# nothing scored, unless the run's gap.json checks pass, the two runs' settings agree apart from the simulator's, and
# the reference's full depth predictions come out identical to its stored inner_predictions.h5ad. Settings go after the
# script name, e.g.
#   sbatch slurm/compare_inner_models.sbatch --run cvae_fixbg_combc_sim1_d24_w256_own0.1
set -euo pipefail
source "${REPO:-/projects/$USER/synovial_atlas}/slurm/config.sh"
activate_env
if [ $# -eq 0 ]; then echo "arguments: (none; give --run)"; else echo "arguments: $*"; fi
nvidia-smi --query-gpu=name,memory.total --format=csv
gpu_usage "results/phase1_cvae/logs/synatlas_p1_inner_cmp_${SLURM_JOB_ID}_gpu.csv"
python phase1/compare_inner_models.py --work "$WORK" --scheme "$SCHEME" --device cuda "$@"
