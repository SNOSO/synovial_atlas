#!/bin/bash
#SBATCH --job-name=synatlas_p1_evaluate
#SBATCH --partition=acpu
#SBATCH --qos=cpu-normal
#SBATCH --time=6:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=4
#SBATCH --mem=64G
#SBATCH --output=synatlas_p1_evaluate_%j.out
#SBATCH --error=synatlas_p1_evaluate_%j.err
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=samantha.reynoso@cuanschutz.edu
#SBATCH --export=ALL
# Score every fold against the baselines (phase1/evaluate.py). Settings go after the file name, which sbatch
# always passes to the job (EVAL_ARGS still works where the submitting shell's variables reach the job), e.g.
#   sbatch slurm/evaluate.sbatch --add-run cvae_d16_w256
set -euo pipefail
source "${REPO:-/projects/$USER/synovial_atlas}/slurm/config.sh"
activate_env
args="${EVAL_ARGS:-} $*"
if [ -z "${args// /}" ]; then echo "arguments: (none; defaults)"; else echo "arguments:${args}"; fi
python phase1/evaluate.py --work "$WORK" --scheme "$SCHEME" ${EVAL_ARGS:-} "$@"
