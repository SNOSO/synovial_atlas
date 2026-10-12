#!/bin/bash
#SBATCH --job-name=synatlas_p2_reference
#SBATCH --partition=aa100
#SBATCH --qos=gpu-normal
#SBATCH --time=6:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:a100-40gb:1
#SBATCH --mem=64G
#SBATCH --output=synatlas_p2_reference_%j.out
#SBATCH --error=synatlas_p2_reference_%j.err
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=samantha.reynoso@cuanschutz.edu
# Train one totalVI reference on every AMP donor (Xenium panel genes, 46 proteins).
set -euo pipefail
source "${REPO:-/projects/$USER/synovial_atlas}/slurm/config.sh"
activate_env
python phase2/train_reference.py --work "$WORK" --out "$PHASE2/reference" --accelerator gpu ${P2_TRAIN_ARGS:-}
