#!/bin/bash
#SBATCH --job-name=synatlas_p1_convergence
#SBATCH --partition=acpu
#SBATCH --qos=cpu-normal
#SBATCH --time=0:20:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --mem=8G
#SBATCH --output=synatlas_p1_convergence_%j.out
#SBATCH --error=synatlas_p1_convergence_%j.err
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=samantha.reynoso@cuanschutz.edu
# Plot training and validation ELBO for every fold; set RUN to check a named rerun.
set -euo pipefail
source "${REPO:-/projects/$USER/synovial_atlas}/slurm/config.sh"
activate_env
python phase1/convergence.py --work "$WORK" --scheme "$SCHEME" ${RUN:+--run "$RUN"}
