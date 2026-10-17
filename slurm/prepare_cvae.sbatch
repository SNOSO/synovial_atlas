#!/bin/bash
#SBATCH --job-name=synatlas_p1_cvae_prep
#SBATCH --partition=acpu
#SBATCH --qos=cpu-normal
#SBATCH --time=1:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --output=results/phase1_cvae/logs/synatlas_p1_cvae_prep_%j.out
#SBATCH --error=results/phase1_cvae/logs/synatlas_p1_cvae_prep_%j.err
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=samantha.reynoso@cuanschutz.edu
#SBATCH --export=ALL
# Stage A preprocessing: depth factors, starting backgrounds, the inner validation and OA test splits,
# and the fingerprints to compare with a rebuilt copy of the work folder.
set -euo pipefail
source "${REPO:-/projects/$USER/synovial_atlas}/slurm/config.sh"
activate_env
python phase1/fingerprint.py --work "$WORK"
python phase1/prepare_cvae.py --ref "$REF" --work "$WORK"
