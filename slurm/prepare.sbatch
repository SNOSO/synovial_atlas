#!/bin/bash
#SBATCH --job-name=p1_prepare
#SBATCH --partition=amilan
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=4
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x_%j.out
# Restrict the reference to the Xenium panel and write the donor splits.
set -euo pipefail
source slurm/config.sh
activate_env
python phase1/prepare.py --ref "$REF" --panel "$PANEL" --out "$WORK" $PREPARE_ARGS
