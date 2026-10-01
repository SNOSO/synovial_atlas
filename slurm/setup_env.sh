#!/bin/bash
# Build the conda environment once. Run from a compile node, not a login node:
#   acompile --time=02:00:00
#   bash slurm/setup_env.sh
set -euo pipefail
source "$(dirname "$0")/config.sh"
module purge
module load miniforge
mkdir -p "$(dirname "$ENV_PREFIX")"
mamba env create -f "$REPO/environment.yml" -p "$ENV_PREFIX" || mamba env update -f "$REPO/environment.yml" -p "$ENV_PREFIX"
conda activate "$ENV_PREFIX"
python -c "import scvi, torch; print('scvi', scvi.__version__, 'torch', torch.__version__, 'cuda build', torch.version.cuda)"
(cd "$REPO" && python -m pytest -q tests)
