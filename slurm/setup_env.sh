#!/bin/bash
# Check the conda environment named in config.sh (RAINDROP by default) and list what the
# pipeline still needs. Run from a compile node:
#   acompile --time=02:00:00
#   bash /projects/$USER/synovial_atlas/slurm/setup_env.sh
# Add INSTALL=1 to install the missing packages into that environment. scvi-tools pins
# its own torch and lightning versions, so check that RAINDROP's other work still runs
# afterwards, or build a separate environment from environment.yml instead.
set -euo pipefail
source "${REPO:-/projects/$USER/synovial_atlas}/slurm/config.sh"
module purge
module load "$CONDA_MODULE"
conda activate "$CONDA_ENV"
echo "python $(which python)"
missing=$(python - <<'PY'
import importlib.util
need = {"numpy": "numpy", "scipy": "scipy", "pandas": "pandas", "h5py": "h5py",
        "sklearn": "scikit-learn", "matplotlib": "matplotlib", "anndata": "anndata",
        "scanpy": "scanpy", "scvi": "scvi-tools==1.5.1", "pytest": "pytest"}
print(" ".join(pkg for mod, pkg in need.items() if importlib.util.find_spec(mod) is None))
PY
)
if [ -z "$missing" ]; then
    echo "all packages present"
elif [ "${INSTALL:-0}" = 1 ]; then
    pip install $missing
else
    echo "missing: $missing"
    echo "rerun with INSTALL=1 to pip install them into $CONDA_ENV"
    exit 1
fi
python -c "import scvi, torch; print('scvi', scvi.__version__, 'torch', torch.__version__, 'cuda build', torch.version.cuda)"
(cd "$REPO" && python -m pytest -q tests)
