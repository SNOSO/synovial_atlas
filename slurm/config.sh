# Paths and settings shared by every Phase 1 job on Alpine.
# To change a setting, put only that line in slurm/config.local.sh (gitignored), e.g.
#   PANEL=/projects/$USER/xenium/gene_panel.json
# Do not copy this whole file there.

# Local overrides load first, so the defaults below only fill what they leave unset
# and the activate_env defined here always wins over anything in the local file.
_cfg_dir=$(dirname "${BASH_SOURCE[0]}")
if [ -f "$_cfg_dir/config.local.sh" ] && [ -z "${_SYNATLAS_LOCAL:-}" ]; then
    _SYNATLAS_LOCAL=1
    source "$_cfg_dir/config.local.sh"
fi

# Alpine allocation to charge. Leave empty to use your default account.
ALPINE_ACCOUNT=${ALPINE_ACCOUNT:-}

# Code checkout, reference, panel and work directory. The data files sit in the repo
# folder next to the code (*.h5ad and gene_panel.json are gitignored).
# /projects/$USER is backed up but small; /scratch/alpine/$USER is large but purged after 90 days.
REPO=${REPO:-/projects/$USER/synovial_atlas}
REF=${REF:-$REPO/amp_ra_synovium_citeseq_2023-03-12.h5ad}
# Panel: your run's gene_panel.json if present, otherwise the standard 10x 5K list
if [ -z "${PANEL:-}" ]; then
    PANEL=$REPO/gene_panel.json
    [ -f "$PANEL" ] || PANEL=$REPO/XeniumPrimeHuman5Kpan_tissue_pathways_metadata.csv
fi
WORK=${WORK:-/scratch/alpine/$USER/synatlas/phase1}

# Partitions and QoS (Alpine pairs each partition with its own QoS names; see
# https://curc.readthedocs.io/en/latest/clusters/alpine/alpine-hardware.html)
CPU_PARTITION=${CPU_PARTITION:-acpu}       # prepare and evaluate
CPU_QOS=${CPU_QOS:-cpu-normal}
GPU_PARTITION=${GPU_PARTITION:-aa100}      # one job per fold
GPU_QOS=${GPU_QOS:-gpu-normal}

# Conda environment: a name (RAINDROP) or a full path, and the module that provides conda
CONDA_ENV=${CONDA_ENV:-RAINDROP}
CONDA_MODULE=${CONDA_MODULE:-miniforge}

# Split scheme: donor_k5 (5 fold, donors grouped, stratified by CTAP) or lo_ctap
SCHEME=${SCHEME:-donor_k5}

# Extra arguments passed through to each step
PREPARE_ARGS=${PREPARE_ARGS:-}
TRAIN_ARGS=${TRAIN_ARGS:-}
EVAL_ARGS=${EVAL_ARGS:-}

activate_env() {
    module purge
    module load "$CONDA_MODULE"
    conda activate "$CONDA_ENV"
    cd "$REPO"
    echo "host $(hostname)  python $(which python)  job ${SLURM_JOB_ID:-none} task ${SLURM_ARRAY_TASK_ID:-none}"
    python - <<'PY' || { echo "environment $CONDA_ENV is missing packages; see slurm/setup_env.sh"; exit 1; }
import importlib.util, sys
missing = [m for m in ("numpy", "scipy", "pandas", "h5py", "sklearn", "matplotlib", "anndata", "scvi", "torch")
           if importlib.util.find_spec(m) is None]
if missing:
    sys.exit(f"missing: {' '.join(missing)}")
import scvi, torch
print(f"scvi {scvi.__version__}  torch {torch.__version__}  cuda available {torch.cuda.is_available()}")
PY
}
