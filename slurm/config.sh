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
# Panel: the gene_panel.json of each PsA query slide (Xenium Prime 5K plus 16 custom
# genes); prepare.py uses the genes common to all files listed. A one gene per line
# text file or the 10x panel CSV also work.
if [ -z "${XENIUM_DIR:-}" ]; then
    for d in /projects/$USER/processed_detection_based/zhang_jonsson/Xenium \
             /scratch/alpine/$USER/processed_detection_based/zhang_jonsson/Xenium; do
        ls "$d"/*/gene_panel.json >/dev/null 2>&1 && XENIUM_DIR=$d && break
    done
fi
if [ -z "${PANEL:-}" ]; then
    for run in output-XETG00230__0086328__100153F1S__20260523__202324 \
               output-XETG00230__0086325__PSRGEN_051_023PA4__20260523__202324; do
        [ -f "$XENIUM_DIR/$run/gene_panel.json" ] && PANEL="${PANEL:+$PANEL }$XENIUM_DIR/$run/gene_panel.json"
    done
fi
WORK=${WORK:-/scratch/alpine/$USER/synatlas/phase1}

# Partitions and QoS (Alpine pairs each partition with its own QoS names; see
# https://curc.readthedocs.io/en/latest/clusters/alpine/alpine-hardware.html)
CPU_PARTITION=${CPU_PARTITION:-acpu}       # prepare and evaluate
CPU_QOS=${CPU_QOS:-cpu-normal}
GPU_PARTITION=${GPU_PARTITION:-aa100}      # one job per fold
GPU_QOS=${GPU_QOS:-gpu-normal}

# Xenium slides for the thinning test, as name:run folder under XENIUM_DIR. Optional cell
# type matching for the detection efficiency: LABEL_KEY is an obs column of each slide's
# annotated h5ad, LABEL_MAP maps its labels to reference cell types ("T cells=T cell,...").
SLIDES=${SLIDES:-"100153F1S:output-XETG00230__0086328__100153F1S__20260523__202324 PSRGEN_051_023PA4:output-XETG00230__0086325__PSRGEN_051_023PA4__20260523__202324"}
LABEL_KEY=${LABEL_KEY:-}
LABEL_MAP=${LABEL_MAP:-}

# Conda environment: a name (RAINDROP) or a full path. Conda itself comes from your own
# install at CONDA_BASE; the module is only a fallback when that install is not found.
CONDA_ENV=${CONDA_ENV:-RAINDROP}
CONDA_BASE=${CONDA_BASE:-/projects/$USER/software/anaconda}
CONDA_MODULE=${CONDA_MODULE:-miniforge}

load_conda() {
    if [ -f "$CONDA_BASE/etc/profile.d/conda.sh" ]; then
        source "$CONDA_BASE/etc/profile.d/conda.sh"
    else
        module purge
        module load "$CONDA_MODULE"
    fi
}

# Split scheme: donor_k5 (5 fold, donors grouped, stratified by CTAP) or lo_ctap
SCHEME=${SCHEME:-donor_k5}

# Extra arguments passed through to each step
PREPARE_ARGS=${PREPARE_ARGS:-}
TRAIN_ARGS=${TRAIN_ARGS:-}
EVAL_ARGS=${EVAL_ARGS:-}

activate_env() {
    load_conda
    conda activate "$CONDA_ENV"
    cd "$REPO"
    echo "host $(hostname)  python $(which python)  job ${SLURM_JOB_ID:-none} task ${SLURM_ARRAY_TASK_ID:-none}"
    echo "code $REPO  $(git -C "$REPO" log --oneline -1 2>/dev/null)"
    if [ -z "${PANEL:-}" ]; then
        echo "ERROR: no gene_panel.json found under ${XENIUM_DIR:-the Xenium folder}; set PANEL in slurm/config.local.sh"
        exit 1
    fi
    echo "panel $PANEL"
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
