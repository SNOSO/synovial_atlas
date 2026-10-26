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
XENIUM_DIR=${XENIUM_DIR:-}   # empty when no Xenium folder is found (jobs that need it check)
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

# Phase 2 (mapping the PsA slides): output folder, and where your PsA preprocessing
# scripts (01 to 04 and psa_config.py) live on Alpine
PHASE2=${PHASE2:-/scratch/alpine/$USER/synatlas/phase2}
PSA_SCRIPTS=${PSA_SCRIPTS:-/projects/$USER/zhang_jonsson/preprocessing}
# Preprocessing outputs go here, one folder per run, so the files already in the Xenium
# run folders (made by the older scripts) are never overwritten
PSA_OUT=${PSA_OUT:-$PHASE2/preprocessing}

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
    # the commit that ran: the job's own git if it works; else GIT_COMMIT exported at submission, or the
    # CODE_VERSION file that slurm/pack_code.sh puts in a checkout without git; with why git failed
    local here sub dirty=""
    here=$(git -C "$REPO" rev-parse --short HEAD 2>&1) || here="unknown ($(printf '%s\n' "$here" | head -1 | sed 's/^fatal: //'))"
    sub=${GIT_COMMIT:-}
    if [[ "$here" != unknown* ]]; then
        local n
        n=$(git -C "$REPO" status --porcelain --untracked-files=no 2>/dev/null | wc -l | tr -d ' ') || n=0
        [ "${n:-0}" != "0" ] && dirty=" plus $n modified tracked files"
        echo "code $REPO  commit $here$dirty${sub:+ (submitted at $sub)}"
    elif [ -n "$sub" ]; then
        echo "code $REPO  commit $sub (from GIT_COMMIT; git in the job: $here)"
    elif [ -f "$REPO/CODE_VERSION" ]; then
        echo "code $REPO  commit $(sed -n 's/^commit //p' "$REPO/CODE_VERSION") (from CODE_VERSION, packed by slurm/pack_code.sh)"
    else
        echo "code $REPO  commit $here"
    fi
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

# GPU jobs: sample the GPU every 5 s into the CSV given (beside the job's log) and, when the job ends, print the mean
# use and the most memory used, so requests can be sized from measurements. The job's exit status is unchanged.
gpu_usage() {
    _GPU_CSV=$1
    echo "timestamp, utilization.gpu [%], utilization.memory [%], memory.used [MiB]" > "$_GPU_CSV"
    nvidia-smi --query-gpu=timestamp,utilization.gpu,utilization.memory,memory.used \
        --format=csv,noheader,nounits -l 5 >> "$_GPU_CSV" 2>/dev/null &
    _GPU_SAMPLER=$!
    disown "$_GPU_SAMPLER" 2>/dev/null || true     # no notice in the log when it is stopped
    trap _gpu_usage_end EXIT
}
_gpu_usage_end() {
    kill "$_GPU_SAMPLER" 2>/dev/null || true
    awk -F', *' 'NR > 1 && $2 != "" {u += $2; n++; if ($4 + 0 > m) m = $4 + 0}
        END {if (n) printf "GPU use: mean %.0f%% over %d samples 5 s apart; most memory used %d MiB (%s)\n", u / n, n, m, FILENAME}' \
        "$_GPU_CSV" 2>/dev/null || true
}
