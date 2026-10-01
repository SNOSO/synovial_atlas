# Paths and settings shared by every Phase 1 job on Alpine.
# Copy to slurm/config.local.sh and edit there; that file is gitignored and wins.

# Alpine allocation to charge. Leave empty to use your default account.
ALPINE_ACCOUNT=${ALPINE_ACCOUNT:-}

# Code checkout, reference, panel and work directory.
# /projects/$USER is backed up but small; /scratch/alpine/$USER is large but purged after 90 days.
REPO=${REPO:-/projects/$USER/synovial_atlas}
REF=${REF:-/projects/$USER/AMP_RA/amp_ra_synovium_citeseq_2023-03-12.h5ad}
PANEL=${PANEL:-/projects/$USER/xenium/gene_panel.json}
WORK=${WORK:-/scratch/alpine/$USER/synatlas/phase1}

# Partitions and QoS (Alpine pairs each partition with its own QoS names; see
# https://curc.readthedocs.io/en/latest/clusters/alpine/alpine-hardware.html)
CPU_PARTITION=${CPU_PARTITION:-acpu}       # prepare and evaluate
CPU_QOS=${CPU_QOS:-cpu-normal}
GPU_PARTITION=${GPU_PARTITION:-aa100}      # one job per fold
GPU_QOS=${GPU_QOS:-gpu-normal}

# Conda environment (built by slurm/setup_env.sh)
ENV_PREFIX=${ENV_PREFIX:-/projects/$USER/software/envs/synatlas}

# Split scheme: donor_k5 (5 fold, donors grouped, stratified by CTAP) or lo_ctap
SCHEME=${SCHEME:-donor_k5}

# Extra arguments passed through to each step
PREPARE_ARGS=${PREPARE_ARGS:-}
TRAIN_ARGS=${TRAIN_ARGS:-}
EVAL_ARGS=${EVAL_ARGS:-}

here=$(dirname "${BASH_SOURCE[0]}")
[ -f "$here/config.local.sh" ] && source "$here/config.local.sh"

activate_env() {
    module purge
    module load miniforge
    conda activate "$ENV_PREFIX"
    cd "$REPO"
    echo "host $(hostname)  python $(which python)  job ${SLURM_JOB_ID:-none} task ${SLURM_ARRAY_TASK_ID:-none}"
}
