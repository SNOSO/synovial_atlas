# synovial_atlas

Imputing single cell surface protein from synovial spatial transcriptomics, using the AMP phase 2 synovial CITE-seq (Zhang et al. 2023) as the reference and validating against the proteins measured on the same Xenium slides.

This repository holds code only. The reference h5ad, the Xenium data and all outputs live outside git.

## Phase 1: reference benchmark

Phase 1 asks how well protein can be predicted from RNA when RNA is limited to the Xenium panel genes, using donors the model has never seen. It sets the ceiling before any spatial effects come in.

| Step | Script | Where it runs |
|---|---|---|
| Restrict the reference to the panel, define donor splits | `phase1/prepare.py` | CPU, about 10 minutes |
| Train totalVI on training donors, map held out donors, impute protein | `phase1/train_fold.py` | GPU (aa100), one job per fold |
| Score every fold against the baselines | `phase1/evaluate.py` | CPU |

### Design

**Splits.** Whole donors are held out. Repeat biopsies are grouped with their originals by subject ID without the visit suffix (`300-0251F2` goes with `300-0251V0`), and the three known pairs are asserted at run time. Donors are dealt into 5 folds stratified by the CTAP of the original biopsy; the 9 OA donors form their own stratum. `splits_lo_ctap.csv` gives the leave one CTAP out shift test.

**Genes and proteins.** RNA is restricted to the panel genes found in the reference (`panel_report.json` lists any panel genes missing from it). totalVI trains on the 45 antibodies with η² ≥ 0.2; `--extra-proteins 'CD56/NCAM'` adds others.

**Model.** totalVI is trained on the training donors with the architecture scArches needs (layer norm, no batch norm), with sample as the batch. Held out donors are mapped as a query with protein set to zero, so totalVI treats it as missing. This is the same route the Xenium cells take in phase 2. Protein is the posterior mean over 25 samples, in log1p scale, expressed as if measured in the 5 largest training samples. The posterior SD is kept as one confidence measure.

**Methods compared** (all fit on training donors only):

| Name | What it is |
|---|---|
| `totalvi` | the model |
| `knn_mean` | mean CLR protein of the 30 nearest reference cells in the totalVI latent space (a simple anchor transfer analog) |
| `state_mean` | mean CLR protein of the cell's annotated state (77 states) |
| `state_mean_pred` | the same, using the state transferred by kNN from the RNA only latent |
| `rna` | log normalized RNA of the encoding gene (NaN when it is not on the panel) |
| `type_mean` | mean per broad cell type; constant within type, so its within type Spearman is undefined by design |

**Two state mean baselines.** If the published states were clustered on a joint mRNA and protein embedding, the annotated state mean has seen protein and is an upper bound, not a fair baseline. `state_mean_pred` is what can actually be done on Xenium. The gate is reported against both.

**Metric.** Spearman per protein within each cell type, with held out cells pooled across folds. Summaries keep, per cell type, only proteins expressed in it (mean CLR in the type at or above the protein's overall mean). Also reported: per CTAP stratum, per held out donor, within state (variation the annotation cannot explain), and 95% donor bootstrap intervals on totalVI minus each baseline.

**Gate.** The median gain of totalVI over the state mean, across proteins expressed in the type, is positive in both T and B cells.

**Calibration.** Per cell error is the mean squared difference of within cell type percentile ranks across proteins. Three confidence measures are tested: kNN label agreement, distance to reference neighbors (as a percentile of the reference's own neighbor distances), and totalVI posterior SD. Outputs are error by confidence decile, error after masking the least confident cells (with an oracle curve), and the share of total error in the least confident 10% and 20%.

### Outputs

`$WORK/<scheme>/eval/` holds `summary.md` (gate, per type table, within state table, calibration), long CSVs for every table, and figures:

* `fig_totalvi_vs_state_mean.png`, `fig_totalvi_vs_rna.png`: per protein Spearman, one panel per cell type
* `fig_methods_T.png`, `fig_methods_B.png`: methods side by side for T and B cell proteins
* `fig_gain_by_ctap.png`: median gain over the state mean by cell type and CTAP
* `fig_calibration.png`: error by confidence decile and error after masking

## Running on Alpine

1. Clone the code to `/projects/$USER/synovial_atlas` and put `amp_ra_synovium_citeseq_2023-03-12.h5ad` in that folder (data files are gitignored).
2. Put the panel file on Alpine. The best source is `gene_panel.json` from the Xenium output bundle of the validation slides, since it includes any add on genes. The 10x panel metadata CSV or a one gene per line text file also work.
3. Create `slurm/config.local.sh` with at least:
   ```bash
   PANEL=/projects/$USER/synovial_atlas/gene_panel.json   # the default; set it only if the file is elsewhere
   ```
   Every other path in `slurm/config.sh` can be overridden the same way, including `ALPINE_ACCOUNT` if a job should not go to your default account.
4. The jobs use the conda environment `RAINDROP` (set `CONDA_ENV` in `config.local.sh` to change it). Check it has what the pipeline needs, from a compile node:
   ```bash
   acompile --time=02:00:00
   ```
   ```bash
   bash slurm/setup_env.sh
   ```
   If packages are missing, `INSTALL=1 bash slurm/setup_env.sh` pip installs them into that environment. scvi-tools brings its own torch and lightning versions, so confirm RAINDROP's other work still runs afterwards.
5. Check the GPU setup with the 45 minute smoke test (stand in genes, 8% of cells, 3 epochs):
   ```bash
   sbatch slurm/smoke_gpu.sbatch
   ```
6. Submit the full chain (each job writes `<job name>_<id>.out` and `.err` to the submit directory and emails on end or failure):
   ```bash
   bash slurm/submit_phase1.sh
   ```
   and the leave one CTAP out test:
   ```bash
   SCHEME=lo_ctap bash slurm/submit_phase1.sh
   ```

Each fold trains on about 250,000 cells. The fold jobs ask for one A100, 4 tasks, 64 GB of memory and 16 hours; expect a few hours each. Training stops early on the validation loss. Change epochs or posterior samples with `TRAIN_ARGS`, for example `TRAIN_ARGS="--max-epochs 200 --n-samples 50"`.

## Local smoke test

```bash
python phase1/prepare.py --ref ~/AMP_RA/amp_ra_synovium_citeseq_2023-03-12.h5ad --standin-top 2000 --subsample 0.08 --out work/smoke
```
```bash
for k in 0 1 2 3 4; do python phase1/train_fold.py --work work/smoke --scheme donor_k5 --fold $k --max-epochs 8 --query-epochs 8 --n-samples 5 --accelerator cpu; done
```
```bash
python phase1/evaluate.py --work work/smoke --scheme donor_k5 --n-boot 50
```
```bash
python -m pytest -q tests
```

The stand in gene set is only for checking that the code runs; the summary flags results made with it.
