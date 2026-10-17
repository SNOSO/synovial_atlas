# Phase 1 benchmark (lo_ctap)

Generated 2026-10-05 by `phase1/evaluate.py` at commit `unknown`.

## What was run

* **Reference:** AMP phase 2 synovial CITE-seq, 270,422 held out cells scored, 46 antibodies (η² ≥ 0.2).
* **Genes:** RNA restricted to the Xenium panel (`output-XETG00230__0086328__100153F1S__20260523__202324/gene_panel.json`, `output-XETG00230__0086325__PSRGEN_051_023PA4__20260523__202324/gene_panel.json`): 5009 of 5015 panel genes found in the reference (31 through an older symbol; missing: DLEU1, H19, SNHG1, SNHG11, SNHG17, SOX2-OT).
* **Splits:** 6 folds of whole donors, stratified by CTAP; repeat biopsies grouped with their originals (BRI-629 with BRI-627, BRI-633R with BRI-631, BRI-637R with BRI-635). test_fold: 73 samples from 70 donors; train_only_OA: 9 samples from 9 donors.
* **OA samples** (never in a test fold; role `train_only_OA`): BRI-399, BRI-438, BRI-442, BRI-456, BRI-477, BRI-487, BRI-517, BRI-587, BRI-609.
* **Model:** totalVI (scvi-tools 1.4.1, torch 2.4.0+cu121) on raw protein counts, batch key `sequencing_pool`, 20 latent dimensions, up to 100 epochs with early stopping. Held out donors mapped with scArches (protein hidden, one query batch per pool), protein predicted from RNA only as the mean of 25 posterior samples.
* **Baselines:** RNA of the encoding gene (log normalized, NaN when the gene is not on the panel); mean CLR protein per `cluster_number` from training donors, using the annotated cluster (`state_mean`) and the cluster transferred from the RNA latent (`state_mean_pred`). Also reported: `knn_mean`, the mean protein of the 30 nearest reference cells.
* **Metric:** Spearman per protein against measured CLR protein: overall, within lineage, within each `cell_type`, within each `cluster_number`, and within cell type by CTAP.

| fold | test donors | test cells | train donors | train cells | epochs (ref, query) |
|---|---|---|---|---|---|
| 0 | 7 | 19,452 | 72 | 294,559 | 100, 100 |
| 1 | 11 | 49,956 | 68 | 264,055 | 100, 100 |
| 2 | 18 | 70,159 | 61 | 243,852 | 100, 100 |
| 3 | 14 | 38,599 | 65 | 275,412 | 100, 100 |
| 4 | 8 | 55,274 | 71 | 258,737 | 100, 100 |
| 5 | 12 | 36,982 | 67 | 277,029 | 100, 100 |

## Headline

Gate, totalVI beats the cluster mean within T and B cells: against the annotated cluster mean **PASSED**, against the transferred cluster mean **PASSED**.

Median Spearman across proteins (within cell type, proteins expressed in the type), and overall with all cells pooled:

| method | immune | stromal | overall |
|---|---|---|---|
| totalvi | 0.508 | 0.317 | 0.501 |
| state_mean | 0.382 | 0.129 | 0.531 |
| state_mean_pred | 0.372 | 0.116 | 0.535 |
| knn_mean | 0.510 | 0.301 | 0.546 |
| rna | 0.318 | 0.191 | 0.429 |

## COMET SeqIF overlap proteins

The proteins phase 2 can validate on the PsA slides, within each cell type that expresses them. `rna` is blank when the encoding gene is not on the Xenium panel.

| protein | cell type | gene on panel | totalvi | state_mean | state_mean_pred | rna |
|---|---|---|---|---|---|---|
| CD14 | Myeloid | yes | 0.477 | 0.374 | 0.339 | 0.386 |
| CD20 | B cell | yes | 0.727 | 0.695 | 0.697 | 0.688 |
| CD3 | T cell | yes | 0.219 | 0.083 | 0.022 | 0.041 |
| CD31 | B cell | yes | 0.746 | 0.728 | 0.733 | 0.684 |
| CD31 | Endothelial | yes | 0.228 | -0.053 | -0.032 | 0.100 |
| CD31 | Myeloid | yes | 0.339 | 0.209 | 0.198 | 0.239 |
| CD4 | T cell | yes | 0.726 | 0.598 | 0.591 | 0.445 |
| CD45(2D1) | B cell | no | 0.398 | 0.175 | 0.151 |  |
| CD45(2D1) | Myeloid | no | 0.431 | 0.280 | 0.277 |  |
| CD45(2D1) | NK | no | 0.283 | 0.305 | 0.268 |  |
| CD45(2D1) | T cell | no | 0.404 | 0.196 | 0.195 |  |
| CD56 | B cell | yes | -0.024 | -0.071 | -0.084 | 0.051 |
| CD56 | Fibroblast | yes | 0.003 | -0.018 | -0.024 | 0.061 |
| CD56 | NK | yes | 0.458 | 0.356 | 0.349 | 0.292 |
| CD56 | T cell | yes | -0.015 | 0.038 | 0.046 | 0.079 |
| CD68 | Fibroblast | yes | 0.339 | 0.300 | 0.292 | 0.245 |
| CD68 | Myeloid | yes | 0.530 | 0.394 | 0.406 | 0.322 |
| CD8a | T cell | yes | 0.665 | 0.619 | 0.585 | 0.707 |
| HLA-DR | B cell | no | 0.656 | 0.545 | 0.550 |  |
| HLA-DR | Endothelial | no | 0.480 | 0.241 | 0.249 |  |
| HLA-DR | Myeloid | no | 0.657 | 0.554 | 0.511 |  |

Overall Spearman is inflated by cell identity; the within cell type numbers are the headline. Full tables and the calibration analysis are in `summary.md` and the CSVs below.

## Files

* `bootstrap_ci.csv`
* `calibration_deciles.csv`
* `calibration_retention.csv`
* `calibration_share.csv`
* `fig_calibration.png`
* `fig_gain_by_ctap.png`
* `fig_methods_B.png`
* `fig_methods_T.png`
* `fig_totalvi_vs_rna.png`
* `fig_totalvi_vs_state_mean.png`
* `fig_totalvi_vs_state_mean_pred.png`
* `spearman_by_lineage.csv`
* `spearman_by_type.csv`
* `spearman_by_type_ctap.csv`
* `spearman_by_type_donor.csv`
* `spearman_by_type_donor_long.csv`
* `spearman_by_type_wide.csv`
* `spearman_overall.csv`
* `spearman_within_cluster.csv`
* `spearman_within_cluster_median.csv`
* `summary.md`
* `summary_by_ctap.csv`
* `summary_by_lineage.csv`
* `summary_by_type.csv`
* `summary_comet_overlap.csv`
