# Phase 1 benchmark (donor_k5, run e300)

Generated 2026-10-12 by `phase1/evaluate.py` at commit `unknown`.

## What was run

* **Reference:** AMP phase 2 synovial CITE-seq, 59,369 held out cells scored, 46 antibodies (η² ≥ 0.2).
* **Genes:** RNA restricted to the Xenium panel (`output-XETG00230__0086328__100153F1S__20260523__202324/gene_panel.json`, `output-XETG00230__0086325__PSRGEN_051_023PA4__20260523__202324/gene_panel.json`): 5009 of 5015 panel genes found in the reference (31 through an older symbol; missing: DLEU1, H19, SNHG1, SNHG11, SNHG17, SOX2-OT).
* **Splits:** 5 folds of whole donors, stratified by CTAP; repeat biopsies grouped with their originals (BRI-629 with BRI-627, BRI-633R with BRI-631, BRI-637R with BRI-635). test_fold: 73 samples from 70 donors; train_only_OA: 9 samples from 9 donors.
* **OA samples** (never in a test fold; role `train_only_OA`): BRI-399, BRI-438, BRI-442, BRI-456, BRI-477, BRI-487, BRI-517, BRI-587, BRI-609.
* **Model:** totalVI (scvi-tools 1.4.1, torch 2.4.0+cu121) on raw protein counts, batch key `sequencing_pool`, 20 latent dimensions, up to 300 epochs with early stopping. Held out donors mapped with scArches (protein hidden, one query batch per pool), protein predicted from RNA only as the mean of 25 posterior samples.
* **Baselines:** RNA of the encoding gene (log normalized, NaN when the gene is not on the panel); mean CLR protein per `cluster_number` from training donors, using the annotated cluster (`state_mean`) and the cluster transferred from the RNA latent (`state_mean_pred`).
* **Second method:** `knn_mean`, the mean measured CLR protein of the 30 nearest training cells in totalVI's latent space, with the spread across those neighbors as its uncertainty. It is evaluated on equal terms with totalVI (gate, intervals, calibration).
* **Metric:** Spearman per protein against measured CLR protein: overall, within lineage, within each `cell_type`, within each `cluster_number`, and within cell type by CTAP.

| fold | test donors | test cells | train donors | train cells | epochs (ref, query) |
|---|---|---|---|---|---|
| 2 | 14 | 59,369 | 65 | 254,642 | 300, 300 |

## Headline

Gate, the method beats the cluster mean within T and B cells:

* **totalvi:** against the annotated cluster mean **PASSED**, against the transferred cluster mean **PASSED**
* **knn_mean:** against the annotated cluster mean **PASSED**, against the transferred cluster mean **PASSED**

Median Spearman across proteins (within cell type, proteins expressed in the type), and overall with all cells pooled:

| method | immune | stromal | overall |
|---|---|---|---|
| totalvi | 0.532 | 0.375 | 0.486 |
| knn_mean | 0.548 | 0.331 | 0.533 |
| state_mean | 0.417 | 0.231 | 0.538 |
| state_mean_pred | 0.434 | 0.235 | 0.539 |
| rna | 0.306 | 0.112 | 0.415 |

## Gain over the annotated cluster mean, T and B cells

Paired bootstrap over held out donors (method and baseline scored on the same resampled donors); `gain` means the 95% interval of the difference is above zero, `loss` below, `unclear` crosses zero. `gain_ci.csv` has the same against the transferred cluster mean.

| cell type | protein | method | Spearman | cluster mean | gain | 95% interval | verdict |
|---|---|---|---|---|---|---|---|
| B cell | CD19 | totalvi | 0.451 | 0.373 | +0.078 | +0.004 to +0.140 | gain |
| B cell | CD19 | knn_mean | 0.456 | 0.373 | +0.083 | +0.027 to +0.134 | gain |
| B cell | CD192 | totalvi | 0.366 | 0.398 | -0.031 | -0.067 to +0.016 | unclear |
| B cell | CD192 | knn_mean | 0.372 | 0.398 | -0.025 | -0.061 to +0.006 | unclear |
| B cell | CD1c | totalvi | 0.413 | 0.390 | +0.023 | -0.016 to +0.065 | unclear |
| B cell | CD1c | knn_mean | 0.408 | 0.390 | +0.018 | -0.024 to +0.066 | unclear |
| B cell | CD20 | totalvi | 0.660 | 0.595 | +0.065 | +0.010 to +0.091 | gain |
| B cell | CD20 | knn_mean | 0.651 | 0.595 | +0.055 | +0.002 to +0.087 | gain |
| B cell | CD21 | totalvi | 0.664 | 0.529 | +0.136 | +0.079 to +0.193 | gain |
| B cell | CD21 | knn_mean | 0.653 | 0.529 | +0.125 | +0.082 to +0.185 | gain |
| B cell | CD24 | totalvi | 0.652 | 0.585 | +0.067 | -0.001 to +0.122 | unclear |
| B cell | CD24 | knn_mean | 0.647 | 0.585 | +0.063 | +0.004 to +0.113 | gain |
| B cell | CD27(LG.3A10) | totalvi | 0.584 | 0.470 | +0.114 | +0.014 to +0.188 | gain |
| B cell | CD27(LG.3A10) | knn_mean | 0.601 | 0.470 | +0.131 | +0.049 to +0.185 | gain |
| B cell | CD314 | totalvi | -0.104 | -0.042 | -0.062 | -0.149 to +0.057 | unclear |
| B cell | CD314 | knn_mean | -0.082 | -0.042 | -0.040 | -0.105 to +0.065 | unclear |
| B cell | CD38(HIT2) | totalvi | 0.650 | 0.614 | +0.036 | +0.012 to +0.067 | gain |
| B cell | CD38(HIT2) | knn_mean | 0.648 | 0.614 | +0.034 | +0.015 to +0.054 | gain |
| B cell | CD45(2D1) | totalvi | 0.393 | 0.138 | +0.255 | +0.103 to +0.388 | gain |
| B cell | CD45(2D1) | knn_mean | 0.374 | 0.138 | +0.236 | +0.132 to +0.327 | gain |
| B cell | CD45RA | totalvi | 0.663 | 0.521 | +0.142 | +0.028 to +0.252 | gain |
| B cell | CD45RA | knn_mean | 0.642 | 0.521 | +0.121 | +0.027 to +0.208 | gain |
| B cell | CD55 | totalvi | 0.465 | 0.364 | +0.101 | +0.032 to +0.172 | gain |
| B cell | CD55 | knn_mean | 0.469 | 0.364 | +0.104 | +0.051 to +0.149 | gain |
| B cell | CD56 | totalvi | 0.028 | 0.028 | -0.000 | -0.066 to +0.067 | unclear |
| B cell | CD56 | knn_mean | 0.018 | 0.028 | -0.010 | -0.078 to +0.052 | unclear |
| B cell | CD69 | totalvi | 0.260 | 0.254 | +0.006 | -0.052 to +0.121 | unclear |
| B cell | CD69 | knn_mean | 0.300 | 0.254 | +0.046 | +0.019 to +0.115 | gain |
| B cell | HLA-DR | totalvi | 0.565 | 0.437 | +0.129 | +0.096 to +0.159 | gain |
| B cell | HLA-DR | knn_mean | 0.598 | 0.437 | +0.161 | +0.104 to +0.198 | gain |
| T cell | CD127 | totalvi | 0.635 | 0.551 | +0.084 | +0.026 to +0.123 | gain |
| T cell | CD127 | knn_mean | 0.630 | 0.551 | +0.079 | +0.030 to +0.113 | gain |
| T cell | CD195 | totalvi | 0.545 | 0.419 | +0.126 | +0.096 to +0.164 | gain |
| T cell | CD195 | knn_mean | 0.546 | 0.419 | +0.127 | +0.111 to +0.147 | gain |
| T cell | CD27(LG.3A10) | totalvi | 0.555 | 0.406 | +0.150 | +0.065 to +0.195 | gain |
| T cell | CD27(LG.3A10) | knn_mean | 0.556 | 0.406 | +0.150 | +0.059 to +0.189 | gain |
| T cell | CD278 | totalvi | 0.507 | 0.407 | +0.100 | +0.061 to +0.171 | gain |
| T cell | CD278 | knn_mean | 0.507 | 0.407 | +0.100 | +0.073 to +0.150 | gain |
| T cell | CD279 | totalvi | 0.667 | 0.539 | +0.128 | +0.078 to +0.196 | gain |
| T cell | CD279 | knn_mean | 0.678 | 0.539 | +0.139 | +0.102 to +0.184 | gain |
| T cell | CD3 | totalvi | 0.243 | 0.168 | +0.075 | -0.018 to +0.172 | unclear |
| T cell | CD3 | knn_mean | 0.228 | 0.168 | +0.060 | -0.010 to +0.141 | unclear |
| T cell | CD314 | totalvi | 0.578 | 0.516 | +0.062 | +0.027 to +0.078 | gain |
| T cell | CD314 | knn_mean | 0.573 | 0.516 | +0.057 | +0.032 to +0.081 | gain |
| T cell | CD4 | totalvi | 0.770 | 0.681 | +0.088 | +0.067 to +0.133 | gain |
| T cell | CD4 | knn_mean | 0.750 | 0.681 | +0.068 | +0.050 to +0.098 | gain |
| T cell | CD44 | totalvi | 0.704 | 0.395 | +0.308 | +0.254 to +0.352 | gain |
| T cell | CD44 | knn_mean | 0.677 | 0.395 | +0.282 | +0.235 to +0.315 | gain |
| T cell | CD45(2D1) | totalvi | 0.564 | 0.375 | +0.190 | +0.142 to +0.278 | gain |
| T cell | CD45(2D1) | knn_mean | 0.519 | 0.375 | +0.144 | +0.104 to +0.194 | gain |
| T cell | CD45RO | totalvi | 0.618 | 0.453 | +0.165 | +0.118 to +0.207 | gain |
| T cell | CD45RO | knn_mean | 0.588 | 0.453 | +0.135 | +0.108 to +0.161 | gain |
| T cell | CD56 | totalvi | 0.000 | 0.010 | -0.009 | -0.111 to +0.064 | unclear |
| T cell | CD56 | knn_mean | 0.037 | 0.010 | +0.027 | -0.023 to +0.067 | unclear |
| T cell | CD69 | totalvi | 0.524 | 0.362 | +0.162 | +0.122 to +0.248 | gain |
| T cell | CD69 | knn_mean | 0.526 | 0.362 | +0.164 | +0.123 to +0.231 | gain |
| T cell | CD8a | totalvi | 0.724 | 0.675 | +0.049 | +0.014 to +0.075 | gain |
| T cell | CD8a | knn_mean | 0.721 | 0.675 | +0.047 | +0.010 to +0.067 | gain |

## Method choice for the atlas, per lineage

Within cell type Spearman averaged over the lineage's cell types that express the protein (weighted by cells). `pick` is the better of totalVI and the neighbor mean; `clear` means the paired donor interval of their difference excludes zero, otherwise they tie. `vs cluster mean` is the pick against the annotated cluster mean. Per cell type picks are in `method_choice.csv`. The picks are made on this benchmark, so the phase 2 COMET comparison is their independent test.

| lineage | protein | totalvi | knn_mean | cluster mean | totalvi minus knn (95%) | pick | clear | vs cluster mean |
|---|---|---|---|---|---|---|---|---|
| immune | CD107a | 0.780 | 0.780 | 0.662 | +0.000 (-0.007 to +0.015) | totalvi | tie | gain |
| immune | CD11b | 0.500 | 0.565 | 0.377 | -0.064 (-0.124 to +0.013) | knn_mean | tie | gain |
| immune | CD11c | 0.712 | 0.770 | 0.585 | -0.059 (-0.094 to -0.020) | knn_mean | yes | gain |
| immune | CD127 | 0.635 | 0.630 | 0.551 | +0.005 (-0.007 to +0.015) | totalvi | tie | gain |
| immune | CD14 | 0.510 | 0.459 | 0.459 | +0.051 (-0.051 to +0.123) | totalvi | tie | unclear |
| immune | CD141 | 0.276 | 0.366 | 0.178 | -0.090 (-0.182 to +0.003) | knn_mean | tie | gain |
| immune | CD155 | 0.289 | 0.288 | 0.166 | +0.000 (-0.047 to +0.043) | totalvi | tie | gain |
| immune | CD16 | 0.448 | 0.408 | 0.280 | +0.040 (-0.081 to +0.122) | totalvi | tie | gain |
| immune | CD163 | 0.769 | 0.760 | 0.640 | +0.009 (-0.017 to +0.040) | totalvi | tie | gain |
| immune | CD19 | 0.451 | 0.456 | 0.373 | -0.005 (-0.028 to +0.020) | knn_mean | tie | gain |
| immune | CD192 | 0.466 | 0.530 | 0.509 | -0.065 (-0.123 to -0.029) | knn_mean | yes | unclear |
| immune | CD195 | 0.545 | 0.546 | 0.419 | -0.002 (-0.019 to +0.016) | knn_mean | tie | gain |
| immune | CD1c | 0.346 | 0.356 | 0.338 | -0.011 (-0.026 to +0.006) | knn_mean | tie | unclear |
| immune | CD20 | 0.660 | 0.651 | 0.595 | +0.009 (-0.016 to +0.035) | totalvi | tie | gain |
| immune | CD206 | 0.811 | 0.809 | 0.706 | +0.002 (-0.005 to +0.015) | totalvi | tie | gain |
| immune | CD21 | 0.664 | 0.653 | 0.529 | +0.011 (-0.015 to +0.031) | totalvi | tie | gain |
| immune | CD24 | 0.652 | 0.647 | 0.585 | +0.004 (-0.011 to +0.015) | totalvi | tie | unclear |
| immune | CD27(LG.3A10) | 0.561 | 0.565 | 0.418 | -0.004 (-0.027 to +0.019) | knn_mean | tie | gain |
| immune | CD278 | 0.507 | 0.507 | 0.407 | -0.001 (-0.015 to +0.025) | knn_mean | tie | gain |
| immune | CD279 | 0.667 | 0.678 | 0.539 | -0.010 (-0.030 to +0.016) | knn_mean | tie | gain |
| immune | CD3 | 0.243 | 0.228 | 0.168 | +0.015 (-0.019 to +0.041) | totalvi | tie | unclear |
| immune | CD31 | 0.454 | 0.495 | 0.306 | -0.041 (-0.115 to +0.032) | knn_mean | tie | gain |
| immune | CD314 | 0.442 | 0.438 | 0.404 | +0.003 (-0.039 to +0.034) | totalvi | tie | unclear |
| immune | CD38(HIT2) | 0.448 | 0.519 | 0.273 | -0.072 (-0.108 to -0.027) | knn_mean | yes | gain |
| immune | CD4 | 0.770 | 0.750 | 0.681 | +0.020 (+0.012 to +0.033) | totalvi | yes | gain |
| immune | CD44 | 0.697 | 0.683 | 0.431 | +0.014 (-0.005 to +0.030) | totalvi | tie | gain |
| immune | CD45(2D1) | 0.492 | 0.497 | 0.345 | -0.005 (-0.044 to +0.038) | knn_mean | tie | gain |
| immune | CD45RA | 0.595 | 0.587 | 0.487 | +0.008 (-0.017 to +0.034) | totalvi | tie | gain |
| immune | CD45RO | 0.618 | 0.588 | 0.453 | +0.030 (+0.002 to +0.058) | totalvi | yes | gain |
| immune | CD55 | 0.620 | 0.641 | 0.468 | -0.020 (-0.042 to +0.002) | knn_mean | tie | gain |
| immune | CD56 | 0.045 | 0.070 | 0.046 | -0.026 (-0.081 to +0.025) | knn_mean | tie | unclear |
| immune | CD64 | 0.573 | 0.686 | 0.451 | -0.113 (-0.151 to -0.010) | knn_mean | yes | gain |
| immune | CD68 | 0.636 | 0.633 | 0.527 | +0.004 (-0.005 to +0.015) | totalvi | tie | gain |
| immune | CD69 | 0.477 | 0.485 | 0.351 | -0.009 (-0.029 to +0.030) | knn_mean | tie | gain |
| immune | CD86 | 0.569 | 0.593 | 0.408 | -0.024 (-0.057 to +0.016) | knn_mean | tie | gain |
| immune | CD8a | 0.724 | 0.721 | 0.675 | +0.003 (-0.007 to +0.014) | totalvi | tie | gain |
| immune | FR-beta | 0.865 | 0.866 | 0.804 | -0.001 (-0.014 to +0.009) | knn_mean | tie | gain |
| immune | HLA-DR | 0.654 | 0.647 | 0.557 | +0.007 (-0.025 to +0.052) | totalvi | tie | gain |
| stromal | CD107a | 0.351 | 0.239 | 0.094 | +0.113 (+0.005 to +0.161) | totalvi | yes | gain |
| stromal | CD112 | 0.388 | 0.322 | 0.028 | +0.065 (-0.011 to +0.079) | totalvi | tie | gain |
| stromal | CD141 | 0.252 | 0.314 | 0.227 | -0.062 (-0.192 to +0.043) | knn_mean | tie | unclear |
| stromal | CD144 | 0.105 | 0.223 | 0.218 | -0.118 (-0.214 to +0.038) | knn_mean | tie | unclear |
| stromal | CD146 | 0.530 | 0.468 | 0.194 | +0.063 (-0.033 to +0.093) | totalvi | tie | gain |
| stromal | CD155 | 0.351 | 0.291 | 0.251 | +0.060 (+0.001 to +0.109) | totalvi | yes | gain |
| stromal | CD304 | 0.052 | 0.026 | 0.021 | +0.025 (-0.034 to +0.107) | totalvi | tie | unclear |
| stromal | CD31 | 0.386 | 0.255 | 0.043 | +0.131 (-0.012 to +0.170) | totalvi | tie | gain |
| stromal | CD34 | 0.706 | 0.671 | 0.589 | +0.035 (-0.006 to +0.067) | totalvi | tie | gain |
| stromal | CD44 | 0.723 | 0.684 | 0.566 | +0.039 (+0.023 to +0.080) | totalvi | yes | gain |
| stromal | CD55 | 0.543 | 0.497 | 0.242 | +0.046 (-0.010 to +0.077) | totalvi | tie | gain |
| stromal | CD68 | 0.364 | 0.362 | 0.338 | +0.002 (-0.047 to +0.047) | totalvi | tie | unclear |
| stromal | CD90 | 0.797 | 0.783 | 0.623 | +0.015 (+0.006 to +0.030) | totalvi | yes | gain |
| stromal | EGFR | 0.345 | 0.246 | 0.232 | +0.100 (+0.049 to +0.133) | totalvi | yes | gain |
| stromal | HLA-DR | 0.470 | 0.379 | 0.204 | +0.091 (+0.008 to +0.107) | totalvi | yes | gain |
| stromal | Podoplanin | 0.757 | 0.714 | 0.518 | +0.043 (+0.015 to +0.080) | totalvi | yes | gain |

## COMET SeqIF overlap proteins

The proteins phase 2 can validate on the PsA slides, within each cell type that expresses them. `rna` is blank when the encoding gene is not on the Xenium panel.

| protein | cell type | gene on panel | totalvi | knn_mean | state_mean | state_mean_pred | rna |
|---|---|---|---|---|---|---|---|
| CD14 | Myeloid | yes | 0.510 | 0.459 | 0.459 | 0.434 | 0.367 |
| CD20 | B cell | yes | 0.660 | 0.651 | 0.595 | 0.603 | 0.545 |
| CD3 | T cell | yes | 0.243 | 0.228 | 0.168 | 0.103 | 0.045 |
| CD31 | Endothelial | yes | 0.386 | 0.255 | 0.043 | 0.004 | 0.087 |
| CD31 | Myeloid | yes | 0.454 | 0.495 | 0.306 | 0.278 | 0.220 |
| CD4 | T cell | yes | 0.770 | 0.750 | 0.681 | 0.672 | 0.462 |
| CD45(2D1) | B cell | no | 0.393 | 0.374 | 0.138 | 0.116 |  |
| CD45(2D1) | Myeloid | no | 0.435 | 0.548 | 0.395 | 0.419 |  |
| CD45(2D1) | NK | no | 0.386 | 0.243 | 0.223 | 0.200 |  |
| CD45(2D1) | T cell | no | 0.564 | 0.519 | 0.375 | 0.399 |  |
| CD56 | B cell | yes | 0.028 | 0.018 | 0.028 | 0.054 | 0.058 |
| CD56 | NK | yes | 0.518 | 0.519 | 0.439 | 0.467 | 0.302 |
| CD56 | T cell | yes | 0.000 | 0.037 | 0.010 | -0.003 | 0.052 |
| CD68 | Fibroblast | yes | 0.364 | 0.362 | 0.338 | 0.342 | 0.249 |
| CD68 | Myeloid | yes | 0.636 | 0.633 | 0.527 | 0.542 | 0.414 |
| CD8a | T cell | yes | 0.724 | 0.721 | 0.675 | 0.660 | 0.730 |
| HLA-DR | B cell | no | 0.565 | 0.598 | 0.437 | 0.472 |  |
| HLA-DR | Endothelial | no | 0.470 | 0.379 | 0.204 | 0.174 |  |
| HLA-DR | Myeloid | no | 0.686 | 0.665 | 0.601 | 0.556 |  |

Overall Spearman is inflated by cell identity; the within cell type numbers are the headline. Full tables and the calibration analysis are in `summary.md` and the CSVs below.

## Files

* `bootstrap_ci.csv`
* `calibration_deciles.csv`
* `calibration_retention.csv`
* `calibration_share.csv`
* `fig_calibration.png`
* `fig_calibration_knn_mean.png`
* `fig_gain_by_ctap.png`
* `fig_gain_ci_B.png`
* `fig_gain_ci_T.png`
* `fig_methods_B.png`
* `fig_methods_T.png`
* `fig_totalvi_vs_rna.png`
* `fig_totalvi_vs_state_mean.png`
* `fig_totalvi_vs_state_mean_pred.png`
* `gain_ci.csv`
* `method_choice.csv`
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
