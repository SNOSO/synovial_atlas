# Phase 1 benchmark (donor_k5)

Generated 2026-11-13 by `phase1/evaluate.py` at commit `unknown`.

## What was run

* **Reference:** AMP phase 2 synovial CITE-seq, 270,422 held out cells scored, 46 antibodies (η² ≥ 0.2).
* **Genes:** RNA restricted to the Xenium panel (`output-XETG00230__0086328__100153F1S__20260523__202324/gene_panel.json`, `output-XETG00230__0086325__PSRGEN_051_023PA4__20260523__202324/gene_panel.json`): 5009 of 5015 panel genes found in the reference (31 through an older symbol; missing: DLEU1, H19, SNHG1, SNHG11, SNHG17, SOX2-OT).
* **Splits:** 5 folds of whole donors, stratified by CTAP; repeat biopsies grouped with their originals (BRI-629 with BRI-627, BRI-633R with BRI-631, BRI-637R with BRI-635). test_fold: 73 samples from 70 donors; train_only_OA: 9 samples from 9 donors.
* **OA samples** (never in a test fold; role `train_only_OA`): BRI-399, BRI-438, BRI-442, BRI-456, BRI-477, BRI-487, BRI-517, BRI-587, BRI-609.
* **Model:** totalVI (scvi-tools 1.4.1, torch 2.4.0+cu121) on raw protein counts, batch key `sequencing_pool`, 20 latent dimensions, up to 100 epochs with early stopping. Held out donors mapped with scArches (protein hidden, one query batch per pool), protein predicted from RNA only as the mean of 25 posterior samples.
* **Baselines:** RNA of the encoding gene (log normalized, NaN when the gene is not on the panel); mean CLR protein per `cluster_number` from training donors, using the annotated cluster (`state_mean`) and the cluster transferred from the RNA latent (`state_mean_pred`).
* **Second method:** `knn_mean`, the mean measured CLR protein of the 30 nearest training cells in totalVI's latent space, with the spread across those neighbors as its uncertainty. It is evaluated on equal terms with totalVI (gate, intervals, calibration).
* **Metric:** Spearman per protein against measured CLR protein: overall, within lineage, within each `cell_type`, within each `cluster_number`, and within cell type by CTAP.

| fold | test donors | test cells | train donors | train cells | epochs (ref, query) |
|---|---|---|---|---|---|
| 0 | 14 | 41,652 | 65 | 272,359 | 100, 100 |
| 1 | 14 | 50,270 | 65 | 263,741 | 100, 100 |
| 2 | 14 | 59,369 | 65 | 254,642 | 100, 100 |
| 3 | 14 | 57,825 | 65 | 256,186 | 100, 100 |
| 4 | 14 | 61,306 | 65 | 252,705 | 100, 100 |

Folds whose training reached its epoch cap, so early stopping did not end it: 0, 1, 2, 3, 4 (`baseline_epochs.csv`).

## Headline

Gate, the method beats the cluster mean within T and B cells:

* **totalvi:** against the annotated cluster mean **PASSED**, against the transferred cluster mean **PASSED**
* **knn_mean:** against the annotated cluster mean **PASSED**, against the transferred cluster mean **PASSED**
* **cvae:** against the annotated cluster mean **PASSED**, against the transferred cluster mean **PASSED**

Median Spearman across proteins (within cell type, proteins expressed in the type), and overall with all cells pooled:

| method | immune | stromal | overall |
|---|---|---|---|
| totalvi | 0.510 | 0.324 | 0.490 |
| knn_mean | 0.514 | 0.333 | 0.546 |
| state_mean | 0.394 | 0.136 | 0.532 |
| state_mean_pred | 0.374 | 0.136 | 0.532 |
| rna | 0.318 | 0.191 | 0.429 |

## Gain over the annotated cluster mean, T and B cells

Paired bootstrap over held out donors (method and baseline scored on the same resampled donors); `gain` means the 95% interval of the difference is above zero, `loss` below, `unclear` crosses zero. `gain_ci.csv` has the same against the transferred cluster mean.

| cell type | protein | method | Spearman | cluster mean | gain | 95% interval | verdict |
|---|---|---|---|---|---|---|---|
| B cell | CD19 | totalvi | 0.337 | 0.295 | +0.041 | -0.033 to +0.115 | unclear |
| B cell | CD19 | knn_mean | 0.388 | 0.295 | +0.093 | +0.055 to +0.131 | gain |
| B cell | CD19 | cvae | 0.464 | 0.295 | +0.168 | +0.111 to +0.220 | gain |
| B cell | CD192 | totalvi | 0.407 | 0.413 | -0.007 | -0.030 to +0.015 | unclear |
| B cell | CD192 | knn_mean | 0.419 | 0.413 | +0.006 | -0.010 to +0.019 | unclear |
| B cell | CD192 | cvae | 0.413 | 0.413 | -0.000 | -0.043 to +0.038 | unclear |
| B cell | CD1c | totalvi | 0.442 | 0.422 | +0.020 | -0.006 to +0.042 | unclear |
| B cell | CD1c | knn_mean | 0.442 | 0.422 | +0.020 | -0.002 to +0.038 | unclear |
| B cell | CD1c | cvae | 0.475 | 0.422 | +0.053 | +0.031 to +0.076 | gain |
| B cell | CD20 | totalvi | 0.713 | 0.685 | +0.028 | -0.014 to +0.063 | unclear |
| B cell | CD20 | knn_mean | 0.732 | 0.685 | +0.048 | +0.018 to +0.077 | gain |
| B cell | CD20 | cvae | 0.741 | 0.685 | +0.057 | +0.022 to +0.095 | gain |
| B cell | CD21 | totalvi | 0.643 | 0.492 | +0.152 | +0.088 to +0.225 | gain |
| B cell | CD21 | knn_mean | 0.634 | 0.492 | +0.143 | +0.092 to +0.197 | gain |
| B cell | CD21 | cvae | 0.658 | 0.492 | +0.167 | +0.111 to +0.235 | gain |
| B cell | CD24 | totalvi | 0.687 | 0.638 | +0.049 | +0.016 to +0.079 | gain |
| B cell | CD24 | knn_mean | 0.704 | 0.638 | +0.066 | +0.033 to +0.095 | gain |
| B cell | CD24 | cvae | 0.701 | 0.638 | +0.063 | +0.030 to +0.097 | gain |
| B cell | CD27(LG.3A10) | totalvi | 0.569 | 0.442 | +0.127 | +0.084 to +0.163 | gain |
| B cell | CD27(LG.3A10) | knn_mean | 0.579 | 0.442 | +0.137 | +0.086 to +0.179 | gain |
| B cell | CD27(LG.3A10) | cvae | 0.605 | 0.442 | +0.163 | +0.106 to +0.220 | gain |
| B cell | CD31 | totalvi | 0.752 | 0.723 | +0.029 | +0.009 to +0.045 | gain |
| B cell | CD31 | knn_mean | 0.751 | 0.723 | +0.028 | +0.014 to +0.048 | gain |
| B cell | CD31 | cvae | 0.763 | 0.723 | +0.040 | +0.008 to +0.078 | gain |
| B cell | CD38(HIT2) | totalvi | 0.744 | 0.710 | +0.035 | +0.007 to +0.067 | gain |
| B cell | CD38(HIT2) | knn_mean | 0.758 | 0.710 | +0.049 | +0.028 to +0.076 | gain |
| B cell | CD38(HIT2) | cvae | 0.766 | 0.710 | +0.056 | +0.039 to +0.081 | gain |
| B cell | CD45(2D1) | totalvi | 0.392 | 0.222 | +0.171 | +0.107 to +0.232 | gain |
| B cell | CD45(2D1) | knn_mean | 0.376 | 0.222 | +0.155 | +0.104 to +0.215 | gain |
| B cell | CD45(2D1) | cvae | 0.481 | 0.222 | +0.259 | +0.173 to +0.393 | gain |
| B cell | CD45RA | totalvi | 0.704 | 0.609 | +0.095 | +0.066 to +0.140 | gain |
| B cell | CD45RA | knn_mean | 0.705 | 0.609 | +0.096 | +0.058 to +0.147 | gain |
| B cell | CD45RA | cvae | 0.756 | 0.609 | +0.147 | +0.094 to +0.222 | gain |
| B cell | CD55 | totalvi | 0.456 | 0.383 | +0.074 | +0.048 to +0.098 | gain |
| B cell | CD55 | knn_mean | 0.471 | 0.383 | +0.089 | +0.063 to +0.114 | gain |
| B cell | CD55 | cvae | 0.507 | 0.383 | +0.125 | +0.093 to +0.153 | gain |
| B cell | CD56 | totalvi | -0.058 | -0.077 | +0.019 | -0.097 to +0.132 | unclear |
| B cell | CD56 | knn_mean | -0.012 | -0.077 | +0.065 | -0.021 to +0.133 | unclear |
| B cell | CD56 | cvae | -0.016 | -0.077 | +0.061 | -0.070 to +0.195 | unclear |
| B cell | CD69 | totalvi | 0.373 | 0.318 | +0.055 | +0.004 to +0.103 | gain |
| B cell | CD69 | knn_mean | 0.364 | 0.318 | +0.046 | +0.016 to +0.066 | gain |
| B cell | CD69 | cvae | 0.420 | 0.318 | +0.101 | +0.068 to +0.135 | gain |
| B cell | HLA-DR | totalvi | 0.689 | 0.545 | +0.144 | +0.090 to +0.222 | gain |
| B cell | HLA-DR | knn_mean | 0.692 | 0.545 | +0.146 | +0.096 to +0.221 | gain |
| B cell | HLA-DR | cvae | 0.750 | 0.545 | +0.205 | +0.149 to +0.276 | gain |
| T cell | CD127 | totalvi | 0.656 | 0.564 | +0.092 | +0.069 to +0.109 | gain |
| T cell | CD127 | knn_mean | 0.656 | 0.564 | +0.092 | +0.070 to +0.109 | gain |
| T cell | CD127 | cvae | 0.650 | 0.564 | +0.086 | +0.062 to +0.107 | gain |
| T cell | CD195 | totalvi | 0.512 | 0.385 | +0.127 | +0.107 to +0.147 | gain |
| T cell | CD195 | knn_mean | 0.514 | 0.385 | +0.129 | +0.114 to +0.142 | gain |
| T cell | CD195 | cvae | 0.483 | 0.385 | +0.097 | +0.073 to +0.117 | gain |
| T cell | CD27(LG.3A10) | totalvi | 0.510 | 0.339 | +0.171 | +0.120 to +0.202 | gain |
| T cell | CD27(LG.3A10) | knn_mean | 0.500 | 0.339 | +0.161 | +0.113 to +0.187 | gain |
| T cell | CD27(LG.3A10) | cvae | 0.522 | 0.339 | +0.183 | +0.145 to +0.212 | gain |
| T cell | CD278 | totalvi | 0.239 | 0.375 | -0.136 | -0.295 to +0.031 | unclear |
| T cell | CD278 | knn_mean | 0.494 | 0.375 | +0.119 | +0.095 to +0.137 | gain |
| T cell | CD278 | cvae | 0.534 | 0.375 | +0.159 | +0.134 to +0.180 | gain |
| T cell | CD279 | totalvi | 0.660 | 0.509 | +0.151 | +0.123 to +0.175 | gain |
| T cell | CD279 | knn_mean | 0.660 | 0.509 | +0.151 | +0.126 to +0.169 | gain |
| T cell | CD279 | cvae | 0.689 | 0.509 | +0.180 | +0.147 to +0.201 | gain |
| T cell | CD3 | totalvi | 0.239 | 0.160 | +0.079 | +0.009 to +0.126 | gain |
| T cell | CD3 | knn_mean | 0.236 | 0.160 | +0.076 | +0.027 to +0.108 | gain |
| T cell | CD3 | cvae | 0.330 | 0.160 | +0.170 | +0.112 to +0.211 | gain |
| T cell | CD314 | totalvi | 0.555 | 0.473 | +0.082 | +0.054 to +0.106 | gain |
| T cell | CD314 | knn_mean | 0.532 | 0.473 | +0.060 | +0.038 to +0.080 | gain |
| T cell | CD314 | cvae | 0.555 | 0.473 | +0.082 | +0.052 to +0.110 | gain |
| T cell | CD4 | totalvi | 0.729 | 0.634 | +0.096 | +0.076 to +0.118 | gain |
| T cell | CD4 | knn_mean | 0.709 | 0.634 | +0.075 | +0.057 to +0.093 | gain |
| T cell | CD4 | cvae | 0.739 | 0.634 | +0.105 | +0.082 to +0.127 | gain |
| T cell | CD44 | totalvi | 0.554 | 0.340 | +0.214 | +0.156 to +0.266 | gain |
| T cell | CD44 | knn_mean | 0.555 | 0.340 | +0.215 | +0.177 to +0.255 | gain |
| T cell | CD44 | cvae | 0.603 | 0.340 | +0.263 | +0.217 to +0.304 | gain |
| T cell | CD45(2D1) | totalvi | 0.388 | 0.225 | +0.163 | +0.085 to +0.219 | gain |
| T cell | CD45(2D1) | knn_mean | 0.359 | 0.225 | +0.134 | +0.088 to +0.172 | gain |
| T cell | CD45(2D1) | cvae | 0.451 | 0.225 | +0.225 | +0.170 to +0.268 | gain |
| T cell | CD45RO | totalvi | 0.598 | 0.466 | +0.133 | +0.095 to +0.162 | gain |
| T cell | CD45RO | knn_mean | 0.585 | 0.466 | +0.119 | +0.094 to +0.141 | gain |
| T cell | CD45RO | cvae | 0.635 | 0.466 | +0.169 | +0.137 to +0.197 | gain |
| T cell | CD56 | totalvi | -0.011 | 0.057 | -0.069 | -0.163 to +0.013 | unclear |
| T cell | CD56 | knn_mean | 0.065 | 0.057 | +0.008 | -0.028 to +0.041 | unclear |
| T cell | CD56 | cvae | 0.030 | 0.057 | -0.027 | -0.077 to +0.023 | unclear |
| T cell | CD69 | totalvi | 0.381 | 0.244 | +0.137 | +0.101 to +0.176 | gain |
| T cell | CD69 | knn_mean | 0.367 | 0.244 | +0.123 | +0.083 to +0.162 | gain |
| T cell | CD69 | cvae | 0.435 | 0.244 | +0.191 | +0.144 to +0.234 | gain |
| T cell | CD8a | totalvi | 0.672 | 0.609 | +0.063 | +0.041 to +0.085 | gain |
| T cell | CD8a | knn_mean | 0.657 | 0.609 | +0.049 | +0.028 to +0.062 | gain |
| T cell | CD8a | cvae | 0.683 | 0.609 | +0.075 | +0.052 to +0.091 | gain |

## Method choice for the atlas, per lineage

Within cell type Spearman averaged over the lineage's cell types that express the protein (weighted by cells). `pick` is the better of totalVI and the neighbor mean; `clear` means the paired donor interval of their difference excludes zero, otherwise they tie. `vs cluster mean` is the pick against the annotated cluster mean. Per cell type picks are in `method_choice.csv`. The picks are made on this benchmark, so the phase 2 COMET comparison is their independent test.

| lineage | protein | totalvi | knn_mean | cluster mean | totalvi minus knn (95%) | pick | clear | vs cluster mean |
|---|---|---|---|---|---|---|---|---|
| immune | CD107a | 0.678 | 0.673 | 0.557 | +0.005 (-0.006 to +0.017) | totalvi | tie | gain |
| immune | CD112 | 0.468 | 0.533 | 0.228 | -0.065 (-0.090 to -0.037) | knn_mean | yes | gain |
| immune | CD11b | 0.479 | 0.528 | 0.338 | -0.048 (-0.097 to -0.005) | knn_mean | yes | gain |
| immune | CD11c | 0.613 | 0.671 | 0.420 | -0.059 (-0.083 to -0.037) | knn_mean | yes | gain |
| immune | CD127 | 0.656 | 0.656 | 0.564 | -0.000 (-0.011 to +0.008) | knn_mean | tie | gain |
| immune | CD14 | 0.477 | 0.472 | 0.386 | +0.005 (-0.026 to +0.048) | totalvi | tie | gain |
| immune | CD141 | 0.326 | 0.406 | 0.123 | -0.081 (-0.129 to -0.020) | knn_mean | yes | gain |
| immune | CD155 | 0.309 | 0.291 | 0.163 | +0.018 (-0.015 to +0.052) | totalvi | tie | gain |
| immune | CD16 | 0.292 | 0.315 | 0.121 | -0.022 (-0.042 to -0.000) | knn_mean | yes | gain |
| immune | CD163 | 0.697 | 0.682 | 0.469 | +0.015 (+0.001 to +0.031) | totalvi | yes | gain |
| immune | CD19 | 0.337 | 0.388 | 0.295 | -0.052 (-0.110 to +0.004) | knn_mean | tie | gain |
| immune | CD192 | 0.495 | 0.569 | 0.478 | -0.075 (-0.106 to -0.042) | knn_mean | yes | gain |
| immune | CD195 | 0.512 | 0.514 | 0.385 | -0.002 (-0.012 to +0.007) | knn_mean | tie | gain |
| immune | CD1c | 0.391 | 0.417 | 0.381 | -0.026 (-0.038 to -0.015) | knn_mean | yes | gain |
| immune | CD20 | 0.713 | 0.732 | 0.685 | -0.019 (-0.050 to +0.002) | knn_mean | tie | gain |
| immune | CD206 | 0.766 | 0.744 | 0.583 | +0.022 (+0.011 to +0.035) | totalvi | yes | gain |
| immune | CD21 | 0.643 | 0.634 | 0.492 | +0.009 (-0.008 to +0.034) | totalvi | tie | gain |
| immune | CD24 | 0.687 | 0.704 | 0.638 | -0.017 (-0.032 to -0.006) | knn_mean | yes | gain |
| immune | CD27(LG.3A10) | 0.524 | 0.519 | 0.363 | +0.006 (-0.009 to +0.024) | totalvi | tie | gain |
| immune | CD278 | 0.239 | 0.494 | 0.375 | -0.255 (-0.395 to -0.063) | knn_mean | yes | gain |
| immune | CD279 | 0.660 | 0.660 | 0.509 | +0.000 (-0.012 to +0.009) | totalvi | tie | gain |
| immune | CD3 | 0.239 | 0.236 | 0.160 | +0.003 (-0.044 to +0.044) | totalvi | tie | gain |
| immune | CD31 | 0.484 | 0.509 | 0.369 | -0.025 (-0.068 to +0.012) | knn_mean | tie | gain |
| immune | CD314 | 0.538 | 0.516 | 0.459 | +0.022 (+0.007 to +0.034) | totalvi | yes | gain |
| immune | CD38(HIT2) | 0.519 | 0.552 | 0.311 | -0.034 (-0.055 to -0.011) | knn_mean | yes | gain |
| immune | CD4 | 0.729 | 0.709 | 0.634 | +0.020 (+0.008 to +0.034) | totalvi | yes | gain |
| immune | CD44 | 0.594 | 0.600 | 0.373 | -0.006 (-0.021 to +0.013) | knn_mean | tie | gain |
| immune | CD45(2D1) | 0.394 | 0.416 | 0.256 | -0.022 (-0.047 to +0.007) | knn_mean | tie | gain |
| immune | CD45RA | 0.642 | 0.648 | 0.562 | -0.006 (-0.026 to +0.016) | knn_mean | tie | gain |
| immune | CD45RO | 0.546 | 0.541 | 0.401 | +0.005 (-0.004 to +0.015) | totalvi | tie | gain |
| immune | CD55 | 0.565 | 0.605 | 0.421 | -0.040 (-0.057 to -0.021) | knn_mean | yes | gain |
| immune | CD56 | 0.010 | 0.072 | 0.048 | -0.062 (-0.110 to +0.003) | knn_mean | tie | unclear |
| immune | CD64 | 0.642 | 0.701 | 0.346 | -0.059 (-0.118 to -0.008) | knn_mean | yes | gain |
| immune | CD68 | 0.529 | 0.513 | 0.394 | +0.016 (+0.003 to +0.028) | totalvi | yes | gain |
| immune | CD69 | 0.390 | 0.376 | 0.275 | +0.014 (-0.008 to +0.039) | totalvi | tie | gain |
| immune | CD86 | 0.474 | 0.515 | 0.362 | -0.041 (-0.064 to -0.020) | knn_mean | yes | gain |
| immune | CD8a | 0.672 | 0.657 | 0.609 | +0.014 (+0.003 to +0.023) | totalvi | yes | gain |
| immune | FR-beta | 0.868 | 0.858 | 0.730 | +0.010 (+0.004 to +0.015) | totalvi | yes | gain |
| immune | HLA-DR | 0.666 | 0.667 | 0.543 | -0.001 (-0.024 to +0.017) | knn_mean | tie | gain |
| stromal | CD107a | 0.317 | 0.284 | 0.107 | +0.033 (+0.000 to +0.067) | totalvi | yes | gain |
| stromal | CD112 | 0.233 | 0.251 | -0.035 | -0.018 (-0.057 to +0.037) | knn_mean | tie | gain |
| stromal | CD141 | 0.284 | 0.273 | 0.065 | +0.011 (-0.060 to +0.068) | totalvi | tie | gain |
| stromal | CD144 | 0.281 | 0.322 | 0.130 | -0.041 (-0.102 to +0.018) | knn_mean | tie | gain |
| stromal | CD146 | 0.437 | 0.436 | 0.135 | +0.001 (-0.038 to +0.039) | totalvi | tie | gain |
| stromal | CD155 | 0.284 | 0.244 | 0.138 | +0.040 (-0.000 to +0.070) | totalvi | tie | gain |
| stromal | CD304 | 0.065 | 0.045 | -0.022 | +0.020 (-0.053 to +0.079) | totalvi | tie | unclear |
| stromal | CD31 | 0.146 | 0.172 | -0.053 | -0.026 (-0.112 to +0.061) | knn_mean | tie | gain |
| stromal | CD34 | 0.655 | 0.669 | 0.478 | -0.014 (-0.043 to +0.009) | knn_mean | tie | gain |
| stromal | CD44 | 0.558 | 0.530 | 0.356 | +0.028 (-0.006 to +0.060) | totalvi | tie | gain |
| stromal | CD55 | 0.607 | 0.586 | 0.398 | +0.021 (+0.011 to +0.030) | totalvi | yes | gain |
| stromal | CD56 | -0.006 | 0.029 | -0.081 | -0.035 (-0.105 to +0.040) | knn_mean | tie | gain |
| stromal | CD68 | 0.351 | 0.351 | 0.307 | +0.001 (-0.028 to +0.035) | totalvi | tie | unclear |
| stromal | CD90 | 0.746 | 0.741 | 0.437 | +0.005 (-0.007 to +0.014) | totalvi | tie | gain |
| stromal | EGFR | 0.290 | 0.234 | 0.106 | +0.057 (+0.003 to +0.095) | totalvi | yes | gain |
| stromal | HLA-DR | 0.498 | 0.521 | 0.288 | -0.023 (-0.061 to +0.024) | knn_mean | tie | gain |
| stromal | Podoplanin | 0.648 | 0.619 | 0.348 | +0.029 (+0.008 to +0.056) | totalvi | yes | gain |

## COMET SeqIF overlap proteins

The proteins phase 2 can validate on the PsA slides, within each cell type that expresses them. `rna` is blank when the encoding gene is not on the Xenium panel.

| protein | cell type | gene on panel | totalvi | knn_mean | state_mean | state_mean_pred | rna |
|---|---|---|---|---|---|---|---|
| CD14 | Myeloid | yes | 0.477 | 0.472 | 0.386 | 0.368 | 0.386 |
| CD20 | B cell | yes | 0.713 | 0.732 | 0.685 | 0.685 | 0.688 |
| CD3 | T cell | yes | 0.239 | 0.236 | 0.160 | 0.112 | 0.041 |
| CD31 | B cell | yes | 0.752 | 0.751 | 0.723 | 0.730 | 0.684 |
| CD31 | Endothelial | yes | 0.146 | 0.172 | -0.053 | -0.045 | 0.100 |
| CD31 | Myeloid | yes | 0.374 | 0.410 | 0.224 | 0.205 | 0.239 |
| CD4 | T cell | yes | 0.729 | 0.709 | 0.634 | 0.625 | 0.445 |
| CD45(2D1) | B cell | no | 0.392 | 0.376 | 0.222 | 0.194 |  |
| CD45(2D1) | Myeloid | no | 0.413 | 0.514 | 0.301 | 0.314 |  |
| CD45(2D1) | NK | no | 0.315 | 0.362 | 0.327 | 0.294 |  |
| CD45(2D1) | T cell | no | 0.388 | 0.359 | 0.225 | 0.218 |  |
| CD56 | B cell | yes | -0.058 | -0.012 | -0.077 | -0.109 | 0.051 |
| CD56 | Fibroblast | yes | -0.006 | 0.029 | -0.081 | -0.088 | 0.061 |
| CD56 | NK | yes | 0.478 | 0.442 | 0.366 | 0.362 | 0.292 |
| CD56 | T cell | yes | -0.011 | 0.065 | 0.057 | 0.057 | 0.079 |
| CD68 | Fibroblast | yes | 0.351 | 0.351 | 0.307 | 0.298 | 0.245 |
| CD68 | Myeloid | yes | 0.529 | 0.513 | 0.394 | 0.384 | 0.322 |
| CD8a | T cell | yes | 0.672 | 0.657 | 0.609 | 0.579 | 0.707 |
| HLA-DR | B cell | no | 0.689 | 0.692 | 0.545 | 0.544 |  |
| HLA-DR | Endothelial | no | 0.498 | 0.521 | 0.288 | 0.275 |  |
| HLA-DR | Myeloid | no | 0.657 | 0.657 | 0.542 | 0.496 |  |

Overall Spearman is inflated by cell identity; the within cell type numbers are the headline. Full tables and the calibration analysis are in `summary.md` and the CSVs below.

## Files

* `baseline_epochs.csv`
* `bootstrap_ci.csv`
* `calibration_deciles.csv`
* `calibration_retention.csv`
* `calibration_share.csv`
* `fig_calibration.png`
* `fig_calibration_cvae.png`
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
* `noninferiority.csv`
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
