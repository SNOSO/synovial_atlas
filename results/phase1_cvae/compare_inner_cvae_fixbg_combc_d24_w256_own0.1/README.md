# Phase 1 benchmark (donor_k5, run inner_e1000)

Generated 2026-11-13 by `phase1/evaluate.py` at commit `unknown`.

## What was run

* **Reference:** AMP phase 2 synovial CITE-seq, 270,422 held out cells scored, 46 antibodies (η² ≥ 0.2).
* **Genes:** RNA restricted to the Xenium panel (`output-XETG00230__0086328__100153F1S__20260523__202324/gene_panel.json`, `output-XETG00230__0086325__PSRGEN_051_023PA4__20260523__202324/gene_panel.json`): 5009 of 5015 panel genes found in the reference (31 through an older symbol; missing: DLEU1, H19, SNHG1, SNHG11, SNHG17, SOX2-OT).
* **Splits:** 5 folds of whole donors, stratified by CTAP; repeat biopsies grouped with their originals (BRI-629 with BRI-627, BRI-633R with BRI-631, BRI-637R with BRI-635). test_fold: 73 samples from 70 donors; train_only_OA: 9 samples from 9 donors.
* **OA samples** (never in a test fold; role `train_only_OA`): BRI-399, BRI-438, BRI-442, BRI-456, BRI-477, BRI-487, BRI-517, BRI-587, BRI-609.
* **Model:** totalVI (scvi-tools 1.4.1, torch 2.4.0+cu121) on raw protein counts, batch key `sequencing_pool`, 20 latent dimensions, up to 1000 epochs with early stopping. Held out donors mapped with scArches (protein hidden, one query batch per pool), protein predicted from RNA only as the mean of 25 posterior samples.
* **Baselines:** RNA of the encoding gene (log normalized, NaN when the gene is not on the panel); mean CLR protein per `cluster_number` from training donors, using the annotated cluster (`state_mean`) and the cluster transferred from the RNA latent (`state_mean_pred`).
* **Second method:** `knn_mean`, the mean measured CLR protein of the 30 nearest training cells in totalVI's latent space, with the spread across those neighbors as its uncertainty. It is evaluated on equal terms with totalVI (gate, intervals, calibration).
* **Metric:** Spearman per protein against measured CLR protein: overall, within lineage, within each `cell_type`, within each `cluster_number`, and within cell type by CTAP.

| fold | test donors | test cells | train donors | train cells | epochs (ref, query) |
|---|---|---|---|---|---|
| 0 | 14 | 41,652 | 65 | 272,359 | 572, 411 |
| 1 | 14 | 50,270 | 65 | 263,741 | 450, 377 |
| 2 | 14 | 59,369 | 65 | 254,642 | 436, 360 |
| 3 | 14 | 57,825 | 65 | 256,186 | 583, 322 |
| 4 | 14 | 61,306 | 65 | 252,705 | 492, 316 |

## Headline

Gate, the method beats the cluster mean within T and B cells:

* **totalvi:** against the annotated cluster mean **PASSED**, against the transferred cluster mean **PASSED**
* **knn_mean:** against the annotated cluster mean **PASSED**, against the transferred cluster mean **PASSED**
* **cvae:** against the annotated cluster mean **PASSED**, against the transferred cluster mean **PASSED**

Median Spearman across proteins (within cell type, proteins expressed in the type), and overall with all cells pooled:

| method | immune | stromal | overall |
|---|---|---|---|
| totalvi | 0.525 | 0.365 | 0.516 |
| knn_mean | 0.523 | 0.352 | 0.542 |
| state_mean | 0.394 | 0.136 | 0.532 |
| state_mean_pred | 0.371 | 0.143 | 0.531 |
| rna | 0.318 | 0.191 | 0.429 |

## Gain over the annotated cluster mean, T and B cells

Paired bootstrap over held out donors (method and baseline scored on the same resampled donors); `gain` means the 95% interval of the difference is above zero, `loss` below, `unclear` crosses zero. `gain_ci.csv` has the same against the transferred cluster mean.

| cell type | protein | method | Spearman | cluster mean | gain | 95% interval | verdict |
|---|---|---|---|---|---|---|---|
| B cell | CD19 | totalvi | 0.403 | 0.295 | +0.107 | +0.055 to +0.154 | gain |
| B cell | CD19 | knn_mean | 0.393 | 0.295 | +0.098 | +0.067 to +0.129 | gain |
| B cell | CD19 | cvae | 0.464 | 0.295 | +0.168 | +0.111 to +0.220 | gain |
| B cell | CD192 | totalvi | 0.413 | 0.413 | -0.001 | -0.030 to +0.023 | unclear |
| B cell | CD192 | knn_mean | 0.417 | 0.413 | +0.004 | -0.010 to +0.019 | unclear |
| B cell | CD192 | cvae | 0.413 | 0.413 | -0.000 | -0.043 to +0.038 | unclear |
| B cell | CD1c | totalvi | 0.465 | 0.422 | +0.043 | +0.017 to +0.077 | gain |
| B cell | CD1c | knn_mean | 0.456 | 0.422 | +0.034 | +0.015 to +0.056 | gain |
| B cell | CD1c | cvae | 0.475 | 0.422 | +0.053 | +0.031 to +0.076 | gain |
| B cell | CD20 | totalvi | 0.716 | 0.685 | +0.031 | -0.008 to +0.078 | unclear |
| B cell | CD20 | knn_mean | 0.738 | 0.685 | +0.053 | +0.023 to +0.088 | gain |
| B cell | CD20 | cvae | 0.741 | 0.685 | +0.057 | +0.022 to +0.095 | gain |
| B cell | CD21 | totalvi | 0.655 | 0.492 | +0.164 | +0.097 to +0.256 | gain |
| B cell | CD21 | knn_mean | 0.637 | 0.492 | +0.145 | +0.095 to +0.200 | gain |
| B cell | CD21 | cvae | 0.658 | 0.492 | +0.167 | +0.111 to +0.235 | gain |
| B cell | CD24 | totalvi | 0.675 | 0.638 | +0.037 | +0.006 to +0.073 | gain |
| B cell | CD24 | knn_mean | 0.709 | 0.638 | +0.071 | +0.040 to +0.099 | gain |
| B cell | CD24 | cvae | 0.701 | 0.638 | +0.063 | +0.030 to +0.097 | gain |
| B cell | CD27(LG.3A10) | totalvi | 0.574 | 0.442 | +0.132 | +0.093 to +0.169 | gain |
| B cell | CD27(LG.3A10) | knn_mean | 0.587 | 0.442 | +0.145 | +0.099 to +0.187 | gain |
| B cell | CD27(LG.3A10) | cvae | 0.605 | 0.442 | +0.163 | +0.106 to +0.220 | gain |
| B cell | CD31 | totalvi | 0.763 | 0.723 | +0.040 | +0.020 to +0.066 | gain |
| B cell | CD31 | knn_mean | 0.752 | 0.723 | +0.029 | +0.014 to +0.046 | gain |
| B cell | CD31 | cvae | 0.763 | 0.723 | +0.040 | +0.008 to +0.078 | gain |
| B cell | CD38(HIT2) | totalvi | 0.758 | 0.710 | +0.049 | +0.025 to +0.079 | gain |
| B cell | CD38(HIT2) | knn_mean | 0.753 | 0.710 | +0.043 | +0.026 to +0.073 | gain |
| B cell | CD38(HIT2) | cvae | 0.766 | 0.710 | +0.056 | +0.039 to +0.081 | gain |
| B cell | CD45(2D1) | totalvi | 0.449 | 0.222 | +0.227 | +0.144 to +0.343 | gain |
| B cell | CD45(2D1) | knn_mean | 0.419 | 0.222 | +0.197 | +0.146 to +0.272 | gain |
| B cell | CD45(2D1) | cvae | 0.481 | 0.222 | +0.259 | +0.173 to +0.393 | gain |
| B cell | CD45RA | totalvi | 0.734 | 0.609 | +0.125 | +0.090 to +0.188 | gain |
| B cell | CD45RA | knn_mean | 0.726 | 0.609 | +0.117 | +0.073 to +0.179 | gain |
| B cell | CD45RA | cvae | 0.756 | 0.609 | +0.147 | +0.094 to +0.222 | gain |
| B cell | CD55 | totalvi | 0.468 | 0.383 | +0.085 | +0.061 to +0.108 | gain |
| B cell | CD55 | knn_mean | 0.484 | 0.383 | +0.101 | +0.075 to +0.132 | gain |
| B cell | CD55 | cvae | 0.507 | 0.383 | +0.125 | +0.093 to +0.153 | gain |
| B cell | CD56 | totalvi | -0.036 | -0.077 | +0.041 | -0.105 to +0.165 | unclear |
| B cell | CD56 | knn_mean | -0.019 | -0.077 | +0.058 | -0.031 to +0.143 | unclear |
| B cell | CD56 | cvae | -0.016 | -0.077 | +0.061 | -0.070 to +0.195 | unclear |
| B cell | CD69 | totalvi | 0.407 | 0.318 | +0.089 | +0.029 to +0.150 | gain |
| B cell | CD69 | knn_mean | 0.373 | 0.318 | +0.055 | +0.017 to +0.091 | gain |
| B cell | CD69 | cvae | 0.420 | 0.318 | +0.101 | +0.068 to +0.135 | gain |
| B cell | HLA-DR | totalvi | 0.691 | 0.545 | +0.145 | +0.088 to +0.234 | gain |
| B cell | HLA-DR | knn_mean | 0.684 | 0.545 | +0.139 | +0.090 to +0.208 | gain |
| B cell | HLA-DR | cvae | 0.750 | 0.545 | +0.205 | +0.149 to +0.276 | gain |
| T cell | CD127 | totalvi | 0.657 | 0.564 | +0.093 | +0.068 to +0.110 | gain |
| T cell | CD127 | knn_mean | 0.655 | 0.564 | +0.091 | +0.069 to +0.108 | gain |
| T cell | CD127 | cvae | 0.650 | 0.564 | +0.086 | +0.062 to +0.107 | gain |
| T cell | CD195 | totalvi | 0.488 | 0.385 | +0.102 | +0.087 to +0.122 | gain |
| T cell | CD195 | knn_mean | 0.499 | 0.385 | +0.113 | +0.101 to +0.127 | gain |
| T cell | CD195 | cvae | 0.483 | 0.385 | +0.097 | +0.073 to +0.117 | gain |
| T cell | CD27(LG.3A10) | totalvi | 0.504 | 0.339 | +0.165 | +0.130 to +0.198 | gain |
| T cell | CD27(LG.3A10) | knn_mean | 0.491 | 0.339 | +0.152 | +0.112 to +0.179 | gain |
| T cell | CD27(LG.3A10) | cvae | 0.522 | 0.339 | +0.183 | +0.145 to +0.212 | gain |
| T cell | CD278 | totalvi | 0.498 | 0.375 | +0.123 | +0.081 to +0.156 | gain |
| T cell | CD278 | knn_mean | 0.487 | 0.375 | +0.112 | +0.086 to +0.134 | gain |
| T cell | CD278 | cvae | 0.534 | 0.375 | +0.159 | +0.134 to +0.180 | gain |
| T cell | CD279 | totalvi | 0.661 | 0.509 | +0.152 | +0.118 to +0.179 | gain |
| T cell | CD279 | knn_mean | 0.646 | 0.509 | +0.137 | +0.112 to +0.156 | gain |
| T cell | CD279 | cvae | 0.689 | 0.509 | +0.180 | +0.147 to +0.201 | gain |
| T cell | CD3 | totalvi | 0.255 | 0.160 | +0.095 | +0.019 to +0.154 | gain |
| T cell | CD3 | knn_mean | 0.246 | 0.160 | +0.085 | +0.046 to +0.115 | gain |
| T cell | CD3 | cvae | 0.330 | 0.160 | +0.170 | +0.112 to +0.211 | gain |
| T cell | CD314 | totalvi | 0.548 | 0.473 | +0.075 | +0.045 to +0.101 | gain |
| T cell | CD314 | knn_mean | 0.527 | 0.473 | +0.054 | +0.031 to +0.074 | gain |
| T cell | CD314 | cvae | 0.555 | 0.473 | +0.082 | +0.052 to +0.110 | gain |
| T cell | CD4 | totalvi | 0.732 | 0.634 | +0.098 | +0.079 to +0.125 | gain |
| T cell | CD4 | knn_mean | 0.714 | 0.634 | +0.081 | +0.062 to +0.099 | gain |
| T cell | CD4 | cvae | 0.739 | 0.634 | +0.105 | +0.082 to +0.127 | gain |
| T cell | CD44 | totalvi | 0.577 | 0.340 | +0.237 | +0.184 to +0.283 | gain |
| T cell | CD44 | knn_mean | 0.565 | 0.340 | +0.225 | +0.186 to +0.264 | gain |
| T cell | CD44 | cvae | 0.603 | 0.340 | +0.263 | +0.217 to +0.304 | gain |
| T cell | CD45(2D1) | totalvi | 0.437 | 0.225 | +0.212 | +0.134 to +0.283 | gain |
| T cell | CD45(2D1) | knn_mean | 0.380 | 0.225 | +0.155 | +0.109 to +0.192 | gain |
| T cell | CD45(2D1) | cvae | 0.451 | 0.225 | +0.225 | +0.170 to +0.268 | gain |
| T cell | CD45RO | totalvi | 0.602 | 0.466 | +0.136 | +0.094 to +0.165 | gain |
| T cell | CD45RO | knn_mean | 0.589 | 0.466 | +0.123 | +0.095 to +0.143 | gain |
| T cell | CD45RO | cvae | 0.635 | 0.466 | +0.169 | +0.137 to +0.197 | gain |
| T cell | CD56 | totalvi | 0.015 | 0.057 | -0.043 | -0.127 to +0.033 | unclear |
| T cell | CD56 | knn_mean | 0.058 | 0.057 | +0.000 | -0.034 to +0.030 | unclear |
| T cell | CD56 | cvae | 0.030 | 0.057 | -0.027 | -0.077 to +0.023 | unclear |
| T cell | CD69 | totalvi | 0.402 | 0.244 | +0.158 | +0.112 to +0.205 | gain |
| T cell | CD69 | knn_mean | 0.356 | 0.244 | +0.112 | +0.071 to +0.148 | gain |
| T cell | CD69 | cvae | 0.435 | 0.244 | +0.191 | +0.144 to +0.234 | gain |
| T cell | CD8a | totalvi | 0.665 | 0.609 | +0.057 | +0.033 to +0.076 | gain |
| T cell | CD8a | knn_mean | 0.653 | 0.609 | +0.045 | +0.024 to +0.058 | gain |
| T cell | CD8a | cvae | 0.683 | 0.609 | +0.075 | +0.052 to +0.091 | gain |

## Method choice for the atlas, per lineage

Within cell type Spearman averaged over the lineage's cell types that express the protein (weighted by cells). `pick` is the better of totalVI and the neighbor mean; `clear` means the paired donor interval of their difference excludes zero, otherwise they tie. `vs cluster mean` is the pick against the annotated cluster mean. Per cell type picks are in `method_choice.csv`. The picks are made on this benchmark, so the phase 2 COMET comparison is their independent test.

| lineage | protein | totalvi | knn_mean | cluster mean | totalvi minus knn (95%) | pick | clear | vs cluster mean |
|---|---|---|---|---|---|---|---|---|
| immune | CD107a | 0.695 | 0.685 | 0.557 | +0.010 (-0.001 to +0.020) | totalvi | tie | gain |
| immune | CD112 | 0.471 | 0.527 | 0.228 | -0.056 (-0.082 to -0.027) | knn_mean | yes | gain |
| immune | CD11b | 0.541 | 0.550 | 0.338 | -0.009 (-0.051 to +0.029) | knn_mean | tie | gain |
| immune | CD11c | 0.641 | 0.669 | 0.420 | -0.028 (-0.050 to -0.008) | knn_mean | yes | gain |
| immune | CD127 | 0.657 | 0.655 | 0.564 | +0.002 (-0.005 to +0.010) | totalvi | tie | gain |
| immune | CD14 | 0.532 | 0.494 | 0.386 | +0.037 (+0.010 to +0.073) | totalvi | yes | gain |
| immune | CD141 | 0.304 | 0.406 | 0.123 | -0.102 (-0.165 to -0.026) | knn_mean | yes | gain |
| immune | CD155 | 0.297 | 0.296 | 0.163 | +0.001 (-0.030 to +0.032) | totalvi | tie | gain |
| immune | CD16 | 0.259 | 0.303 | 0.121 | -0.045 (-0.075 to -0.012) | knn_mean | yes | gain |
| immune | CD163 | 0.685 | 0.663 | 0.469 | +0.022 (+0.002 to +0.037) | totalvi | yes | gain |
| immune | CD19 | 0.403 | 0.393 | 0.295 | +0.010 (-0.020 to +0.037) | totalvi | tie | gain |
| immune | CD192 | 0.521 | 0.552 | 0.478 | -0.031 (-0.049 to -0.009) | knn_mean | yes | gain |
| immune | CD195 | 0.488 | 0.499 | 0.385 | -0.011 (-0.019 to -0.003) | knn_mean | yes | gain |
| immune | CD1c | 0.392 | 0.421 | 0.381 | -0.029 (-0.040 to -0.018) | knn_mean | yes | gain |
| immune | CD20 | 0.716 | 0.738 | 0.685 | -0.022 (-0.043 to -0.003) | knn_mean | yes | gain |
| immune | CD206 | 0.763 | 0.750 | 0.583 | +0.013 (+0.000 to +0.027) | totalvi | yes | gain |
| immune | CD21 | 0.655 | 0.637 | 0.492 | +0.019 (-0.003 to +0.044) | totalvi | tie | gain |
| immune | CD24 | 0.675 | 0.709 | 0.638 | -0.034 (-0.060 to -0.009) | knn_mean | yes | gain |
| immune | CD27(LG.3A10) | 0.521 | 0.514 | 0.363 | +0.007 (-0.013 to +0.036) | totalvi | tie | gain |
| immune | CD278 | 0.498 | 0.487 | 0.375 | +0.011 (-0.006 to +0.032) | totalvi | tie | gain |
| immune | CD279 | 0.661 | 0.646 | 0.509 | +0.015 (+0.004 to +0.028) | totalvi | yes | gain |
| immune | CD3 | 0.255 | 0.246 | 0.160 | +0.010 (-0.043 to +0.071) | totalvi | tie | gain |
| immune | CD31 | 0.521 | 0.543 | 0.369 | -0.022 (-0.060 to +0.010) | knn_mean | tie | gain |
| immune | CD314 | 0.529 | 0.512 | 0.459 | +0.017 (-0.006 to +0.036) | totalvi | tie | gain |
| immune | CD38(HIT2) | 0.532 | 0.545 | 0.311 | -0.013 (-0.037 to +0.010) | knn_mean | tie | gain |
| immune | CD4 | 0.732 | 0.714 | 0.634 | +0.017 (+0.002 to +0.038) | totalvi | yes | gain |
| immune | CD44 | 0.625 | 0.616 | 0.373 | +0.009 (-0.007 to +0.029) | totalvi | tie | gain |
| immune | CD45(2D1) | 0.459 | 0.444 | 0.256 | +0.015 (-0.011 to +0.052) | totalvi | tie | gain |
| immune | CD45RA | 0.664 | 0.659 | 0.562 | +0.006 (-0.015 to +0.024) | totalvi | tie | gain |
| immune | CD45RO | 0.563 | 0.553 | 0.401 | +0.010 (-0.000 to +0.022) | totalvi | tie | gain |
| immune | CD55 | 0.586 | 0.615 | 0.421 | -0.029 (-0.048 to -0.008) | knn_mean | yes | gain |
| immune | CD56 | 0.033 | 0.066 | 0.048 | -0.033 (-0.075 to +0.013) | knn_mean | tie | unclear |
| immune | CD64 | 0.674 | 0.690 | 0.346 | -0.016 (-0.051 to +0.015) | knn_mean | tie | gain |
| immune | CD68 | 0.525 | 0.527 | 0.394 | -0.002 (-0.011 to +0.008) | knn_mean | tie | gain |
| immune | CD69 | 0.412 | 0.369 | 0.275 | +0.042 (+0.005 to +0.086) | totalvi | yes | gain |
| immune | CD86 | 0.486 | 0.523 | 0.362 | -0.036 (-0.062 to -0.014) | knn_mean | yes | gain |
| immune | CD8a | 0.665 | 0.653 | 0.609 | +0.012 (+0.003 to +0.023) | totalvi | yes | gain |
| immune | FR-beta | 0.864 | 0.857 | 0.730 | +0.006 (+0.001 to +0.013) | totalvi | yes | gain |
| immune | HLA-DR | 0.695 | 0.679 | 0.543 | +0.017 (+0.006 to +0.028) | totalvi | yes | gain |
| stromal | CD107a | 0.338 | 0.296 | 0.107 | +0.042 (-0.003 to +0.072) | totalvi | tie | gain |
| stromal | CD112 | 0.321 | 0.309 | -0.035 | +0.012 (-0.043 to +0.073) | totalvi | tie | gain |
| stromal | CD141 | 0.385 | 0.324 | 0.065 | +0.061 (-0.013 to +0.134) | totalvi | tie | gain |
| stromal | CD144 | 0.298 | 0.320 | 0.130 | -0.022 (-0.091 to +0.032) | knn_mean | tie | gain |
| stromal | CD146 | 0.483 | 0.459 | 0.135 | +0.025 (-0.038 to +0.077) | totalvi | tie | gain |
| stromal | CD155 | 0.309 | 0.322 | 0.138 | -0.012 (-0.061 to +0.040) | knn_mean | tie | gain |
| stromal | CD304 | 0.094 | 0.059 | -0.022 | +0.035 (-0.022 to +0.093) | totalvi | tie | gain |
| stromal | CD31 | 0.319 | 0.296 | -0.053 | +0.023 (-0.053 to +0.086) | totalvi | tie | gain |
| stromal | CD34 | 0.692 | 0.681 | 0.478 | +0.011 (-0.011 to +0.032) | totalvi | tie | gain |
| stromal | CD44 | 0.603 | 0.541 | 0.356 | +0.062 (+0.026 to +0.099) | totalvi | yes | gain |
| stromal | CD55 | 0.616 | 0.591 | 0.398 | +0.026 (+0.011 to +0.037) | totalvi | yes | gain |
| stromal | CD56 | -0.038 | 0.012 | -0.081 | -0.050 (-0.132 to +0.034) | knn_mean | tie | gain |
| stromal | CD68 | 0.329 | 0.350 | 0.307 | -0.021 (-0.056 to +0.012) | knn_mean | tie | gain |
| stromal | CD90 | 0.761 | 0.730 | 0.437 | +0.031 (+0.016 to +0.043) | totalvi | yes | gain |
| stromal | EGFR | 0.259 | 0.201 | 0.106 | +0.058 (+0.010 to +0.094) | totalvi | yes | gain |
| stromal | HLA-DR | 0.549 | 0.511 | 0.288 | +0.038 (+0.000 to +0.090) | totalvi | yes | gain |
| stromal | Podoplanin | 0.645 | 0.576 | 0.348 | +0.069 (+0.033 to +0.100) | totalvi | yes | gain |

## COMET SeqIF overlap proteins

The proteins phase 2 can validate on the PsA slides, within each cell type that expresses them. `rna` is blank when the encoding gene is not on the Xenium panel.

| protein | cell type | gene on panel | totalvi | knn_mean | state_mean | state_mean_pred | rna |
|---|---|---|---|---|---|---|---|
| CD14 | Myeloid | yes | 0.532 | 0.494 | 0.386 | 0.373 | 0.386 |
| CD20 | B cell | yes | 0.716 | 0.738 | 0.685 | 0.680 | 0.688 |
| CD3 | T cell | yes | 0.255 | 0.246 | 0.160 | 0.111 | 0.041 |
| CD31 | B cell | yes | 0.763 | 0.752 | 0.723 | 0.729 | 0.684 |
| CD31 | Endothelial | yes | 0.319 | 0.296 | -0.053 | -0.055 | 0.100 |
| CD31 | Myeloid | yes | 0.422 | 0.458 | 0.224 | 0.217 | 0.239 |
| CD4 | T cell | yes | 0.732 | 0.714 | 0.634 | 0.627 | 0.445 |
| CD45(2D1) | B cell | no | 0.449 | 0.419 | 0.222 | 0.213 |  |
| CD45(2D1) | Myeloid | no | 0.505 | 0.550 | 0.301 | 0.307 |  |
| CD45(2D1) | NK | no | 0.351 | 0.357 | 0.327 | 0.285 |  |
| CD45(2D1) | T cell | no | 0.437 | 0.380 | 0.225 | 0.221 |  |
| CD56 | B cell | yes | -0.036 | -0.019 | -0.077 | -0.111 | 0.051 |
| CD56 | Fibroblast | yes | -0.038 | 0.012 | -0.081 | -0.089 | 0.061 |
| CD56 | NK | yes | 0.474 | 0.447 | 0.366 | 0.353 | 0.292 |
| CD56 | T cell | yes | 0.015 | 0.058 | 0.057 | 0.056 | 0.079 |
| CD68 | Fibroblast | yes | 0.329 | 0.350 | 0.307 | 0.300 | 0.245 |
| CD68 | Myeloid | yes | 0.525 | 0.527 | 0.394 | 0.381 | 0.322 |
| CD8a | T cell | yes | 0.665 | 0.653 | 0.609 | 0.573 | 0.707 |
| HLA-DR | B cell | no | 0.691 | 0.684 | 0.545 | 0.546 |  |
| HLA-DR | Endothelial | no | 0.549 | 0.511 | 0.288 | 0.289 |  |
| HLA-DR | Myeloid | no | 0.697 | 0.676 | 0.542 | 0.509 |  |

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
