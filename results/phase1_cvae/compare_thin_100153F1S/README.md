# Phase 1 benchmark (donor_k5, run thin_100153F1S)

Generated 2026-11-13 by `phase1/evaluate.py` at commit `unknown`.

## What was run

* **Reference:** AMP phase 2 synovial CITE-seq, 270,422 held out cells scored, 46 antibodies (η² ≥ 0.2).
* **Genes:** RNA restricted to the Xenium panel (`output-XETG00230__0086328__100153F1S__20260523__202324/gene_panel.json`, `output-XETG00230__0086325__PSRGEN_051_023PA4__20260523__202324/gene_panel.json`): 5009 of 5015 panel genes found in the reference (31 through an older symbol; missing: DLEU1, H19, SNHG1, SNHG11, SNHG17, SOX2-OT).
* **Splits:** 5 folds of whole donors, stratified by CTAP; repeat biopsies grouped with their originals (BRI-629 with BRI-627, BRI-633R with BRI-631, BRI-637R with BRI-635). test_fold: 73 samples from 70 donors; train_only_OA: 9 samples from 9 donors.
* **OA samples** (never in a test fold; role `train_only_OA`): BRI-399, BRI-438, BRI-442, BRI-456, BRI-477, BRI-487, BRI-517, BRI-587, BRI-609.
* **Thinned to Xenium slide 100153F1S:** held out RNA thinned to that slide's depth and per gene detection before mapping. Per fold, median transcripts per cell went 1302 to 462; 1144 to 462; 1242 to 462; 1074 to 462; 1172 to 462 (slide median 462), median genes per cell to 338, 337, 339, 342, 342 (slide 341); cells that could not reach their target depth: 0.0%, 0.0%, 0.0%, 0.1%, 0.0%. The reference model is unchanged.
* **Reference model reused** from `donor_k5`; only the query mapping was rerun.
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
| totalvi | 0.461 | 0.305 | 0.480 |
| knn_mean | 0.458 | 0.292 | 0.536 |
| state_mean | 0.394 | 0.136 | 0.532 |
| state_mean_pred | 0.348 | 0.126 | 0.525 |
| rna | 0.254 | 0.124 | 0.366 |

## Gain over the annotated cluster mean, T and B cells

Paired bootstrap over held out donors (method and baseline scored on the same resampled donors); `gain` means the 95% interval of the difference is above zero, `loss` below, `unclear` crosses zero. `gain_ci.csv` has the same against the transferred cluster mean.

| cell type | protein | method | Spearman | cluster mean | gain | 95% interval | verdict |
|---|---|---|---|---|---|---|---|
| B cell | CD19 | totalvi | 0.265 | 0.295 | -0.030 | -0.113 to +0.062 | unclear |
| B cell | CD19 | knn_mean | 0.336 | 0.295 | +0.040 | +0.003 to +0.087 | gain |
| B cell | CD19 | cvae | 0.346 | 0.295 | +0.051 | -0.034 to +0.129 | unclear |
| B cell | CD192 | totalvi | 0.403 | 0.413 | -0.010 | -0.032 to +0.010 | unclear |
| B cell | CD192 | knn_mean | 0.416 | 0.413 | +0.003 | -0.015 to +0.018 | unclear |
| B cell | CD192 | cvae | 0.416 | 0.413 | +0.003 | -0.035 to +0.039 | unclear |
| B cell | CD1c | totalvi | 0.389 | 0.422 | -0.033 | -0.056 to -0.011 | loss |
| B cell | CD1c | knn_mean | 0.400 | 0.422 | -0.022 | -0.047 to -0.007 | loss |
| B cell | CD1c | cvae | 0.401 | 0.422 | -0.021 | -0.041 to -0.003 | loss |
| B cell | CD20 | totalvi | 0.698 | 0.685 | +0.014 | -0.032 to +0.052 | unclear |
| B cell | CD20 | knn_mean | 0.705 | 0.685 | +0.020 | -0.012 to +0.048 | unclear |
| B cell | CD20 | cvae | 0.714 | 0.685 | +0.029 | -0.011 to +0.068 | unclear |
| B cell | CD21 | totalvi | 0.608 | 0.492 | +0.116 | +0.054 to +0.184 | gain |
| B cell | CD21 | knn_mean | 0.591 | 0.492 | +0.099 | +0.055 to +0.145 | gain |
| B cell | CD21 | cvae | 0.543 | 0.492 | +0.052 | -0.022 to +0.119 | unclear |
| B cell | CD24 | totalvi | 0.641 | 0.638 | +0.003 | -0.037 to +0.026 | unclear |
| B cell | CD24 | knn_mean | 0.661 | 0.638 | +0.024 | -0.009 to +0.045 | unclear |
| B cell | CD24 | cvae | 0.615 | 0.638 | -0.022 | -0.054 to -0.001 | loss |
| B cell | CD27(LG.3A10) | totalvi | 0.540 | 0.442 | +0.098 | +0.050 to +0.128 | gain |
| B cell | CD27(LG.3A10) | knn_mean | 0.543 | 0.442 | +0.101 | +0.052 to +0.139 | gain |
| B cell | CD27(LG.3A10) | cvae | 0.529 | 0.442 | +0.087 | +0.034 to +0.143 | gain |
| B cell | CD31 | totalvi | 0.743 | 0.723 | +0.020 | +0.006 to +0.032 | gain |
| B cell | CD31 | knn_mean | 0.745 | 0.723 | +0.022 | +0.008 to +0.038 | gain |
| B cell | CD31 | cvae | 0.751 | 0.723 | +0.028 | -0.006 to +0.064 | unclear |
| B cell | CD38(HIT2) | totalvi | 0.724 | 0.710 | +0.015 | -0.005 to +0.044 | unclear |
| B cell | CD38(HIT2) | knn_mean | 0.738 | 0.710 | +0.028 | +0.013 to +0.049 | gain |
| B cell | CD38(HIT2) | cvae | 0.738 | 0.710 | +0.028 | +0.016 to +0.045 | gain |
| B cell | CD45(2D1) | totalvi | 0.274 | 0.222 | +0.052 | -0.024 to +0.120 | unclear |
| B cell | CD45(2D1) | knn_mean | 0.299 | 0.222 | +0.077 | +0.033 to +0.128 | gain |
| B cell | CD45(2D1) | cvae | 0.341 | 0.222 | +0.119 | +0.006 to +0.266 | gain |
| B cell | CD45RA | totalvi | 0.697 | 0.609 | +0.088 | +0.060 to +0.126 | gain |
| B cell | CD45RA | knn_mean | 0.674 | 0.609 | +0.065 | +0.032 to +0.107 | gain |
| B cell | CD45RA | cvae | 0.714 | 0.609 | +0.105 | +0.057 to +0.173 | gain |
| B cell | CD55 | totalvi | 0.429 | 0.383 | +0.047 | +0.018 to +0.072 | gain |
| B cell | CD55 | knn_mean | 0.432 | 0.383 | +0.049 | +0.023 to +0.076 | gain |
| B cell | CD55 | cvae | 0.432 | 0.383 | +0.049 | +0.012 to +0.084 | gain |
| B cell | CD56 | totalvi | -0.070 | -0.077 | +0.007 | -0.109 to +0.120 | unclear |
| B cell | CD56 | knn_mean | 0.019 | -0.077 | +0.096 | +0.015 to +0.171 | gain |
| B cell | CD56 | cvae | 0.021 | -0.077 | +0.098 | -0.035 to +0.228 | unclear |
| B cell | CD69 | totalvi | 0.346 | 0.318 | +0.027 | -0.023 to +0.072 | unclear |
| B cell | CD69 | knn_mean | 0.348 | 0.318 | +0.030 | +0.004 to +0.048 | gain |
| B cell | CD69 | cvae | 0.402 | 0.318 | +0.083 | +0.043 to +0.124 | gain |
| B cell | HLA-DR | totalvi | 0.657 | 0.545 | +0.112 | +0.061 to +0.178 | gain |
| B cell | HLA-DR | knn_mean | 0.659 | 0.545 | +0.113 | +0.067 to +0.178 | gain |
| B cell | HLA-DR | cvae | 0.694 | 0.545 | +0.148 | +0.092 to +0.220 | gain |
| T cell | CD127 | totalvi | 0.599 | 0.564 | +0.035 | +0.008 to +0.055 | gain |
| T cell | CD127 | knn_mean | 0.583 | 0.564 | +0.019 | -0.008 to +0.038 | unclear |
| T cell | CD127 | cvae | 0.535 | 0.564 | -0.029 | -0.057 to -0.007 | loss |
| T cell | CD195 | totalvi | 0.450 | 0.385 | +0.065 | +0.046 to +0.082 | gain |
| T cell | CD195 | knn_mean | 0.451 | 0.385 | +0.066 | +0.052 to +0.079 | gain |
| T cell | CD195 | cvae | 0.343 | 0.385 | -0.043 | -0.069 to -0.021 | loss |
| T cell | CD27(LG.3A10) | totalvi | 0.444 | 0.339 | +0.105 | +0.056 to +0.131 | gain |
| T cell | CD27(LG.3A10) | knn_mean | 0.421 | 0.339 | +0.083 | +0.036 to +0.109 | gain |
| T cell | CD27(LG.3A10) | cvae | 0.350 | 0.339 | +0.011 | -0.030 to +0.052 | unclear |
| T cell | CD278 | totalvi | 0.196 | 0.375 | -0.179 | -0.321 to -0.028 | loss |
| T cell | CD278 | knn_mean | 0.424 | 0.375 | +0.049 | +0.020 to +0.070 | gain |
| T cell | CD278 | cvae | 0.406 | 0.375 | +0.031 | +0.006 to +0.058 | gain |
| T cell | CD279 | totalvi | 0.584 | 0.509 | +0.075 | +0.046 to +0.105 | gain |
| T cell | CD279 | knn_mean | 0.586 | 0.509 | +0.077 | +0.053 to +0.097 | gain |
| T cell | CD279 | cvae | 0.555 | 0.509 | +0.046 | +0.015 to +0.070 | gain |
| T cell | CD3 | totalvi | 0.209 | 0.160 | +0.049 | -0.006 to +0.092 | unclear |
| T cell | CD3 | knn_mean | 0.167 | 0.160 | +0.007 | -0.039 to +0.039 | unclear |
| T cell | CD3 | cvae | 0.220 | 0.160 | +0.060 | +0.003 to +0.105 | gain |
| T cell | CD314 | totalvi | 0.532 | 0.473 | +0.059 | +0.028 to +0.087 | gain |
| T cell | CD314 | knn_mean | 0.502 | 0.473 | +0.029 | +0.005 to +0.052 | gain |
| T cell | CD314 | cvae | 0.498 | 0.473 | +0.025 | -0.008 to +0.058 | unclear |
| T cell | CD4 | totalvi | 0.699 | 0.634 | +0.065 | +0.045 to +0.082 | gain |
| T cell | CD4 | knn_mean | 0.660 | 0.634 | +0.026 | +0.010 to +0.039 | gain |
| T cell | CD4 | cvae | 0.662 | 0.634 | +0.029 | -0.001 to +0.056 | unclear |
| T cell | CD44 | totalvi | 0.465 | 0.340 | +0.125 | +0.085 to +0.173 | gain |
| T cell | CD44 | knn_mean | 0.427 | 0.340 | +0.087 | +0.059 to +0.121 | gain |
| T cell | CD44 | cvae | 0.441 | 0.340 | +0.101 | +0.043 to +0.153 | gain |
| T cell | CD45(2D1) | totalvi | 0.325 | 0.225 | +0.099 | +0.044 to +0.142 | gain |
| T cell | CD45(2D1) | knn_mean | 0.265 | 0.225 | +0.039 | -0.001 to +0.067 | unclear |
| T cell | CD45(2D1) | cvae | 0.347 | 0.225 | +0.121 | +0.066 to +0.186 | gain |
| T cell | CD45RO | totalvi | 0.515 | 0.466 | +0.049 | +0.012 to +0.071 | gain |
| T cell | CD45RO | knn_mean | 0.494 | 0.466 | +0.028 | +0.003 to +0.045 | gain |
| T cell | CD45RO | cvae | 0.477 | 0.466 | +0.011 | -0.024 to +0.044 | unclear |
| T cell | CD56 | totalvi | -0.014 | 0.057 | -0.071 | -0.159 to +0.008 | unclear |
| T cell | CD56 | knn_mean | 0.068 | 0.057 | +0.011 | -0.021 to +0.047 | unclear |
| T cell | CD56 | cvae | 0.016 | 0.057 | -0.041 | -0.080 to -0.000 | loss |
| T cell | CD69 | totalvi | 0.329 | 0.244 | +0.085 | +0.047 to +0.124 | gain |
| T cell | CD69 | knn_mean | 0.311 | 0.244 | +0.067 | +0.040 to +0.094 | gain |
| T cell | CD69 | cvae | 0.309 | 0.244 | +0.065 | +0.019 to +0.110 | gain |
| T cell | CD8a | totalvi | 0.624 | 0.609 | +0.016 | -0.006 to +0.041 | unclear |
| T cell | CD8a | knn_mean | 0.606 | 0.609 | -0.003 | -0.026 to +0.017 | unclear |
| T cell | CD8a | cvae | 0.612 | 0.609 | +0.004 | -0.017 to +0.018 | unclear |

## Method choice for the atlas, per lineage

Within cell type Spearman averaged over the lineage's cell types that express the protein (weighted by cells). `pick` is the better of totalVI and the neighbor mean; `clear` means the paired donor interval of their difference excludes zero, otherwise they tie. `vs cluster mean` is the pick against the annotated cluster mean. Per cell type picks are in `method_choice.csv`. The picks are made on this benchmark, so the phase 2 COMET comparison is their independent test.

| lineage | protein | totalvi | knn_mean | cluster mean | totalvi minus knn (95%) | pick | clear | vs cluster mean |
|---|---|---|---|---|---|---|---|---|
| immune | CD107a | 0.653 | 0.637 | 0.557 | +0.016 (+0.004 to +0.028) | totalvi | yes | gain |
| immune | CD112 | 0.461 | 0.508 | 0.228 | -0.047 (-0.075 to -0.017) | knn_mean | yes | gain |
| immune | CD11b | 0.471 | 0.492 | 0.338 | -0.021 (-0.068 to +0.015) | knn_mean | tie | gain |
| immune | CD11c | 0.570 | 0.628 | 0.420 | -0.058 (-0.082 to -0.034) | knn_mean | yes | gain |
| immune | CD127 | 0.599 | 0.583 | 0.564 | +0.016 (+0.003 to +0.026) | totalvi | yes | gain |
| immune | CD14 | 0.468 | 0.458 | 0.386 | +0.010 (-0.026 to +0.053) | totalvi | tie | gain |
| immune | CD141 | 0.298 | 0.371 | 0.123 | -0.073 (-0.126 to -0.008) | knn_mean | yes | gain |
| immune | CD155 | 0.292 | 0.270 | 0.163 | +0.022 (-0.010 to +0.058) | totalvi | tie | gain |
| immune | CD16 | 0.259 | 0.273 | 0.121 | -0.014 (-0.041 to +0.014) | knn_mean | tie | gain |
| immune | CD163 | 0.678 | 0.641 | 0.469 | +0.037 (+0.021 to +0.052) | totalvi | yes | gain |
| immune | CD19 | 0.265 | 0.336 | 0.295 | -0.070 (-0.150 to -0.007) | knn_mean | yes | unclear |
| immune | CD192 | 0.494 | 0.556 | 0.478 | -0.062 (-0.086 to -0.035) | knn_mean | yes | gain |
| immune | CD195 | 0.450 | 0.451 | 0.385 | -0.001 (-0.012 to +0.007) | knn_mean | tie | gain |
| immune | CD1c | 0.369 | 0.397 | 0.381 | -0.028 (-0.042 to -0.015) | knn_mean | yes | gain |
| immune | CD20 | 0.698 | 0.705 | 0.685 | -0.007 (-0.043 to +0.018) | knn_mean | tie | unclear |
| immune | CD206 | 0.750 | 0.715 | 0.583 | +0.035 (+0.021 to +0.049) | totalvi | yes | gain |
| immune | CD21 | 0.608 | 0.591 | 0.492 | +0.017 (-0.007 to +0.049) | totalvi | tie | gain |
| immune | CD24 | 0.641 | 0.661 | 0.638 | -0.021 (-0.043 to -0.005) | knn_mean | yes | unclear |
| immune | CD27(LG.3A10) | 0.467 | 0.450 | 0.363 | +0.017 (-0.001 to +0.034) | totalvi | tie | gain |
| immune | CD278 | 0.196 | 0.424 | 0.375 | -0.228 (-0.359 to -0.046) | knn_mean | yes | gain |
| immune | CD279 | 0.584 | 0.586 | 0.509 | -0.002 (-0.018 to +0.011) | knn_mean | tie | gain |
| immune | CD3 | 0.209 | 0.167 | 0.160 | +0.041 (+0.012 to +0.077) | totalvi | yes | unclear |
| immune | CD31 | 0.462 | 0.469 | 0.369 | -0.007 (-0.050 to +0.031) | knn_mean | tie | gain |
| immune | CD314 | 0.512 | 0.484 | 0.459 | +0.028 (+0.014 to +0.042) | totalvi | yes | gain |
| immune | CD38(HIT2) | 0.491 | 0.515 | 0.311 | -0.024 (-0.040 to -0.004) | knn_mean | yes | gain |
| immune | CD4 | 0.699 | 0.660 | 0.634 | +0.039 (+0.027 to +0.049) | totalvi | yes | gain |
| immune | CD44 | 0.541 | 0.511 | 0.373 | +0.029 (+0.013 to +0.050) | totalvi | yes | gain |
| immune | CD45(2D1) | 0.334 | 0.333 | 0.256 | +0.002 (-0.024 to +0.032) | totalvi | tie | gain |
| immune | CD45RA | 0.615 | 0.604 | 0.562 | +0.010 (-0.008 to +0.028) | totalvi | tie | gain |
| immune | CD45RO | 0.480 | 0.465 | 0.401 | +0.015 (+0.003 to +0.026) | totalvi | yes | gain |
| immune | CD55 | 0.549 | 0.570 | 0.421 | -0.021 (-0.039 to +0.003) | knn_mean | tie | gain |
| immune | CD56 | 0.003 | 0.076 | 0.048 | -0.073 (-0.127 to -0.011) | knn_mean | yes | gain |
| immune | CD64 | 0.608 | 0.663 | 0.346 | -0.054 (-0.108 to -0.006) | knn_mean | yes | gain |
| immune | CD68 | 0.499 | 0.475 | 0.394 | +0.024 (+0.009 to +0.040) | totalvi | yes | gain |
| immune | CD69 | 0.344 | 0.329 | 0.275 | +0.015 (-0.013 to +0.042) | totalvi | tie | gain |
| immune | CD86 | 0.443 | 0.497 | 0.362 | -0.054 (-0.078 to -0.036) | knn_mean | yes | gain |
| immune | CD8a | 0.624 | 0.606 | 0.609 | +0.019 (+0.007 to +0.031) | totalvi | yes | unclear |
| immune | FR-beta | 0.858 | 0.845 | 0.730 | +0.014 (+0.007 to +0.020) | totalvi | yes | gain |
| immune | HLA-DR | 0.653 | 0.648 | 0.543 | +0.004 (-0.014 to +0.019) | totalvi | tie | gain |
| stromal | CD107a | 0.301 | 0.264 | 0.107 | +0.037 (+0.009 to +0.067) | totalvi | yes | gain |
| stromal | CD112 | 0.211 | 0.181 | -0.035 | +0.030 (+0.003 to +0.061) | totalvi | yes | gain |
| stromal | CD141 | 0.265 | 0.233 | 0.065 | +0.032 (-0.021 to +0.072) | totalvi | tie | gain |
| stromal | CD144 | 0.232 | 0.269 | 0.130 | -0.037 (-0.094 to +0.027) | knn_mean | tie | gain |
| stromal | CD146 | 0.403 | 0.357 | 0.135 | +0.046 (+0.011 to +0.079) | totalvi | yes | gain |
| stromal | CD155 | 0.275 | 0.244 | 0.138 | +0.032 (-0.015 to +0.061) | totalvi | tie | gain |
| stromal | CD304 | 0.088 | 0.053 | -0.022 | +0.035 (-0.034 to +0.093) | totalvi | tie | gain |
| stromal | CD31 | 0.184 | 0.151 | -0.053 | +0.033 (-0.036 to +0.091) | totalvi | tie | gain |
| stromal | CD34 | 0.632 | 0.639 | 0.478 | -0.007 (-0.028 to +0.011) | knn_mean | tie | gain |
| stromal | CD44 | 0.531 | 0.494 | 0.356 | +0.037 (+0.006 to +0.068) | totalvi | yes | gain |
| stromal | CD55 | 0.576 | 0.558 | 0.398 | +0.018 (+0.006 to +0.029) | totalvi | yes | gain |
| stromal | CD56 | 0.052 | 0.037 | -0.081 | +0.015 (-0.068 to +0.093) | totalvi | tie | unclear |
| stromal | CD68 | 0.329 | 0.351 | 0.307 | -0.023 (-0.054 to +0.009) | knn_mean | tie | gain |
| stromal | CD90 | 0.721 | 0.727 | 0.437 | -0.006 (-0.019 to +0.006) | knn_mean | tie | gain |
| stromal | EGFR | 0.274 | 0.227 | 0.106 | +0.047 (-0.002 to +0.079) | totalvi | tie | gain |
| stromal | HLA-DR | 0.514 | 0.502 | 0.288 | +0.012 (-0.026 to +0.059) | totalvi | tie | gain |
| stromal | Podoplanin | 0.649 | 0.593 | 0.348 | +0.056 (+0.032 to +0.080) | totalvi | yes | gain |

## COMET SeqIF overlap proteins

The proteins phase 2 can validate on the PsA slides, within each cell type that expresses them. `rna` is blank when the encoding gene is not on the Xenium panel.

| protein | cell type | gene on panel | totalvi | knn_mean | state_mean | state_mean_pred | rna |
|---|---|---|---|---|---|---|---|
| CD14 | Myeloid | yes | 0.468 | 0.458 | 0.386 | 0.348 | 0.363 |
| CD20 | B cell | yes | 0.698 | 0.705 | 0.685 | 0.665 | 0.598 |
| CD3 | T cell | yes | 0.209 | 0.167 | 0.160 | 0.110 | 0.064 |
| CD31 | B cell | yes | 0.743 | 0.745 | 0.723 | 0.724 | 0.653 |
| CD31 | Endothelial | yes | 0.184 | 0.151 | -0.053 | -0.053 | 0.089 |
| CD31 | Myeloid | yes | 0.347 | 0.356 | 0.224 | 0.191 | 0.207 |
| CD4 | T cell | yes | 0.699 | 0.660 | 0.634 | 0.574 | 0.445 |
| CD45(2D1) | B cell | no | 0.274 | 0.299 | 0.222 | 0.178 |  |
| CD45(2D1) | Myeloid | no | 0.396 | 0.452 | 0.301 | 0.255 |  |
| CD45(2D1) | NK | no | 0.135 | 0.194 | 0.327 | 0.190 |  |
| CD45(2D1) | T cell | no | 0.325 | 0.265 | 0.225 | 0.201 |  |
| CD56 | B cell | yes | -0.070 | 0.019 | -0.077 | -0.112 | 0.040 |
| CD56 | Fibroblast | yes | 0.052 | 0.037 | -0.081 | -0.081 | 0.034 |
| CD56 | NK | yes | 0.440 | 0.360 | 0.366 | 0.296 | 0.216 |
| CD56 | T cell | yes | -0.014 | 0.068 | 0.057 | 0.040 | 0.052 |
| CD68 | Fibroblast | yes | 0.329 | 0.351 | 0.307 | 0.299 | 0.188 |
| CD68 | Myeloid | yes | 0.499 | 0.475 | 0.394 | 0.362 | 0.247 |
| CD8a | T cell | yes | 0.624 | 0.606 | 0.609 | 0.518 | 0.654 |
| HLA-DR | B cell | no | 0.657 | 0.659 | 0.545 | 0.518 |  |
| HLA-DR | Endothelial | no | 0.514 | 0.502 | 0.288 | 0.261 |  |
| HLA-DR | Myeloid | no | 0.651 | 0.644 | 0.542 | 0.477 |  |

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
