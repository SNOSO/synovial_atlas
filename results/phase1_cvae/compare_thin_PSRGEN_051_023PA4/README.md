# Phase 1 benchmark (donor_k5, run thin_PSRGEN_051_023PA4)

Generated 2026-11-13 by `phase1/evaluate.py` at commit `unknown`.

## What was run

* **Reference:** AMP phase 2 synovial CITE-seq, 270,422 held out cells scored, 46 antibodies (η² ≥ 0.2).
* **Genes:** RNA restricted to the Xenium panel (`output-XETG00230__0086328__100153F1S__20260523__202324/gene_panel.json`, `output-XETG00230__0086325__PSRGEN_051_023PA4__20260523__202324/gene_panel.json`): 5009 of 5015 panel genes found in the reference (31 through an older symbol; missing: DLEU1, H19, SNHG1, SNHG11, SNHG17, SOX2-OT).
* **Splits:** 5 folds of whole donors, stratified by CTAP; repeat biopsies grouped with their originals (BRI-629 with BRI-627, BRI-633R with BRI-631, BRI-637R with BRI-635). test_fold: 73 samples from 70 donors; train_only_OA: 9 samples from 9 donors.
* **OA samples** (never in a test fold; role `train_only_OA`): BRI-399, BRI-438, BRI-442, BRI-456, BRI-477, BRI-487, BRI-517, BRI-587, BRI-609.
* **Thinned to Xenium slide PSRGEN_051_023PA4:** held out RNA thinned to that slide's depth and per gene detection before mapping. Per fold, median transcripts per cell went 1302 to 289; 1144 to 289; 1242 to 289; 1074 to 289; 1172 to 289 (slide median 290), median genes per cell to 234, 235, 228, 236, 231 (slide 230); cells that could not reach their target depth: 0.0%, 0.0%, 0.0%, 0.0%, 0.0%. The reference model is unchanged.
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

* **totalvi:** against the annotated cluster mean **NOT PASSED**, against the transferred cluster mean **PASSED**
* **knn_mean:** against the annotated cluster mean **NOT PASSED**, against the transferred cluster mean **PASSED**
* **cvae:** against the annotated cluster mean **NOT PASSED**, against the transferred cluster mean **NOT PASSED**

Median Spearman across proteins (within cell type, proteins expressed in the type), and overall with all cells pooled:

| method | immune | stromal | overall |
|---|---|---|---|
| totalvi | 0.431 | 0.314 | 0.478 |
| knn_mean | 0.408 | 0.309 | 0.521 |
| state_mean | 0.394 | 0.136 | 0.532 |
| state_mean_pred | 0.320 | 0.127 | 0.517 |
| rna | 0.160 | 0.149 | 0.255 |

## Gain over the annotated cluster mean, T and B cells

Paired bootstrap over held out donors (method and baseline scored on the same resampled donors); `gain` means the 95% interval of the difference is above zero, `loss` below, `unclear` crosses zero. `gain_ci.csv` has the same against the transferred cluster mean.

| cell type | protein | method | Spearman | cluster mean | gain | 95% interval | verdict |
|---|---|---|---|---|---|---|---|
| B cell | CD19 | totalvi | 0.331 | 0.295 | +0.036 | -0.041 to +0.083 | unclear |
| B cell | CD19 | knn_mean | 0.291 | 0.295 | -0.005 | -0.055 to +0.040 | unclear |
| B cell | CD19 | cvae | 0.300 | 0.295 | +0.005 | -0.066 to +0.056 | unclear |
| B cell | CD192 | totalvi | 0.408 | 0.413 | -0.006 | -0.026 to +0.012 | unclear |
| B cell | CD192 | knn_mean | 0.408 | 0.413 | -0.006 | -0.023 to +0.010 | unclear |
| B cell | CD192 | cvae | 0.238 | 0.413 | -0.175 | -0.248 to -0.100 | loss |
| B cell | CD1c | totalvi | 0.362 | 0.422 | -0.060 | -0.082 to -0.042 | loss |
| B cell | CD1c | knn_mean | 0.365 | 0.422 | -0.057 | -0.088 to -0.038 | loss |
| B cell | CD1c | cvae | 0.326 | 0.422 | -0.096 | -0.121 to -0.070 | loss |
| B cell | CD20 | totalvi | 0.689 | 0.685 | +0.005 | -0.044 to +0.039 | unclear |
| B cell | CD20 | knn_mean | 0.655 | 0.685 | -0.030 | -0.069 to +0.000 | unclear |
| B cell | CD20 | cvae | 0.631 | 0.685 | -0.054 | -0.101 to -0.017 | loss |
| B cell | CD21 | totalvi | 0.526 | 0.492 | +0.034 | -0.046 to +0.102 | unclear |
| B cell | CD21 | knn_mean | 0.528 | 0.492 | +0.037 | -0.021 to +0.086 | unclear |
| B cell | CD21 | cvae | 0.393 | 0.492 | -0.099 | -0.189 to -0.013 | loss |
| B cell | CD24 | totalvi | 0.555 | 0.638 | -0.082 | -0.127 to -0.053 | loss |
| B cell | CD24 | knn_mean | 0.568 | 0.638 | -0.070 | -0.108 to -0.042 | loss |
| B cell | CD24 | cvae | 0.427 | 0.638 | -0.211 | -0.271 to -0.171 | loss |
| B cell | CD27(LG.3A10) | totalvi | 0.431 | 0.442 | -0.011 | -0.072 to +0.019 | unclear |
| B cell | CD27(LG.3A10) | knn_mean | 0.443 | 0.442 | +0.001 | -0.053 to +0.037 | unclear |
| B cell | CD27(LG.3A10) | cvae | 0.156 | 0.442 | -0.285 | -0.356 to -0.205 | loss |
| B cell | CD31 | totalvi | 0.709 | 0.723 | -0.014 | -0.030 to -0.001 | loss |
| B cell | CD31 | knn_mean | 0.716 | 0.723 | -0.007 | -0.025 to +0.017 | unclear |
| B cell | CD31 | cvae | 0.549 | 0.723 | -0.174 | -0.226 to -0.113 | loss |
| B cell | CD38(HIT2) | totalvi | 0.702 | 0.710 | -0.008 | -0.031 to +0.013 | unclear |
| B cell | CD38(HIT2) | knn_mean | 0.705 | 0.710 | -0.004 | -0.027 to +0.015 | unclear |
| B cell | CD38(HIT2) | cvae | 0.491 | 0.710 | -0.218 | -0.271 to -0.150 | loss |
| B cell | CD45(2D1) | totalvi | 0.150 | 0.222 | -0.072 | -0.119 to -0.022 | loss |
| B cell | CD45(2D1) | knn_mean | 0.151 | 0.222 | -0.071 | -0.127 to -0.004 | loss |
| B cell | CD45(2D1) | cvae | 0.165 | 0.222 | -0.057 | -0.134 to +0.065 | unclear |
| B cell | CD45RA | totalvi | 0.689 | 0.609 | +0.080 | +0.045 to +0.122 | gain |
| B cell | CD45RA | knn_mean | 0.639 | 0.609 | +0.030 | -0.007 to +0.077 | unclear |
| B cell | CD45RA | cvae | 0.502 | 0.609 | -0.107 | -0.201 to -0.013 | loss |
| B cell | CD55 | totalvi | 0.377 | 0.383 | -0.006 | -0.039 to +0.024 | unclear |
| B cell | CD55 | knn_mean | 0.367 | 0.383 | -0.015 | -0.052 to +0.016 | unclear |
| B cell | CD55 | cvae | 0.275 | 0.383 | -0.108 | -0.151 to -0.059 | loss |
| B cell | CD56 | totalvi | -0.055 | -0.077 | +0.022 | -0.116 to +0.133 | unclear |
| B cell | CD56 | knn_mean | -0.010 | -0.077 | +0.067 | -0.018 to +0.149 | unclear |
| B cell | CD56 | cvae | -0.006 | -0.077 | +0.071 | -0.070 to +0.196 | unclear |
| B cell | CD69 | totalvi | 0.285 | 0.318 | -0.033 | -0.087 to +0.019 | unclear |
| B cell | CD69 | knn_mean | 0.297 | 0.318 | -0.021 | -0.046 to -0.001 | loss |
| B cell | CD69 | cvae | 0.161 | 0.318 | -0.158 | -0.231 to -0.074 | loss |
| B cell | HLA-DR | totalvi | 0.612 | 0.545 | +0.067 | +0.020 to +0.117 | gain |
| B cell | HLA-DR | knn_mean | 0.603 | 0.545 | +0.058 | +0.009 to +0.117 | gain |
| B cell | HLA-DR | cvae | 0.535 | 0.545 | -0.010 | -0.091 to +0.085 | unclear |
| T cell | CD127 | totalvi | 0.546 | 0.564 | -0.018 | -0.045 to +0.008 | unclear |
| T cell | CD127 | knn_mean | 0.510 | 0.564 | -0.054 | -0.078 to -0.029 | loss |
| T cell | CD127 | cvae | 0.388 | 0.564 | -0.176 | -0.201 to -0.154 | loss |
| T cell | CD195 | totalvi | 0.406 | 0.385 | +0.021 | -0.001 to +0.046 | unclear |
| T cell | CD195 | knn_mean | 0.398 | 0.385 | +0.013 | -0.004 to +0.027 | unclear |
| T cell | CD195 | cvae | 0.248 | 0.385 | -0.137 | -0.161 to -0.114 | loss |
| T cell | CD27(LG.3A10) | totalvi | 0.369 | 0.339 | +0.030 | -0.015 to +0.054 | unclear |
| T cell | CD27(LG.3A10) | knn_mean | 0.327 | 0.339 | -0.012 | -0.055 to +0.019 | unclear |
| T cell | CD27(LG.3A10) | cvae | 0.183 | 0.339 | -0.156 | -0.202 to -0.107 | loss |
| T cell | CD278 | totalvi | 0.151 | 0.375 | -0.224 | -0.354 to -0.092 | loss |
| T cell | CD278 | knn_mean | 0.336 | 0.375 | -0.040 | -0.074 to -0.019 | loss |
| T cell | CD278 | cvae | 0.221 | 0.375 | -0.154 | -0.183 to -0.129 | loss |
| T cell | CD279 | totalvi | 0.525 | 0.509 | +0.016 | -0.008 to +0.040 | unclear |
| T cell | CD279 | knn_mean | 0.518 | 0.509 | +0.009 | -0.021 to +0.030 | unclear |
| T cell | CD279 | cvae | 0.410 | 0.509 | -0.099 | -0.129 to -0.072 | loss |
| T cell | CD3 | totalvi | 0.173 | 0.160 | +0.013 | -0.038 to +0.055 | unclear |
| T cell | CD3 | knn_mean | 0.084 | 0.160 | -0.076 | -0.122 to -0.048 | loss |
| T cell | CD3 | cvae | 0.096 | 0.160 | -0.064 | -0.117 to -0.020 | loss |
| T cell | CD314 | totalvi | 0.500 | 0.473 | +0.027 | -0.013 to +0.067 | unclear |
| T cell | CD314 | knn_mean | 0.455 | 0.473 | -0.018 | -0.048 to +0.012 | unclear |
| T cell | CD314 | cvae | 0.398 | 0.473 | -0.075 | -0.112 to -0.035 | loss |
| T cell | CD4 | totalvi | 0.640 | 0.634 | +0.007 | -0.021 to +0.027 | unclear |
| T cell | CD4 | knn_mean | 0.585 | 0.634 | -0.049 | -0.073 to -0.030 | loss |
| T cell | CD4 | cvae | 0.471 | 0.634 | -0.162 | -0.202 to -0.121 | loss |
| T cell | CD44 | totalvi | 0.416 | 0.340 | +0.076 | +0.033 to +0.130 | gain |
| T cell | CD44 | knn_mean | 0.336 | 0.340 | -0.004 | -0.040 to +0.040 | unclear |
| T cell | CD44 | cvae | 0.366 | 0.340 | +0.026 | -0.037 to +0.078 | unclear |
| T cell | CD45(2D1) | totalvi | 0.262 | 0.225 | +0.037 | -0.012 to +0.079 | unclear |
| T cell | CD45(2D1) | knn_mean | 0.160 | 0.225 | -0.065 | -0.105 to -0.032 | loss |
| T cell | CD45(2D1) | cvae | 0.203 | 0.225 | -0.022 | -0.072 to +0.025 | unclear |
| T cell | CD45RO | totalvi | 0.451 | 0.466 | -0.015 | -0.058 to +0.013 | unclear |
| T cell | CD45RO | knn_mean | 0.401 | 0.466 | -0.065 | -0.098 to -0.040 | loss |
| T cell | CD45RO | cvae | 0.318 | 0.466 | -0.148 | -0.178 to -0.117 | loss |
| T cell | CD56 | totalvi | -0.013 | 0.057 | -0.070 | -0.159 to +0.012 | unclear |
| T cell | CD56 | knn_mean | 0.061 | 0.057 | +0.003 | -0.026 to +0.036 | unclear |
| T cell | CD56 | cvae | -0.002 | 0.057 | -0.059 | -0.128 to +0.004 | unclear |
| T cell | CD69 | totalvi | 0.292 | 0.244 | +0.048 | +0.020 to +0.091 | gain |
| T cell | CD69 | knn_mean | 0.266 | 0.244 | +0.022 | -0.002 to +0.052 | unclear |
| T cell | CD69 | cvae | 0.250 | 0.244 | +0.006 | -0.040 to +0.052 | unclear |
| T cell | CD8a | totalvi | 0.554 | 0.609 | -0.055 | -0.085 to -0.021 | loss |
| T cell | CD8a | knn_mean | 0.529 | 0.609 | -0.080 | -0.107 to -0.053 | loss |
| T cell | CD8a | cvae | 0.476 | 0.609 | -0.133 | -0.164 to -0.107 | loss |

## Method choice for the atlas, per lineage

Within cell type Spearman averaged over the lineage's cell types that express the protein (weighted by cells). `pick` is the better of totalVI and the neighbor mean; `clear` means the paired donor interval of their difference excludes zero, otherwise they tie. `vs cluster mean` is the pick against the annotated cluster mean. Per cell type picks are in `method_choice.csv`. The picks are made on this benchmark, so the phase 2 COMET comparison is their independent test.

| lineage | protein | totalvi | knn_mean | cluster mean | totalvi minus knn (95%) | pick | clear | vs cluster mean |
|---|---|---|---|---|---|---|---|---|
| immune | CD107a | 0.630 | 0.614 | 0.557 | +0.016 (+0.000 to +0.028) | totalvi | yes | gain |
| immune | CD112 | 0.438 | 0.464 | 0.228 | -0.025 (-0.057 to -0.000) | knn_mean | yes | gain |
| immune | CD11b | 0.438 | 0.442 | 0.338 | -0.004 (-0.049 to +0.031) | knn_mean | tie | gain |
| immune | CD11c | 0.560 | 0.579 | 0.420 | -0.019 (-0.044 to +0.001) | knn_mean | tie | gain |
| immune | CD127 | 0.546 | 0.510 | 0.564 | +0.036 (+0.022 to +0.048) | totalvi | yes | unclear |
| immune | CD14 | 0.462 | 0.441 | 0.386 | +0.021 (-0.004 to +0.056) | totalvi | tie | gain |
| immune | CD141 | 0.290 | 0.360 | 0.123 | -0.071 (-0.119 to -0.014) | knn_mean | yes | gain |
| immune | CD155 | 0.267 | 0.231 | 0.163 | +0.036 (+0.004 to +0.071) | totalvi | yes | gain |
| immune | CD16 | 0.235 | 0.264 | 0.121 | -0.029 (-0.056 to -0.001) | knn_mean | yes | gain |
| immune | CD163 | 0.666 | 0.634 | 0.469 | +0.032 (+0.015 to +0.046) | totalvi | yes | gain |
| immune | CD19 | 0.331 | 0.291 | 0.295 | +0.041 (+0.003 to +0.066) | totalvi | yes | unclear |
| immune | CD192 | 0.496 | 0.531 | 0.478 | -0.034 (-0.056 to -0.013) | knn_mean | yes | gain |
| immune | CD195 | 0.406 | 0.398 | 0.385 | +0.008 (-0.006 to +0.019) | totalvi | tie | unclear |
| immune | CD1c | 0.372 | 0.384 | 0.381 | -0.012 (-0.023 to +0.001) | knn_mean | tie | unclear |
| immune | CD20 | 0.689 | 0.655 | 0.685 | +0.035 (+0.009 to +0.055) | totalvi | yes | unclear |
| immune | CD206 | 0.734 | 0.698 | 0.583 | +0.036 (+0.022 to +0.050) | totalvi | yes | gain |
| immune | CD21 | 0.526 | 0.528 | 0.492 | -0.002 (-0.024 to +0.027) | knn_mean | tie | unclear |
| immune | CD24 | 0.555 | 0.568 | 0.638 | -0.013 (-0.041 to +0.008) | knn_mean | tie | loss |
| immune | CD27(LG.3A10) | 0.383 | 0.354 | 0.363 | +0.029 (+0.004 to +0.049) | totalvi | yes | unclear |
| immune | CD278 | 0.151 | 0.336 | 0.375 | -0.185 (-0.306 to -0.021) | knn_mean | yes | loss |
| immune | CD279 | 0.525 | 0.518 | 0.509 | +0.007 (-0.013 to +0.024) | totalvi | tie | unclear |
| immune | CD3 | 0.173 | 0.084 | 0.160 | +0.090 (+0.055 to +0.129) | totalvi | yes | unclear |
| immune | CD31 | 0.411 | 0.417 | 0.369 | -0.006 (-0.045 to +0.028) | knn_mean | tie | gain |
| immune | CD314 | 0.480 | 0.437 | 0.459 | +0.043 (+0.030 to +0.057) | totalvi | yes | unclear |
| immune | CD38(HIT2) | 0.457 | 0.464 | 0.311 | -0.008 (-0.028 to +0.014) | knn_mean | tie | gain |
| immune | CD4 | 0.640 | 0.585 | 0.634 | +0.055 (+0.043 to +0.069) | totalvi | yes | unclear |
| immune | CD44 | 0.498 | 0.433 | 0.373 | +0.065 (+0.050 to +0.083) | totalvi | yes | gain |
| immune | CD45(2D1) | 0.264 | 0.225 | 0.256 | +0.040 (+0.010 to +0.069) | totalvi | yes | unclear |
| immune | CD45RA | 0.590 | 0.555 | 0.562 | +0.034 (+0.015 to +0.050) | totalvi | yes | unclear |
| immune | CD45RO | 0.413 | 0.379 | 0.401 | +0.034 (+0.019 to +0.049) | totalvi | yes | unclear |
| immune | CD55 | 0.508 | 0.520 | 0.421 | -0.012 (-0.029 to +0.010) | knn_mean | tie | gain |
| immune | CD56 | 0.002 | 0.055 | 0.048 | -0.052 (-0.120 to +0.017) | knn_mean | tie | unclear |
| immune | CD64 | 0.622 | 0.620 | 0.346 | +0.002 (-0.035 to +0.043) | totalvi | tie | gain |
| immune | CD68 | 0.484 | 0.454 | 0.394 | +0.029 (+0.016 to +0.044) | totalvi | yes | gain |
| immune | CD69 | 0.302 | 0.284 | 0.275 | +0.018 (-0.008 to +0.051) | totalvi | tie | unclear |
| immune | CD86 | 0.443 | 0.476 | 0.362 | -0.033 (-0.049 to -0.019) | knn_mean | yes | gain |
| immune | CD8a | 0.554 | 0.529 | 0.609 | +0.025 (+0.012 to +0.039) | totalvi | yes | loss |
| immune | FR-beta | 0.841 | 0.821 | 0.730 | +0.020 (+0.012 to +0.028) | totalvi | yes | gain |
| immune | HLA-DR | 0.625 | 0.602 | 0.543 | +0.023 (-0.005 to +0.046) | totalvi | tie | gain |
| stromal | CD107a | 0.270 | 0.243 | 0.107 | +0.027 (-0.003 to +0.055) | totalvi | tie | gain |
| stromal | CD112 | 0.202 | 0.167 | -0.035 | +0.036 (-0.014 to +0.078) | totalvi | tie | gain |
| stromal | CD141 | 0.298 | 0.249 | 0.065 | +0.049 (-0.025 to +0.111) | totalvi | tie | gain |
| stromal | CD144 | 0.240 | 0.293 | 0.130 | -0.053 (-0.109 to +0.026) | knn_mean | tie | gain |
| stromal | CD146 | 0.403 | 0.378 | 0.135 | +0.024 (-0.014 to +0.070) | totalvi | tie | gain |
| stromal | CD155 | 0.256 | 0.216 | 0.138 | +0.040 (-0.012 to +0.076) | totalvi | tie | gain |
| stromal | CD304 | 0.080 | 0.044 | -0.022 | +0.036 (-0.046 to +0.103) | totalvi | tie | gain |
| stromal | CD31 | 0.213 | 0.182 | -0.053 | +0.031 (-0.058 to +0.109) | totalvi | tie | gain |
| stromal | CD34 | 0.641 | 0.662 | 0.478 | -0.021 (-0.037 to -0.006) | knn_mean | yes | gain |
| stromal | CD44 | 0.543 | 0.506 | 0.356 | +0.037 (+0.011 to +0.063) | totalvi | yes | gain |
| stromal | CD55 | 0.593 | 0.568 | 0.398 | +0.025 (+0.014 to +0.036) | totalvi | yes | gain |
| stromal | CD56 | 0.019 | 0.021 | -0.081 | -0.002 (-0.074 to +0.071) | knn_mean | tie | gain |
| stromal | CD68 | 0.335 | 0.341 | 0.307 | -0.006 (-0.037 to +0.024) | knn_mean | tie | gain |
| stromal | CD90 | 0.721 | 0.722 | 0.437 | -0.001 (-0.016 to +0.011) | knn_mean | tie | gain |
| stromal | EGFR | 0.262 | 0.220 | 0.106 | +0.042 (-0.019 to +0.085) | totalvi | tie | gain |
| stromal | HLA-DR | 0.529 | 0.498 | 0.288 | +0.031 (-0.028 to +0.086) | totalvi | tie | gain |
| stromal | Podoplanin | 0.622 | 0.581 | 0.348 | +0.041 (+0.016 to +0.069) | totalvi | yes | gain |

## COMET SeqIF overlap proteins

The proteins phase 2 can validate on the PsA slides, within each cell type that expresses them. `rna` is blank when the encoding gene is not on the Xenium panel.

| protein | cell type | gene on panel | totalvi | knn_mean | state_mean | state_mean_pred | rna |
|---|---|---|---|---|---|---|---|
| CD14 | Myeloid | yes | 0.462 | 0.441 | 0.386 | 0.330 | 0.309 |
| CD20 | B cell | yes | 0.689 | 0.655 | 0.685 | 0.581 | 0.342 |
| CD3 | T cell | yes | 0.173 | 0.084 | 0.160 | 0.092 | 0.066 |
| CD31 | B cell | yes | 0.709 | 0.716 | 0.723 | 0.663 | 0.596 |
| CD31 | Endothelial | yes | 0.213 | 0.182 | -0.053 | -0.040 | 0.085 |
| CD31 | Myeloid | yes | 0.289 | 0.295 | 0.224 | 0.177 | 0.193 |
| CD4 | T cell | yes | 0.640 | 0.585 | 0.634 | 0.511 | 0.311 |
| CD45(2D1) | B cell | no | 0.150 | 0.151 | 0.222 | 0.108 |  |
| CD45(2D1) | Myeloid | no | 0.343 | 0.360 | 0.301 | 0.204 |  |
| CD45(2D1) | NK | no | 0.028 | 0.060 | 0.327 | 0.095 |  |
| CD45(2D1) | T cell | no | 0.262 | 0.160 | 0.225 | 0.173 |  |
| CD56 | B cell | yes | -0.055 | -0.010 | -0.077 | -0.115 | 0.032 |
| CD56 | Fibroblast | yes | 0.019 | 0.021 | -0.081 | -0.090 | 0.037 |
| CD56 | NK | yes | 0.364 | 0.213 | 0.366 | 0.113 | 0.208 |
| CD56 | T cell | yes | -0.013 | 0.061 | 0.057 | 0.037 | 0.054 |
| CD68 | Fibroblast | yes | 0.335 | 0.341 | 0.307 | 0.301 | 0.122 |
| CD68 | Myeloid | yes | 0.484 | 0.454 | 0.394 | 0.347 | 0.166 |
| CD8a | T cell | yes | 0.554 | 0.529 | 0.609 | 0.446 | 0.458 |
| HLA-DR | B cell | no | 0.612 | 0.603 | 0.545 | 0.479 |  |
| HLA-DR | Endothelial | no | 0.529 | 0.498 | 0.288 | 0.267 |  |
| HLA-DR | Myeloid | no | 0.630 | 0.601 | 0.542 | 0.459 |  |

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
