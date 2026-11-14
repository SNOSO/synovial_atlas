# Phase 1 benchmark (donor_k5, run inner_e1000_thin_100153F1S)

Generated 2026-11-13 by `phase1/evaluate.py` at commit `unknown`.

## What was run

* **Reference:** AMP phase 2 synovial CITE-seq, 270,422 held out cells scored, 46 antibodies (η² ≥ 0.2).
* **Genes:** RNA restricted to the Xenium panel (`output-XETG00230__0086328__100153F1S__20260523__202324/gene_panel.json`, `output-XETG00230__0086325__PSRGEN_051_023PA4__20260523__202324/gene_panel.json`): 5009 of 5015 panel genes found in the reference (31 through an older symbol; missing: DLEU1, H19, SNHG1, SNHG11, SNHG17, SOX2-OT).
* **Splits:** 5 folds of whole donors, stratified by CTAP; repeat biopsies grouped with their originals (BRI-629 with BRI-627, BRI-633R with BRI-631, BRI-637R with BRI-635). test_fold: 73 samples from 70 donors; train_only_OA: 9 samples from 9 donors.
* **OA samples** (never in a test fold; role `train_only_OA`): BRI-399, BRI-438, BRI-442, BRI-456, BRI-477, BRI-487, BRI-517, BRI-587, BRI-609.
* **Thinned to Xenium slide 100153F1S:** held out RNA thinned to that slide's depth and per gene detection before mapping. Per fold, median transcripts per cell went 1302 to 462; 1144 to 462; 1242 to 462; 1074 to 462; 1172 to 462 (slide median 462), median genes per cell to 338, 337, 339, 342, 342 (slide 341); cells that could not reach their target depth: 0.0%, 0.0%, 0.0%, 0.1%, 0.0%. The reference model is unchanged.
* **Reference model reused** from `donor_k5_inner_e1000`; only the query mapping was rerun.
* **Model:** totalVI (scvi-tools 1.4.1, torch 2.4.0+cu121) on raw protein counts, batch key `sequencing_pool`, 20 latent dimensions, up to 100 epochs with early stopping. Held out donors mapped with scArches (protein hidden, one query batch per pool), protein predicted from RNA only as the mean of 25 posterior samples.
* **Baselines:** RNA of the encoding gene (log normalized, NaN when the gene is not on the panel); mean CLR protein per `cluster_number` from training donors, using the annotated cluster (`state_mean`) and the cluster transferred from the RNA latent (`state_mean_pred`).
* **Second method:** `knn_mean`, the mean measured CLR protein of the 30 nearest training cells in totalVI's latent space, with the spread across those neighbors as its uncertainty. It is evaluated on equal terms with totalVI (gate, intervals, calibration).
* **Metric:** Spearman per protein against measured CLR protein: overall, within lineage, within each `cell_type`, within each `cluster_number`, and within cell type by CTAP.

| fold | test donors | test cells | train donors | train cells | epochs (ref, query) |
|---|---|---|---|---|---|
| 0 | 14 | 41,652 | 65 | 272,359 | 572, 383 |
| 1 | 14 | 50,270 | 65 | 263,741 | 450, 345 |
| 2 | 14 | 59,369 | 65 | 254,642 | 436, 350 |
| 3 | 14 | 57,825 | 65 | 256,186 | 583, 460 |
| 4 | 14 | 61,306 | 65 | 252,705 | 492, 228 |

## Headline

Gate, the method beats the cluster mean within T and B cells:

* **totalvi:** against the annotated cluster mean **PASSED**, against the transferred cluster mean **PASSED**
* **knn_mean:** against the annotated cluster mean **PASSED**, against the transferred cluster mean **PASSED**
* **cvae:** against the annotated cluster mean **PASSED**, against the transferred cluster mean **PASSED**

Median Spearman across proteins (within cell type, proteins expressed in the type), and overall with all cells pooled:

| method | immune | stromal | overall |
|---|---|---|---|
| totalvi | 0.466 | 0.320 | 0.507 |
| knn_mean | 0.473 | 0.324 | 0.528 |
| state_mean | 0.394 | 0.136 | 0.532 |
| state_mean_pred | 0.347 | 0.133 | 0.524 |
| rna | 0.254 | 0.124 | 0.366 |

## Gain over the annotated cluster mean, T and B cells

Paired bootstrap over held out donors (method and baseline scored on the same resampled donors); `gain` means the 95% interval of the difference is above zero, `loss` below, `unclear` crosses zero. `gain_ci.csv` has the same against the transferred cluster mean.

| cell type | protein | method | Spearman | cluster mean | gain | 95% interval | verdict |
|---|---|---|---|---|---|---|---|
| B cell | CD19 | totalvi | 0.378 | 0.295 | +0.082 | +0.028 to +0.132 | gain |
| B cell | CD19 | knn_mean | 0.360 | 0.295 | +0.065 | +0.039 to +0.093 | gain |
| B cell | CD19 | cvae | 0.346 | 0.295 | +0.051 | -0.034 to +0.129 | unclear |
| B cell | CD192 | totalvi | 0.411 | 0.413 | -0.003 | -0.028 to +0.022 | unclear |
| B cell | CD192 | knn_mean | 0.406 | 0.413 | -0.008 | -0.024 to +0.010 | unclear |
| B cell | CD192 | cvae | 0.416 | 0.413 | +0.003 | -0.035 to +0.039 | unclear |
| B cell | CD1c | totalvi | 0.417 | 0.422 | -0.005 | -0.037 to +0.023 | unclear |
| B cell | CD1c | knn_mean | 0.407 | 0.422 | -0.015 | -0.034 to +0.001 | unclear |
| B cell | CD1c | cvae | 0.401 | 0.422 | -0.021 | -0.041 to -0.003 | loss |
| B cell | CD20 | totalvi | 0.705 | 0.685 | +0.021 | -0.014 to +0.059 | unclear |
| B cell | CD20 | knn_mean | 0.715 | 0.685 | +0.030 | -0.002 to +0.060 | unclear |
| B cell | CD20 | cvae | 0.714 | 0.685 | +0.029 | -0.011 to +0.068 | unclear |
| B cell | CD21 | totalvi | 0.609 | 0.492 | +0.118 | +0.051 to +0.202 | gain |
| B cell | CD21 | knn_mean | 0.586 | 0.492 | +0.095 | +0.053 to +0.139 | gain |
| B cell | CD21 | cvae | 0.543 | 0.492 | +0.052 | -0.022 to +0.119 | unclear |
| B cell | CD24 | totalvi | 0.635 | 0.638 | -0.003 | -0.038 to +0.039 | unclear |
| B cell | CD24 | knn_mean | 0.673 | 0.638 | +0.036 | +0.006 to +0.061 | gain |
| B cell | CD24 | cvae | 0.615 | 0.638 | -0.022 | -0.054 to -0.001 | loss |
| B cell | CD27(LG.3A10) | totalvi | 0.544 | 0.442 | +0.103 | +0.058 to +0.142 | gain |
| B cell | CD27(LG.3A10) | knn_mean | 0.553 | 0.442 | +0.111 | +0.064 to +0.154 | gain |
| B cell | CD27(LG.3A10) | cvae | 0.529 | 0.442 | +0.087 | +0.034 to +0.143 | gain |
| B cell | CD31 | totalvi | 0.745 | 0.723 | +0.022 | +0.000 to +0.040 | gain |
| B cell | CD31 | knn_mean | 0.745 | 0.723 | +0.022 | +0.009 to +0.035 | gain |
| B cell | CD31 | cvae | 0.751 | 0.723 | +0.028 | -0.006 to +0.064 | unclear |
| B cell | CD38(HIT2) | totalvi | 0.739 | 0.710 | +0.030 | +0.004 to +0.058 | gain |
| B cell | CD38(HIT2) | knn_mean | 0.732 | 0.710 | +0.022 | +0.003 to +0.045 | gain |
| B cell | CD38(HIT2) | cvae | 0.738 | 0.710 | +0.028 | +0.016 to +0.045 | gain |
| B cell | CD45(2D1) | totalvi | 0.316 | 0.222 | +0.094 | +0.005 to +0.213 | gain |
| B cell | CD45(2D1) | knn_mean | 0.336 | 0.222 | +0.114 | +0.070 to +0.176 | gain |
| B cell | CD45(2D1) | cvae | 0.341 | 0.222 | +0.119 | +0.006 to +0.266 | gain |
| B cell | CD45RA | totalvi | 0.725 | 0.609 | +0.116 | +0.077 to +0.177 | gain |
| B cell | CD45RA | knn_mean | 0.700 | 0.609 | +0.091 | +0.048 to +0.150 | gain |
| B cell | CD45RA | cvae | 0.714 | 0.609 | +0.105 | +0.057 to +0.173 | gain |
| B cell | CD55 | totalvi | 0.416 | 0.383 | +0.034 | +0.005 to +0.065 | gain |
| B cell | CD55 | knn_mean | 0.435 | 0.383 | +0.053 | +0.029 to +0.078 | gain |
| B cell | CD55 | cvae | 0.432 | 0.383 | +0.049 | +0.012 to +0.084 | gain |
| B cell | CD56 | totalvi | -0.040 | -0.077 | +0.037 | -0.118 to +0.175 | unclear |
| B cell | CD56 | knn_mean | -0.011 | -0.077 | +0.066 | -0.018 to +0.151 | unclear |
| B cell | CD56 | cvae | 0.021 | -0.077 | +0.098 | -0.035 to +0.228 | unclear |
| B cell | CD69 | totalvi | 0.378 | 0.318 | +0.059 | -0.019 to +0.139 | unclear |
| B cell | CD69 | knn_mean | 0.359 | 0.318 | +0.040 | -0.007 to +0.084 | unclear |
| B cell | CD69 | cvae | 0.402 | 0.318 | +0.083 | +0.043 to +0.124 | gain |
| B cell | HLA-DR | totalvi | 0.655 | 0.545 | +0.109 | +0.060 to +0.182 | gain |
| B cell | HLA-DR | knn_mean | 0.648 | 0.545 | +0.102 | +0.065 to +0.153 | gain |
| B cell | HLA-DR | cvae | 0.694 | 0.545 | +0.148 | +0.092 to +0.220 | gain |
| T cell | CD127 | totalvi | 0.598 | 0.564 | +0.034 | +0.009 to +0.054 | gain |
| T cell | CD127 | knn_mean | 0.588 | 0.564 | +0.024 | +0.001 to +0.040 | gain |
| T cell | CD127 | cvae | 0.535 | 0.564 | -0.029 | -0.057 to -0.007 | loss |
| T cell | CD195 | totalvi | 0.428 | 0.385 | +0.043 | +0.027 to +0.061 | gain |
| T cell | CD195 | knn_mean | 0.434 | 0.385 | +0.049 | +0.034 to +0.069 | gain |
| T cell | CD195 | cvae | 0.343 | 0.385 | -0.043 | -0.069 to -0.021 | loss |
| T cell | CD27(LG.3A10) | totalvi | 0.425 | 0.339 | +0.086 | +0.054 to +0.121 | gain |
| T cell | CD27(LG.3A10) | knn_mean | 0.422 | 0.339 | +0.083 | +0.046 to +0.108 | gain |
| T cell | CD27(LG.3A10) | cvae | 0.350 | 0.339 | +0.011 | -0.030 to +0.052 | unclear |
| T cell | CD278 | totalvi | 0.433 | 0.375 | +0.058 | +0.008 to +0.091 | gain |
| T cell | CD278 | knn_mean | 0.426 | 0.375 | +0.051 | +0.016 to +0.077 | gain |
| T cell | CD278 | cvae | 0.406 | 0.375 | +0.031 | +0.006 to +0.058 | gain |
| T cell | CD279 | totalvi | 0.583 | 0.509 | +0.073 | +0.036 to +0.102 | gain |
| T cell | CD279 | knn_mean | 0.571 | 0.509 | +0.062 | +0.030 to +0.085 | gain |
| T cell | CD279 | cvae | 0.555 | 0.509 | +0.046 | +0.015 to +0.070 | gain |
| T cell | CD3 | totalvi | 0.213 | 0.160 | +0.053 | -0.007 to +0.103 | unclear |
| T cell | CD3 | knn_mean | 0.201 | 0.160 | +0.040 | +0.005 to +0.072 | gain |
| T cell | CD3 | cvae | 0.220 | 0.160 | +0.060 | +0.003 to +0.105 | gain |
| T cell | CD314 | totalvi | 0.524 | 0.473 | +0.051 | +0.019 to +0.084 | gain |
| T cell | CD314 | knn_mean | 0.494 | 0.473 | +0.021 | -0.002 to +0.044 | unclear |
| T cell | CD314 | cvae | 0.498 | 0.473 | +0.025 | -0.008 to +0.058 | unclear |
| T cell | CD4 | totalvi | 0.697 | 0.634 | +0.063 | +0.044 to +0.086 | gain |
| T cell | CD4 | knn_mean | 0.670 | 0.634 | +0.036 | +0.020 to +0.049 | gain |
| T cell | CD4 | cvae | 0.662 | 0.634 | +0.029 | -0.001 to +0.056 | unclear |
| T cell | CD44 | totalvi | 0.476 | 0.340 | +0.136 | +0.090 to +0.183 | gain |
| T cell | CD44 | knn_mean | 0.470 | 0.340 | +0.130 | +0.097 to +0.166 | gain |
| T cell | CD44 | cvae | 0.441 | 0.340 | +0.101 | +0.043 to +0.153 | gain |
| T cell | CD45(2D1) | totalvi | 0.376 | 0.225 | +0.150 | +0.091 to +0.205 | gain |
| T cell | CD45(2D1) | knn_mean | 0.323 | 0.225 | +0.098 | +0.055 to +0.132 | gain |
| T cell | CD45(2D1) | cvae | 0.347 | 0.225 | +0.121 | +0.066 to +0.186 | gain |
| T cell | CD45RO | totalvi | 0.522 | 0.466 | +0.056 | +0.010 to +0.089 | gain |
| T cell | CD45RO | knn_mean | 0.506 | 0.466 | +0.040 | +0.005 to +0.064 | gain |
| T cell | CD45RO | cvae | 0.477 | 0.466 | +0.011 | -0.024 to +0.044 | unclear |
| T cell | CD56 | totalvi | -0.016 | 0.057 | -0.073 | -0.150 to -0.006 | loss |
| T cell | CD56 | knn_mean | 0.053 | 0.057 | -0.005 | -0.030 to +0.026 | unclear |
| T cell | CD56 | cvae | 0.016 | 0.057 | -0.041 | -0.080 to -0.000 | loss |
| T cell | CD69 | totalvi | 0.346 | 0.244 | +0.102 | +0.049 to +0.159 | gain |
| T cell | CD69 | knn_mean | 0.305 | 0.244 | +0.061 | +0.027 to +0.089 | gain |
| T cell | CD69 | cvae | 0.309 | 0.244 | +0.065 | +0.019 to +0.110 | gain |
| T cell | CD8a | totalvi | 0.617 | 0.609 | +0.008 | -0.016 to +0.031 | unclear |
| T cell | CD8a | knn_mean | 0.597 | 0.609 | -0.011 | -0.035 to +0.006 | unclear |
| T cell | CD8a | cvae | 0.612 | 0.609 | +0.004 | -0.017 to +0.018 | unclear |

## Method choice for the atlas, per lineage

Within cell type Spearman averaged over the lineage's cell types that express the protein (weighted by cells). `pick` is the better of totalVI and the neighbor mean; `clear` means the paired donor interval of their difference excludes zero, otherwise they tie. `vs cluster mean` is the pick against the annotated cluster mean. Per cell type picks are in `method_choice.csv`. The picks are made on this benchmark, so the phase 2 COMET comparison is their independent test.

| lineage | protein | totalvi | knn_mean | cluster mean | totalvi minus knn (95%) | pick | clear | vs cluster mean |
|---|---|---|---|---|---|---|---|---|
| immune | CD107a | 0.670 | 0.655 | 0.557 | +0.015 (-0.000 to +0.030) | totalvi | tie | gain |
| immune | CD112 | 0.429 | 0.491 | 0.228 | -0.062 (-0.093 to -0.024) | knn_mean | yes | gain |
| immune | CD11b | 0.502 | 0.505 | 0.338 | -0.003 (-0.048 to +0.037) | knn_mean | tie | gain |
| immune | CD11c | 0.584 | 0.618 | 0.420 | -0.034 (-0.057 to -0.011) | knn_mean | yes | gain |
| immune | CD127 | 0.598 | 0.588 | 0.564 | +0.010 (-0.001 to +0.019) | totalvi | tie | gain |
| immune | CD14 | 0.519 | 0.473 | 0.386 | +0.046 (+0.014 to +0.080) | totalvi | yes | gain |
| immune | CD141 | 0.276 | 0.377 | 0.123 | -0.101 (-0.162 to -0.036) | knn_mean | yes | gain |
| immune | CD155 | 0.255 | 0.262 | 0.163 | -0.007 (-0.043 to +0.032) | knn_mean | tie | gain |
| immune | CD16 | 0.223 | 0.251 | 0.121 | -0.029 (-0.059 to +0.006) | knn_mean | tie | gain |
| immune | CD163 | 0.669 | 0.643 | 0.469 | +0.026 (+0.005 to +0.042) | totalvi | yes | gain |
| immune | CD19 | 0.378 | 0.360 | 0.295 | +0.018 (-0.020 to +0.045) | totalvi | tie | gain |
| immune | CD192 | 0.517 | 0.537 | 0.478 | -0.020 (-0.037 to +0.003) | knn_mean | tie | gain |
| immune | CD195 | 0.428 | 0.434 | 0.385 | -0.006 (-0.011 to +0.001) | knn_mean | tie | gain |
| immune | CD1c | 0.373 | 0.395 | 0.381 | -0.022 (-0.035 to -0.007) | knn_mean | yes | unclear |
| immune | CD20 | 0.705 | 0.715 | 0.685 | -0.009 (-0.028 to +0.006) | knn_mean | tie | unclear |
| immune | CD206 | 0.738 | 0.728 | 0.583 | +0.009 (-0.006 to +0.026) | totalvi | tie | gain |
| immune | CD21 | 0.609 | 0.586 | 0.492 | +0.023 (-0.006 to +0.058) | totalvi | tie | gain |
| immune | CD24 | 0.635 | 0.673 | 0.638 | -0.038 (-0.062 to -0.014) | knn_mean | yes | unclear |
| immune | CD27(LG.3A10) | 0.453 | 0.453 | 0.363 | +0.000 (-0.020 to +0.029) | totalvi | tie | gain |
| immune | CD278 | 0.433 | 0.426 | 0.375 | +0.007 (-0.007 to +0.024) | totalvi | tie | gain |
| immune | CD279 | 0.583 | 0.571 | 0.509 | +0.012 (-0.004 to +0.024) | totalvi | tie | gain |
| immune | CD3 | 0.213 | 0.201 | 0.160 | +0.012 (-0.033 to +0.061) | totalvi | tie | unclear |
| immune | CD31 | 0.475 | 0.506 | 0.369 | -0.031 (-0.072 to +0.006) | knn_mean | tie | gain |
| immune | CD314 | 0.497 | 0.475 | 0.459 | +0.022 (+0.002 to +0.038) | totalvi | yes | unclear |
| immune | CD38(HIT2) | 0.497 | 0.506 | 0.311 | -0.009 (-0.027 to +0.009) | knn_mean | tie | gain |
| immune | CD4 | 0.697 | 0.670 | 0.634 | +0.027 (+0.014 to +0.044) | totalvi | yes | gain |
| immune | CD44 | 0.549 | 0.544 | 0.373 | +0.005 (-0.013 to +0.026) | totalvi | tie | gain |
| immune | CD45(2D1) | 0.382 | 0.376 | 0.256 | +0.007 (-0.019 to +0.040) | totalvi | tie | gain |
| immune | CD45RA | 0.633 | 0.616 | 0.562 | +0.017 (+0.000 to +0.033) | totalvi | yes | gain |
| immune | CD45RO | 0.494 | 0.476 | 0.401 | +0.018 (+0.003 to +0.036) | totalvi | yes | gain |
| immune | CD55 | 0.548 | 0.574 | 0.421 | -0.026 (-0.045 to +0.000) | knn_mean | tie | gain |
| immune | CD56 | 0.004 | 0.058 | 0.048 | -0.054 (-0.093 to -0.011) | knn_mean | yes | unclear |
| immune | CD64 | 0.620 | 0.639 | 0.346 | -0.019 (-0.056 to +0.019) | knn_mean | tie | gain |
| immune | CD68 | 0.499 | 0.496 | 0.394 | +0.003 (-0.010 to +0.017) | totalvi | tie | gain |
| immune | CD69 | 0.362 | 0.326 | 0.275 | +0.036 (-0.004 to +0.081) | totalvi | tie | gain |
| immune | CD86 | 0.446 | 0.497 | 0.362 | -0.051 (-0.074 to -0.034) | knn_mean | yes | gain |
| immune | CD8a | 0.617 | 0.597 | 0.609 | +0.019 (+0.006 to +0.033) | totalvi | yes | unclear |
| immune | FR-beta | 0.849 | 0.846 | 0.730 | +0.003 (-0.005 to +0.014) | totalvi | tie | gain |
| immune | HLA-DR | 0.672 | 0.659 | 0.543 | +0.013 (+0.004 to +0.025) | totalvi | yes | gain |
| stromal | CD107a | 0.300 | 0.256 | 0.107 | +0.044 (-0.011 to +0.084) | totalvi | tie | gain |
| stromal | CD112 | 0.272 | 0.226 | -0.035 | +0.046 (-0.020 to +0.117) | totalvi | tie | gain |
| stromal | CD141 | 0.324 | 0.251 | 0.065 | +0.073 (-0.020 to +0.177) | totalvi | tie | gain |
| stromal | CD144 | 0.222 | 0.279 | 0.130 | -0.057 (-0.124 to +0.010) | knn_mean | tie | gain |
| stromal | CD146 | 0.372 | 0.352 | 0.135 | +0.020 (-0.061 to +0.100) | totalvi | tie | gain |
| stromal | CD155 | 0.256 | 0.268 | 0.138 | -0.012 (-0.066 to +0.044) | knn_mean | tie | gain |
| stromal | CD304 | 0.108 | 0.056 | -0.022 | +0.052 (-0.019 to +0.123) | totalvi | tie | gain |
| stromal | CD31 | 0.304 | 0.267 | -0.053 | +0.037 (-0.068 to +0.121) | totalvi | tie | gain |
| stromal | CD34 | 0.663 | 0.649 | 0.478 | +0.014 (-0.008 to +0.044) | totalvi | tie | gain |
| stromal | CD44 | 0.556 | 0.495 | 0.356 | +0.061 (+0.027 to +0.094) | totalvi | yes | gain |
| stromal | CD55 | 0.579 | 0.560 | 0.398 | +0.019 (+0.005 to +0.031) | totalvi | yes | gain |
| stromal | CD56 | -0.028 | 0.015 | -0.081 | -0.043 (-0.114 to +0.029) | knn_mean | tie | gain |
| stromal | CD68 | 0.317 | 0.342 | 0.307 | -0.025 (-0.069 to +0.012) | knn_mean | tie | gain |
| stromal | CD90 | 0.734 | 0.707 | 0.437 | +0.027 (+0.011 to +0.041) | totalvi | yes | gain |
| stromal | EGFR | 0.217 | 0.171 | 0.106 | +0.046 (-0.005 to +0.088) | totalvi | tie | gain |
| stromal | HLA-DR | 0.513 | 0.495 | 0.288 | +0.019 (-0.036 to +0.094) | totalvi | tie | gain |
| stromal | Podoplanin | 0.622 | 0.554 | 0.348 | +0.068 (+0.030 to +0.094) | totalvi | yes | gain |

## COMET SeqIF overlap proteins

The proteins phase 2 can validate on the PsA slides, within each cell type that expresses them. `rna` is blank when the encoding gene is not on the Xenium panel.

| protein | cell type | gene on panel | totalvi | knn_mean | state_mean | state_mean_pred | rna |
|---|---|---|---|---|---|---|---|
| CD14 | Myeloid | yes | 0.519 | 0.473 | 0.386 | 0.365 | 0.363 |
| CD20 | B cell | yes | 0.705 | 0.715 | 0.685 | 0.657 | 0.598 |
| CD3 | T cell | yes | 0.213 | 0.201 | 0.160 | 0.107 | 0.064 |
| CD31 | B cell | yes | 0.745 | 0.745 | 0.723 | 0.722 | 0.653 |
| CD31 | Endothelial | yes | 0.304 | 0.267 | -0.053 | -0.075 | 0.089 |
| CD31 | Myeloid | yes | 0.364 | 0.408 | 0.224 | 0.207 | 0.207 |
| CD4 | T cell | yes | 0.697 | 0.670 | 0.634 | 0.564 | 0.445 |
| CD45(2D1) | B cell | no | 0.316 | 0.336 | 0.222 | 0.187 |  |
| CD45(2D1) | Myeloid | no | 0.440 | 0.479 | 0.301 | 0.248 |  |
| CD45(2D1) | NK | no | 0.202 | 0.228 | 0.327 | 0.195 |  |
| CD45(2D1) | T cell | no | 0.376 | 0.323 | 0.225 | 0.202 |  |
| CD56 | B cell | yes | -0.040 | -0.011 | -0.077 | -0.115 | 0.040 |
| CD56 | Fibroblast | yes | -0.028 | 0.015 | -0.081 | -0.084 | 0.034 |
| CD56 | NK | yes | 0.374 | 0.353 | 0.366 | 0.292 | 0.216 |
| CD56 | T cell | yes | -0.016 | 0.053 | 0.057 | 0.034 | 0.052 |
| CD68 | Fibroblast | yes | 0.317 | 0.342 | 0.307 | 0.297 | 0.188 |
| CD68 | Myeloid | yes | 0.499 | 0.496 | 0.394 | 0.369 | 0.247 |
| CD8a | T cell | yes | 0.617 | 0.597 | 0.609 | 0.509 | 0.654 |
| HLA-DR | B cell | no | 0.655 | 0.648 | 0.545 | 0.519 |  |
| HLA-DR | Endothelial | no | 0.513 | 0.495 | 0.288 | 0.285 |  |
| HLA-DR | Myeloid | no | 0.680 | 0.664 | 0.542 | 0.505 |  |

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
