# Phase 1 benchmark: donor_k5

59,369 held out cells from 14 donors, 46 proteins. Spearman is within cell type, on proteins expressed in that type.

Gate: median gain over the cell state mean, across proteins expressed in the type, is positive in both T and B cells.

* totalvi against the annotated state mean (upper bound baseline): **PASSED**; against the state mean of RNA transferred labels: **PASSED**
* knn_mean against the annotated state mean (upper bound baseline): **PASSED**; against the state mean of RNA transferred labels: **PASSED**

| method | cell type | n proteins | median totalvi | median knn mean | median state mean | median state mean pred | median rna | median gain vs state mean | n win vs state mean | n sig win vs state mean | n sig loss vs state mean | median gain vs state mean pred | n sig win vs state mean pred | n sig loss vs state mean pred |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| totalvi | B cell | 15 | 0.465 | 0.469 | 0.398 | 0.401 | 0.270 | 0.067 | 12 | 9 | 0 | 0.057 | 11 | 0 |
| totalvi | Endothelial | 12 | 0.384 | 0.309 | 0.199 | 0.195 | 0.103 | 0.259 | 12 | 12 | 0 | 0.278 | 12 | 0 |
| totalvi | Fibroblast | 10 | 0.355 | 0.350 | 0.296 | 0.299 | 0.217 | 0.100 | 7 | 6 | 0 | 0.098 | 5 | 0 |
| totalvi | Myeloid | 21 | 0.569 | 0.593 | 0.459 | 0.470 | 0.367 | 0.122 | 20 | 17 | 1 | 0.108 | 18 | 1 |
| totalvi | NK | 9 | 0.436 | 0.459 | 0.406 | 0.368 | 0.312 | 0.040 | 7 | 3 | 0 | 0.042 | 3 | 0 |
| totalvi | T cell | 14 | 0.571 | 0.565 | 0.413 | 0.441 | 0.231 | 0.113 | 13 | 12 | 0 | 0.095 | 13 | 0 |
| knn_mean | B cell | 15 | 0.465 | 0.469 | 0.398 | 0.401 | 0.270 | 0.063 | 12 | 11 | 0 | 0.089 | 11 | 0 |
| knn_mean | Endothelial | 12 | 0.384 | 0.309 | 0.199 | 0.195 | 0.103 | 0.170 | 12 | 10 | 0 | 0.167 | 10 | 0 |
| knn_mean | Fibroblast | 10 | 0.355 | 0.350 | 0.296 | 0.299 | 0.217 | 0.073 | 8 | 6 | 0 | 0.073 | 3 | 0 |
| knn_mean | Myeloid | 21 | 0.569 | 0.593 | 0.459 | 0.470 | 0.367 | 0.146 | 21 | 19 | 0 | 0.129 | 20 | 0 |
| knn_mean | NK | 9 | 0.436 | 0.459 | 0.406 | 0.368 | 0.312 | 0.039 | 8 | 3 | 0 | 0.052 | 6 | 0 |
| knn_mean | T cell | 14 | 0.571 | 0.565 | 0.413 | 0.441 | 0.231 | 0.114 | 14 | 12 | 0 | 0.096 | 13 | 0 |

Significant wins and losses use a 95% donor bootstrap interval on the difference.
Held out cells whose annotated state never occurs in their training donors (no state mean, dropped from that baseline only): 0.

## Within state (variation the annotation cannot explain)

| cell_type | knn_mean | rna | totalvi |
|---|---|---|---|
| B cell | 0.279 | 0.173 | 0.311 |
| Endothelial | 0.325 | 0.096 | 0.353 |
| Fibroblast | 0.204 | 0.140 | 0.277 |
| Myeloid | 0.430 | 0.198 | 0.408 |
| NK | 0.244 | 0.201 | 0.262 |
| T cell | 0.376 | 0.168 | 0.397 |

## Calibration

Cells whose predicted cell type disagrees with the annotation: 0.4%.

Share of total error in the least confident 10% and 20% of cells (0.10 and 0.20 mean confidence carries no information):

| method | confidence_measure | share_err_bottom10 | share_err_bottom20 | spearman_conf_vs_error |
|---|---|---|---|---|
| totalvi | label_agreement | 0.100 | 0.198 | 0.045 |
| totalvi | neighbor_distance | 0.102 | 0.204 | -0.026 |
| totalvi | posterior_sd | 0.105 | 0.203 | -0.034 |
| knn_mean | label_agreement | 0.100 | 0.199 | 0.031 |
| knn_mean | neighbor_distance | 0.095 | 0.193 | 0.083 |
| knn_mean | neighbor_sd | 0.106 | 0.209 | -0.064 |

