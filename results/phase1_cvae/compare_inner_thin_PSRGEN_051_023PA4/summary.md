# Phase 1 benchmark: donor_k5

270,422 held out cells from 70 donors, 46 proteins. Spearman is within cell type, on proteins expressed in that type.

Gate: median gain over the cell state mean, across proteins expressed in the type, is positive in both T and B cells.

* totalvi against the annotated state mean (upper bound baseline): **NOT PASSED**; against the state mean of RNA transferred labels: **PASSED**
* knn_mean against the annotated state mean (upper bound baseline): **NOT PASSED**; against the state mean of RNA transferred labels: **PASSED**
* cvae against the annotated state mean (upper bound baseline): **NOT PASSED**; against the state mean of RNA transferred labels: **NOT PASSED**

| method | cell type | n proteins | median totalvi | median knn mean | median state mean | median state mean pred | median rna | median gain vs state mean | n win vs state mean | n sig win vs state mean | n sig loss vs state mean | median gain vs state mean pred | n sig win vs state mean pred | n sig loss vs state mean pred |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| totalvi | B cell | 15 | 0.435 | 0.454 | 0.442 | 0.392 | 0.189 | -0.006 | 7 | 2 | 3 | 0.061 | 10 | 0 |
| totalvi | Endothelial | 12 | 0.337 | 0.307 | 0.132 | 0.123 | 0.095 | 0.272 | 12 | 11 | 0 | 0.328 | 11 | 0 |
| totalvi | Fibroblast | 10 | 0.429 | 0.419 | 0.328 | 0.319 | 0.178 | 0.132 | 10 | 8 | 0 | 0.145 | 8 | 0 |
| totalvi | Myeloid | 23 | 0.497 | 0.470 | 0.365 | 0.342 | 0.193 | 0.113 | 22 | 22 | 0 | 0.167 | 22 | 0 |
| totalvi | NK | 9 | 0.276 | 0.249 | 0.398 | 0.186 | 0.132 | -0.126 | 1 | 0 | 7 | 0.070 | 6 | 0 |
| totalvi | T cell | 14 | 0.403 | 0.402 | 0.380 | 0.256 | 0.110 | 0.010 | 8 | 3 | 3 | 0.130 | 13 | 0 |
| knn_mean | B cell | 15 | 0.435 | 0.454 | 0.442 | 0.392 | 0.189 | 0.003 | 9 | 2 | 4 | 0.093 | 13 | 0 |
| knn_mean | Endothelial | 12 | 0.337 | 0.307 | 0.132 | 0.123 | 0.095 | 0.232 | 12 | 12 | 0 | 0.263 | 12 | 0 |
| knn_mean | Fibroblast | 10 | 0.429 | 0.419 | 0.328 | 0.319 | 0.178 | 0.120 | 10 | 6 | 0 | 0.137 | 7 | 0 |
| knn_mean | Myeloid | 23 | 0.497 | 0.470 | 0.365 | 0.342 | 0.193 | 0.116 | 23 | 22 | 0 | 0.172 | 23 | 0 |
| knn_mean | NK | 9 | 0.276 | 0.249 | 0.398 | 0.186 | 0.132 | -0.159 | 0 | 0 | 8 | 0.069 | 9 | 0 |
| knn_mean | T cell | 14 | 0.403 | 0.402 | 0.380 | 0.256 | 0.110 | -0.011 | 4 | 3 | 4 | 0.098 | 13 | 0 |
| cvae | B cell | 15 | 0.435 | 0.454 | 0.442 | 0.392 | 0.189 | -0.107 | 2 | 0 | 11 | -0.020 | 4 | 5 |
| cvae | Endothelial | 12 | 0.337 | 0.307 | 0.132 | 0.123 | 0.095 | 0.220 | 12 | 11 | 0 | 0.240 | 12 | 0 |
| cvae | Fibroblast | 10 | 0.429 | 0.419 | 0.328 | 0.319 | 0.178 | 0.132 | 9 | 7 | 1 | 0.143 | 8 | 1 |
| cvae | Myeloid | 23 | 0.497 | 0.470 | 0.365 | 0.342 | 0.193 | 0.019 | 15 | 9 | 5 | 0.086 | 14 | 1 |
| cvae | NK | 9 | 0.276 | 0.249 | 0.398 | 0.186 | 0.132 | -0.167 | 0 | 0 | 9 | 0.033 | 3 | 0 |
| cvae | T cell | 14 | 0.403 | 0.402 | 0.380 | 0.256 | 0.110 | -0.116 | 2 | 0 | 10 | 0.015 | 4 | 2 |

Significant wins and losses use a 95% donor bootstrap interval on the difference.
Held out cells whose annotated state never occurs in their training donors (no state mean, dropped from that baseline only): 0.

## Within state (variation the annotation cannot explain)

| cell_type | cvae | knn_mean | rna | totalvi |
|---|---|---|---|---|
| B cell | 0.102 | 0.134 | 0.100 | 0.131 |
| Endothelial | 0.235 | 0.263 | 0.090 | 0.291 |
| Fibroblast | 0.238 | 0.243 | 0.152 | 0.290 |
| Myeloid | 0.220 | 0.294 | 0.100 | 0.288 |
| NK | 0.099 | 0.053 | 0.099 | 0.085 |
| T cell | 0.154 | 0.198 | 0.063 | 0.235 |

## Calibration

Cells whose predicted cell type disagrees with the annotation: 3.8%.

Share of total error in the least confident 10% and 20% of cells (0.10 and 0.20 mean confidence carries no information):

| method | confidence_measure | share_err_bottom10 | share_err_bottom20 | spearman_conf_vs_error |
|---|---|---|---|---|
| totalvi | label_agreement | 0.105 | 0.206 | -0.031 |
| totalvi | neighbor_distance | 0.100 | 0.196 | 0.011 |
| totalvi | posterior_sd | 0.109 | 0.204 | -0.045 |
| knn_mean | label_agreement | 0.107 | 0.211 | -0.095 |
| knn_mean | neighbor_distance | 0.092 | 0.185 | 0.152 |
| knn_mean | neighbor_sd | 0.107 | 0.209 | -0.031 |
| cvae | label_agreement | 0.104 | 0.205 | -0.019 |
| cvae | neighbor_distance | 0.097 | 0.194 | 0.058 |
| cvae | interval_width | 0.107 | 0.207 | 0.038 |

