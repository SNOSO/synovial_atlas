# Phase 1 benchmark: donor_k5

270,422 held out cells from 70 donors, 46 proteins. Spearman is within cell type, on proteins expressed in that type.

Gate: median gain over the cell state mean, across proteins expressed in the type, is positive in both T and B cells.

* totalvi against the annotated state mean (upper bound baseline): **PASSED**; against the state mean of RNA transferred labels: **PASSED**
* knn_mean against the annotated state mean (upper bound baseline): **PASSED**; against the state mean of RNA transferred labels: **PASSED**
* cvae against the annotated state mean (upper bound baseline): **PASSED**; against the state mean of RNA transferred labels: **PASSED**

| method | cell type | n proteins | median totalvi | median knn mean | median state mean | median state mean pred | median rna | median gain vs state mean | n win vs state mean | n sig win vs state mean | n sig loss vs state mean | median gain vs state mean pred | n sig win vs state mean pred | n sig loss vs state mean pred |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| totalvi | B cell | 15 | 0.544 | 0.553 | 0.442 | 0.441 | 0.299 | 0.037 | 12 | 9 | 0 | 0.075 | 12 | 0 |
| totalvi | Endothelial | 12 | 0.314 | 0.300 | 0.132 | 0.120 | 0.108 | 0.263 | 12 | 11 | 0 | 0.307 | 11 | 0 |
| totalvi | Fibroblast | 10 | 0.436 | 0.418 | 0.328 | 0.315 | 0.207 | 0.128 | 10 | 8 | 0 | 0.149 | 8 | 0 |
| totalvi | Myeloid | 23 | 0.519 | 0.497 | 0.365 | 0.347 | 0.268 | 0.140 | 22 | 22 | 0 | 0.174 | 22 | 0 |
| totalvi | NK | 9 | 0.356 | 0.353 | 0.398 | 0.292 | 0.262 | -0.083 | 3 | 1 | 6 | 0.064 | 7 | 0 |
| totalvi | T cell | 14 | 0.454 | 0.452 | 0.380 | 0.324 | 0.166 | 0.057 | 13 | 11 | 1 | 0.132 | 13 | 0 |
| knn_mean | B cell | 15 | 0.544 | 0.553 | 0.442 | 0.441 | 0.299 | 0.053 | 13 | 10 | 0 | 0.085 | 13 | 0 |
| knn_mean | Endothelial | 12 | 0.314 | 0.300 | 0.132 | 0.120 | 0.108 | 0.212 | 12 | 12 | 0 | 0.232 | 12 | 0 |
| knn_mean | Fibroblast | 10 | 0.436 | 0.418 | 0.328 | 0.315 | 0.207 | 0.116 | 10 | 8 | 0 | 0.137 | 7 | 0 |
| knn_mean | Myeloid | 23 | 0.519 | 0.497 | 0.365 | 0.347 | 0.268 | 0.161 | 23 | 23 | 0 | 0.192 | 23 | 0 |
| knn_mean | NK | 9 | 0.356 | 0.353 | 0.398 | 0.292 | 0.262 | -0.039 | 1 | 1 | 3 | 0.072 | 9 | 0 |
| knn_mean | T cell | 14 | 0.454 | 0.452 | 0.380 | 0.324 | 0.166 | 0.044 | 12 | 11 | 0 | 0.107 | 13 | 0 |
| cvae | B cell | 15 | 0.544 | 0.553 | 0.442 | 0.441 | 0.299 | 0.051 | 13 | 7 | 2 | 0.081 | 10 | 0 |
| cvae | Endothelial | 12 | 0.314 | 0.300 | 0.132 | 0.120 | 0.108 | 0.224 | 12 | 11 | 0 | 0.239 | 11 | 0 |
| cvae | Fibroblast | 10 | 0.436 | 0.418 | 0.328 | 0.315 | 0.207 | 0.134 | 9 | 7 | 0 | 0.155 | 8 | 0 |
| cvae | Myeloid | 23 | 0.519 | 0.497 | 0.365 | 0.347 | 0.268 | 0.125 | 22 | 21 | 0 | 0.148 | 22 | 0 |
| cvae | NK | 9 | 0.356 | 0.353 | 0.398 | 0.292 | 0.262 | -0.083 | 1 | 0 | 6 | 0.064 | 4 | 0 |
| cvae | T cell | 14 | 0.454 | 0.452 | 0.380 | 0.324 | 0.166 | 0.027 | 11 | 6 | 3 | 0.104 | 12 | 0 |

Significant wins and losses use a 95% donor bootstrap interval on the difference.
Held out cells whose annotated state never occurs in their training donors (no state mean, dropped from that baseline only): 0.

## Within state (variation the annotation cannot explain)

| cell_type | cvae | knn_mean | rna | totalvi |
|---|---|---|---|---|
| B cell | 0.221 | 0.193 | 0.106 | 0.224 |
| Endothelial | 0.202 | 0.231 | 0.122 | 0.290 |
| Fibroblast | 0.257 | 0.253 | 0.126 | 0.303 |
| Myeloid | 0.314 | 0.325 | 0.144 | 0.329 |
| NK | 0.133 | 0.093 | 0.133 | 0.126 |
| T cell | 0.255 | 0.252 | 0.114 | 0.278 |

## Calibration

Cells whose predicted cell type disagrees with the annotation: 1.7%.

Share of total error in the least confident 10% and 20% of cells (0.10 and 0.20 mean confidence carries no information):

| method | confidence_measure | share_err_bottom10 | share_err_bottom20 | spearman_conf_vs_error |
|---|---|---|---|---|
| totalvi | label_agreement | 0.102 | 0.200 | 0.014 |
| totalvi | neighbor_distance | 0.103 | 0.202 | -0.027 |
| totalvi | posterior_sd | 0.101 | 0.197 | -0.010 |
| knn_mean | label_agreement | 0.105 | 0.206 | -0.047 |
| knn_mean | neighbor_distance | 0.096 | 0.190 | 0.106 |
| knn_mean | neighbor_sd | 0.109 | 0.210 | -0.036 |
| cvae | label_agreement | 0.102 | 0.202 | 0.011 |
| cvae | neighbor_distance | 0.100 | 0.198 | 0.024 |
| cvae | interval_width | 0.104 | 0.199 | 0.117 |

