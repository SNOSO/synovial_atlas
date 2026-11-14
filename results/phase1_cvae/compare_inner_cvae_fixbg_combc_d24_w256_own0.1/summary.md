# Phase 1 benchmark: donor_k5

270,422 held out cells from 70 donors, 46 proteins. Spearman is within cell type, on proteins expressed in that type.

Gate: median gain over the cell state mean, across proteins expressed in the type, is positive in both T and B cells.

* totalvi against the annotated state mean (upper bound baseline): **PASSED**; against the state mean of RNA transferred labels: **PASSED**
* knn_mean against the annotated state mean (upper bound baseline): **PASSED**; against the state mean of RNA transferred labels: **PASSED**
* cvae against the annotated state mean (upper bound baseline): **PASSED**; against the state mean of RNA transferred labels: **PASSED**

| method | cell type | n proteins | median totalvi | median knn mean | median state mean | median state mean pred | median rna | median gain vs state mean | n win vs state mean | n sig win vs state mean | n sig loss vs state mean | median gain vs state mean pred | n sig win vs state mean pred | n sig loss vs state mean pred |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| totalvi | B cell | 15 | 0.574 | 0.587 | 0.442 | 0.476 | 0.329 | 0.085 | 14 | 12 | 0 | 0.097 | 12 | 0 |
| totalvi | Endothelial | 12 | 0.365 | 0.339 | 0.132 | 0.131 | 0.126 | 0.334 | 12 | 12 | 0 | 0.358 | 12 | 0 |
| totalvi | Fibroblast | 10 | 0.469 | 0.445 | 0.328 | 0.319 | 0.290 | 0.158 | 10 | 7 | 0 | 0.171 | 8 | 0 |
| totalvi | Myeloid | 23 | 0.532 | 0.550 | 0.365 | 0.360 | 0.333 | 0.181 | 22 | 22 | 0 | 0.189 | 22 | 0 |
| totalvi | NK | 9 | 0.425 | 0.447 | 0.398 | 0.351 | 0.337 | 0.023 | 8 | 3 | 0 | 0.070 | 6 | 0 |
| totalvi | T cell | 14 | 0.526 | 0.513 | 0.380 | 0.384 | 0.219 | 0.113 | 13 | 13 | 0 | 0.135 | 13 | 0 |
| knn_mean | B cell | 15 | 0.574 | 0.587 | 0.442 | 0.476 | 0.329 | 0.071 | 15 | 13 | 0 | 0.092 | 13 | 0 |
| knn_mean | Endothelial | 12 | 0.365 | 0.339 | 0.132 | 0.131 | 0.126 | 0.291 | 12 | 12 | 0 | 0.315 | 12 | 0 |
| knn_mean | Fibroblast | 10 | 0.469 | 0.445 | 0.328 | 0.319 | 0.290 | 0.140 | 10 | 8 | 0 | 0.154 | 8 | 0 |
| knn_mean | Myeloid | 23 | 0.532 | 0.550 | 0.365 | 0.360 | 0.333 | 0.194 | 23 | 23 | 0 | 0.215 | 23 | 0 |
| knn_mean | NK | 9 | 0.425 | 0.447 | 0.398 | 0.351 | 0.337 | 0.038 | 9 | 6 | 0 | 0.072 | 9 | 0 |
| knn_mean | T cell | 14 | 0.526 | 0.513 | 0.380 | 0.384 | 0.219 | 0.112 | 14 | 13 | 0 | 0.115 | 13 | 0 |
| cvae | B cell | 15 | 0.574 | 0.587 | 0.442 | 0.476 | 0.329 | 0.101 | 14 | 13 | 0 | 0.118 | 13 | 0 |
| cvae | Endothelial | 12 | 0.365 | 0.339 | 0.132 | 0.131 | 0.126 | 0.311 | 12 | 12 | 0 | 0.311 | 12 | 0 |
| cvae | Fibroblast | 10 | 0.469 | 0.445 | 0.328 | 0.319 | 0.290 | 0.190 | 10 | 9 | 0 | 0.204 | 9 | 0 |
| cvae | Myeloid | 23 | 0.532 | 0.550 | 0.365 | 0.360 | 0.333 | 0.203 | 23 | 22 | 0 | 0.221 | 22 | 0 |
| cvae | NK | 9 | 0.425 | 0.447 | 0.398 | 0.351 | 0.337 | 0.080 | 9 | 9 | 0 | 0.118 | 9 | 0 |
| cvae | T cell | 14 | 0.526 | 0.513 | 0.380 | 0.384 | 0.219 | 0.164 | 13 | 13 | 0 | 0.166 | 13 | 0 |

Significant wins and losses use a 95% donor bootstrap interval on the difference.
Held out cells whose annotated state never occurs in their training donors (no state mean, dropped from that baseline only): 0.

## Within state (variation the annotation cannot explain)

| cell_type | cvae | knn_mean | rna | totalvi |
|---|---|---|---|---|
| B cell | 0.329 | 0.241 | 0.169 | 0.262 |
| Endothelial | 0.330 | 0.292 | 0.129 | 0.305 |
| Fibroblast | 0.368 | 0.282 | 0.203 | 0.341 |
| Myeloid | 0.407 | 0.386 | 0.216 | 0.372 |
| NK | 0.218 | 0.129 | 0.203 | 0.187 |
| T cell | 0.360 | 0.305 | 0.173 | 0.333 |

## Calibration

Cells whose predicted cell type disagrees with the annotation: 0.5%.

Share of total error in the least confident 10% and 20% of cells (0.10 and 0.20 mean confidence carries no information):

| method | confidence_measure | share_err_bottom10 | share_err_bottom20 | spearman_conf_vs_error |
|---|---|---|---|---|
| totalvi | label_agreement | 0.101 | 0.199 | 0.032 |
| totalvi | neighbor_distance | 0.101 | 0.200 | 0.008 |
| totalvi | posterior_sd | 0.096 | 0.192 | 0.015 |
| knn_mean | label_agreement | 0.101 | 0.201 | 0.002 |
| knn_mean | neighbor_distance | 0.096 | 0.191 | 0.091 |
| knn_mean | neighbor_sd | 0.108 | 0.208 | -0.015 |
| cvae | label_agreement | 0.098 | 0.195 | 0.091 |
| cvae | neighbor_distance | 0.097 | 0.193 | 0.057 |
| cvae | interval_width | 0.093 | 0.186 | 0.224 |

