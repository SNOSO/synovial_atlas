# Phase 1 benchmark: donor_k5

270,422 held out cells from 70 donors, 46 proteins. Spearman is within cell type, on proteins expressed in that type.

Gate: median gain over the cell state mean, across proteins expressed in the type, is positive in both T and B cells.

* totalvi against the annotated state mean (upper bound baseline): **PASSED**; against the state mean of RNA transferred labels: **PASSED**
* knn_mean against the annotated state mean (upper bound baseline): **PASSED**; against the state mean of RNA transferred labels: **PASSED**
* cvae against the annotated state mean (upper bound baseline): **PASSED**; against the state mean of RNA transferred labels: **PASSED**

| method | cell type | n proteins | median totalvi | median knn mean | median state mean | median state mean pred | median rna | median gain vs state mean | n win vs state mean | n sig win vs state mean | n sig loss vs state mean | median gain vs state mean pred | n sig win vs state mean pred | n sig loss vs state mean pred |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| totalvi | B cell | 15 | 0.569 | 0.579 | 0.442 | 0.480 | 0.329 | 0.049 | 14 | 10 | 0 | 0.075 | 11 | 0 |
| totalvi | Endothelial | 12 | 0.284 | 0.311 | 0.132 | 0.128 | 0.126 | 0.208 | 12 | 12 | 0 | 0.226 | 11 | 0 |
| totalvi | Fibroblast | 10 | 0.455 | 0.440 | 0.328 | 0.326 | 0.290 | 0.182 | 10 | 7 | 0 | 0.178 | 7 | 0 |
| totalvi | Myeloid | 23 | 0.485 | 0.533 | 0.365 | 0.368 | 0.333 | 0.155 | 23 | 21 | 0 | 0.169 | 21 | 0 |
| totalvi | NK | 9 | 0.431 | 0.453 | 0.398 | 0.362 | 0.337 | 0.031 | 7 | 4 | 1 | 0.069 | 6 | 0 |
| totalvi | T cell | 14 | 0.533 | 0.523 | 0.380 | 0.398 | 0.219 | 0.111 | 12 | 12 | 0 | 0.110 | 12 | 0 |
| knn_mean | B cell | 15 | 0.569 | 0.579 | 0.442 | 0.480 | 0.329 | 0.066 | 15 | 12 | 0 | 0.097 | 13 | 0 |
| knn_mean | Endothelial | 12 | 0.284 | 0.311 | 0.132 | 0.128 | 0.126 | 0.229 | 12 | 12 | 0 | 0.232 | 12 | 0 |
| knn_mean | Fibroblast | 10 | 0.455 | 0.440 | 0.328 | 0.326 | 0.290 | 0.142 | 10 | 8 | 0 | 0.147 | 9 | 0 |
| knn_mean | Myeloid | 23 | 0.485 | 0.533 | 0.365 | 0.368 | 0.333 | 0.186 | 23 | 23 | 0 | 0.196 | 23 | 0 |
| knn_mean | NK | 9 | 0.431 | 0.453 | 0.398 | 0.362 | 0.337 | 0.049 | 9 | 7 | 0 | 0.068 | 9 | 0 |
| knn_mean | T cell | 14 | 0.533 | 0.523 | 0.380 | 0.398 | 0.219 | 0.119 | 14 | 13 | 0 | 0.117 | 13 | 0 |
| cvae | B cell | 15 | 0.569 | 0.579 | 0.442 | 0.480 | 0.329 | 0.101 | 14 | 13 | 0 | 0.117 | 13 | 0 |
| cvae | Endothelial | 12 | 0.284 | 0.311 | 0.132 | 0.128 | 0.126 | 0.311 | 12 | 12 | 0 | 0.313 | 12 | 0 |
| cvae | Fibroblast | 10 | 0.455 | 0.440 | 0.328 | 0.326 | 0.290 | 0.190 | 10 | 9 | 0 | 0.195 | 9 | 0 |
| cvae | Myeloid | 23 | 0.485 | 0.533 | 0.365 | 0.368 | 0.333 | 0.203 | 23 | 22 | 0 | 0.216 | 22 | 0 |
| cvae | NK | 9 | 0.431 | 0.453 | 0.398 | 0.362 | 0.337 | 0.080 | 9 | 9 | 0 | 0.104 | 9 | 0 |
| cvae | T cell | 14 | 0.533 | 0.523 | 0.380 | 0.398 | 0.219 | 0.164 | 13 | 13 | 0 | 0.151 | 13 | 0 |

Significant wins and losses use a 95% donor bootstrap interval on the difference.
Held out cells whose annotated state never occurs in their training donors (no state mean, dropped from that baseline only): 0.

## Within state (variation the annotation cannot explain)

| cell_type | cvae | knn_mean | rna | totalvi |
|---|---|---|---|---|
| B cell | 0.329 | 0.240 | 0.169 | 0.207 |
| Endothelial | 0.330 | 0.263 | 0.129 | 0.237 |
| Fibroblast | 0.368 | 0.296 | 0.203 | 0.330 |
| Myeloid | 0.407 | 0.366 | 0.216 | 0.366 |
| NK | 0.218 | 0.164 | 0.203 | 0.161 |
| T cell | 0.360 | 0.305 | 0.173 | 0.307 |

## Calibration

Cells whose predicted cell type disagrees with the annotation: 0.4%.

Share of total error in the least confident 10% and 20% of cells (0.10 and 0.20 mean confidence carries no information):

| method | confidence_measure | share_err_bottom10 | share_err_bottom20 | spearman_conf_vs_error |
|---|---|---|---|---|
| totalvi | label_agreement | 0.101 | 0.199 | 0.049 |
| totalvi | neighbor_distance | 0.103 | 0.202 | -0.000 |
| totalvi | posterior_sd | 0.107 | 0.205 | 0.019 |
| knn_mean | label_agreement | 0.101 | 0.201 | 0.005 |
| knn_mean | neighbor_distance | 0.098 | 0.194 | 0.081 |
| cvae | label_agreement | 0.099 | 0.196 | 0.083 |
| cvae | neighbor_distance | 0.100 | 0.197 | 0.051 |
| cvae | interval_width | 0.093 | 0.186 | 0.224 |

