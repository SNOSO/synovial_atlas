# Phase 1 benchmark: donor_k5

270,422 held out cells from 70 donors, 46 proteins. Spearman is within cell type, on proteins expressed in that type.

Gate: median gain over the cell state mean, across proteins expressed in the type, is positive in both T and B cells.

* totalvi against the annotated state mean (upper bound baseline): **PASSED**; against the state mean of RNA transferred labels: **PASSED**
* knn_mean against the annotated state mean (upper bound baseline): **PASSED**; against the state mean of RNA transferred labels: **PASSED**
* cvae against the annotated state mean (upper bound baseline): **PASSED**; against the state mean of RNA transferred labels: **PASSED**

| method | cell type | n proteins | median totalvi | median knn mean | median state mean | median state mean pred | median rna | median gain vs state mean | n win vs state mean | n sig win vs state mean | n sig loss vs state mean | median gain vs state mean pred | n sig win vs state mean pred | n sig loss vs state mean pred |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| totalvi | B cell | 15 | 0.540 | 0.543 | 0.442 | 0.447 | 0.299 | 0.020 | 12 | 6 | 1 | 0.046 | 8 | 0 |
| totalvi | Endothelial | 12 | 0.270 | 0.262 | 0.132 | 0.112 | 0.108 | 0.213 | 12 | 12 | 0 | 0.245 | 11 | 0 |
| totalvi | Fibroblast | 10 | 0.430 | 0.423 | 0.328 | 0.322 | 0.207 | 0.156 | 10 | 7 | 0 | 0.160 | 8 | 0 |
| totalvi | Myeloid | 23 | 0.483 | 0.506 | 0.365 | 0.348 | 0.268 | 0.129 | 22 | 20 | 0 | 0.171 | 21 | 0 |
| totalvi | NK | 9 | 0.376 | 0.368 | 0.398 | 0.296 | 0.262 | -0.023 | 3 | 0 | 3 | 0.097 | 7 | 0 |
| totalvi | T cell | 14 | 0.457 | 0.439 | 0.380 | 0.345 | 0.166 | 0.062 | 12 | 10 | 1 | 0.111 | 12 | 0 |
| knn_mean | B cell | 15 | 0.540 | 0.543 | 0.442 | 0.447 | 0.299 | 0.040 | 14 | 11 | 1 | 0.080 | 15 | 0 |
| knn_mean | Endothelial | 12 | 0.270 | 0.262 | 0.132 | 0.112 | 0.108 | 0.209 | 12 | 12 | 0 | 0.216 | 12 | 0 |
| knn_mean | Fibroblast | 10 | 0.430 | 0.423 | 0.328 | 0.322 | 0.207 | 0.125 | 10 | 10 | 0 | 0.130 | 9 | 0 |
| knn_mean | Myeloid | 23 | 0.483 | 0.506 | 0.365 | 0.348 | 0.268 | 0.135 | 23 | 23 | 0 | 0.175 | 23 | 0 |
| knn_mean | NK | 9 | 0.376 | 0.368 | 0.398 | 0.296 | 0.262 | -0.021 | 1 | 1 | 3 | 0.086 | 8 | 0 |
| knn_mean | T cell | 14 | 0.457 | 0.439 | 0.380 | 0.345 | 0.166 | 0.034 | 13 | 9 | 0 | 0.087 | 13 | 0 |
| cvae | B cell | 15 | 0.540 | 0.543 | 0.442 | 0.447 | 0.299 | 0.051 | 13 | 7 | 2 | 0.080 | 10 | 0 |
| cvae | Endothelial | 12 | 0.270 | 0.262 | 0.132 | 0.112 | 0.108 | 0.224 | 12 | 11 | 0 | 0.237 | 11 | 0 |
| cvae | Fibroblast | 10 | 0.430 | 0.423 | 0.328 | 0.322 | 0.207 | 0.134 | 9 | 7 | 0 | 0.148 | 8 | 0 |
| cvae | Myeloid | 23 | 0.483 | 0.506 | 0.365 | 0.348 | 0.268 | 0.125 | 22 | 21 | 0 | 0.158 | 22 | 0 |
| cvae | NK | 9 | 0.376 | 0.368 | 0.398 | 0.296 | 0.262 | -0.083 | 1 | 0 | 6 | 0.054 | 3 | 1 |
| cvae | T cell | 14 | 0.457 | 0.439 | 0.380 | 0.345 | 0.166 | 0.027 | 11 | 6 | 3 | 0.085 | 12 | 0 |

Significant wins and losses use a 95% donor bootstrap interval on the difference.
Held out cells whose annotated state never occurs in their training donors (no state mean, dropped from that baseline only): 0.

## Within state (variation the annotation cannot explain)

| cell_type | cvae | knn_mean | rna | totalvi |
|---|---|---|---|---|
| B cell | 0.221 | 0.158 | 0.106 | 0.164 |
| Endothelial | 0.202 | 0.204 | 0.122 | 0.217 |
| Fibroblast | 0.257 | 0.260 | 0.126 | 0.307 |
| Myeloid | 0.314 | 0.341 | 0.144 | 0.328 |
| NK | 0.133 | 0.100 | 0.133 | 0.165 |
| T cell | 0.255 | 0.245 | 0.114 | 0.264 |

## Calibration

Cells whose predicted cell type disagrees with the annotation: 1.4%.

Share of total error in the least confident 10% and 20% of cells (0.10 and 0.20 mean confidence carries no information):

| method | confidence_measure | share_err_bottom10 | share_err_bottom20 | spearman_conf_vs_error |
|---|---|---|---|---|
| totalvi | label_agreement | 0.103 | 0.203 | -0.001 |
| totalvi | neighbor_distance | 0.103 | 0.205 | -0.058 |
| totalvi | posterior_sd | 0.107 | 0.205 | 0.034 |
| knn_mean | label_agreement | 0.105 | 0.208 | -0.055 |
| knn_mean | neighbor_distance | 0.097 | 0.195 | 0.064 |
| knn_mean | neighbor_sd | 0.106 | 0.207 | -0.035 |
| cvae | label_agreement | 0.103 | 0.203 | 0.002 |
| cvae | neighbor_distance | 0.102 | 0.203 | -0.027 |
| cvae | interval_width | 0.104 | 0.199 | 0.117 |

