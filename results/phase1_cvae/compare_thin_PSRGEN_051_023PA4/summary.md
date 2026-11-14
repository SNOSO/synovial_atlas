# Phase 1 benchmark: donor_k5

270,422 held out cells from 70 donors, 46 proteins. Spearman is within cell type, on proteins expressed in that type.

Gate: median gain over the cell state mean, across proteins expressed in the type, is positive in both T and B cells.

* totalvi against the annotated state mean (upper bound baseline): **NOT PASSED**; against the state mean of RNA transferred labels: **PASSED**
* knn_mean against the annotated state mean (upper bound baseline): **NOT PASSED**; against the state mean of RNA transferred labels: **PASSED**
* cvae against the annotated state mean (upper bound baseline): **NOT PASSED**; against the state mean of RNA transferred labels: **NOT PASSED**

| method | cell type | n proteins | median totalvi | median knn mean | median state mean | median state mean pred | median rna | median gain vs state mean | n win vs state mean | n sig win vs state mean | n sig loss vs state mean | median gain vs state mean pred | n sig win vs state mean pred | n sig loss vs state mean pred |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| totalvi | B cell | 15 | 0.431 | 0.443 | 0.442 | 0.387 | 0.189 | -0.006 | 6 | 2 | 4 | 0.058 | 10 | 0 |
| totalvi | Endothelial | 12 | 0.277 | 0.293 | 0.132 | 0.110 | 0.095 | 0.235 | 12 | 12 | 0 | 0.257 | 12 | 0 |
| totalvi | Fibroblast | 10 | 0.439 | 0.424 | 0.328 | 0.323 | 0.178 | 0.154 | 10 | 7 | 0 | 0.152 | 7 | 0 |
| totalvi | Myeloid | 23 | 0.462 | 0.464 | 0.365 | 0.330 | 0.193 | 0.111 | 23 | 19 | 0 | 0.168 | 22 | 0 |
| totalvi | NK | 9 | 0.305 | 0.271 | 0.398 | 0.191 | 0.132 | -0.054 | 1 | 0 | 6 | 0.099 | 6 | 0 |
| totalvi | T cell | 14 | 0.411 | 0.367 | 0.380 | 0.288 | 0.110 | 0.015 | 9 | 2 | 2 | 0.103 | 12 | 0 |
| knn_mean | B cell | 15 | 0.431 | 0.443 | 0.442 | 0.387 | 0.189 | -0.006 | 5 | 1 | 4 | 0.057 | 13 | 0 |
| knn_mean | Endothelial | 12 | 0.277 | 0.293 | 0.132 | 0.110 | 0.095 | 0.206 | 12 | 12 | 0 | 0.219 | 12 | 0 |
| knn_mean | Fibroblast | 10 | 0.439 | 0.424 | 0.328 | 0.323 | 0.178 | 0.128 | 10 | 8 | 0 | 0.134 | 8 | 0 |
| knn_mean | Myeloid | 23 | 0.462 | 0.464 | 0.365 | 0.330 | 0.193 | 0.114 | 23 | 21 | 0 | 0.158 | 23 | 0 |
| knn_mean | NK | 9 | 0.305 | 0.271 | 0.398 | 0.191 | 0.132 | -0.131 | 0 | 0 | 8 | 0.084 | 8 | 0 |
| knn_mean | T cell | 14 | 0.411 | 0.367 | 0.380 | 0.288 | 0.110 | -0.029 | 4 | 0 | 7 | 0.075 | 11 | 0 |
| cvae | B cell | 15 | 0.431 | 0.443 | 0.442 | 0.387 | 0.189 | -0.107 | 2 | 0 | 11 | -0.031 | 2 | 5 |
| cvae | Endothelial | 12 | 0.277 | 0.293 | 0.132 | 0.110 | 0.095 | 0.220 | 12 | 11 | 0 | 0.238 | 12 | 0 |
| cvae | Fibroblast | 10 | 0.439 | 0.424 | 0.328 | 0.323 | 0.178 | 0.132 | 9 | 7 | 1 | 0.140 | 7 | 1 |
| cvae | Myeloid | 23 | 0.462 | 0.464 | 0.365 | 0.330 | 0.193 | 0.019 | 15 | 9 | 5 | 0.087 | 15 | 2 |
| cvae | NK | 9 | 0.305 | 0.271 | 0.398 | 0.191 | 0.132 | -0.167 | 0 | 0 | 9 | 0.034 | 3 | 0 |
| cvae | T cell | 14 | 0.411 | 0.367 | 0.380 | 0.288 | 0.110 | -0.116 | 2 | 0 | 10 | -0.003 | 3 | 4 |

Significant wins and losses use a 95% donor bootstrap interval on the difference.
Held out cells whose annotated state never occurs in their training donors (no state mean, dropped from that baseline only): 0.

## Within state (variation the annotation cannot explain)

| cell_type | cvae | knn_mean | rna | totalvi |
|---|---|---|---|---|
| B cell | 0.102 | 0.115 | 0.100 | 0.167 |
| Endothelial | 0.235 | 0.228 | 0.090 | 0.224 |
| Fibroblast | 0.238 | 0.256 | 0.152 | 0.304 |
| Myeloid | 0.220 | 0.292 | 0.100 | 0.281 |
| NK | 0.099 | 0.096 | 0.099 | 0.117 |
| T cell | 0.154 | 0.164 | 0.063 | 0.208 |

## Calibration

Cells whose predicted cell type disagrees with the annotation: 3.2%.

Share of total error in the least confident 10% and 20% of cells (0.10 and 0.20 mean confidence carries no information):

| method | confidence_measure | share_err_bottom10 | share_err_bottom20 | spearman_conf_vs_error |
|---|---|---|---|---|
| totalvi | label_agreement | 0.107 | 0.208 | -0.045 |
| totalvi | neighbor_distance | 0.100 | 0.199 | -0.016 |
| totalvi | posterior_sd | 0.112 | 0.207 | 0.025 |
| knn_mean | label_agreement | 0.111 | 0.215 | -0.120 |
| knn_mean | neighbor_distance | 0.093 | 0.187 | 0.141 |
| knn_mean | neighbor_sd | 0.111 | 0.212 | -0.058 |
| cvae | label_agreement | 0.104 | 0.205 | -0.031 |
| cvae | neighbor_distance | 0.100 | 0.199 | 0.011 |
| cvae | interval_width | 0.107 | 0.207 | 0.038 |

