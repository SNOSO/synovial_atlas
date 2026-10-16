# Phase 1 benchmark: donor_k5

270,422 held out cells from 70 donors, 46 proteins. Spearman is within cell type, on proteins expressed in that type.

Gate: median gain of totalVI over the cell state mean, across proteins expressed in the type, is positive in both T and B cells.

* against the annotated state mean (upper bound baseline): **PASSED**
* against the state mean of RNA transferred labels: **PASSED**

| cell type | n proteins | median totalvi | median state mean | median state mean pred | median knn mean | median rna | median gain vs state mean | n win vs state mean | n sig win vs state mean | n sig loss vs state mean | median gain vs state mean pred | n sig win vs state mean pred | n sig loss vs state mean pred |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| B cell | 15 | 0.569 | 0.442 | 0.480 | 0.579 | 0.329 | 0.049 | 14 | 10 | 0 | 0.075 | 11 | 0 |
| Endothelial | 12 | 0.284 | 0.132 | 0.128 | 0.311 | 0.126 | 0.208 | 12 | 12 | 0 | 0.226 | 11 | 0 |
| Fibroblast | 10 | 0.455 | 0.328 | 0.326 | 0.440 | 0.290 | 0.182 | 10 | 7 | 0 | 0.178 | 7 | 0 |
| Myeloid | 23 | 0.485 | 0.365 | 0.368 | 0.533 | 0.333 | 0.155 | 23 | 21 | 0 | 0.169 | 21 | 0 |
| NK | 9 | 0.431 | 0.398 | 0.362 | 0.453 | 0.337 | 0.031 | 7 | 4 | 1 | 0.069 | 6 | 0 |
| T cell | 14 | 0.533 | 0.380 | 0.398 | 0.523 | 0.219 | 0.111 | 12 | 12 | 0 | 0.110 | 12 | 0 |

Significant wins and losses use a 95% donor bootstrap interval on the difference.
Held out cells whose annotated state never occurs in their training donors (no state mean, dropped from that baseline only): 0.

## Within state (variation the annotation cannot explain)

| cell_type | knn_mean | rna | totalvi |
|---|---|---|---|
| B cell | 0.240 | 0.169 | 0.207 |
| Endothelial | 0.263 | 0.129 | 0.237 |
| Fibroblast | 0.296 | 0.203 | 0.330 |
| Myeloid | 0.366 | 0.216 | 0.366 |
| NK | 0.164 | 0.203 | 0.161 |
| T cell | 0.305 | 0.173 | 0.307 |

## Calibration

Cells whose predicted cell type disagrees with the annotation: 0.4%.

Share of total error in the least confident 10% and 20% of cells (0.10 and 0.20 mean confidence carries no information):

| confidence_measure | share_err_bottom10 | share_err_bottom20 | spearman_conf_vs_error |
|---|---|---|---|
| label_agreement | 0.101 | 0.199 | 0.049 |
| neighbor_distance | 0.103 | 0.202 | -0.000 |
| posterior_sd | 0.107 | 0.205 | 0.019 |

