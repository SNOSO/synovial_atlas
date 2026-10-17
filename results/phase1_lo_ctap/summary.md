# Phase 1 benchmark: lo_ctap

270,422 held out cells from 70 donors, 46 proteins. Spearman is within cell type, on proteins expressed in that type.

Gate: median gain of totalVI over the cell state mean, across proteins expressed in the type, is positive in both T and B cells.

* against the annotated state mean (upper bound baseline): **PASSED**
* against the state mean of RNA transferred labels: **PASSED**

| cell type | n proteins | median totalvi | median state mean | median state mean pred | median knn mean | median rna | median gain vs state mean | n win vs state mean | n sig win vs state mean | n sig loss vs state mean | median gain vs state mean pred | n sig win vs state mean pred | n sig loss vs state mean pred |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| B cell | 15 | 0.589 | 0.439 | 0.465 | 0.574 | 0.329 | 0.063 | 15 | 10 | 0 | 0.086 | 11 | 0 |
| Endothelial | 12 | 0.276 | 0.080 | 0.077 | 0.283 | 0.126 | 0.294 | 12 | 12 | 0 | 0.265 | 12 | 0 |
| Fibroblast | 10 | 0.459 | 0.333 | 0.323 | 0.449 | 0.290 | 0.167 | 10 | 9 | 0 | 0.168 | 9 | 0 |
| Myeloid | 23 | 0.505 | 0.362 | 0.361 | 0.520 | 0.333 | 0.151 | 23 | 21 | 0 | 0.145 | 20 | 0 |
| NK | 9 | 0.435 | 0.369 | 0.349 | 0.440 | 0.337 | 0.035 | 6 | 3 | 1 | 0.056 | 5 | 0 |
| T cell | 14 | 0.542 | 0.387 | 0.398 | 0.529 | 0.219 | 0.124 | 13 | 13 | 0 | 0.129 | 13 | 0 |

Significant wins and losses use a 95% donor bootstrap interval on the difference.
Held out cells whose annotated state never occurs in their training donors (no state mean, dropped from that baseline only): 0.

## Within state (variation the annotation cannot explain)

| cell_type | knn_mean | rna | totalvi |
|---|---|---|---|
| B cell | 0.209 | 0.169 | 0.226 |
| Endothelial | 0.226 | 0.129 | 0.262 |
| Fibroblast | 0.291 | 0.203 | 0.323 |
| Myeloid | 0.345 | 0.216 | 0.327 |
| NK | 0.146 | 0.203 | 0.165 |
| T cell | 0.286 | 0.173 | 0.327 |

## Calibration

Cells whose predicted cell type disagrees with the annotation: 0.4%.

Share of total error in the least confident 10% and 20% of cells (0.10 and 0.20 mean confidence carries no information):

| confidence_measure | share_err_bottom10 | share_err_bottom20 | spearman_conf_vs_error |
|---|---|---|---|
| label_agreement | 0.102 | 0.201 | 0.052 |
| neighbor_distance | 0.102 | 0.202 | -0.016 |
| posterior_sd | 0.105 | 0.202 | 0.082 |

