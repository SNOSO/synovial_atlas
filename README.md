# synovial_atlas

Imputing single cell surface protein from synovial spatial transcriptomics, using the AMP phase 2 synovial CITE-seq (Zhang et al. 2023) as the reference and validating against the proteins measured on the same Xenium slides.

This repository holds code only. The reference h5ad, the Xenium data and all outputs live outside git.

## Phase 1: reference benchmark

Phase 1 asks how well protein can be predicted from RNA when RNA is limited to the Xenium panel genes, using donors the model has never seen. It sets the ceiling before any spatial effects come in.

| Step | Script | Where it runs |
|---|---|---|
| Restrict the reference to the panel, define donor splits | `phase1/prepare.py` | CPU, about 10 minutes |
| Train totalVI on training donors, map held out donors, impute protein | `phase1/train_fold.py` | GPU (aa100), one job per fold |
| Score every fold against the baselines | `phase1/evaluate.py` | CPU |

### Design

**Splits.** Whole donors are held out. Repeat biopsies are grouped with their originals by subject ID without the visit suffix (`300-0251F2` goes with `300-0251V0`), and the three known pairs (BRI-629 with BRI-627, BRI-633R with BRI-631, BRI-637R with BRI-635) are asserted at run time. The 70 RA donors are dealt into 5 folds of 14, stratified by the CTAP of the original biopsy. The 9 OA donors never enter a test fold: they are in every training set and recorded with role `train_only_OA` in the split table (`--oa exclude` drops them, `--oa test` tests them). `splits_lo_ctap.csv` gives the leave one CTAP out shift test.

**Genes and proteins.** RNA is restricted to the genes on the PsA slides' Xenium panel (both runs' `gene_panel.json`, genes common to both) that the reference has. Panel symbols renamed since the reference was built (CCN2 for CTGF, SEPTIN9 for SEPT9, and so on) are matched through the older name; `panel_report.json` lists what matched and what is missing. totalVI trains on the 45 antibodies with η² ≥ 0.2; `--extra-proteins 'CD56/NCAM'` adds others.

**Model.** totalVI is trained on raw protein counts from the training donors with the architecture scArches needs (layer norm, no batch norm), with `sequencing_pool` as the batch. Held out donors are mapped as a query with protein set to zero, so totalVI treats it as missing. Because held out donors share pools with training donors, each gets a query batch per pool (`query_<pool>`), so the query weights learn to work without protein instead of reusing a pool the reference saw with protein. This is the same route the Xenium cells take in phase 2. Protein is the posterior mean over 25 samples, in log1p scale, averaged over all training pools. The posterior SD is kept as one confidence measure.

**Methods compared** (all fit on training donors only):

| Name | What it is |
|---|---|
| `totalvi` | candidate 1: totalVI posterior mean protein |
| `knn_mean` | candidate 2: mean measured CLR protein of the 30 nearest reference cells in the totalVI latent space (an anchor transfer analog); the spread across those neighbors (`knn_sd`) is its uncertainty |
| `state_mean` | mean CLR protein of the cell's annotated state (77 states) |
| `state_mean_pred` | the same, using the state transferred by kNN from the RNA only latent |
| `rna` | log normalized RNA of the encoding gene (NaN when it is not on the panel) |
| `type_mean` | mean per broad cell type; constant within type, so its within type Spearman is undefined by design |

**Two state mean baselines.** If the published states were clustered on a joint mRNA and protein embedding, the annotated state mean has seen protein and is an upper bound, not a fair baseline. `state_mean_pred` is what can actually be done on Xenium. The gate is reported against both.

**Metric.** Spearman per protein: overall (all held out cells), within lineage (immune, stromal), within each `cell_type`, within each `cluster_number`, and within cell type per CTAP. Held out cells are pooled across folds. Summaries keep, per cell type, only proteins expressed in it (mean CLR in the type at or above the protein's overall mean). Also reported: per CTAP stratum, per held out donor, within state (variation the annotation cannot explain), and 95% donor bootstrap intervals on totalVI minus each baseline.

**Two candidates on equal terms.** totalVI and the neighbor mean each get the gate, paired donor bootstrap intervals against every baseline, and calibration against their own uncertainty (posterior SD for totalVI, neighbor SD for the neighbor mean). They are also compared head to head.

**Gate.** For each candidate, the median gain over the state mean, across proteins expressed in the type, is positive in both T and B cells.

**Method choice for the atlas.** `method_choice.csv` picks, per cell type and per lineage (immune, stromal) and protein, whichever candidate ranks cells better, flags whether the difference is clear (paired donor interval of totalVI minus neighbor mean excludes zero) or a tie, and says whether the pick beats the annotated cluster mean. At lineage level, donors are resampled once across all the lineage's cell types and the within cell type Spearman is averaged over the types that express the protein. The picks are made on this benchmark, so the phase 2 COMET comparison is their independent test.

**Calibration.** Per cell error is the mean squared difference of within cell type percentile ranks across proteins. Three confidence measures are tested: kNN label agreement, distance to reference neighbors (as a percentile of the reference's own neighbor distances), and totalVI posterior SD. Outputs are error by confidence decile, error after masking the least confident cells (with an oracle curve), and the share of total error in the least confident 10% and 20%.

### Outputs

`results/phase1/` (or `results/phase1_lo_ctap/`) holds a generated `README.md` recording what was run (panel, splits, OA samples, model settings, versions, commit), `summary.md` (gate, per type table, within cluster table, calibration), CSVs for every table (`spearman_overall`, `_by_lineage`, `_by_type`, `_by_type_ctap`, `_within_cluster`, `summary_by_lineage`, `summary_by_ctap`, calibration), and figures:

* `fig_totalvi_vs_state_mean.png`, `fig_totalvi_vs_rna.png`: per protein Spearman, one panel per cell type
* `fig_methods_T.png`, `fig_methods_B.png`: methods side by side for T and B cell proteins
* `fig_gain_by_ctap.png`: median gain over the state mean by cell type and CTAP
* `fig_gain_ci_T.png`, `fig_gain_ci_B.png` and `gain_ci.csv`: gain of each candidate over the cluster mean per protein with 95% paired donor bootstrap intervals
* `fig_calibration.png`, `fig_calibration_knn_mean.png`: error by confidence decile and error after masking, per candidate
* `method_choice.csv`: totalVI or neighbor mean per cell type and per lineage, for the atlas

## Convergence and the simulated Xenium test

**Convergence.** Every fold of the first runs stopped at the 100 epoch cap. `slurm/convergence.sbatch` plots training and validation ELBO for every fold (`results/phase1_convergence/`) and flags curves still falling at the end. `bash slurm/submit_long_fold.sh` retrains one fold with 300 epochs into a separate run (`--run-name e300`), scores it and the same fold of the main run, and `phase1/compare_runs.py` sets them side by side.

**Simulated Xenium.** `bash slurm/submit_thinning.sh` builds a profile for each PsA slide (`phase1/xenium_profile.py`: transcripts per cell from the QC filtered cells, and per gene detection relative to the reference), thins the held out RNA of every donor_k5 fold to that slide (`synatlas/thin.py`), maps it with the already trained reference models (`--ref-model-from donor_k5`, so only the query mapping reruns) and scores it into `results/phase1_donor_k5_thin_<slide>/`. Each cell keeps its depth rank, so the slide's spread of transcripts per cell is reproduced, and each count is kept with a probability proportional to its gene's detection efficiency. By default efficiency compares the whole slide with the whole reference, which mixes in tissue composition; set `LABEL_KEY` and `LABEL_MAP` in `config.local.sh` to compare within matching cell types instead. Segmentation mixing between neighboring cells is not simulated.

## Phase 2: mapping the PsA Xenium slides

Phase 2 imputes protein for every cell on the PsA slides, as input to the COMET comparison and the calibration to the spatial scale.

| Step | Script | Where it runs |
|---|---|---|
| Preprocess each slide (load, QC, figures, clustering) with the PsA scripts | `slurm/psa_preprocess.sbatch` (runs the scripts in `$PSA_SCRIPTS`) | CPU |
| Train one totalVI reference on every AMP donor (all 82 samples, Xenium panel genes, 46 proteins) | `phase2/train_reference.py` | GPU |
| Map one slide onto it and impute protein | `phase2/map_xenium.py` | GPU, one job per slide |

`bash slurm/submit_phase2.sh` chains all three (preprocessing and reference training run in parallel; each slide's mapping waits for both). `ONLY=100153F1S` limits it to one slide, `SKIP_PREPROCESS=1` reuses preprocessed files, and an existing reference is reused unless `FORCE_TRAIN=1`.

Phase 2 trains the reference and maps each slide for 300 epochs. In Phase 1 fold 2, 300 epochs converged where 100 had not quite, and within cell type accuracy rose in endothelial (+0.07) and B cells (+0.04) without falling elsewhere; the 300 epoch fold took 1 h 39 min. The slide is mapped exactly like the Phase 1 held out donors: scArches query training with protein unobserved, the slide as its own batch, and protein read out as if measured in the reference's sequencing pools. Gene symbols renamed since the reference was built are matched through their older names. The mapping reads the annotated file from the PsA clustering step when it exists, so each cell carries both its transferred AMP label and the slide's own label.

Preprocessing writes to `$PSA_OUT` (default `$PHASE2/preprocessing`), so files already in the Xenium run folders are never overwritten. Per slide, `$PHASE2/<slide>/` holds:

* `imputed.h5ad`: every cell with coordinates, transferred cell state and cell type with their neighbor agreement, neighbor distance percentile, the slide's own labels, and in obsm `totalvi`, `totalvi_sd`, `knn_mean`, `knn_sd` (46 proteins) and the latent coordinates
* `imputed_totalvi.parquet`, `imputed_knn_mean.parquet`: one row per cell with ID, coordinates, labels and the 46 imputed proteins
* `mapping_report.json`: genes matched, depth, epochs, transferred composition, median neighbor agreement and distance

Check the neighbor distance percentile first: 0.5 means a slide's cells sit as close to the reference as reference cells do to each other, and values near 1 mean the slide is mapped far from every reference cell.

## COMET: protein measured on the slides

| Step | Script |
|---|---|
| Copy the needed channels from a slow share (one pyramid level, resumable) | `phase2/comet_fetch.py` |
| Starting alignment for a slide without a manual one, then nucleus matching with `~/register_nuclei.py` | `phase2/comet_init_alignment.py` |
| Measure every Xenium cell (cell, nucleus, ring, outer; autofluorescence subtracted, interpolated by cycle or fitted) | `phase2/comet_table.py` (`--tiff` on Alpine, `--raw-dir` after a fetch) |
| Check the table: DAPI registration, protein against RNA, cell types | `phase2/comet_checks.py` |
| Each marker's distribution by the slide's own lineages | `phase2/comet_distributions.py` |
| Measured protein on both platforms (densities, AUC with spatial block intervals) | `phase2/cite_vs_comet.py` |
| One protein's separation of its expressing cells from the rest on both platforms, drawn (e.g. CD3: T cells against all other cells, NK cells apart) | `phase2/marker_separation.py` |
| Draft labels: one lineage at a time (T / NK, then B / plasma) re-annotated by clustering first (subclusters named from marker genes, a dot plot, the AMP transfer's calls as a check), written beside the current labels | `phase2/reannotate.py` |
| COMET AUC per protein under two label sets | `phase2/compare_labels.py` |
| Maps of a slide's labels: cell types or lineages under each label set, and the cells whose label changed | `phase2/label_maps.py` |
| The PsA clustering step's annotation figures (dot plots, detection rate heatmap, composition by cluster, neighborhood enrichment, immune subregion, maps) for any label table, drawn by that step's own functions | `phase2/annotation_figures.py` |
| Draft, not applied: T cell states (Th17, Th1, TRM, Tph/Tfh) scored from RNA within the cluster first T cell labels, as a separate column | `phase2/t_states_draft.py` |
| Imputed protein against COMET within cell types (the Phase 2 gate) | `phase2/comet_gate.py` |
| Calibration to the COMET scale, and its figures | `phase2/calibrate_slide.py`, `phase2/calibration_figures.py` |
| Diagnostics behind the comparison (zeros, depth, labels, mast cells, vascular split, autofluorescence by cycle, AUC raw and unclipped, autofluorescence fitted per marker, anchor cells by lineage under both corrections, AUC with each lineage left out and anchor residuals under each background version, end against start autofluorescence and leftover antibody, AUC with the start image only, NK cells' CD3 by T cell genes and T cell contact, registration shift, autofluorescence model, copy check) | `phase2/comet_diagnostics.py` |

The scoring rules shared by the comparison and the diagnostics are in `synatlas/scoring.py`, and the 31 COMET antibodies (vendor, clone, catalog) are in `phase2/comet_antibodies.csv`. The diagnostics expect each slide folder to hold `comet/<slide>_comet_registered.parquet`, `imputed_totalvi.parquet`, `xenium/` and `comet_level1/`, for example:

```bash
python phase2/comet_diagnostics.py all --slide 100153F1S --slide PSRGEN_051_023PA4 --out results/comet_diagnostics
```

COMET imaged each filter's background only twice, with the same exposure and LED current as the markers in that filter (the run report and jobfile; chromatic shift correction was off). `*_AF` and `*_End_AF` are background images, taken before the first cycle and after the final elution: the tissue's autofluorescence and whatever the cycles add or change. The end image is 1.33 to 1.49 times the start in every lineage on both slides, a rise of 33% to 49%. `comet_table.py` subtracts the background interpolated to each marker's cycle by default. With `--af-correction fitted --labels <slide>/imputed_totalvi.parquet` it subtracts a robust line fitted per marker in the calibration's anchor cells instead: each half of a 1000 µm checkerboard is corrected with the line fitted on the other half (what `comet_diagnostics.py affit` scores). That run writes `<slide>_comet_registered_affit.parquet` and the other outputs with `_affit` beside the default ones, so `--comet` can point the comparison, distributions and calibration at either table. The fitted values depend on the AMP transfer, which chooses the anchor cells. The fitted line runs through the middle of the negative cells, so about half of them fall below 0: read that table unclipped (`--comet-unclipped` in `cite_vs_comet.py`, `comet_distributions.py` and `calibrate_slide.py`). The figures then rank the values as they are for the AUC and draw them on an asinh scale whose cofactor is each marker's robust SD (MAD × 1.4826) in its anchor cells. `calibrate_slide.py --comet-background asinh` calibrates on asinh((COMET − b) / c), with b and c the anchor cells' median and robust SD, read unclipped and never floored. The negative cells then spread around 0, where the negative-median background puts half of them at its floor.

`--af-correction weighted` subtracts start + w × (end − start), w fitted per marker in the anchor cells (cross fitted, free to exceed 1); `end` subtracts the end image for markers imaged at cycle 8 or later (a cutoff taken from the anchor analysis) and the interpolation before that; `start` subtracts the start image only (the COMET paper's baseline); `elution` interpolates by elutions instead of cycles. The jobfile's cycle types count the elutions before each image: every staining cycle ends with one except the last, whose elution opens the end cycle, so a marker at cycle k sits (k − 1)/17 of the way from the start image to the end image instead of k/18. Their files get `_afweighted`, `_afend`, `_afstart` and `_afelution`. `--af-columns` adds each cell's mean in the four background images, and `comet_fetch.py --extra` copies further channels by name (HuC5 for the leftover test in `comet_diagnostics.py endaf`).

**Background correction: interpolated is the default; fitted, weighted, end image, start image and elution are sensitivity analyses.** The fitted slopes exceed 1 in 19 of 20 marker and slide pairs, so the interpolated correction leaves extra signal in autofluorescent cells. On 100153F1S the fitted AUC gains hold whichever non-expressing lineage is left out (`comet_diagnostics.py leaveout`), except CD45's, a small net of a gain against vascular cells and a loss against stromal ones. On PSRGEN they come mostly from vascular cells moving down: without vascular cells, the gain for CD3 goes from +0.033 to +0.015, for CD45 from +0.043 to +0.018 and for CD68 from +0.026 to +0.001, and with stromal cells left out the fit lowers HLA-DR's AUC from 0.66 to 0.59. The fit also makes COMET depend on the AMP transfer. Under the asinh calibration the two corrections give τ within 0.03 of each other, so the choice matters for the descriptive figures and AUCs, not the calibration. The start image alone does worse: the end image is 1.33 to 1.49 times the start in every lineage, so the background rises over the run, and subtracting the start image leaves that rise in the late markers (on 100153F1S CD3's AUC falls from 0.79 to 0.59, CD8a's from 0.79 to 0.62 and CD45's from 0.62 to 0.50). The fitted slopes put most of the rise in the first half of the run, by cycle 8 (`background_by_cycle.csv`), which is why the straight line between the two images leaves slopes above 1. The expressing cells of the late Cy5 markers show no excess in the end image beyond what TRITC shows, so little antibody survives the last elution. The weighted fit measures where each marker's background sits between the two images: w is 0.95 to 0.97 for the Cy5 markers on 100153F1S and 1.21 to 1.22 on PSRGEN (above the end image), and rises with cycle in TRITC, from about 0 at cycle 1 to 0.92 to 1.03 at cycles 12 and 14. A decision rule was set before the end image version's results: being free of cell labels, it would become the default if every marker's AUC stayed within 0.01 of the interpolated one or above it on both slides, with each non-expressing lineage left out (`comet_diagnostics.py leaveout`). It did not: it costs CD31 0.034 on 100153F1S (0.046 with stromal cells left out) and 0.015 on PSRGEN with stromal cells left out. Interpolating by elutions instead of cycles lowers each marker's weight on the end image by 0.013 to 0.056 and leaves 2 to 9 a.u. more in its anchor cells (`anchor_residual_by_correction.csv`): HLA-DR's goes from 27 to 36 a.u. on 100153F1S and from −9 to 0 on PSRGEN, and in the slides' plasma cells and pericytes from 10 to 20 and from −23 to −12. AUCs change by −0.014 (CD56) to +0.001 (HLA-DR). The background rises mostly early in the run, so counting elutions moves the line the wrong way for most markers. So every version stays a sensitivity analysis. The weighted version gains the most (on 100153F1S CD8a 0.79 to 0.87, CD45 0.62 to 0.72; on PSRGEN CD8a 0.63 to 0.69, CD31 0.74 to 0.78), at worst 0.02 below the interpolated AUC with one lineage left out, and depends on the AMP transfer.

**NK cells and COMET CD3.** CD3 is scored on T cells against all other cells, NK cells among the others, since NK cells carry no CD3 on their surface. NK cells here are the slide's own label (`xenium_cell_type` NK_cell, from the PsA clustering step), assigned within clusters: 1,102 of the slide's 1,425 sit in Leiden cluster 1, mostly T cells. On 100153F1S 34% of them sit above the midpoint between the T cells' and the other cells' CD3 medians (88 a.u.), against 23% of the other cells and 70% of T cells (`comet_diagnostics.py nkcd3`, `fig_nk_cd3_<slide>.png`). The excess belongs to the cells whose NK label is in doubt. The 253 that the AMP transfer also calls NK sit at 19%, below the other cells, and the 344 it calls T cells at 44%. The 70 (10%) that detect CD3G, CD5, CD6 or CD8B, genes 1% to 8% of AMP's NK cells detect, are as bright as T cells (74% above) and carry half of the excess: T cells labeled NK, or T cell material in their outline. The 187 that detect CD3E alone carry 41% of it (39% above; 43% of the 94 touching a T cell and 35% of the 93 that don't). CD3E is the CD3 gene NK cells make (36% of AMP's NK cells detect it, against 6% for CD3G and 87% of T cells), and LN10, specific for CD3 epsilon, was raised against CD3's C-terminal region inside the cell, so a cut section could show NK cells' own CD3 epsilon. It shows little: among the NK cells the AMP transfer also calls NK, those with CD3E alone sit at 25%, near the other cells. The 435 NK cells with no T cell gene sit with the other cells (25%). Touching means Xenium outlines within 0.5 µm (neighbors' outlines meet within 0.2 µm). Among the other cells (neither T nor NK), those touching a T cell sit above the midpoint 29% of the time and those that don't 21%, an estimate of neighbor spillover (5 points, 25% against 20%, among cells with no T cell gene). Touching a T cell explains little of the NK cells' excess: 35% of the NK cells that touch one sit above the midpoint and 32% of those that don't. TRAC and GNLY are not on the panel. On PSRGEN, where CD3 barely separates T cells, NK cells sit at 49% against the other cells' 43%.

**Cluster first labels (draft).** The slide labels come from the PsA clustering step (`04_clustering_annotation_synovium.py`): every cell is scored for about 20 marker gene sets with `sc.tl.score_genes` and takes the highest score above 0, cell by cell; its Leiden clusters (resolution 0.8, 50 PCs, all genes) are not used for the labels. Its NK set shares half its genes with T cells (KLRB1, KLRD1, NCR3 and XCL2, which 8% to 30% of AMP's T cells detect) or myeloid cells (FCGR3A). `reannotate.py` labels one lineage per round by clustering first: it subclusters the Leiden clusters where most cells carry the lineage's labels and names each subcluster from the marker genes it detects and those it lacks. Names come from RNA marker detection only: the AMP transfer's calls are reported beside each subcluster as a check and never used, and COMET is never read. One design step was informed by AMP's calls: the second pass for T / NK subclusters with an NK signal was added after a subcluster mixed NK cells with gamma delta T cells, seen in TRDC and in the AMP states, though the pass itself is triggered by RNA (KLRF1, NCR1, SH2D1B); so AMP agreement on 100153F1S, where the rules were built, is not fully independent, and PSRGEN, labeled with frozen rules, is the cleaner check. Cells carrying a lineage's label outside its clusters take their cluster's main cell type and are flagged discordant (`xenium_discordant`). Two limits follow. The approach depends on Leiden separating the lineages, and on PSRGEN it partly does not: no cluster there is mostly B / plasma, so its B and plasma cells sit inside the T / NK cluster or scatter, mostly into stromal clusters (fewer transcripts per cell or mixing in dense immune areas could explain it; neither is tested). And it removes rare, scattered cell types that do not form their own Leiden cluster: 100153F1S keeps 481 of its 2,315 mast cell calls (1,170 of the rest sit in a low quality cluster and become Unassigned), PSRGEN keeps the 3,998 in its mast cell cluster and loses the 2,474 scattered elsewhere, no neutrophil call survives on either slide (no subcluster detects CXCR2 or CXCR1), osteoclasts fall from 6,904 to 528 on 100153F1S and to none on PSRGEN, and PSRGEN keeps no monocytes. Rule versions, each written beside the current labels with links to the slide's folders so every script reruns there:

| Round and rules | Set on, frozen at | Output |
|---|---|---|
| T / NK v1 | 100153F1S, 4cdb430; PSRGEN under v1 is the held out replication | `labels_tnk_v1/<slide>/` |
| T / NK v2: v1 plus dendritic cells (cDC1, cDC2, pDC) | prompted by PSRGEN, b16c1eb; no held out replication | `labels_tnk_v2/<slide>/` |
| B / plasma v1, after T / NK v2 | 100153F1S, b16c1eb; PSRGEN tests only its discordant step | `labels_tnk_v2_bplasma_v1/<slide>/` |
| Myeloid v1, after both | 100153F1S, 184a328; applied unchanged to PSRGEN's myeloid clusters | `labels_tnk_v2_bplasma_v1_myeloid_v1/<slide>/` |

Results per round are in `results/<output>/`: `fig_auc_by_labels_<slide>.png` (current labels against the round's), `fig_auc_<lineage>_round_<slide>.png` (the round alone), with `_groups.csv` (group sizes, AUC on the cells scored under both label sets and in the 200 to 399 transcript band) and `_amp_agreement.csv`, maps, subcluster dot plots, and `lab_figures/<slide>/` (`annotation_figures.py`, the clustering step's own figures). For the proteins each round improved, more than half of the gain survives at fixed depth (AUC in the 200 to 399 transcript band, from unrounded values): 54% to 87% in the T / NK and B / plasma rounds (CD3 73% and 69%, CD56 87% and 54%, CD20 58% and 62%), and 62% or more for CD14, HLA-DR and CD31 in the myeloid round; CD68's +0.013 on 100153F1S does not survive (0.778 to 0.776).

**T / NK round.** COMET AUC, current against T / NK v1 labels: on 100153F1S CD3 0.795 to 0.877, CD4 0.742 to 0.867, CD8a 0.789 to 0.816 and CD56 0.736 to 0.856; on PSRGEN, with the rules unchanged, CD3 0.582 to 0.658, CD56 0.654 to 0.837 and CD8a 0.633 to 0.639; the other proteins move under 0.01. PSRGEN's CD4 rises from 0.665 to 0.942, but only one subcluster is called CD4 there, so its CD4 group shrinks from 4,979 cells to 919 and the two values describe different groups. On the cells scored under both label sets CD3 goes from 0.807 to 0.877 and from 0.591 to 0.659, CD56 from 0.761 to 0.857 and from 0.691 to 0.836. Agreement with a confident AMP transfer (agreement at least 0.8) rises among the subclustered cells from 78% to 88% on 100153F1S and, of comparable labels, from 82% to 91% on PSRGEN, and among the discordant cells from 38% to 54% and from 26% to 65%. The new NK cells (1,288 on 100153F1S) sit above the CD3 midpoint 23% of the time against 18% of the other cells. A CD4 T subcluster on 100153F1S (406 cells, 247 in the COMET area) holds pDC transcripts: 81% of its cells detect LILRA4, CLEC4C or IL3RA and 65% detect one of them with CD3E or CD3G, so pDC and T cell material share outlines; it is 0.9% of the T cells, and leaving it out moves CD3's AUC by under 0.001 (a sensitivity check; the label stands). T / NK v2 changes only PSRGEN: its three dendritic cell subclusters (1,471 cells) go from Unassigned to Dendritic_cell, and AUCs move by at most 0.008 (HLA-DR). Of those cells, 1,007 have a confident AMP call (55% myeloid, 31% B cell, 12% T cell), which raises agreement among PSRGEN's subclustered cells from 79% to 84%; v1's 13% without a comparable label (1,460 cells) were those 1,007 plus 163 still unassigned and 290 proliferating.

**B / plasma round.** On 100153F1S the four B / plasma clusters (136,479 cells) split into 16 subclusters named from MZB1, PRDM1, TNFRSF17, DERL3 and FKBP11 against MS4A1, CD19, PAX5, BANK1 and CD22 (with CD79A and CD79B for the lineage): 14 plasma, one B (12,969 cells) and one proliferating (plasmablasts). The 18,001 B or plasma calls outside them and outside the T / NK cluster take their cluster's main type (macrophage 9,116, stromal 4,442); they are the 19,840 plasma calls outside the B / plasma clusters, less the 3,918 in the T / NK cluster that the T / NK round relabeled, plus the 2,079 B calls outside both. The T / NK round had moved 3,112 plasma calls (2.3% of 138,095) to T_cell and 3,904 (2.8%) to any T / NK type or proliferating; in the COMET area 1,594 (2.5%) and 2,013 (3.2%) of 62,872. That 86% of the plasma calls sit in B / plasma clusters shows per cell scoring and clustering of the same RNA agree on them, not that they are independently confirmed. The 9,116 calls that became macrophages are mixed rather than plasma calls made from unspecific genes: they detect TNFRSF17 (23%) and MZB1 (78%) far above the myeloid cluster cells never called plasma (1% and 8%), though below the plasma subclusters (41% and 93%), and macrophage genes (CD68 60%, CD163 45%) far above the plasma subclusters (21% and 8%). COMET AUC against the T / NK v2 labels: CD20 0.919 to 0.963 on 100153F1S (B group 7,903 to 6,946; same cells 0.929 to 0.963; 200 to 399 transcripts 0.929 to 0.954) and 0.703 to 0.793 on PSRGEN (B group 1,227 to 773; same cells 0.717 to 0.793; band 0.720 to 0.776); the other proteins move under 0.01. PSRGEN has no B / plasma cluster, so it tests only the round's discordant step, not its subcluster names. The AMP transfer backs that step: of the confident discordant B / plasma calls, 12% match AMP before and 75% after on 100153F1S, 11% and 73% on PSRGEN, where 258 of the 2,263 confident ones carry an AMP B cell call (81 of them plasma or plasmablast states), scattered B and plasma cells the step may have removed. Inside the B / plasma clusters agreement stays near 93% of comparable labels.

**Myeloid round.** The myeloid clusters (100153F1S 3, 6, 9 and 11, 149,738 cells; PSRGEN 1 and 14, 34,647 cells) split into 22 and 14 subclusters. On 100153F1S: macrophages, one monocyte subcluster (14,930 cells; FCN1, CCR2, LILRB2, CD300E), four dendritic cell subclusters (cDC1, cDC2, pDC and a LAMP3+ mature DC), osteoclasts (528), mast cells (389), proliferating cells and a low depth subcluster left unassigned; on PSRGEN macrophages, a mast cell subcluster (3,998), cDC1, cDC2 and a low depth subcluster. Myeloid calls outside these clusters take their cluster's main type (16,488 and 13,904 cells). COMET AUC against the previous round's labels (100153F1S, PSRGEN): CD14 0.822 to 0.847 and 0.691 to 0.773 (same cells 0.837 to 0.848 and 0.700 to 0.772; band 0.804 to 0.819 and 0.702 to 0.777), HLA-DR 0.809 to 0.831 and 0.634 to 0.654, CD31 0.802 to 0.836 and 0.743 to 0.795 as vascular calls inside the myeloid clusters leave the vascular group, CD68 0.814 to 0.827 and 0.529 to 0.533; the T, B and NK proteins move under 0.002. PSRGEN applies the frozen rules to real myeloid clusters, so it replicates this round. Agreement with a confident AMP transfer rises among the subclustered cells from 85% to 86% and from 62% to 81%, and among the discordant calls from 9% to 76% and from 18% to 65%.

**CD68 and mast cells.** CD68 is scored with mast cells left out of both groups, since KP1, the COMET clone, stains mast cell granules (`synatlas/scoring.py`, LEFT_OUT; AMP has no mast cells). `comet_diagnostics.py mast` reports every protein with mast cells in the expressing group, among the other cells, or left out. On 100153F1S the placement moves CD68 by under 0.001; on PSRGEN, with 4,611 mast cells in the COMET area under the current labels, CD68 is 0.556 with them in the myeloid group, 0.527 among the other cells and 0.532 left out (0.555, 0.529 and 0.533 under the cluster first labels). Mast cells also lower PSRGEN's CD14 and HLA-DR while counted as myeloid (cluster first labels: CD14 0.773, 0.796 left out; HLA-DR 0.654, 0.681).

**Across the rounds.** From the current labels to all three rounds (`results/labels_tnk_v2_bplasma_v1_myeloid_v1/fig_auc_by_labels_<slide>.png`), on 100153F1S and PSRGEN: CD3 0.795 to 0.877 and 0.582 to 0.657, CD56 0.736 to 0.856 and 0.654 to 0.836, CD20 0.919 to 0.963 and 0.694 to 0.793, CD14 0.821 to 0.847 and 0.684 to 0.773, HLA-DR 0.798 to 0.831 and 0.620 to 0.654, CD31 0.799 to 0.836 and 0.740 to 0.795, CD45 0.621 to 0.638 and 0.578 to 0.592; CD8a 0.789 to 0.816 and 0.633 to 0.638, CD68 0.814 to 0.827 and 0.532 to 0.533; CD4 0.742 to 0.867 on 100153F1S (PSRGEN's narrower CD4 group is not comparable). Seven of the ten improve by more than 0.01 on both slides (CD3, CD56, CD20, CD14, HLA-DR, CD31 and, modestly, CD45, +0.017 and +0.015); CD8a and CD68 are flat on PSRGEN. Leaving out every cell a round flagged discordant moves the AUCs by 0.015 or less in all three rounds (`comet_diagnostics.py discordant`, `auc_discordant_left_out.csv`). CD68 barely separates myeloid cells on PSRGEN under either label set: their median is 6% above the other cells' (100153F1S 70%) and 10% of them sit above the other cells' 90th percentile, as by chance (`contrast.csv`, from `depth`; CD14 on PSRGEN: 76% and 41%). With mast cells left out of CD14 and HLA-DR as well, PSRGEN's CD14 would be 0.796 and HLA-DR 0.681 (a sensitivity check only; the rules stay as they are until the drafts below are settled).

**Drafts, not applied.** `scoring_table_draft.py` marks every cell type expected positive, expected negative or excluded for each protein from AMP's CITE-seq protein (median CLR at least 1 positive, at the background 0 negative, in between excluded) and from the literature for the types AMP lacks (`results/scoring_rules_v2_draft.csv`, with the source of each entry; COMET not used). It departs from the current rules mainly for HLA-DR (B cells and endothelium positive), CD31 (plasma, myeloid and gamma delta T cells positive) and CD14 (dendritic, NK and stromal cells excluded, mast cells negative). A mast cell rescue rule, set on 100153F1S, would keep a lost per cell mast call that detects at least three of KIT, HPGDS, HDC, CTSG, MS4A2 and GATA2 and fewer of its cluster's lineage genes than that lineage's typical cell: it rescues 1,218 of 1,912 lost calls on 100153F1S (1,035 from the low quality cluster) and 366 of 2,521 on PSRGEN, against 14 and 50 cells never called mast that meet it; AMP has no mast cells and calls the rescued cells mostly ILC (KIT+) or myeloid.

**Calibration runs.** asinh is `calibrate_slide.py`'s default background. All runs use `--exclude-from-pool CD68 --fit-min-transcripts 100 --fit-min-agreement 0.8`; `<imputation>` is `totalvi` or `knn_mean`, and each folder holds its report, tables and `fig_calibration_<folder>.png` (COMET with the imputed values before and after correction).

| Role | Folder | COMET scale (`--comet-background`) |
|---|---|---|
| Primary | `<slide>/calibration_asinh_<imputation>` | `asinh`: asinh((COMET − b) / c), unclipped, b and c the anchor cells' median and robust SD |
| Sensitivity | `<slide>/calibration_bg_<imputation>` | `negative-median`: log1p(COMET minus the anchor cells' median), floored at 0, which puts half of each marker's negative cells at the floor |
| Sensitivity | `<slide>/calibration_floor_<imputation>` | `none`: log1p(COMET), the floor kept |
| Sensitivity (fitted, weighted or end image background) | `<slide>/calibration_affit_asinh_<imputation>`, `calibration_afweighted_asinh_<imputation>`, `calibration_afend_asinh_<imputation>` | `asinh`, on the `_affit`, `_afweighted` or `_afend` table |
| Sensitivity (HLA-DR anchored on plasma cells) | `<slide>/calibration_asinh_hladr_plasma_<imputation>` | `asinh`, with `--markers phase2/comet_markers_hladr_plasma.json`: HLA-DR's anchor cells are AMP's plasma states (B-6, B-8; the HLA-DR+ plasmablasts, B-7, left out) instead of T and NK cells |

The other folders (`calibration_<imputation>` without a prefix, `*_bg_unclipped_*`, `*_affit_bg_unclipped_*`) are earlier checks. `calibration_figures.py` also writes `sd_by_group.csv` into each folder: the SD of COMET and of the corrected imputed values within the positive and the negative lineages, which the calibration matches only over all cells. A compact version of the figure, for slides: `--proteins CD3,CD4,CD8a,CD14,CD68,HLA-DR --groups positive,negative --text-scale 1.6 --intervals` (the last prints the 90% interval for an unmeasured protein's shift and ratio beneath). The primary run:

```bash
python phase2/calibrate_slide.py --imputed <slide>/imputed_totalvi.parquet --comet <slide>/comet/<slide>_comet_registered.parquet --markers phase2/comet_markers.json --exclude-from-pool CD68 --comet-background asinh --fit-min-transcripts 100 --fit-min-agreement 0.8 --out <slide>/calibration_asinh_totalvi
```

## Running on Alpine

1. Clone the code to `/projects/$USER/synovial_atlas` and put `amp_ra_synovium_citeseq_2023-03-12.h5ad` in that folder (data files are gitignored).
2. The panel defaults to the `gene_panel.json` of both PsA slides under `processed_detection_based/zhang_jonsson/Xenium/` in `/projects/$USER` or `/scratch/alpine/$USER` (whichever exists, projects first) (5K plus 16 custom genes); `prepare.py` checks the two agree and uses the genes they share. Set `PANEL` to override.
3. Create `slurm/config.local.sh` with at least:
   ```bash
   REF=/projects/$USER/synovial_atlas/amp_ra_synovium_citeseq_2023-03-12.h5ad   # the default
   ```
   Every other path in `slurm/config.sh` can be overridden the same way, including `ALPINE_ACCOUNT` if a job should not go to your default account.
4. The jobs use the conda environment `RAINDROP` (set `CONDA_ENV` in `config.local.sh` to change it). Check it has what the pipeline needs, from a compile node:
   ```bash
   acompile --time=02:00:00
   ```
   ```bash
   bash slurm/setup_env.sh
   ```
   If packages are missing, `INSTALL=1 bash slurm/setup_env.sh` pip installs them into that environment. scvi-tools brings its own torch and lightning versions, so confirm RAINDROP's other work still runs afterwards.
5. Check the GPU setup with the 45 minute smoke test (stand in genes, 8% of cells, 3 epochs):
   ```bash
   sbatch slurm/smoke_gpu.sbatch
   ```
6. Submit the full chain (each job writes `<job name>_<id>.out` and `.err` to the submit directory and emails on end or failure):
   ```bash
   bash slurm/submit_phase1.sh
   ```
   and the leave one CTAP out test:
   ```bash
   SCHEME=lo_ctap bash slurm/submit_phase1.sh
   ```

Each fold trains on about 250,000 cells. The fold jobs ask for one A100, 4 CPUs, 64 GB of memory and 6 hours; on an A100 an epoch over a full fold takes about 15 seconds, so a fold should finish in well under an hour. Training stops early on the validation loss. Change epochs or posterior samples with `TRAIN_ARGS`, for example `TRAIN_ARGS="--max-epochs 200 --n-samples 50"`.

## Local smoke test

```bash
python phase1/prepare.py --ref ~/AMP_RA/amp_ra_synovium_citeseq_2023-03-12.h5ad --standin-top 2000 --subsample 0.08 --out work/smoke
```
```bash
for k in 0 1 2 3 4; do python phase1/train_fold.py --work work/smoke --scheme donor_k5 --fold $k --max-epochs 8 --query-epochs 8 --n-samples 5 --accelerator cpu; done
```
```bash
python phase1/evaluate.py --work work/smoke --scheme donor_k5 --n-boot 50
```
```bash
python -m pytest -q tests
```

The stand in gene set is only for checking that the code runs; the summary flags results made with it.
