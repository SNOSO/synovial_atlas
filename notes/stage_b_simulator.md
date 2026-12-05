# Stage B, the simulator: design note (2026-11-23)

**Status: agreed by me before any code, in two steps. I took the first draft's decisions on 2026-11-23.
This revision was committed that day before I had seen it; I reviewed it and agreed decision 7 on
2026-11-24. Round 1's code was built on 2026-11-24 (Mac debugging only, see "Built") and ran on Alpine on 2026-12-01;
its result is under "What round 1's result would mean".**

It follows the architecture document's simulator (its steps 1 to 4) in two rounds, as I set them that day:
- **Round 1** is the complete thinning. It is a development run, scored on the inner validation donors against stage
  A's model, both thinned with the stress test's recipe and at full depth.
- **Round 2** adds neighbor mixing and false detections. The model that takes stage B's test meets the held out donors
  once, in the held out stress test.

On the first draft, I took decisions 1 to 4 and 6 as proposed, changed how round 1 is scored, and settled
decision 5 under a narrower reading of the README, which the project lead has since agreed to. Decision 7 came with
this revision, and I agreed it on 2026-11-24 (see "Decisions"). Round 1's jitter size is settled here. Round
2's mixing calibration and the line for the check against real Xenium are set before round 2 runs.

Numbers marked Mac debugging come from `phase1/stage_b_jitter.py` (`work/phase1/debug_stage_b_jitter/`).
- They were computed on the Mac from the slides' RNA matrices and final labels and from AMP's reference RNA.
- No protein and no COMET file was read, and nothing was trained.
- The Mac's inputs rebuild Alpine's two stage A profiles exactly: efficiency to 4.4e−16 and 4.5e−13, and the same
  transcripts per cell.
- Before round 1 trains, its profile job on Alpine recomputes them.

## Why

- Stage A trains on clean CITE-seq. On held out RNA thinned to each slide (stage A's stress test, Alpine, results
  README 2026-11-13) it is behind totalVI on both slides, and all four intervals lie below 0:
  - on 100153F1S, −0.032 (−0.050 to −0.012) against phase 1's totalVI and −0.041 (−0.060 to −0.023) against
    `inner_e1000`;
  - on PSRGEN_051_023PA4, −0.099 (−0.111 to −0.064) and −0.097 (−0.119 to −0.065).

  By depth bin (Mac debugging), every bin under 500 transcripts lies below 0 in all four comparisons, and the gap is
  largest at 100 to 249 in three of them.
- Stage B's test (main README, set on 2026-10-16) asks the stage B model's 90% interval to lie above 0 on both slides.
  The plan's way there is training on RNA that looks like Xenium, so the networks learn from the depth and the gene by
  gene detection they will see.
- Only part of the thinning exists. `synatlas/thin.py` ranks depth across all cells, uses one slide and has no
  jitter. Stage A's profiles compare the whole slide with the whole reference, which mixes detection with tissue
  composition.

## Round 1: the complete thinning

Each epoch, every training cell's RNA gets a fresh draw, step 3 of the architecture document's simulator as written:

1. **Slide.** One of the two slides, each with chance 1/2. Stage B's test weighs the slides equally, and stage A's gap
   is largest on PSRGEN_051_023PA4, the shallower slide.
2. **Depth target, ranked within matched cell types.** Take the cell's rank among the fold's training cells of its
   AMP cell type, by depth weighted with the drawn slide's efficiency before the jitter. It is mapped to the same
   quantile of the transcripts per cell of that slide's cells in the matched Xenium types (the table below), as
   `thin.py` maps ranks now. With chance u the target comes instead from the slide's Unassigned cells, at the same
   quantile. u is the slide's share of Unassigned cells among its matched and Unassigned cells: 6.1% on 100153F1S and
   10.9% on PSRGEN_051_023PA4 (Mac debugging).
3. **Efficiency within matched cell types, with a fresh jitter.**
   - For each gene, the slide's share of transcripts over AMP's share of UMIs, taken within each matched type and
     averaged over the types with weights min(slide cells, reference cells). This is the arithmetic of
     `phase1/xenium_profile.py --label-key`.
   - The AMP side comes from the fold's training cells, as the depth factors do.
   - Each draw multiplies it by exp(ε_g), with ε_g drawn from N(0, 0.22²) afresh for each gene and slide every epoch.
     The cells that drew that slide share it: a slide's efficiency belongs to its probes and chemistry, so it moves
     for all its cells together.
4. **Thinning.** Each count is kept with chance min(1, s_c e_g), with s_c solved so the cell's expected total meets
   its target. A cell shallower than its target keeps all its counts (`thin.py`'s `solve_scale`, as now). Then
   log1p, as now.

### Matched cell types

| AMP cell type | Xenium labels (annotation-v1) | 100153F1S: cells, median transcripts | PSRGEN_051_023PA4: cells, median transcripts |
|---|---|---|---|
| B cell | B_cell, Plasma_cell (AMP's B cell type holds its plasma and plasmablast states, B-6 to B-8) | 132,857, 421 | 1,692, 346.5 |
| Endothelial | Endothelial, Lymphatic_endothelial (AMP's E-4) | 38,726, 487 | 57,088, 323 |
| Fibroblast | Stromal, Pericyte_SMC (AMP's fibroblast type holds Mu-0, mural) | 142,672, 494 | 135,885, 326 |
| Myeloid | Macrophage, Monocyte, Dendritic_cell (AMP's myeloid type holds DC1 to DC4, pDC and LAMP3+) | 142,479, 565 | 28,050, 305 |
| NK | NK_cell | 2,591, 461 | 223, 340 |
| T cell | T_cell, CD4_T_cell, CD8_T_cell, Treg, gamma_delta_T_cell | 52,326, 438 | 9,534, 297 |
| any type, with chance u | Unassigned | 33,239, 87 | 28,353, 43 |

The table counts cells with at least 10 transcripts, as the profiles keep (Mac debugging).

**Left out:** labels with no AMP type (Mast_cell, Osteoclast, Adipocyte, Schwann_cell), Proliferating (mixed
lineages) and cells without a label row. That is 3.6% and 4.6% of the slides' cells, with medians of 260.5 to 998
transcripts; the 261 cells without a label row are shallow but few. Leaving them out barely moves the depth mix.

**Why Unassigned cells enter through u.**
- They are the slides' shallowest cells, with medians of 87 and 43 transcripts.
- 5.0% and 13.6% of the slides' cells have under 100 transcripts, and two thirds of those are Unassigned (67.0% and
  65.3%). Left out, training would rarely see the depths of the stress test's shallowest bin.
- Their types are unknown, so every training cell, whatever its type, takes an Unassigned target at the slide's
  share.

**AMP cells short of their target.** AMP's medians on the 5,009 genes run from 568 (T cell) to 2,177 (fibroblast).
With targets matched by type, at most 2.6% of a type's cells are shallower than their target: T cells against
100153F1S, and 0.3% or less of every type against PSRGEN_051_023PA4 (Mac debugging, all reference cells). These cells
keep all their counts.

### The jitter size: σ = 0.22, settled here

**The measure.**
- The two slides are the only replicate measurement of how a gene's efficiency moves from slide to slide.
- For each gene, take the difference between the slides in log efficiency within matched types, each slide's
  centered at its median gene. Its spread is made of that movement plus sampling noise, and split halves of each
  slide's cells (seed 0) give the noise.
- σ is one slide's deviation from what the two share: the square root of half the difference's variance, less the
  noise, using robust SDs (1.4826 times the median absolute deviation).

Mac debugging:

| Genes | Genes counted | Robust SD of the difference between slides | Sampling noise (variance) | σ |
|---|---|---|---|---|
| all | 5,009 | 0.425 | 0.0003 | 0.300 |
| at least 1,000 transcripts on each slide | 3,644 | 0.317 | 0.0001 | 0.224 |
| at least 10,000 transcripts on each slide | 2,140 | 0.260 | 0.0001 | 0.183 |

With stage A's whole slide efficiencies the same spreads are 0.616, 0.470 and 0.377. Matching cell types removes
about a third of the difference between the slides, the part that tissue composition makes.

**Settled at σ = 0.22**, the value over the 3,644 genes with at least 1,000 transcripts on each slide.
- Genes with fewer counts differ more between the slides than their sampling noise explains (σ 0.300 over all genes).
  Background detections could do that, and round 2 adds them, so round 1 doesn't widen the jitter for these genes.
- With σ = 0.22, a gene's efficiency moves by a factor between about 0.65 and 1.54 in 95% of draws. For scale, across
  genes the efficiency runs from 0.21 to 29.8 times the median gene's on 100153F1S (5th to 95th percentile) and from
  0.20 to 54.6 on PSRGEN_051_023PA4.
- It also covers the stress test's own thinning, which uses stage A's whole slide efficiencies. On the same genes,
  those sit 0.197 and 0.247 (robust SD) from the matched type ones (Mac debugging).
- σ is computed once, from all reference cells, as stage A's profiles use them. The profile job on Alpine recomputes
  the rule's value as a check.

### Inner validation and held out donors

- **Inner validation donors, for stopping:** one simulator draw per fold, kept fixed. Slides and Unassigned targets
  are drawn as in training, so the stopping score moves only with the model.
- **Inner validation donors, for scoring:** their RNA is thinned with the stress test's recipe (`thin.py` with stage
  A's profiles, each slide separately) and also used at full depth; see "Scored on the inner validation donors".
- **Held out donors: untouched in round 1.** Round 1 writes no held out predictions, clean or thinned, so development
  never touches the held out donors.
  - The held out stress test stays as written (main README, 2026-10-22: it is the depth test). It is kept for the
    model that takes stage B's test.
  - It uses `thin.py` with stage A's profiles and seed 0 + 1000 × fold, so the counts are those totalVI's thinned runs
    saw (`thin_<slide>` and `inner_e1000_thin_<slide>`). Those runs are reused.
- **One overlap.** Each fold's inner donors are on that fold's training side, and 27 of the 31 inner donors are held
  out donors of another fold (the other 4 are OA donors, never held out). Their cells reach development only as
  predicted by the folds that kept them out of training, as in every choice since stage A, but stage B's test then
  scores them too. The 43 held out donors that are never inner donors are free of it (decision 7).
- **Generators:** training draws come from one stream seeded 0 + 1000 × fold + 2, the stopping draw from 0 + 1000 ×
  fold + 1, and the scoring thinning of the inner donors from 0 + 1000 × fold + 3. The held out stress test keeps 0 +
  1000 × fold.
- **Training and scoring thin differently by design:** training by type, from both slides and with jitter; the
  scoring and the held out stress test across all cells and one slide at a time, with stage A's profiles.

### What stays as in stage A

- **d 24 centered's setting:** d 24, width 256, λ = 0.1, the centered combined term with each training sample's
  scale, and seed 0. It uses the same per fold inputs and five folds, and stops on the inner validation donors'
  importance weighted score. Nothing is re-chosen, so round 1 differs from d 24 centered only in the RNA the networks
  read. Run name: `cvae_fixbg_combc_sim1_d24_w256_own0.1`.
- **Degraded copies only:** each cell enters each epoch once, degraded. The architecture document allows clean and
  degraded copies in one minibatch; leaving the clean ones out keeps the change to one thing.
- **The protein side is untouched:** the depth factor ℓ_c, the fixed backgrounds and the readout. The simulator changes
  only RNA.

### Scored on the inner validation donors, against stage A's model

- **Three comparisons**, each round 1 minus stage A's model (d 24 centered, the same fold's model) on the same cells,
  through the same code: the inner RNA thinned to 100153F1S, thinned to PSRGEN_051_023PA4, and at full depth. The
  thinned comparisons ask whether thinning helps; the full depth one asks whether accuracy at full depth drops.
- **The statistic** is goal 1's: per cell type, the difference in median within cell type Spearman over the proteins
  expressed in the type on these cells; then the median over the six types, with its 90% donor bootstrap interval
  (1,000 draws, donors resampled once per draw across types).
- **The cells:** each fold's 7 inner donors, predicted by that fold's models and pooled over folds: 35 donor and fold
  entries from 31 donors. The 4 donors that are inner in two folds count in both, and a draw resamples each donor as
  one.
- **The same counts for both models:** one thinning per fold and slide, fed to both. Stage A's full depth predictions
  are recomputed with the new code and must equal the stored ones (`inner_predictions.h5ad`) entry by entry, as for
  every new pack.
- **A lean.** Both models stopped on these donors, each on its own version of their RNA: stage A on their full depth
  RNA, round 1 on its stopping draw. So each comparison leans a little toward the model that stopped on RNA like the
  RNA scored: stage A at full depth, round 1 thinned.
- **Checks before any score is read:** round 1's `gap.json` in each fold (the sample term and centering set, with
  training samples and τ reported), and the entry by entry check above.
- **Not in round 1:** any held out donor, clean or thinned, and totalVI. Round 1 is compared with stage A's model
  only.

### What round 1's result would mean

A comparison reads "above 0" when its interval's lower end is above 0, "below 0" when its upper end is below 0, and
"no clear difference" otherwise.

- **Thinned above 0 on both slides, full depth not below 0:** training at Xenium depth helps on thinned RNA, with no
  clear cost at full depth.
- **Thinned above 0 on both slides, full depth below 0:** it helps on thinned RNA and costs accuracy at full depth.
  Xenium's cells are far shallower than CITE-seq's, so the thinned comparisons are the ones that matter for the atlas.
  The full depth cost is reported beside them.
- **Thinned above 0 on one slide only:** it helps at one slide's depth, and the slide by slide results show where it
  stops helping.
- **Thinned not above 0 on either slide:** training at Xenium depth doesn't help the model on thinned RNA. The next
  step is a decision; no parameter of round 1 is refit on these donors.

**Round 1's result** (Alpine, read on 2026-12-02 after its checks; results README, 2026-12-02): thinned to 100153F1S
+0.072 (90% interval +0.052 to +0.083) and to PSRGEN_051_023PA4 +0.082 (+0.068 to +0.107), both above 0; full depth
+0.011 (−0.008 to +0.017), no clear difference. The first case. At full depth myeloid alone is below 0 (−0.062,
−0.093 to −0.037), so the first case's "no clear cost at full depth" holds for the median over types, not for every
type.

## The held out stress test, for the model that takes stage B's test

- **When:** round 2's model (decision 4) takes it once, after its own development on the inner donors.
- **The comparisons:** the four of stage A's stress test. These are `evaluate.py --run thin_<slide> --add-run
  <run>_thin_<slide> --margin 0` and the same against `inner_e1000_thin_<slide>`, on both slides. The pooled statistic
  is stage B's test's.
- **Checks first, as for stage A:** each thinned fold's `gap.json` and thinning report.
- **Reporting:** beside stage A's stress test, comparison by comparison, and also on the 43 held out donors that are
  never inner donors, as information (decision 7).
- **Goal 5's no mixing copy** (main README, goal 5, addition d): round 2's model also predicts the held out cells
  from the same degraded draw with the mixing step off. It is a second prediction for our model only, since the no
  collapse rule compares the model with itself; totalVI gets no such copy.

## Round 2: neighbor mixing and false detections, set before it runs

- **Mixing (step 2):** a fraction of a neighbor's RNA mixed in. The partner's type follows Xenium neighborhood
  enrichment and the fraction follows contact, calibrated against the mixed flag levels and nuclear against ring
  transcripts. The calibration goes into this note before round 2 runs.
- **False detections (step 4):** at each slide's negative control probe rate.
- **The check against real Xenium:** within matched cell types, each gene's detection rate against depth matches the
  slides'. Its line is set before round 2 runs, and it is also run on round 1's draws, as information.
- **Development:** as round 1, on the inner validation donors.
- **Goal 5:** round 2's degraded held out RNA is goal 5's data (main README, goal 5). Goal 5's numbers were decided
  by me on 2026-12-03 (the project lead left the decisions to me), with the details of its additions
  settled on 2026-12-04. Its addition b, the guard noise check redone with round 2's real mixing, comes after
  round 2's mixing calibration is written here and before round 2's model meets the held out donors.

### Round 2's design (2026-12-04; nothing coded or run)

Started on 2026-12-04 at my request, as text only. It fills in the bullets above, which stay as they were
set, apart from the false detection rate (step 4 below). I decided its open choices on 2026-12-04, before any
round 2 number (marked **Decided by me**), and approved its proposals the same day, apart from the generator
streams, which I approved later that day with the draw check that needs them (below).

**The draw.** Round 2 keeps round 1's draw whole (the slide, the depth target within matched types with Unassigned
targets at u, the efficiency with σ = 0.22, the thinning) and adds the architecture document's steps 2 and 4 around
it, in that document's order (since 2026-12-04, with round 2's own efficiencies and σ,
as decided after the Mac debugging numbers below):
1. keep the 5,009 genes;
2. mix in a neighbor's RNA (new);
3. thin, as round 1;
4. add false detections (new).

Each degraded held out cell's mixed share is recorded with its draw, since goal 5's mixing bins read it (main
README, goal 5: "the share of its RNA mixed in from a neighbor").

**Step 2, mixing (approved by me on 2026-12-04).**
- With the drawn slide, the cell takes a mixed share f from that slide's calibrated distribution for its matched
  type. f is 0 for the share of cells the calibration finds unmixed (since the whole cell estimate below, no cell's f
  is 0). The architecture document ties the fraction to contact; CITE-seq cells have no neighbors, so the slide's
  distribution of f within the type stands in for it.
- The partner's type is drawn from neighbor frequencies: per slide, among the cells touching cells of the cell's
  matched type, the share of each type. This takes the place of the architecture document's neighborhood enrichment,
  which gives z scores against permuted labels, not probabilities. (Replaced on 2026-12-04 by the adopted partner
  mix, below.)
- The partner is a cell of that type from the same donor and the same split: training cells in training, the inner
  donor's own cells for its stopping and scoring draws, the held out donor's own cells for goal 5's data. So no RNA
  crosses donors or splits. A donor without cells of the drawn type draws again among the types it has.
- Before thinning, the cell's counts are thinned to 1 − f of its total and the partner's to f of it, binomially, and
  added. The cell keeps its depth, and round 1's thinning then brings the mixture to its target. A partner shallower
  than its share gives all its counts, as round 1's thinning does.

**Calibrating the mixed share** (replaced on 2026-12-04 by the whole cell estimate below). From the slides' own
files (each slide's Xenium output folder, `output-XETG00230__0086328__100153F1S__20260523__202324` and
`output-XETG00230__0086325__PSRGEN_051_023PA4__20260523__202324`), with the two measures the architecture document
names:
- *Nuclear against ring transcripts.* Every cell on both slides was segmented by nucleus expansion of 5.0 µm
  (`cells.parquet`'s `segmentation_method`: 566,756 cells on 100153F1S and 279,529 on PSRGEN_051_023PA4), so a cell
  is its nucleus and the ring that expansion adds around it. Each slide's `transcripts.parquet` marks whether a
  transcript lies over the nucleus (`overlaps_nucleus`) and how far it lies from it (`nucleus_distance`). The
  measure rests on a cell's nuclear transcripts being mostly its own, while RNA from its neighbors lands in the
  ring. Within each matched type, the share of a cell's transcripts from other lineages' genes, in the ring against
  over the nucleus and by distance from the nucleus, gives how much of the ring's RNA comes from neighbors, and so
  the mixed share of the cell's RNA. Its limit: other cells lie above and below a nucleus in the section, so nuclear
  transcripts aren't all the cell's own either, and the measure likely underestimates mixing. The flag check below
  is the cross check.
- *The mixed flag, as a check.* The flag marks subclusters, and a per cell draw can't produce a clustering outcome,
  so the flag sets no target. It checks gene detection instead: in the flagged lining, the cells' detection of
  myeloid genes, against simulated fibroblasts mixed with myeloid partners at the calibrated shares. Decided by me on
  2026-12-04: it is information, reported with the calibration before b freezes it. The report says where
  the flagged lining's myeloid gene detection falls within the simulated fibroblasts' distribution, since the
  flagged cells are selected for high detection.

**Decided by me on 2026-12-04: the flag is v1**, the adopted one (`phase2/mixed_flags.py`; `mixed_v1.parquet`,
beside the labels): stromal subclusters that carry macrophage RNA (myeloid genes at 0.4 or more), which is the
lining on both slides, 17,431 cells on 100153F1S and 6,307 on PSRGEN_051_023PA4, with one level and one pair of
lineages. Not v2, the unadopted proposal (`phase2/mixed_flags.py --rules v2`), which reads any lineage's genes at
two levels and flags nine subclusters on 100153F1S (60,867 cells) but only the lining on PSRGEN_051_023PA4.

**Decided by me on 2026-12-04, after the Mac debugging numbers, before the Alpine run and before b.** The first
calibration's Mac debugging run and two diagnostics (`work/phase1/debug_mixing_calibration/`,
`work/phase1/debug_mixing_diagnostics/`) showed that the ring's other lineage genes are mostly contamination, not
the cell's own RNA. In the cells touching no cell they are other types' markers (CXCL12, PRG4, DPT and CCDC80 in
lymphocytes and myeloid cells; CD14, CD68 and CYBB in fibroblasts), at levels the type itself expresses only a
little, and they persist with no segmented cell within 20 µm. A cell's own markers are richer in its ring than in
its nucleus (fibroblasts' 1.4 to 1.6 times), so a neighbor's nucleus understates what it spills. The nuclear against
ring measure with the isolated cells' baseline therefore removed real foreign RNA and missed part of the rest. It is
replaced by the following, and the first design's text above stays as it was written. The details I first left as
proposals were approved by me the same day, before I had seen the whole cell estimate's numbers.

- **Other lineage genes, from AMP alone.** A set gene leaves type T's other lineage set when its share in T's AMP
  cells (pooled over the type's cells, as the profiles compute shares) is at least 10% of its share in its marker
  type's AMP cells. Computed on the Mac from all of AMP's reference cells (Alpine's run writes the list again):
  B cells lose CD55, CYBB, SPI1, PECAM1 and ITGAM; endothelial cells CD34, POSTN, CD55, DKK3, CXCL12, FAP, PRDM1
  and HTRA1; fibroblasts CD68; myeloid cells CD55, PRDM1 and PECAM1; NK cells ITGAM, CD55 and PRDM1; T cells PRDM1
  and CD55.
- **Round 2's efficiencies.** A type counts toward gene g's efficiency only if its AMP share of g (pooled, as above)
  is at least 10% of g's highest type's, with round 1's weights among those types. On the Mac, 2,616 of the 5,009
  genes lose at least one type, and 545 keep only one. σ by σ's rule under them: 0.215 on the genes with at least
  1,000 transcripts on each slide (Mac debugging; round 1's, on Alpine, was 0.224). Alpine's run of the calibration
  computes it again, and round 2's σ is Alpine's value to three digits. The held out stress test's thinning stays as
  written.
- **Round 1b.** Round 1 retrained with round 2's efficiencies and σ and no mixing (run name
  `cvae_fixbg_combc_sim1b_d24_w256_own0.1`). Round 2 is scored against round 1b, not round 1.
- **The whole cell estimate,** per slide, matched type T and contact stratum: the cells touching no cell as their
  own stratum, then contact 1, 2, 3, and 4 or more, a stratum with fewer than 500 cells pooled into the next (the
  isolated cells' included). F = (s_slide − s_amp) / (s_partner − s_amp), where:
  - s_slide is the share of T's other lineage genes among the stratum's whole cell transcripts on the model's genes;
  - s_amp is the same share in AMP's T cells drawn to the slide with round 2's efficiencies and no mixing: round 1's
    draw taken at its expected counts, without the jitter, and with every cell's target from its matched type, so
    AMP's expected shares leave out the draw's Unassigned branch (targets from the slide's Unassigned cells with
    chance u);
  - s_partner is the same share in AMP's cells of the partner types, drawn the same way, weighted by the matched
    types among the cells the stratum's cells touch; for the cells touching none, by the matched types of the cells
    within 20 µm. (These weights were replaced the same day by the partner mix from the excess, below.)
  - Carried over from the first rules: an estimate is used when s_partner is at least 1.5 times s_amp.
    Otherwise the type's strata are pooled into one estimate, and if that fails too, the type takes the slide's F,
    the cell weighted mean of the estimates that pass. F below 0 is set to 0 and above 1 to 1, and their numbers are
    reported.
- **Each stratum's F across its cells,** by ring geometry with equal bin weights: f_i is proportional to the cell's
  share of its transcripts in the ring, scaled so that the stratum's mean f is F. An f_i above 1 is set to 1, and
  their number is reported. (The cap at 1 was replaced the same day by the cap at the ring share, below.)
- **The flag check** stays as decided, on the mixing draw.

**Decided by me on 2026-12-04, after the v2 run's Mac debugging numbers, before the lineage state preview, the Alpine
run and b.** The v2 run (`work/phase1/debug_mixing_calibration_v2/`) and its check
(`work/phase1/debug_mixing_excess_check/`) showed that the touching neighbors don't match the lineages that make up
each type's excess, so s_partner no longer weights the partner types by touching. All of this was written before the
preview ran.

- **The partner mix from the excess.** Per slide and matched type T, over T's other lineage genes, the excess e_g is
  the slide's whole cell share of gene g in T's cells less s_amp's share of g. It is decomposed by non-negative least
  squares over the partner groups' AMP expected shares less T's: e_g ≈ Σ_k c_k (a_k,g − a_T,g), each c_k ≥ 0,
  unweighted over the genes. The mix is w_k = c_k / Σ_k c_k, and s_partner is Σ_k w_k s_k, s_k being group k's AMP
  expected share of T's other lineage genes. F per stratum is otherwise as above: the guard, the pooling, the
  clipping and the spread by ring share.
- **The partner groups** are the matched types other than T, with fibroblasts split by AMP's state labels
  (`cluster_name`) into lining (F-0: PRG4+ CLIC5+ lining and F-1: PRG4+ lining) and sublining (every other fibroblast
  state: F-2 to F-7, F-8: RSPO3+ intermediate and Mu-0: Mural). A group takes part only if its AMP expected share of
  T's other lineage genes is at least 1.5 times T's own: the guard, per partner group.
- **Adopted only if both lines hold for every type on both slides:** the fit's R² (1 − the residual sum of squares
  over the excess's sum of squares, gene by gene over T's other lineage genes) is at least 0.7; and no partner group
  takes more than 10% of a type's mix when its own lineage's genes carry under 5% of that type's excess. A group's
  own lineage's genes are the sets that name its lineage: B and plasma for B cells, T for T and NK cells, myeloid,
  endothelial, and fibroblast for both fibroblast groups. (Changed after the preview, below.)
- **The fallback,** if the preview fails either line: the same decomposition, with each type's excess and the
  partners' expected shares summed by gene set before fitting (the six sets), over the six matched types with
  fibroblasts whole, since lining and sublining can't be told apart once genes are summed by set; the same guard. Its
  fit (R² by set and by gene) and mix are reported beside the preview's. (Not used, after the change below.)
- **The draw** takes the partner's type, or fibroblast group, from the adopted mix, per slide and matched type, in
  place of the neighbor frequencies, which are reported as information. The partner is a cell of that type or group
  from the same donor and split, as above.
- **The cap on f.** Each cell's f is capped at its ring share, its nuclear transcripts taken as its own, in place of
  the cap at 1. With equal bin weights a cell's f is F times its ring share over its stratum's mean ring share, so
  the cap binds every cell of a stratum whose F exceeds that mean, and no cell of the others. The strata and cells it
  binds are reported.
- **Goal 5's "none" mixing bin.** Every cell gets some f, so the bin is empty. The no collapse rule's "value without
  mixing" reads as the same held out cells in the same degraded draw with the mixing step off, and b's redo has three
  mixing bins per slide: up to 10%, 10% to 25% and over 25% (main README, goal 5, addition d).

**Changed by me on 2026-12-04, after the lineage state preview** (Mac debugging,
`work/phase1/debug_mixing_states_preview/`), a change to the rule written before it, above:

- **The rule as written before the preview:** the lineage state version is adopted only if every type's fit R² is at
  least 0.7 and no partner group takes more than 10% of a type's mix when its own lineage's genes carry under 5% of
  that type's excess; otherwise the fallback, summed by gene set over the six matched types, is.
- **The preview's result:** every slide and type's R² was 0.701 to 0.995, but one fit failed the weight line: NK
  cells took 27% of PSRGEN_051_023PA4 fibroblasts' mix, with the T genes 4.4% of their excess and 223 NK cells on the
  slide. By the rule, the fallback applied.
- **The reason for the change:** the fallback fails both lines worse, with R² by gene under 0.7 in 8 of 12 fits and
  four weight flags.
- **The change:** the lineage state version is adopted, and in every fit a partner group that fails the weight line
  is dropped from that fit and the fit redone, until no group fails. The fallback isn't used. On the Mac this drops
  NK cells from PSRGEN_051_023PA4 fibroblasts' fit, whose refit R² is 0.825, and no other fit drops a group. Alpine's
  run of the calibration computes the fits again, and its dropped groups and R² are the ones recorded.
- **The draw** takes its partner types from this mix, as above. When the draw code is written, a check confirms that
  switching the mixing step off leaves the thinning and false detection draws unchanged: the slide, the Unassigned
  branch, the jitter and the false detections come out the same, and the thinning draws from the same generator
  stream. Its kept counts can't be the same, since the mixing changes the counts it thins. This needs the mixing and
  the false detections on their own generator streams, which I approved the same day for this check.
- **Approved by me the same day, after this change was written:** the fit is redone until no group fails; the guard
  per group asks that a group's share be above T's own as well as at least 1.5 times it, as the stratum guard does,
  which changes nothing on the slides, where every type's own share is above 0; one partner mix per slide and type
  serves all its strata, the isolated cells' included; and the draw check as written.

**Step 1 on Alpine, 2026-12-04** (job 36850852, from a4f47ce's code pack; `results/phase1_cvae/mixing_calibration/`;
the results README's entry of that day). Every check passed on both slides, and the outputs equal the Mac debugging
run's apart from the last bits of floating point numbers, with every discrete result the same. These are the numbers
round 2's draw reads.

- **σ:** 0.2148 under round 2's rule on the genes with at least 1,000 transcripts on each slide, so round 2's σ is
  0.215, Alpine's value to three digits. Round 1b and round 2 use it.
- **The partner mix,** per slide and matched type (R² gene by gene over the type's other lineage genes). NK cells
  were dropped from PSRGEN_051_023PA4 fibroblasts' fit by the weight line, as on the Mac:

| Slide | Type | R² | Mix | Dropped by the weight line | Left out by the guard |
|---|---|---|---|---|---|
| 100153F1S | B cell | 0.922 | sublining fibroblasts 61%, myeloid 27%, T 7%, endothelial 5% | none | none |
| 100153F1S | Endothelial | 0.740 | sublining fibroblasts 55%, B 22%, myeloid 11%, T 11% | none | none |
| 100153F1S | Fibroblast | 0.995 | myeloid 75%, B 15%, T 5%, endothelial 5% | none | none |
| 100153F1S | Myeloid | 0.995 | sublining fibroblasts 61%, lining fibroblasts 22%, B 13%, T 4% | none | none |
| 100153F1S | NK | 0.941 | sublining fibroblasts 32%, endothelial 31%, myeloid 25%, B 12% | none | T cell |
| 100153F1S | T cell | 0.992 | sublining fibroblasts 42%, myeloid 36%, B 14%, lining fibroblasts 6%, endothelial 2% | none | NK |
| PSRGEN_051_023PA4 | B cell | 0.716 | sublining fibroblasts 68%, T 24%, myeloid 9% | none | none |
| PSRGEN_051_023PA4 | Endothelial | 0.701 | sublining fibroblasts 94%, T 4%, myeloid 2%, B 1% | none | none |
| PSRGEN_051_023PA4 | Fibroblast | 0.825 | myeloid 65%, endothelial 26%, T 7%, B 2% | NK (first fit 0.827) | none |
| PSRGEN_051_023PA4 | Myeloid | 0.867 | sublining fibroblasts 93%, T 6%, B 1% | none | none |
| PSRGEN_051_023PA4 | NK | 0.734 | sublining fibroblasts 74%, myeloid 17%, B 9% | none | T cell |
| PSRGEN_051_023PA4 | T cell | 0.732 | sublining fibroblasts 79%, myeloid 18%, B 3% | none | NK |

- **F by contact stratum** at 1 µm, after pooling (every estimate passes the guard and uses its own F, and no F_raw
  falls outside 0 to 1 at any tolerance):

| Slide | Type | F by contact stratum |
|---|---|---|
| 100153F1S | B cell | 0: 0.27, 1: 0.29, 2: 0.29, 3: 0.28, 4+: 0.21 |
| 100153F1S | Endothelial | 0-1: 0.06, 2: 0.05, 3: 0.05, 4+: 0.06 |
| 100153F1S | Fibroblast | 0: 0.07, 1: 0.13, 2: 0.16, 3: 0.19, 4+: 0.24 |
| 100153F1S | Myeloid | 0: 0.17, 1: 0.23, 2: 0.28, 3: 0.31, 4+: 0.32 |
| 100153F1S | NK | 0-3: 0.37, 4+: 0.38 |
| 100153F1S | T cell | 0: 0.34, 1: 0.43, 2: 0.52, 3: 0.57, 4+: 0.46 |
| PSRGEN_051_023PA4 | B cell | 0+: 0.36 |
| PSRGEN_051_023PA4 | Endothelial | 0: 0.22, 1: 0.18, 2: 0.16, 3: 0.12, 4+: 0.07 |
| PSRGEN_051_023PA4 | Fibroblast | 0: 0.01, 1: 0.04, 2: 0.10, 3: 0.15, 4+: 0.18 |
| PSRGEN_051_023PA4 | Myeloid | 0: 0.32, 1: 0.37, 2: 0.42, 3: 0.46, 4+: 0.42 |
| PSRGEN_051_023PA4 | NK | 0+: 0.30 |
| PSRGEN_051_023PA4 | T cell | 0-2: 0.52, 3: 0.50, 4+: 0.38 |

- **The cap at the ring share** binds one stratum, T cells touching 3 cells on 100153F1S (5,351 cells at 1 µm, whose
  mean f is 0.553 against an F of 0.566; 5,928 at 0.5 µm and 4,262 at 2 µm), and none on PSRGEN_051_023PA4.
- Step 2's code, the flag check and b come next, by the order below; the calibration is frozen after b's redo.

**Step 4, false detections (the draw approved by me on 2026-12-04; the rate decided below).** After thinning,
each gene in each cell gains a Poisson number of counts, with the slide's false detection rate per gene and cell as
its mean, whatever the cell's RNA. That rate is `metrics_summary.csv`'s counts per control per cell, not its
`adjusted_..._rate` fields, which are 9 to 14 times larger: from the negative control probes
(`negative_control_probe_counts_per_control_per_cell`) 4.72e−5 on 100153F1S and 3.60e−5 on PSRGEN_051_023PA4, and
from the genomic control probes (`genomic_control_probe_counts_per_control_per_cell`) 5.00e−4 and 5.91e−4. Times the
panel's 5,015 target genes, these give Xenium's own estimates of false transcripts per cell, 0.24 and 0.18, and 2.51
and 2.97 including genomic counts (`estimated_number_of_false_positive_transcripts_per_cell` and its
`..._including_genomic_counts` partner; the formula is on 10x's metric calculations page,
https://www.10xgenomics.com/support/software/xenium-onboard-analysis/latest/advanced/metric-calculations). Xenium's
figure including genomic counts is the genomic rate alone, not the two rates added. Round 1's jitter section leaves
the genes with few counts, which differ between the slides more than sampling noise explains, to these background
detections.

**Decided by me on 2026-12-04: the genomic control probes' rate**, used as Xenium uses it, alone and not added
to the negative control probes' rate: 5.00e−4 per gene and cell on 100153F1S and 5.91e−4 on PSRGEN_051_023PA4, 2.51
and 2.97 false transcripts per cell. It replaces the negative control probe rate the bullet above and the
architecture document named (0.24 and 0.18 per cell). 10x's Xenium Prime 5K panel page
(https://www.10xgenomics.com/support/software/xenium-panel-designer/latest/tutorials/pre-designed-xenium-prime-5k)
says the negative control probes target non-biological sequences, while the genomic control probes bind intergenic
genomic DNA and no transcript, so their rate also counts detections from DNA.

**The check against real Xenium.** Within matched cell types, slide by slide, each gene's detection rate (the share
of cells detecting it) against depth (transcripts per cell on the genes the model reads, as the stress test's depth
bins count them), in a draw of the training cells against the slide's cells of those types. It runs on round 1's
draws, as information, and on round 2's draws before round 2 trains (approved by me on 2026-12-04). It checks
the simulator, apart from the pass criteria.

**Decided by me on 2026-12-04, before the check runs on round 1's draws: the other slide as yardstick, in most
bins.** In at least 80% of the bins read (each slide, matched type and goal 5 depth bin: under 100, 100 to 249, 250
to 499 and 500 or more), the draw's gene detection rates are at least as close to that slide's as the other slide's
are, by the median absolute difference over the genes the slide detects in at least 1% of its cells in that bin.
Bins with under 200 cells in the slide, the other slide or the draw are reported only. The bins that fail are
listed.

**Scored on the inner validation donors.** As round 1: each fold's inner donors predicted by that fold's models and
pooled over folds, goal 1's statistic with its 90% donor bootstrap (1,000 draws), through
`phase1/compare_inner_models.py`. The stopping draw stays one fixed draw per fold, now with mixing and false
detections.

**Decided by me on 2026-12-04: round 2 minus round 1**, on plain thinned RNA (the stress test's recipe,
`thin_to_profile`, as round 1 was scored) and on fully degraded RNA (one fixed round 2 draw of the inner donors,
mixing and false detections included); not against stage A's model, which round 1's result already compares. Each
model stopped on its own version of these donors' RNA, round 1 on thinned RNA and round 2 on degraded RNA, so the
plain thinned comparison leans a little toward round 1 and the fully degraded one toward round 2, as round 1's
comparisons leaned. Round 2 minus round 1 at full depth is reported too, as information, as round 1 reported its
full depth comparison. Changed by me on 2026-12-04, after the Mac debugging numbers: round 2 is scored against round
1b instead (above), on the same RNA and with the same leans, since round 1b stops on thinned RNA as round 1 did.

**Decided by me on 2026-12-04: no totalVI comparison on the inner donors.** Only `inner_e1000` could have been
compared there: phase 1's totalVI trained on these donors' cells, and `inner_e1000` used them only to stop, as our
model does. It would have read stage B's test statistic, against one version of totalVI, on 31 donors of whom 27 are
held out donors of other folds, donors the test also scores. Any development on these donors shares that overlap,
but this comparison is the test's own: had it steered round 2, the pooled test would lean optimistic, and decision
7's 43 never inner donors would be the clean read. No code predicts the inner donors with totalVI yet
(`train_fold.py` predicts held out cells only).

**The held out donors** stay untouched until round 2's model takes the held out stress test (decision 4). Goal 5's
data, their RNA degraded by round 2's simulator with totalVI given the same RNA, comes then too.

**Goal 5's addition b.** The guard check is redone with the real mixing, on stage A's thinned held out predictions,
each cell put in a mixing bin by a share drawn from round 2's calibration with its own seed. It comes after the
calibration is written here and before round 2's model meets the held out donors (main README, goal 5). Since no
cell's mixed share is 0, it has three mixing bins per slide: up to 10%, 10% to 25% and over 25%.

**Decided by me on 2026-12-04: b runs right after the calibration is written, before round 2 trains**, so the
guard is settled before any round 2 number exists. The calibration is then frozen: a later change is recorded as
made after development results, and b is redone. b needs no round 2 model.

**What stays as in round 1:** d 24 centered's setting (d 24, width 256, λ = 0.1, the centered combined term, seed
0), five folds, stopping on the inner validation donors, degraded copies only, and the protein side untouched; the
efficiencies and σ change, as decided after the Mac debugging numbers above. The run name, approved by me on
2026-12-04: `cvae_fixbg_combc_sim2_d24_w256_own0.1`. Approved by me the same day, with the draw check that needs
them: generator streams for the mixing and the false detections, numbered after round 1's.

**Order (mine, 2026-12-04; round 2's efficiencies and round 1b added after the Mac debugging numbers):**
1. round 2's efficiencies and σ, the calibration with its partner mix, and the neighbor frequencies as information,
   measured from the slides' files and AMP's reference and written here (Alpine's numbers, after any Mac debugging;
   done on 2026-12-04, job 36850852, recorded above);
2. the code for the mixing draw (the share, the partner's RNA, then round 1's thinning) and the code b needs (each
   held out cell's mixed share drawn from the calibration, and `phase1/guard_noise.py` reading real mixing bins
   instead of imitated ones);
3. the flag check, on the mixing draw, reported with the calibration;
4. b's redo, after which the calibration is frozen;
5. the rest of the code: the false detections and the realism check;
6. the realism check on round 1's draws, as information, and on round 2's draws before training;
7. training on Alpine: round 1b and round 2;
8. scoring on the inner donors, round 2 against round 1b;
9. the held out stress test and goal 5.

### What round 2's result would mean (written on 2026-12-04, before round 2 runs)

A comparison reads "above 0", "below 0" or "no clear difference" as in round 1's section. Round 2 minus round 1b
(round 1 until the decision after the Mac debugging numbers) is read on plain thinned RNA and on fully degraded RNA,
each slide separately.

- **Plain thinned below 0 on either slide:** round 2 is clearly behind round 1b on the RNA stage B's test scores.
  Decided by me on 2026-12-04: this is a decision point before the held out stress test. The next step is my
  decision, made before round 2's model meets the held out donors, and no parameter of round 2 is refit on these
  donors. It would choose between: round 2 takes the test anyway (decision 4); round 1b takes it instead (the option
  first written with round 1), a change to decision 4 recorded as made after development results; or the mixing is
  revised, the calibration unfrozen, recorded the same way, and b redone.
- **Plain thinned not below 0 on either slide:** round 2's model takes the held out stress test (decision 4), and
  the fully degraded comparisons say what the new steps did:
  - above 0 on both slides: mixing and false detections help on RNA like Xenium's, with no clear cost on the depth
    only RNA the test scores;
  - above 0 on one slide only: they help at one slide's depth and mixing, and the slide by slide results show where;
  - not above 0 on either slide: they don't measurably help even on RNA that has them, and round 2 is no worse than
    round 1b on depth only RNA.
- **Full depth**, round 2 minus round 1b, is reported beside them as information.

## Decisions

1. **The slide:** each with chance 1/2. My decision, 2026-11-23, as proposed.
2. **Unassigned cells:** enter through u. As proposed.
3. **The jitter:** σ = 0.22, from the well measured genes. As proposed.
4. **Stage B's test** is taken by round 2's model, in the held out stress test: it has the full simulator and is the
   model that goes to Xenium. As proposed; round 1 never meets the held out donors.
5. **Goal 5 and round 1.** Scored on the inner validation donors, round 1 touches neither the held out donors nor
   goal 5's data. The main README asks for goal 5's numbers "before stage B runs". I record round 1 as a
   development run under a narrower reading: the numbers come before any run that touches the held out donors or goal
   5's data. This reading was put to the project lead (2026-11-23), who agreed to run round 1 as a development run
   (I reported it on 2026-12-01).
6. **Degraded copies only;** clean copies are left out. As proposed.
7. **The never inner donors:** stage B's test is also reported, as information, on the 43 held out donors that are
   never inner donors in any fold, the donors the conformal check was scored on. The line itself (all held out donors,
   main README, 2026-10-16) is unchanged. Proposed with the inner scoring in this revision; my decision,
   2026-11-24, as proposed.

## Code, after this note is committed

Nothing goes to Alpine before I have reviewed the committed version.

- **`synatlas/thin.py`:** a draw function for training (both slides, type matched targets, the Unassigned share and
  the jitter). `thin_to_profile` is unchanged; it serves the held out stress test and now the inner scoring.
- **`phase1/xenium_profile.py`:** a stage B profile per slide, built from the final label tables. It holds each
  matched type's transcripts per cell and shares, and the Unassigned cells' transcripts and u, and computes σ's rule
  as a check.
- **`synatlas/cvae.py` and `phase1/train_cvae.py`:**
  - `--simulate <profiles>`, off by default. A run without it computes what it did before, bit for bit, checked on a
    toy fit and on d9ca398's pack's models, as for every new pack.
  - An option that skips the held out predictions; round 1 uses it.
- **`phase1/compare_inner_models.py` (new):**
  - predicts each fold's inner donors from two runs' fold models, at full depth and thinned with `thin_to_profile`
    (seed 0 + 1000 × fold + 3);
  - checks the reference run's full depth predictions against its stored `inner_predictions.h5ad`;
  - writes goal 1's statistic for the three comparisons.
- **`tests/test_thin.py`:** the draw on made up data: targets by type and the Unassigned share, the jitter's spread,
  and cells short of their target.
- **Mac debugging on one fold for a few epochs:** the draw's medians per type and slide against the profiles, and the
  epoch time.
- **Alpine:**
  - the stage B profile job, on CPU;
  - five folds of round 1's training, on the 80 GB card;
  - the inner scoring job, on the 80 GB card.

### Built on 2026-11-24 (Mac debugging only; nothing has run on Alpine)

The code above, plus `slurm/stage_b_profile.sbatch` and `slurm/compare_inner_models.sbatch`. Choices this note left
open:
- **The stopping draw** ranks each inner validation cell among the fold's inner validation cells of its type, as
  `thin_to_profile` ranks the cells it thins. The training draw ranks among the fold's training cells. I agreed
  on 2026-11-30.
- **Under `--simulate` only the training and inner validation cells are loaded**, training rows first, and
  `--simulate` needs `--skip-held-out`.
- **Each epoch's draw is made on a worker thread while the epoch before trains**, with the scales solved on four
  threads. The draws are the same whatever the threads or the timing.
- **The share of negative own gene slopes** on the inner validation donors is taken at full depth, as stage A's, with
  the share on the stopping draw beside it.

Mac debugging, fold 0 (`work/phase1/debug_stage_b_round1/`; run on 2026-11-24, and rerun on 2026-11-30 with the same
code, inputs and seeds after the Mac's /tmp cleanup deleted the first run's files; the numbers are the rerun's):
- The stage B profiles give this note's table of matched types, u (0.0610 and 0.1087) and the left out shares. The
  efficiency within types, the gene counts and σ's rule (0.300, 0.224 and 0.183) are `phase1/stage_b_jitter.py`'s to
  the bit.
- With the new options off, the code computes what a044170's does, to the bit: on a toy fit, on a short fit on fold
  0's inputs, and on stage A's fold 0 model predicting 4,000 inner validation cells.
- One draw for fold 0's 234,083 training cells takes 21.9 s on four threads (51.5 s on one, the same bits). Its median
  kept totals per slide and type are within 3 transcripts of the profiles' medians.
- A 3 epoch run on all of fold 0's training cells: epochs of 66, 46 and 47 s; only epoch 0 waited for its draw
  (21.4 s); peak memory 6.2 GB. `phase1/compare_inner_models.py` ran end to end on it.
