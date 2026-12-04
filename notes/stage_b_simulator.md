# Stage B, the simulator: design note (2026-11-23)

**Status: agreed by the user before any code, in two steps. The user took the first draft's decisions on 2026-11-23.
This revision was committed that day before the user had seen it; the user reviewed it and agreed decision 7 on
2026-11-24. Round 1's code was built on 2026-11-24 (Mac debugging only, see "Built") and ran on Alpine on 2026-12-01;
its result is under "What round 1's result would mean".**

It follows the architecture document's simulator (its steps 1 to 4) in two rounds, as the user set them that day:
- **Round 1** is the complete thinning. It is a development run, scored on the inner validation donors against stage
  A's model, both thinned with the stress test's recipe and at full depth.
- **Round 2** adds neighbor mixing and false detections. The model that takes stage B's test meets the held out donors
  once, in the held out stress test.

On the first draft, the user took decisions 1 to 4 and 6 as proposed, changed how round 1 is scored, and settled
decision 5 under a narrower reading of the README, which the project lead has since agreed to. Decision 7 came with
this revision, and the user agreed it on 2026-11-24 (see "Decisions"). Round 1's jitter size is settled here. Round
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

## Round 2: neighbor mixing and false detections, set before it runs

- **Mixing (step 2):** a fraction of a neighbor's RNA mixed in. The partner's type follows Xenium neighborhood
  enrichment and the fraction follows contact, calibrated against the mixed flag levels and nuclear against ring
  transcripts. The calibration goes into this note before round 2 runs.
- **False detections (step 4):** at each slide's negative control probe rate.
- **The check against real Xenium:** within matched cell types, each gene's detection rate against depth matches the
  slides'. Its line is set before round 2 runs, and it is also run on round 1's draws, as information.
- **Development:** as round 1, on the inner validation donors.
- **Goal 5:** round 2's degraded held out RNA is goal 5's data (main README, goal 5). Goal 5's numbers were decided
  by the user on 2026-12-03 (the project lead left the decisions to the user), with the details of its additions
  settled on 2026-12-04. Its addition b, the guard noise check redone with round 2's real mixing, comes after
  round 2's mixing calibration is written here and before round 2's model meets the held out donors.

## Decisions

1. **The slide:** each with chance 1/2. The user's decision, 2026-11-23, as proposed.
2. **Unassigned cells:** enter through u. As proposed.
3. **The jitter:** σ = 0.22, from the well measured genes. As proposed.
4. **Stage B's test** is taken by round 2's model, in the held out stress test: it has the full simulator and is the
   model that goes to Xenium. As proposed; round 1 never meets the held out donors.
5. **Goal 5 and round 1.** Scored on the inner validation donors, round 1 touches neither the held out donors nor
   goal 5's data. The main README asks for goal 5's numbers "before stage B runs". The user records round 1 as a
   development run under a narrower reading: the numbers come before any run that touches the held out donors or goal
   5's data. This reading was put to the project lead (2026-11-23), who agreed to run round 1 as a development run
   (the user reported it on 2026-12-01).
6. **Degraded copies only;** clean copies are left out. As proposed.
7. **The never inner donors:** stage B's test is also reported, as information, on the 43 held out donors that are
   never inner donors in any fold, the donors the conformal check was scored on. The line itself (all held out donors,
   main README, 2026-10-16) is unchanged. Proposed with the inner scoring in this revision; the user's decision,
   2026-11-24, as proposed.

## Code, after this note is committed

Nothing goes to Alpine before the user has reviewed the committed version.

- **`synatlas/thin.py`:** a draw function for training (both slides, type matched targets, the Unassigned share and
  the jitter). `thin_to_profile` is unchanged; it serves the held out stress test and now the inner scoring.
- **`phase1/xenium_profile.py`:** a stage B profile per slide, built from the final label tables. It holds each
  matched type's transcripts per cell and shares, and the Unassigned cells' transcripts and u, and computes σ's rule
  as a check.
- **`synatlas/cvae.py` and `phase1/train_cvae.py`:**
  - `--simulate <profiles>`, off by default. A run without it computes what it did before, bit for bit, checked on a
    toy fit and on 4a7d781's pack's models, as for every new pack.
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
  `thin_to_profile` ranks the cells it thins. The training draw ranks among the fold's training cells. The user agreed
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
- With the new options off, the code computes what 1eedc1b's does, to the bit: on a toy fit, on a short fit on fold
  0's inputs, and on stage A's fold 0 model predicting 4,000 inner validation cells.
- One draw for fold 0's 234,083 training cells takes 21.9 s on four threads (51.5 s on one, the same bits). Its median
  kept totals per slide and type are within 3 transcripts of the profiles' medians.
- A 3 epoch run on all of fold 0's training cells: epochs of 66, 46 and 47 s; only epoch 0 waited for its draw
  (21.4 s); peak memory 6.2 GB. `phase1/compare_inner_models.py` ran end to end on it.
