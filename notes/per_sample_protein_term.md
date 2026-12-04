# A per sample and protein term: design note (2026-10-31)

**Status: not adopted, decided by the user on 2026-12-03** (the project lead left the decisions to the user); the
reasons, and what stays open, are under "Decision (2026-12-03)" at the end. The note was written for the decision of
the project lead and the user. Nothing here was coded or run, and nothing changes in the term, the pass line or the d
and lambda rule.

## What it can and cannot do

For a new sample (the inner and held out donors, the Xenium slides), h is integrated, not fitted. So it can only
widen each protein's interval, never move it:

- **It buys calibration, not better point predictions** for new donors. Goal 1 would change only through x being
  trained with h beside it.
- **Every widening counts against item 2.** d 24 centered has 4 expressed pairs above 95% now (4 or 5 on the fresh
  draw sets), and the line is at most 5.

## Why

d 24 with the centered term (`cvae_fixbg_combc_d24_w256_own0.1`) fails the pass line on item 1: 14 of the 78
expressed pairs below 85% by interval (at most 10). The sample wide offset is gone (the donors' mean PIT shift is
+0.020, against +0.018 on the model's own counts), but the spread across donors is not: around each pair's mean, the
donors' median PIT shift has SD 0.180 in the data against 0.082 on the model's own counts. Split three ways
(computed from Alpine's inner predictions, debugging):

| Part of a donor's shift | data | model's own counts |
|---|---|---|
| shared by all of the donor's expressed pairs | 0.105 | 0.064 |
| shared by the donor's pairs within one cell type | 0.051 | 0.017 |
| protein specific, within the donor and type | 0.137 | 0.047 |

The 14 failing pairs are this spread: in each, the donors' shifts spread 1.5 to 4.2 times as much as the null's,
while within a donor the miss is mostly one sided. The pairs miss on both sides because donors are pulled in
opposite directions, not because each donor's interval is too narrow. The protein specific part is the largest, and
the current term, one scale per sample shared by all proteins, cannot follow it.

## The term

The readout's mean becomes

    mean_ci = l_c bg_pool(c),i + l_c^beta_i exp(g_s + h_si) x_i(z_c),     s = s(c)

with g_s the current per sample scale and h_si one value per training sample and protein, h_si ~ N(0, omega_i^2),
omega_i learned per protein (with a floor, as tau has).

## Every flat direction a constraint

Each direction the likelihood cannot see is removed by construction, not left to the prior:

- g_s is centered over the training samples, as now (the overall level goes to x).
- h_si is centered over samples for each protein (a protein's level across samples goes to x_i).
- h_si is centered over proteins for each sample (a sample's level across proteins goes to g_s).

So h is double centered, h = H minus its row means minus its column means plus its grand mean, from a raw matrix H
the optimizer moves. The loss does not depend on H's row and column offsets, as it does not on g's mean.

- **Size:** per fold, 60 or 61 training samples by 46 proteins, with (60 - 1)(46 - 1) = 2,655 values free.
- **omega_i's estimate:** each omega_i rests on about 58 of them ((60 - 1)(46 - 1) / 46). Its maximum likelihood
  estimate runs about 2% low; the variance's runs about 4% low ((59/60)(45/46) = 0.962).

The plain mean over proteins is one choice of the sample direction. With unequal omega_i, the prior's own choice
would weight proteins by 1 / omega_i^2. With 46 proteins the difference is small, and the plain mean keeps g_s
interpretable as the sample's average scale.

Training cells take their sample's fitted g_s + h_si, with no integral, so training costs what it does now. Both
priors enter the objective once per value, divided by the training cells, as the prior on g does now.

A side effect worth knowing: a protein's between sample depth slope (beta_i times a sample's mean log l) is a sample
by protein pattern that h can absorb. beta_i is then identified within samples, which is how step 0's within donor
reliability reads it.

## A new sample

A new sample has neither g nor h, so both are integrated over their priors. Its h_i are drawn independently per
protein from N(0, omega_i^2).

That leaves one asymmetry with the training samples. A training sample's mean over proteins of g + h_si is g
itself, since h is centered over proteins, but a new sample's mean also carries the mean of its 46 h_i. That adds
about omega_bar^2 / 46 (omega_bar^2 the mean of the omega_i^2) to the variance of its average scale, beyond tau^2.
This is small: under 5% of tau^2 while omega_bar stays below 1.5 tau (about 0.3), and 2% at omega_bar = tau.

Centering a new sample's 46 h_i over proteins would remove it. The price is a covariance of about -omega^2 / 46
between any two of them, a correlation of about -1/45.

- **Predictive counts:** each prior draw of z also draws one g ~ N(0, tau^2), shared by the cell's proteins as now,
  and one h_i ~ N(0, omega_i^2) per protein. That is 46 more normal draws per cell and draw, which costs nothing
  next to the counts.
- **The null** (the model's own counts, for the donor checks): one g and one h vector per sample, shared by all of
  its cells, as now one log gamma per sample.
- **Scores** (the prior draw estimate, and the importance weighted estimate that stops training, chooses d and gives
  item 5): per cell and draw,

      log p(a_c | z) = log integral N(g; 0, tau^2) prod_i F_i(g) dg,
      F_i(g) = integral NB(a_ci | b_ci + s_ci exp(g + h)) N(h; 0, omega_i^2) dh,

  with b = l bg and s = l^beta x as in `cvae.log_integral_gamma`. Given g the proteins factor, so the 46 + 1
  dimensional integral is one outer integral over g of a product of 46 one dimensional inner integrals. The outer
  integral is the current adaptive Gauss-Hermite over g, its peak found on sum_i log F_i(g). Each inner integral is
  adaptive too, centered on its own peak in g + h, since an expressed protein's counts pin it tightly.

## Cost per cell and draw

Now: Newton steps to the peak in g (5 to 10 typically, at most 30) plus 9 nodes, each a sum of 46 NB terms, so
about (m + 9) x 46 NB evaluations.

Nested: at each of the 9 outer nodes, 46 inner integrals of k nodes after their own Newton steps (m_h, warm started
from the neighboring node), so about 9 (m_h + k) x 46, plus the inner integrals the outer Newton steps need.

- **Adaptive inner integrals** (k = 5, m_h about 5): about 6 times the current evaluations, more with the outer
  Newton steps.
- **Laplace inner integrals** (one Newton solve and a Gaussian, no nodes): about 3 times.
- **A moment matched NB for F_i** (a closed form NB with the mean scaled by exp(omega_i^2 / 2) and its dispersion
  matched): about the current cost. This is an approximation whose error would first be checked against the nested
  integral on a toy and real counts, as the gamma integral was (`phase1/gamma_integral_check.py`).

Only the scores pay this: the validation pass each epoch (32 helper and 32 prior draws per inner cell), and the
inner checks' and held out predictions' scores. The training pass and the predictive counts do not. Memory per batch
grows by the outer nodes times the inner ones, which batching absorbs.

## What it cannot reach

h_si is shared by all of a sample's cell types. It can absorb the protein specific part only where that part is the
same across a donor's cell types. The same donor and protein's protein specific part correlates 0.42 across cell
types (0.37 even on the model's own counts), so less than half of it looks shared across types. The rest, and the
part shared within a donor's cell type (0.051 against 0.017), are specific to a cell type. A per sample and protein
term cannot follow them.

Reaching them would take a term per sample and cell type (60 x 6 values per fold), or per sample, cell type and
protein (about 16,500 values, many with few cells). For a new sample, either one would still be integrated, not
fitted, so it would widen the intervals rather than move them.

## Risk: tau looks too small for new donors, and omega may too

The donor wide part, which g covers, is 0.105 in the data against 0.064 on the model's own counts. Across the 31
inner donors, the SD of their mean shift is 0.116 against 0.065. It correlates -0.43 with their mean log l (-0.08 on
the model's own counts), and removing that line still leaves 0.106. omega would be fitted the way tau is, so it may
come out too small too.

One possible cause: in training, z comes from the helper, which sees each cell's protein, so part of a sample's shift
can sit in z instead of g. A new donor's z comes from the prior, so there the shift shows in full.

A Mac check, debugging, not reported (`phase1/inner_log_gamma_check.py`,
`work/phase1/debug_inner_log_gamma_cvae_fixbg_combc_d24_w256_own0.1/` with its `log.txt`) estimated each inner
sample's maximum likelihood log gamma with z from the prior. It used the run's prior draws (100 per cell, at most
2,000 cells per sample) on a grid of log gamma, over the five folds' 36 inner sample entries (32 samples of 31
donors; four donors are inner in two folds, and 300-0464 has two samples):

| | inner samples, measured | the same cells, model's own counts |
|---|---|---|
| mean log gamma | +0.348 | true +0.019, estimated +0.031 |
| SD across samples | 0.472 (by fold 0.26 to 0.63) | true 0.161, estimated 0.160 |
| against the fold's tau (0.195 to 0.212) | 1.3 to 3.0 times by fold, 2.3 pooled | about 0.8 times (7 or 8 samples per fold) |

- **The method recovers a known scale:** on the model's own counts the estimate is within 0.012 of the truth on
  average, with a correlation of 0.998.
- **On the measured counts it follows the samples' mean PIT shift only partly** (Pearson 0.64): log gamma = +0.30 +
  2.75 x the mean shift. So its SD splits into 0.30 along the shift and 0.36 beside it. A sample with no PIT shift
  still sits near +0.3, and some carry a large scale without moving the bulk of their PITs (300-0464: +1.6 and +0.97
  with shifts of -0.075 and -0.016).
- **What a likelihood scale may be chasing:** such a scale can be pulled by cells far above their prediction, if the
  data's tails are heavier than the model's, while a median PIT ignores them. That tail is there (next section).

A second reading that the tail cannot pull uses the PITs alone. On the model's own counts, where the truth is known,
a sample's true log gamma = -0.007 + 2.48 x its mean PIT shift (r 0.993; the inverse fit gives 2.51), and that line
turns the null's own shift spread (0.065) back into its true spread (0.160 against 0.161). The measured inner
samples' mean PIT shift has SD 0.111, which the same line turns into 0.274 in log gamma.

| Reading of the inner samples' spread in log gamma | value | against tau (0.206 pooled) |
|---|---|---|
| maximum likelihood scale, the part along the PIT shift | 0.30 | about 1.5 times |
| PIT shift, through the null's slope | 0.27 | 1.33 times (0.71 to 1.67 by fold) |

So new donors need a spread of about 1.3 to 1.5 times tau by the two readings (0.71 to 1.67 times by fold on the
shift reading), less than the raw likelihood SD (0.47) says. omega, fitted the same way, would likely come out too
small as well, and a fitted omega should be checked the same way before its intervals are trusted.

The shortfall is on both sides. The donors' mean shift has three donors at +0.22 to +0.25 (301-1468, 300-0221,
300-2660) and three at -0.18 to -0.22 (300-0469, 300-0414, 300-0149), against at most 0.11 either way on the model's
own counts; without the three high ones the SD is 0.095 against 0.068. So new donors' overall scale varies more than
tau allows on both sides, not only in the three tail donors, and the shortfall may be heavier tails rather than a
wider normal.

What a wider tau would do to items 1 and 2, sized on the Mac (debugging, not reported; `phase1/gamma_center_check.py
--tau-scales`, `work/phase1/debug_tau_scale_cvae_fixbg_combc_d24_w256_own0.1/` with its `log.txt`). d 24 centered's
inner donors were rescored without retraining, with a new sample's log gamma drawn from N(0, (c tau_k)^2). The
results are read against the Mac's own rescoring as trained. That rescoring matches Alpine's item 1, its coverage
and its score, but puts Myeloid CD1c just over 95% (0.950), so item 2 reads 5 there against Alpine's 4.

| new sample prior | below 85% | above 95% | unexpressed inside by PIT | fold coverage | endothelial below | one sided donors (above); model's own counts |
|---|---|---|---|---|---|---|
| N(0, tau^2), as trained | 14 (13 two sided) | 5 | 195 | 0.926 to 0.942 | 6 of 12 | 16 (11); 24 (16) |
| N(0, (1.33 tau)^2) | 8 (all two sided) | 5 | 196 | 0.929 to 0.944 | 3 | 18 (12); 26 (16) |
| N(0, (1.5 tau)^2) | 8 (all two sided) | 6 | 196 | 0.930 to 0.945 | 3 | 17 (11); 25 (15) |

- **Item 1 moves by about half, then stops.** It falls from 14 to 8 at 1.33 times, and the same 8 stay below at 1.5
  times: Endothelial CD144, CD141 and CD107a; Fibroblast CD34; Myeloid CD141 and CD163; NK CD16; T cell CD45RO. They
  barely move with the width, as the protein specific spread above would predict. These 8 are where h would act.
- **Item 2 keeps no margin.** The same 5 pairs sit above 95% at 1.33 times (B cell CD192, Fibroblast CD304, Myeloid
  CD1c, NK CD314, T cell CD314), and B cell CD45RA joins them at 1.5 times.
- **At 1.33 times tau, items 1 to 4 hold, only just.** Item 2's count moves with device arithmetic alone: Myeloid
  CD1c sits at 0.950, over the line on the Mac and under it on Alpine. On Alpine's fresh draw sets item 2 was already
  at 4 or 5, so at 5 it could fail on some draws.
- **The pairs above 95% are too wide before any widening.** On Alpine they are B cell CD192, Fibroblast CD304, NK
  CD314 and T cell CD314, with Myeloid CD1c at the line. A wider tau and h both only widen, so neither would narrow
  them, unless retraining changes them.
- **The inner score is still rising at 1.5 times:** -135.156, -135.078 and -135.065.
- **This only sizes the effect.** A real change would set tau by a rule from the training samples, recorded before
  any run, not from these numbers.

## Risk: a heavy upper tail, which a likelihood weighs by how far out it is

From Alpine's inner predictions (debugging):

- **Values far out:** 2.0% of the expressed cell and protein values have a randomized PIT above 0.999, which with 100
  predictive draws means above all of them or tied with the highest. On the model's own counts it is 0.84%, near
  what 100 draws allow for a correct model. Below 0.001 it is 0.61% against 0.59%, so the excess is all upper.
- **Every type has it:** 1.6% to 2.8% (endothelial highest), against 0.7% to 0.9%.
- **Part of it sits in few cells with several proteins out at once:** 2.0% of cells have 3 or more expressed proteins
  above all draws, against 0.19% on the model's own counts, and 0.55% have 5 or more, against 0.01%.

That is the pattern doublets or antibody aggregates would leave, though it may be biology. The coverage counts each
such value as one miss (about 1.2 points of the expressed pairs' coverage), and the median PITs ignore them. But a
likelihood fit weighs them by how far out they are, so they can pull training, tau, the scores, and omega if h is
fitted.

Sizing the cells with 3 or more expressed proteins out (Mac debugging, not reported; `phase1/tail_cells_check.py`,
`work/phase1/debug_tail_cells_cvae_fixbg_combc_d24_w256_own0.1/` with its `log.txt`). Leaving cells out of the pass
line is not on the table; this only sizes the effect.

- **Where:** 2,794 of the 137,764 inner entries; 5.1% of myeloid cells, 3.0% of endothelial, 1.3% of T cells, 0.9%
  of B cells, 0.7% of fibroblasts and 0.2% of NK cells. They gather in a few donors: 301-1468 (28% of its inner
  cells), 300-0221 (26%) and 300-2660 (10%), the three donors with the largest shifts under λ = 0.1 (Mac debugging,
  2026-10-30), all in sequencing pool 7.
- **What comes out:** mostly the cell's own type's expressed proteins, together (CD45 with CD45RO in T and myeloid
  cells, CD34 with CD141 in endothelial cells, CD44 with Podoplanin in fibroblasts). A protein the type does not
  express comes out in at most 18% of a type's tail cells.
- **Their counts against their type's median:** total counts of the 46 proteins 1.6 to 2.7 times; panel RNA about 1.0
  to 1.2 times; depth factor 0.58 to 0.87 times.
- **The low depth factor belongs to their donors, not to the tail cells.** Within the three donors, tail and other
  cells have about the same depth factor, as a fraction of the type's median over the inner cells: 301-1468's myeloid
  cells 0.63 against 0.68, endothelial 0.64 against 0.69 and fibroblasts 0.61 against 0.61, and 300-0221's T cells
  0.77 against 0.75. The donors as a whole sit at 0.65, 0.73 and 0.82.
- **What fits:** this leans away from doublets, which would raise the RNA and bring another lineage's markers. It
  leans away from antibody aggregates too, which would raise the floor antibodies and with them the depth factor. What
  fits is a donor level difference between background and specific staining (all three donors are in sequencing pool
  7), or biology.
- **For reading only, without them:** item 1's count falls from 14 to 7 and item 2's rises from 4 to 5. The inner
  samples' likelihood log gamma moves little: mean +0.348 to +0.298, SD 0.472 to 0.421. So these cells carry much of
  item 1, but not the likelihood scale's offset or most of its spread.

## Choices for the decision

1. Whether the tail is dealt with first, before h: by a data check (what the tail cells are), or by a heavier tailed
   readout.
2. Whether to add h at all, given that it only widens intervals (against item 2's margin of one pair) and reaches at
   most the part shared across types.
3. Whether tau, and omega with it, should be set or checked on new donors' scales rather than only fitted on training
   samples, given the risk above: a larger tau, set by a rule from the training samples and recorded before any run,
   or a heavier tailed prior for g. A rule could set tau for new donors in two ways without the inner donors' pass
   line picking it:
   - **(a)** from training donors held out of the fit within each fold, a nested split costing a run per fold;
   - **(b)** fitted on the inner donors as part of the model choice, as d is chosen. The pass line would then be
     partly in sample, and goal 3 on the held out donors the clean check.

   Whichever is chosen is recorded before any run.
4. The inner integral for the scores: adaptive, Laplace, or moment matched (after a check).
5. The sample direction's centering, for training and for a new sample: the plain mean over proteins, weighted by
   1 / omega_i^2, or for a new sample none.
6. Whether a cell type term should be weighed instead of, or beside, h.

Nothing in the pass line, or in the d and lambda rule, would change. A run with h would be a new likelihood, recorded
before any run, as the combined term and its centering were.

## Step 1, choice 1's data check: what the tail cells are (written 2026-11-05, before it ran)

Stage A goes ahead with d 24 centered (the README's stage A section, "Decision (2026-11-05)"); a fix replaces it only
by the rule recorded there. Step 1 is choice 1's data check, and step 2, a τ rule under choice 3, is chosen only after
it reads out. It is Mac debugging and read only. It uses only the inner donors' cells: each fold's inner predictions
from Alpine, a cell inner in two folds counted once per fold. It changes nothing.

The tail cells are those sized above: 3 or more of the type's expressed proteins with a randomized PIT above 0.999.
The panel has no isotype controls (its 58 antibodies all target proteins; IgG-Fc detects surface IgG), so every
readout is indirect. Each compares a donor's tail cells with its other cells of the same type.

1. **Own gene RNA.** Take each protein that comes out in a donor's tail cells and has its own gene on the panel.
   Compare its gene's RNA (log counts per 10,000 of the cell's panel RNA) and the protein (log count over the depth
   factor) in those tail cells with the donor's other cells of the type below their 90th percentile of the protein.
   - **The reference** for what a biological rise looks like is the same contrast on the donor's high protein cells,
     at or above that percentile, whose PIT is inside 0.05 to 0.95. They were chosen inside their range, so their RNA
     rise is an upper reference.
   - **Reported:** the RNA rise per unit of protein rise in each group, for each donor, type and protein with at least
     5 cells in each group and 20 in the rest.
2. **RNA state, beyond depth.** For each donor and type with at least 10 tail cells: how well the panel RNA tells
   tail cells from the rest, by cross validated AUC with each cell kept whole across folds.
   - From log RNA depth alone.
   - From depth and the RNA's top 20 principal components.
   - From those components after removing what depth explains, beside the same with the labels shuffled 20 times.
3. **Specific against background, briefly.**
   - The depth factor of tail and other cells within each donor and type with at least 5 tail cells, extended from the
     three tail heavy donors to all.
   - Per type, the share of tail cells with a protein the type does not express above all draws, against other cells.
4. **Pools.** The inner donors per sequencing pool, with each donor's share of tail cells. A sequencing pool is where
   the libraries were sequenced, not a staining batch, so a pattern by pool points to handling without naming the
   step.
5. **Batch columns.** The reference's obs columns beyond sequencing_pool that could mark processing or staining (in
   `ref_panel.h5ad` and in the AMP file it was built from), and the tail cells' shares by any such column.

**Reading map, written before the run:**
- **Technical** (staining or handling): the tail cells' own gene RNA rises much less per unit of protein than the
  reference's; the RNA tells tail cells apart beyond depth no better than shuffled labels; and the tail heavy donors
  share a pool or a processing batch. The fix then leans to a readout that tolerates outliers (choice 1).
- **Biology:** the own gene RNA rises as in the reference; the RNA tells tail cells apart beyond depth; and the tail
  spreads across pools and batches. The fix then leans to τ or h (choices 2 and 3).
- **Mixed or unclear:** said as such. The choice of step 2 stays the user's, made after this reads out.

The check is `phase1/tail_cells_origin.py`, writing to `work/phase1/debug_tail_origin_cvae_fixbg_combc_d24_w256_own0.1/`
with its `log.txt`.

### Step 1's results (2026-11-05, Mac debugging, read after the run; the reading is the user's)

**What ran.** `phase1/tail_cells_origin.py` ran on the Mac from Alpine's inner predictions, on the inner donors' cells
only; the results are in the folder above.
- **The runs:** the log is the sixth run's. The first stopped at readout 4 on a bug in the script, and the fourth lost
  its printed output to the folder, which OneDrive syncs. Each later run reproduced the earlier tables by checksum.
- **The cells:** 2,794 tail entries (2,669 cells) of the 137,764 inner entries, as `tail_cells_check.py` found.
- **Readout 2b,** the tail cells against the reference cells, was added after readout 2 was read, at the user's
  request.

1. **Own gene RNA** (311 combinations of donor, type and protein; 21 donors).
   - **Measured:** for about the same protein rise (median 1.51 in the tail cells and 1.45 in the reference cells, on
     the log of count over depth), the own gene's RNA rose 0.13 in the tail cells against 0.65 in the reference cells.
   - **Per unit of protein:** 0.087 against 0.44, lower in 86% of the combinations (median ratio 0.22). That holds in
     the three tail heavy donors (0.135 against 0.401) and in the others (0.076 against 0.461).
   - **Reading:** this is largely built in by the groups' definitions. Tail cells are, by definition, cells whose
     protein the model, reading RNA, predicts too low, and the reference cells were chosen inside their range. So a
     weak own gene RNA rise in the tail is expected under biology with post-transcriptional regulation as well as under
     a technical cause. It can't tell them apart.
2. **RNA state beyond depth.**
   - **Against all other cells** (50 combinations of donor and type): depth alone gives a median AUC of 0.52, depth and
     RNA 0.62, and RNA beyond depth 0.60 (0.46 to 0.79). That is above the shuffled labels' 95th percentile in 30 of
     the 50; the shuffled median is 0.49.
   - **Against the reference cells** (readout 2b; 44 combinations with at least 10 of each): depth alone gives 0.73,
     because the tail cells carry less panel RNA than the reference cells, a median 0.65 times as much (0.14 to 1.05),
     less in 43 of the 44. Against their type's median the tail cells' RNA is about 1.0 to 1.2 times (the sizing
     above). Depth and RNA give 0.76, and RNA beyond depth 0.63 (0.23 to 0.93), above the shuffled 95th percentile in
     26 of the 44; the shuffled median is 0.49.
   - **On the 44 combinations both cover,** the AUC beyond depth is 0.60 against all others and 0.63 against the
     reference cells.
   - **Reading:** neither version can tell the causes apart. Against all other cells, mostly low protein, the
     separation may reflect a high protein state. Against the reference cells it is built in by the groups'
     definitions, as in readout 1: the reference cells were chosen because the model's range covered their high
     protein, and the tail cells because their protein lay above it. At similar protein (readout 1's groups: median
     rises 1.51 and 1.45), that means the model's predictions differ, so the groups differ by construction in what the
     model reads, chiefly the RNA (beside the antibody depth factor). The prior network reads log1p RNA counts without
     library size normalization, so that can include depth, which fits the tail cells' 0.65 times the reference cells'
     panel RNA and the depth AUC of 0.73. Descriptively, the tail cells carry about their type's median panel RNA (1.0
     to 1.2 times, the sizing above), while the high protein cells the model fits carry more.
3. **Specific against background.**
   - **Depth factor:** the tail cells' depth factor over the other cells' within each donor and type is a median 1.00
     in the three tail heavy donors (0.89 to 1.14, 9 combinations) and 0.96 in the others (0.33 to 1.11, 57). It is
     lower in a few: 300-0507's B and T cells (0.33 and 0.42), 300-2666's myeloid cells (0.55), and 300-0464's T and
     myeloid cells (0.69 and 0.76).
   - **Unexpressed proteins:** per type, a protein the type does not express is above all draws in 26% to 57% of tail
     cells, against 18% to 26% of other cells.
   - **Reading:** no general rise in background binding, but the excess is not purely specific either.
4. **Pools.**
   - **Measured:** the four donors with the highest shares of tail cells are all in sequencing pool 7: 301-1468
     (27.8%), 300-0221 (25.8%), 300-2660 (9.9%) and 300-0502 (6.9%). The next is 300-0489, in pool 5 (5.7%). Pool 7's
     other four inner donors sit at 0.2% to 1.7%, a median of 0.9% against 1.2% for the other pools' donors.
   - **Reading:** 4 of pool 7's 8 inner donors are tail heavy against 1 of the other 23. Tail heavy means over 5% of
     their inner cells; the hypergeometric probability is 0.010, with the 5% line drawn after looking. Pool 7's other
     donors are not. The four span three processing dates (300-2660 and 300-0502 share 2019-09-16) and four sites.
     Not pool wide; a sequencing pool isn't a staining batch.
5. **Batch columns.**
   - **`ref_panel.h5ad`** has, beyond `sequencing_pool`, `pipeline_date` (19 dates) and `tissue_type`.
   - **The AMP file adds:**
     - `site` (12 collection sites);
     - `single_cell_tech`;
     - `cell_count_to_10x` (cells loaded);
     - `protein_run`, one per sample (the ADT library), so it groups nothing;
     - `atac_run` (17 samples, one each);
     - clinical columns.
   - **No staining batch.** None of these columns is a staining batch.
   - **The tail heavy donors:** the three come from three sites (Pittsburgh, Colorado, Columbia), all with
     `single_cell_tech` "CITEseq". Three of the four top donors loaded 800 to 888 cells, but 300-0529, also at 800, has
     0.2% tail cells.

**Overall: mixed.** Step 1 doesn't decide step 2, which is paused. Stage A proceeds under the recorded decision (the
README's stage A section, "Decision (2026-11-05)"). Readouts 1 and 2 can't separate the causes as designed. The one
lead is the concentration in four of pool 7's samples. AMP's records are the best remaining way to explain it; none of
the four has a repeat biopsy to test it within a donor.

**The question for AMP:** were these five donors' samples stained or processed differently from the others (for
example the staining run, antibody lot or titration, washes, or handling)? They are the five donors over the 5% line.
The first four were sequenced in pool 7; 300-0489, in pool 5, is the one tail heavy donor outside pool 7. 301-1468 is
OA tissue from arthroplasty, as the results README records (2026-11-02, the donor effect), and the other three OA
inner donors aren't tail heavy: 301-0169 has 3.3% of its inner cells in the tail, 301-1469 1.1% and 301-0166 0.3%
(step 1, Mac debugging). The five donors' IDs in the AMP file:

| Donor | Sequencing pool | Share of inner cells in the tail | Sample | ADT library |
|---|---|---|---|---|
| 301-1468 | 7 | 27.8% | BRI-477 | BRI-478 |
| 300-0221 | 7 | 25.8% | BRI-527 | BRI-528 |
| 300-2660 | 7 | 9.9% | BRI-509 | BRI-510 |
| 300-0502 | 7 | 6.9% | BRI-503 | BRI-504 |
| 300-0489 | 5 | 5.7% | BRI-485 | BRI-486 |

## Two donor effect checks (written 2026-11-16, before they run)

Two questions about the donor effect, apart from step 2, which stays paused for AMP's answer: how much accuracy it
costs, which says whether it is worth fixing, and whether a donor's RNA pooled over its cells predicts its measured
shift, which says whether it can be fixed from what a new donor brings. Both are Mac debugging and read only, from
Alpine's committed tables, Alpine's held out predictions of d 24 centered already copied to the Mac
(`work/phase1/donor_k5_<run>/fold*/predictions.h5ad`, with each cell's PIT) and the reference's panel RNA
(`work/phase1/ref_panel.h5ad`). Nothing is trained or predicted on the Mac, and nothing here changes the term, the
pass line or the recorded decision. A signal in check 2 could add an option to step 2; it doesn't restart it.

**Check 1, the accuracy cost.**

- **1a, from the committed tables.** In `compare_inner_<run>/` (totalVI stopped on the same validation donors) and
  `compare_<run>/` (phase 1's totalVI): `spearman_by_type.csv` ranks each type's cells pooled over the 70 held out
  donors, and `spearman_by_type_donor_long.csv` within each donor that has at least 50 cells of the type. Per method
  and cell type: the pooled score P, the median over the type's expressed proteins of the pooled Spearman; the per
  donor score D, the median over the expressed proteins of the median over donors; and P minus D, for the model and
  for totalVI. Also the model's D against totalVI's D, per cell type, from the same tables.
- **What 1a can show:** whether a method ranks cells worse across donors than within them, and whether the model
  loses more than totalVI when donors are pooled, which is what offsets the model doesn't predict would do.
- **What 1a can't show:** the cost itself. P minus D mixes four things: the loss from donor offsets a method doesn't
  predict; the gain from differences between donors it does predict; a within donor score lowered by the narrower
  range of protein within one donor and by fewer cells; and a selection, since only donors with 50 or more cells of a
  type count in D. It can't separate biology from handling either.
- **1b, the cost directly, only if the user decides it after 1a.** On the model's held out predictions: within each
  cell type and expressed protein, put the prediction and the measured protein on ranks over all held out cells of
  the type (0 to 1). Split each donor's cells at random into two halves (seed 0). From one half take the donor's
  offset, its median measured rank minus its median predicted rank; add it to the other half's predicted ranks; and
  compute the pooled Spearman on those halves with and without it, then swap the halves and average. Per type, the
  median over its expressed proteins of the rise; overall, the median over the six types, as the test pools them.
  The rise is an estimate of what the donor effect costs: roughly the most a single offset per donor could recover,
  since no method knows a donor's measured offset. Taking each offset from half of the donor's cells makes it run
  slightly low. totalVI's rise would need its held out predictions on the Mac; the model's alone comes first.

**Reading map for check 1, written before it runs:**
- **1a, P minus D:** if the model's P minus D is below totalVI's in at least four of the six types, the model loses
  more than totalVI when donors are pooled, consistent with a cost from offsets, and 1b would size it. Otherwise 1a
  gives no sign of a cost beyond totalVI's. Either way it gives no size.
- **1a, D against D:** a donor wide offset can't change rankings within a donor, so this comparison doesn't test the
  donor effect. It shows whether the model's lead over totalVI holds within donors at full depth, which is where each
  Xenium slide's maps live.
- **1b**, read against two scales in the record, the model's lead over totalVI on held out donors (+0.021) and the
  accuracy test's margin (0.03):
  - **Under 0.01:** the offsets cost little accuracy. Their cost is mainly in the ranges, which the conformal
    calibration already handles, so a fix isn't worth it for accuracy.
  - **0.03 or more:** knowing each donor's offset would be worth as much as the test's margin. A fix is worth it if
    the offset can be predicted (check 2).
  - **Between:** a modest cost; the choice rests on check 2 and on what a fix costs.

**Check 2, whether a donor's pooled RNA predicts its shift.**

- **The shift**, as `phase1/inner_checks.py` defines it for `donors_inner.csv`: for each cell type with at least 20
  of the donor's cells, per protein, the median PIT minus 0.5; the donor's shift is the mean over its expressed pairs
  (expressed as `phase1/evaluate.py` defines it, on all held out cells). It is the record's main donor measure.
- **Donors:** the 70 held out donors, each shift computed from the fold that never trained on the donor. Beside them,
  the 31 inner donors' shifts from Alpine's `donors_inner.csv`, read the same way. Corrected on 2026-11-16, after the
  first run stopped on it: 27 of the inner donors are among the 70, so the two sets are not independent, and 4 are OA
  donors, which are never held out (301-1468, 301-0166, 301-0169 and 301-1469). Every donor's pooled RNA, depth,
  composition and pool come from all its cells in the reference, which for a held out donor are its held out cells.
- **Pooled RNA, two ways; the within cell type version is primary, the all cells version is reported beside it:**
  - **Within cell types (primary):** a donor's panel RNA counts summed within each cell type that most donors have
    enough cells of, as log counts per million. The floor is 50 cells, and a type qualifies when at least 80% of the
    70 donors reach it: endothelial (57 donors), fibroblast (60), myeloid (65) and T cell (67); B cell (48) and NK
    (40) don't. Each type's profiles are centered over the training donors that reach the floor, within each training
    set, as the components are, and the left out donor is centered with the same centers. A donor's four type
    profiles are placed side by side (endothelial, fibroblast, myeloid, T cell), a missing type entered as 0, its
    type's center, and the components are fitted on that, so each type's state stays separate. 49 donors have all
    four, 20 have one to three, and one has none and is left out of this version.
  - **Over all of a donor's cells (beside it):** its panel RNA counts summed over its held out cells, as log counts
    per million. Its components carry the donor's cell type composition as well as cell state.
- **Fit, on donors left out of it:** for each version, leave one donor out. Within each fit, the top 5 principal
  components of the training donors' pooled RNA (unscaled) and an ordinary least squares fit of the shift on them,
  then the left out donor's prediction. The score is the Spearman between predicted and measured shifts over all left
  out donors.
- **Against shuffled donors:** the same with the shifts shuffled across donors, 1,000 times (seed 0); p is the share
  of shuffles scoring at or above the observed.
- **Baselines, the same way:** the donor's RNA depth (log median panel counts per cell), its cell type composition
  (its shares of the six types) and its sequencing pool, each alone. Then the RNA beyond them: the shift's residual
  after the three baselines, fitted within each training set, predicted from the components.

**Reading map for check 2, written before it runs,** for each version of the pooled RNA; the within cell type version
is primary and the one that speaks to cell state. Two versions roughly double the chance of a signal by chance: at 5%
each, about 10% that at least one shows a signal when there is none.
- **A signal beyond depth, composition and pool:** the RNA's prediction of the residual beats 95% of the shuffles.
  Then pooled over a donor's cells, the RNA shows part of the donor's shift. That would qualify the 5 November
  decision's sentence that donors vary in a way "the RNA can't show", which reads as being about each cell's RNA. It
  could add an option to step 2: a donor level term predicted from a donor's or a slide's pooled RNA, since a Xenium
  slide has pooled RNA too. A signal on CITE-seq is necessary but not sufficient for such a term on Xenium, which
  differs in technology, gene detection and disease, with two donors. Step 2 stays paused for AMP either way.
- **A signal only through the baselines:** the RNA beats the shuffles, but its prediction of the residual doesn't.
  What the RNA carries is depth, composition or pool, which points to handling or composition, in line with the
  record's reading that the protein's donor effect leans technical. A pool can't carry over to Xenium, and depth
  doesn't directly either, since Xenium's depth isn't on CITE-seq's scale. Corrected after the results (the
  user's): composition is mostly tissue makeup, which dissociation can affect, not the handling the record means;
  only depth and pool are handling.
- **No signal:** the RNA doesn't beat the shuffles. There is no evidence at 70 donors that pooled RNA predicts the
  shift, in line with the record. A weak link isn't ruled out: with 70 donors only a Spearman of about 0.2 or more
  stands out from the shuffles at one sided 5% (a rough size).

**Composition, a follow up to check 2 (written 2026-11-16, after check 2's results, before it runs).** On the held
out donors composition predicted the shift best of the baselines. A donor's shift averages over the cell types that
reach 20 of its cells, so composition could predict it only through which types enter. To separate that from the
tissue's cell type mix, each donor's shift is recomputed over a fixed set of types, the four common ones (endothelial,
fibroblast, myeloid and T cell), each weighted equally: the mean over the four of each type's mean shift over its
expressed pairs, on the held out donors with at least 20 cells of each. Composition (the shares of the six types) is
then tested on it as in check 2: leave one donor out, least squares, 1,000 shuffles (seed 0). Beside it, composition
against the original shift on the same donors, so that a change can't come from the change of donors.

**Reading map for the composition follow up, written before it runs:**
- **Composition no longer predicts the fixed set shift:** its prediction in check 2 came from which types enter each
  donor's shift, not from the tissue.
- **It still predicts it:** the tissue's cell type mix tracks the shift. A Xenium slide has a cell type mix too, so
  this is a possible option for step 2, with the plan's caution: a signal on CITE-seq is necessary but not sufficient
  for a term on Xenium, which differs in technology, gene detection and disease, with two donors.

Both checks write to `work/phase1/debug_donor_cost_<run>/` and `work/phase1/debug_donor_rna_<run>/`, each with a
`log.txt` whose first line says they were computed on the Mac from Alpine's outputs. Their scripts are written after
this plan is agreed. A number from them goes into a README only as Mac debugging, in its own results folder, or after
a rerun on Alpine.

### Results of the two checks (2026-11-16, Mac debugging, read after the runs)

**What ran.** Check 1a (`phase1/donor_accuracy_cost.py`) from Alpine's committed tables. Check 2
(`phase1/donor_rna_shift.py`), its composition follow up (`phase1/donor_composition_check.py`) and, after the user
decided it, 1b (`phase1/donor_accuracy_cost.py --part 1b`) from Alpine's held out predictions copied to the Mac and
the reference's panel RNA. The outputs are in `work/phase1/debug_donor_cost_<run>/` and
`work/phase1/debug_donor_rna_<run>/`, each `log.txt` opening with a line that says so. Checks that held:
- The shift's code, run on Alpine's inner predictions, reproduces `donors_inner.csv` to within 1e−16, with the same
  pairs.
- D rebuilt from the per donor table matches the committed summary, and the model's scores are the same in both
  comparison folders.
- Every held out donor's cells in the reference are exactly its held out cells.

Check 2's first run stopped on the 4 OA inner donors (corrected above) and its second on a stalled write to the synced
work folder. The third ran in a local folder and was copied in, with both attempts' logs kept; its held out results
equal the first attempt's.

**Check 1a.**
- **P minus D:** the model's is below totalVI's in 1 of the 6 types against both versions of totalVI (myeloid,
  −0.012, against totalVI stopped on the same validation donors; T cell, −0.006, against phase 1's). By the reading
  map: no sign of a cost beyond totalVI's, and no size.
- **D against D:** against totalVI stopped on the same validation donors, the model leads within donors in 5 of the 6
  types (B cell +0.026, fibroblast +0.020, myeloid +0.015, T cell +0.008, NK +0.006; endothelial −0.010), with a
  median over the types of +0.011. Against phase 1's totalVI it leads in all six (+0.017 to +0.048), median +0.024.
  By the reading map: the lead holds within donors at full depth. These are point values, without intervals.

**Check 2**, the Spearman between left out predictions and measured shifts, with p from 1,000 shuffles:

| Donors and model | Within cell types (primary) | All cells |
|---|---|---|
| Held out (70): pooled RNA | +0.170 (p 0.059) | +0.445 (p < 0.001) |
| Held out (70): RNA beyond depth, composition and pool | −0.153 (p 0.846) | −0.137 (p 0.803) |
| Inner (31): pooled RNA | −0.233 (p 0.602) | +0.096 (p 0.207) |
| Inner (31): RNA beyond depth, composition and pool | −0.085 (p 0.598) | +0.048 (p 0.313) |

The baselines alone, on the held out donors: composition +0.407 (p 0.001; +0.356 on the 69 donors of the within
version), depth +0.259 (p 0.006; +0.244) and pool +0.249 (p 0.003; +0.219). On the inner donors: depth +0.456
(p < 0.001), composition +0.083 (p 0.243), pool −0.077 (p 0.424).
- **Within cell types (primary): no signal.** On the held out donors the pooled RNA's p is 0.059, just over 5%; on the
  inner donors it is −0.233; nothing goes beyond the baselines in either set.
- **All cells: a signal only through the baselines.** The pooled RNA predicts the shift (+0.445, p < 0.001), but
  nothing of it goes beyond depth, composition and pool (−0.137). Composition carries most of it on the held out
  donors; as corrected above, composition is mostly tissue makeup, not handling, and only depth and pool are
  handling. Composition's signal shows on the 70 held out donors but not on the 31 inner donors, where depth carries
  it.
- So the 5 November decision's sentence needs no qualifying, and check 2 adds no option to step 2.

**Composition follow up.** 59 of the 70 held out donors have at least 20 cells of each of the four types; on them the
fixed set shift tracks the original (Spearman 0.984). Composition against the fixed set shift: +0.163 (p 0.098, under
the shuffles' 95th percentile of +0.226). Against the original shift on the same donors: +0.218 (p 0.049, at the 95th
percentile of +0.216). Composition no longer predicts the fixed set shift, but read after the results (the user's
reading): the follow up changed both the shift and the donor set. On the same 59 donors composition predicts the
original shift at +0.218 and the fixed set shift at +0.163, so which types enter explains little there. Much of its
signal on all 70 (+0.407) came with the 11 donors missing one of the four types, where the mechanics of the shift and
a real tissue difference can't be separated. The conclusion stays: no option for step 2, since among comparable donors
the signal is weak.

**1b**, the median over each type's expressed proteins of the rise, with the pooled Spearman on the halves (median
over proteins) without and with each donor's offset: B cell +0.050 (0.605 to 0.687), endothelial +0.183 (0.364 to
0.597), fibroblast +0.072 (0.492 to 0.552), myeloid +0.066 (0.535 to 0.668), NK +0.081 (0.491 to 0.624), T cell +0.096
(0.544 to 0.676); overall, the median over the six types, +0.076. By the reading map (0.03 or more), knowing each
donor's offset would be worth as much as the test's margin, two and a half times over; a fix is worth it if the
offset can be predicted, and check 2 found no prediction from pooled RNA beyond depth, composition and pool. Read
after the results: the rise counts offsets in the measured protein whatever their source, staining or handling
included, and a donor wide offset doesn't change rankings within one donor (1a's D), as within one slide. The medians
without and with the offsets (0.605 to 0.687 for B cells, for example) differ by more than the rise, which is the
median of the per protein rises. And check 2 tested the donor's average shift, not 1b's offsets per protein.

### totalVI's 1b (written 2026-11-16, after the model's 1b, before it runs)

The same 1b on totalVI's held out predictions, for totalVI stopped on the same validation donors (`inner_e1000`) and
for phase 1's totalVI, copied from Alpine to the Mac (Mac debugging). It uses the same ranks within each cell type and
expressed protein, the same halves as the model's 1b (each cell's half matched by cell) and the same rise per protein,
median per type and median over the six types. The halves are also redrawn with seeds 1 and 2 for all three methods,
to show how much the rise moves with the split.

**What counts as close, set now:** a method's overall rise (the median over the six types) within 0.02 of the
model's, +0.076 at seed 0. That is about a quarter of the model's rise and about the model's lead over totalVI on
held out donors (+0.021). Clearly smaller means lower by 0.02 or more, clearly larger higher by 0.02 or more; each
type's rise is reported beside. If any method's overall rise moves by 0.02 or more across the three seeds, the
comparison reads as unclear.

**Reading map, written before it runs,** for each version of totalVI separately:
- **Close to the model's:** the donor effect is a property of the measured protein that both methods face.
- **Clearly smaller:** totalVI captures donor level differences our model misses.
- **Clearly larger:** our model captures more of them than totalVI.

**Results (2026-11-16, Mac debugging, read after the runs).** `phase1/donor_accuracy_cost.py --part 1b` with
`--method totalvi`, on Alpine's held out predictions of both totalVI runs copied to the Mac; outputs beside the
model's in `work/phase1/debug_donor_cost_<run>/`. The model's seed 0 rise reproduces exactly with the halves matched
by cell.
The overall rise (the median over the six types) at seeds 0, 1 and 2:
- **The model:** +0.076, +0.075 and +0.073.
- **totalVI stopped on the same validation donors:** +0.096, +0.095 and +0.095.
- **Phase 1's totalVI:** +0.114, +0.115 and +0.115.

No method moves by 0.02 or more across the seeds (the model by 0.003), so neither comparison reads as unclear. Each
type's rise at seed 0:

| Cell type | The model | totalVI, same validation donors | Phase 1's totalVI |
|---|---|---|---|
| B cell | +0.050 | +0.078 | +0.067 |
| Endothelial | +0.183 | +0.201 | +0.214 |
| Fibroblast | +0.072 | +0.084 | +0.098 |
| Myeloid | +0.066 | +0.086 | +0.081 |
| NK | +0.081 | +0.119 | +0.131 |
| T cell | +0.096 | +0.105 | +0.139 |

- **Phase 1's totalVI: clearly larger.** Its rise is 0.038 above the model's at seed 0 (0.040 and 0.041 seed by
  seed), and larger in every type (by 0.015 to 0.050). By the reading map, our model captures more of the donor level
  differences than phase 1's totalVI.
- **totalVI stopped on the same validation donors: close by the rule as written, on its line.** Its rise is 0.019
  above the model's seed 0 rise, within the 0.02 set as close by 0.001; seed by seed it is 0.020 and 0.022 above,
  just past the line, and it is larger in all six types (by 0.009 to 0.038). By the reading map, close means the
  donor effect is a property of the measured protein that both methods face.

At seed 0 all three methods lose a lot to donor offsets (0.076 to 0.114), and the model loses the least at every seed,
consistent with 1a.

## Decision (2026-12-03): not adopted

Decided by the user on 2026-12-03; the project lead left the decisions to the user.

- **Not adopted,** for four reasons:
  - for new donors the term only widens ranges, and the conformal calibration already delivers calibrated ranges: it
    passed on the 43 never calibrated donors (the main README, "Conformal calibration: recorded");
  - it is not a route to better point accuracy;
  - the donor checks added no option to step 2 ("Results of the two checks", above);
  - it would mean retraining, and redoing stage A, the calibration and stage B.
- **Step 2 is closed.**
- **AMP's answer about the five donors,** when it comes, is recorded as information, possibly for a sensitivity
  analysis without those samples.
- **Revisit only** if the Xenium ranges' calibration fails in a way the term would address.
