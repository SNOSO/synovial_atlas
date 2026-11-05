# Conformal calibration of new donors' ranges: design note (2026-11-04)

**Status: recorded in the README on 2026-11-05, with Alpine's pick and the held out pass line; the held out check
ran once the same day and passed.** The project lead left these decisions to the user on 2026-11-04, and the README's
record (its section "Conformal calibration: recorded") carries the delegation with its date. The contest ran on
Alpine on 2026-11-05 (job 35266116, from 1783bc0's code pack) and picked CDF pooling, the only entry that met items 1
to 4. The held out check ran on Alpine the same day (job 35268342, from 2d74c82's pack, `--recorded 2d74c82`). On the
43 donors that score the pass line, CDF pooling meets items 1 to 4: 1 expressed pair below 85%, none above 95%, 3
unexpressed pairs outside and folds at 0.891 to 0.914. Plain fails items 1 and 3 on the same donors, with 12 and 15.
Both runs are in the results README's entries of 2026-11-05, and the result follows the README's record. The code's
pieces are tested on made up data (`tests/test_conformal.py`). The full laptop contest (Mac debugging) ran on the
code as committed in dcb9f55; its results, read after the rules were committed, are in "The laptop contest" below.
The Xenium ranges are still to be decided (decision 3 below). The term, its pass line and the d and λ rule are
unchanged, and stage A goes ahead with d 24 centered (the user's decision of 2026-11-05, under the decisions below).

## Why

d 24 centered (`cvae_fixbg_combc_d24_w256_own0.1`) fails its pass line on item 1: 14 of the 78 expressed pairs below
85% by interval on the inner donors (Alpine). Donors vary more than the model allows, and the model can't see which
way a new donor runs. It predicts from RNA alone, and the depth factor, the one partial predictor of a donor's shift,
exists only on CITE-seq. So no change to the predictions can put a new donor's protein in the right place. What can be
fixed is the ranges' promise: a range that says 90% should catch 90% of new donors' cells. Conformal calibration sizes
each cell type and protein's range from the misses it actually sees on donors the model never trained on.

## What it can and cannot do

- **It changes ranges, not predictions.** Each pair's cutoffs move outward, or inward where the range is wider than it
  needs to be, within the model's own predictive distribution. The model, its point predictions and goal 1 don't
  change, and nothing is retrained.
- **Its promise is on average over new donors**, not for each one. A donor like 300-0221, whose cells run above
  prediction in 41 of its 48 expressed pairs, can still be caught less often than promised.
- **It holds for donors like the ones it is tuned on,** AMP's RA donors. On PsA tissue it is an assumption, and COMET
  can check ranks on its 10 shared proteins but not ranges.
- **The adjustment is itself uncertain:** 21 to 26 donors per pair is a small calibration set.
- **The inner donors steered each fold's early stopping and the choice of d,** so they may fit slightly better than
  new donors; the held out check tests this.

## The method

### Score: the exact randomized PIT

For each cell and protein, the randomized PIT of its measured count under the model's predictive for a new sample: 100
prior draws of z, each with its own log γ from N(0, τ²), and the NB readout. It is computed exactly from the
predictive mixture (`cvae.mixture_cdf`, the mean over the draws of the NB CDF), on the same draws as the stored
predictions, not from one count per draw as `cvae_pit` is. That matters for two reasons (Mac debugging, from Alpine's
inner predictions):

- **The stored PITs can't place a 5% tail.** A cell beyond all 100 count draws sits at PIT 0 or 1. That is 2.3% of
  the expressed pairs' entries at the median and 8.3% for endothelial CD144, and for NK CD16 5.6% are above all draws.
- **Counts are discrete.** "By interval" counts ties at an interval's edges as inside. On the RA inner donors, 123 of
  the 198 unexpressed pairs read over 95% that way, against none by the stored PIT (`cvae_pit`). Expressed, 10 read
  below 85% by interval against 14 by the stored PIT. The randomized PIT treats a count's edges as a continuous
  variable would, so every item below uses it, in its exact form.

**The measure and the population change, and the change came after seeing numbers.** The recorded pass line scores
items 1, 2 and 4 by interval and item 3 by the stored PIT, over all 31 inner donors. Here all four items use the exact
PIT over the 27 RA donors. The switch was made after seeing the interval and stored PIT numbers above. The contest
therefore reports plain, the model's own 90%, beside the entries under each measure: by interval, by exact PIT, by the
stored PIT, and as the recorded pass line scores it. Each is given on the RA donors and on all 31.

### Tails, pairs and donors

- **Separate tails:** a lower and an upper cutoff per pair, each aiming at 5% missed, so the range keeps equal tails.
- **One calibration per pair** (Mondrian): each of the 276 cell type and protein pairs gets its own cutoffs.
- **Whose cells calibrate:** a pair calibrates on the RA inner donors with at least 20 cells of its type. Cells are
  counted as the donor checks count them: each fold's inner cells pooled over the five folds, so a donor inner in two
  folds counts both.
  - That is 21 to 26 of the 27 RA inner donors (Mac count): NK 21, B and endothelial 23, and fibroblast, myeloid
    and T 26. A round that leaves out one of them has one fewer.
  - **Why the rule:** CDF pooling weights every donor equally, so without it a donor with 3 cells would weigh as much
    as one with 3,000. Repeated subsampling would also draw one of its cells as often as anyone's.
  - **Flags:** rounds with fewer than 20 calibration donors are flagged, since repeated subsampling can't place a 5%
    tail with fewer. With NK at 21, none should be.
  - **NK by the other count:** counting entries, as the rule and the donor checks do, NK has 21 calibration donors.
    One of them, 300-0529, qualifies only through its two folds: it is inner in folds 0 and 4 with 17 NK cells, so
    34 entries. Counting each cell once, NK would have 20, so a round leaving out one of them would have 19 and be
    flagged. The other types come out the same either way. `summary.json` logs both counts per type.
  - **Scoring:** every RA inner cell is scored, whatever its donor's count.
  - **Why RA only:** the 4 OA inner donors are left out because OA donors are never test donors, so all 70 held out
    donors are RA.
- **The donor is the exchangeable unit,** since a donor's cells share its offset. Dunn, Wasserman and Ramdas (JASA
  2023, vol. 118) give two ways to calibrate over groups, and the contest below measures both.

### The contest, on the inner donors only

Each entry is calibrated on the other RA inner donors with at least 20 cells of the type (20 to 26 per pair) and
scored on the one left out, for every donor in turn, so each entry's result on the inner donors is out of sample.

| Entry | Each pair's cutoffs |
|---|---|
| plain | 0.05 and 0.95, no change |
| CDF pooling | the 5% and 95% quantiles of the calibration donors' PIT CDFs averaged, each donor weighted 1/k |
| repeated subsampling | B = 100 draws of one cell per calibration donor; a PIT is inside on each side when the conformal p-value averaged over the draws is at least 0.05 (order statistics of the draws' values pooled) |
| one τ rule | 0.05 and 0.95 under a predictive with τ scaled by one factor c for all pairs, the smallest of 1.0, 1.2, 1.33, 1.5, 1.75 and 2.0 with the fewest expressed pairs below 85% on the calibration donors |

The items, on the donors left out, with coverage as the share of a pair's exact PITs inside its cutoffs, over the cells
pooled. Expressed pairs are defined as in `inner_checks.py` but computed on the RA inner cells, so their number may
differ from 78; the contest reports it.

1. At most 10 expressed pairs below 85%.
2. At most 5 expressed pairs above 95%.
3. At most 4 unexpressed pairs outside 85% to 95%.
4. Every fold's coverage within 85% to 95%.

**Beside the items, for information only:**
- each pair's coverage weighted equally by donor, over the left out donors with at least 20 cells of the type;
- each left out donor's coverage over its expressed pairs.

The items count cells pooled over the donors left out, while the calibration aims at a new donor. These two show
whether the two readings differ. The items stay as written.

**The pick:** among the entries that meet items 1 to 4, the narrowest ranges, by the median over expressed pairs of
each pair's median width ratio against plain. Widths are count intervals from the predictive mixture's quantiles
(`cvae.mixture_quantile`) on 20 RA inner cells per cell type and fold, with cutoffs from all the calibrating RA inner
donors. If no entry
meets the items: the fewest items failing, then the fewest expressed pairs outside 85% to 95%, then the width. The
plan first said the fewest expressed pairs below 85%, then the width. The Mac smoke test showed that rule can pick an
entry that only widens every range, so it was changed before anything was recorded.

### The held out check, run once after the records

- **Donors:** the 70 held out donors, each predicted by the fold that never trained on it. The picked entry's cutoffs
  come from all the calibrating RA inner donors.
- **Which donors score the pass line** (the user's decision, 2026-11-04): `inner_validation` (`synatlas/splits.py`)
  takes each fold's inner donors from its training donors, so all 27 RA inner donors that set the cutoffs are also
  among the 70 held out donors. The pass line is scored on the 43 held out donors that are not RA inner donors in any
  fold, taken from the inner split table: 10, 7, 8, 8 and 10 per fold. All 70 are reported beside it as information,
  with the 27 marked. The stage logs, per cell type, how many of the 43 have at least 20 cells of it.
- **Guard:** the stage runs only when given the commit that recorded the method, the pick and this pass line. That
  commit must:
  - exist and be an ancestor of the code that runs;
  - come after this note's commit, dcb9f55, which must be its ancestor;
  - add to README.md the exact line `### Conformal calibration: recorded`, which the record carries as its heading.

  So an older README commit, or a later README edit without that line, can't open it.
- **The record's checksums:** under that heading the record lists the SHA256 of the contest's `calibration.csv` and
  `summary.json`, one line per file naming it and its 64 hex digits (as `shasum -a 256` prints them, or in prose).
  The stage reads them from the recorded commit's README.md, the same text on both computers: on the Mac from git
  (`git show <commit>:README.md`), and on Alpine, which has no git, from `conformal_record_<full hash>.md`, which
  `slurm/pack_code.sh` writes into the code pack the same way for each recorded commit. It checks the two files it
  loads against them, refuses to run on a mismatch and writes both checksums to `heldout_summary.json`.
- **No debugging settings:** with `--recorded`, the stage refuses before anything loads:
  - a device other than cuda (after resolving `--device auto`);
  - `--max-cells`;
  - folds other than all five;
  - `--min-cells` other than 20;
  - an `--out` that already holds `heldout_summary.json`, since the stage runs once;
  - a calibration whose `summary.json` shows anything but a full cuda contest of this run at the default settings
    (device, folds, `max_cells`, `min_cells`, B, the τ grid, `width_cells`, seed).

  Without these, a run on the Mac or on a subsample would look at held out coverage.
- **Pass line (recorded in the README on 2026-11-05):** items 1 to 4 as above, on the 43 donors' cells. The expressed
  pairs are one set for both readings, from all 70 held out donors' measured CLR, as `goal3_report.py` defines it on
  the same cells. So the two readings differ only in which donors are scored, and the labels come from measured
  protein, not the cutoffs.
- **Beside it:** the same items on all 70 held out donors, plain under the same measure, goal 3 as written (not yet
  run on this setting), each pair's coverage weighted equally by donor, and each held out donor's coverage over its
  expressed pairs, the 27 marked.
- **No retuning:** nothing is tuned on it. If it fails, the next step is a decision, not a retune.

## Which conformal variants, and why

| Question | In this note | Later | Left out |
|---|---|---|---|
| How the calibration data is used | split conformal: inner donors calibrate, held out donors check | CV+ (Barber et al. 2021) on all 70 RA donors' out of fold predictions for the final Xenium ranges, which means predicting Xenium with all five fold models | full conformal (it refits per point) |
| What score | the PIT under the model's own predictive, with separate tails (the asymmetric form of distributional conformal prediction, Chernozhukov, Wüthrich and Zhu 2021) | conformal predictive systems, if every PIT level needs calibrating | absolute residuals (counts span about 250 fold); quantile regression shifts on the count scale |
| Who the promise is for | each pair (Mondrian), donors as the unit (Dunn et al.; also Lee, Barber and Willett 2023) | conditional guarantees over overlapping groups (Gibbs, Cherian and Candès 2023), for goal 5's depth bins | marginal coverage over all cells, which would hide the failing pairs |
| Shift to PsA | a stated assumption | | weighted conformal (it covers covariate shift only), robust conformal (its size is arbitrary), adaptive conformal (Xenium gives no protein feedback) |
| Beyond coverage | | conformal selection for positive calls (Jin and Candès 2023; Lee and Ren 2025 for grouped data), for aim 2 | |

Corrections to the survey this note started from:

- **Repeated subsampling's guarantee is 1 − 2α** (Dunn et al., Theorems 6 and 10), so 80% for a 90% target, though
  their simulations land near 90% and overcover at small numbers of groups. Its sets are nontrivial only from about 20
  groups per 5% tail, which 21 to 26 donors per pair just clear.
- **CDF pooling's guarantee is asymptotic in the number of groups,** and their simulations show it undercovering at
  about 35 groups or fewer. With 21 to 26 donors per pair, which of the two holds up is an empirical question, which is
  why the contest measures it.
- **A PIT score needs the exact predictive CDF** here, as above.
- **The τ rule wasn't defined anywhere.** It is defined above from the calibration donors, so it competes on the same
  footing.

## The laptop preview (Mac debugging, before the plan and the rules)

Before the plan was written and before the rules were committed in dcb9f55, a short script on the Mac sized what
calibration could do. It read Alpine's stored inner PITs (`cvae_pit`, from the 100 count draws) for the 27 RA inner
donors, each fold's inner cells pooled over the five folds, and left out one donor at a time. Each pair's cutoffs were
ordinary split conformal over the other RA donors' cells of the type: the 5% and 95% quantiles with the (n + 1)
correction, every cell weighted equally (so each donor by its number of cells) and no 20 cell rule. So it was none of
the contest's entries. On the donors left out, by the stored PIT and over the recorded pass line's 78 expressed pairs
(defined on all 31 inner donors), expressed pairs below 85% went from 14 under plain to 0, none were above 95% either
way, and unexpressed pairs outside 85% to 95% went from 2 to 1 of 198. Folds weren't scored. The plan quoted this
result, so the plan and the rules were written knowing it. It was approximate: cells beyond all 100 draws pile up at
PIT 0 or 1, as under the score above, and a cutoff can't be placed inside a pile. Where more than 5% of a pair's
calibration cells sit on one, the cutoff lands on it and every cell there counts as inside. The script ran inline and
wasn't kept.

## The laptop contest (Mac debugging, read after the rules were committed)

The full contest ran on the Mac (`--device mps`, 8 CDF threads, 858 s). It ran on the code as committed in dcb9f55, and
its results were read only after dcb9f55 and 7e38708; 7e38708 changes the guard and the counts' log, not the contest.
It is in `work/phase1/debug_conformal_cvae_fixbg_combc_d24_w256_own0.1/` with `log.txt`. A first full run, on the code
before dcb9f55, was moved unread to `work/_superseded/debug_conformal_20261104_precommit/`. These numbers are
debugging; the reported contest is Alpine's (2026-11-05, job 35266116), whose contest table and information came out
the same as the two tables below.

- **Not bit for bit on the Mac.** The Mac's batch check found the device path differing in 14,244 values and used the
  host path. With the Mac's arithmetic the count draws drift from Alpine's stored ones. Identical shares by output:
  in90 97.2%, width90 23.2%, the PIT 1.9%, and median, q05, q95 and CRPS none. The entry by entry check can only
  be judged on Alpine.
- **The recorded pass line comes out as the Mac's earlier rescoring did.** On all 31 donors, as recorded: 14 of 78
  expressed pairs below 85%, 5 above 95%, 3 unexpressed pairs outside, and folds at 0.926 to 0.942. Alpine's record
  has 4 above 95% and 197 unexpressed pairs inside; Myeloid CD1c sits at 0.950 and reads over the line on the Mac.
- **Expressed pairs on the RA inner cells: 80,** against 78 on all 31 donors.
- **Plain on the RA donors, by measure:**
  - by interval: 10 below 85%, 4 above 95%, 126 of 196 unexpressed outside;
  - by exact PIT: 14, 0 and 7;
  - by the count draw PIT, the stored kind, here from the Mac's own draws: 14, 0 and 3.

  The two PITs differ only by the count draws' noise. On the unexpressed pairs the exact one puts more outside, 7
  against 3.
- **No round fell under 20 calibration donors.**

The contest, on the 27 RA inner donors, each left out in turn, over 80 expressed and 196 unexpressed pairs:

| Entry | Expressed below 85% | Above 95% | Unexpressed outside | Folds | Items 1 to 4 | Median width ratio |
|---|---|---|---|---|---|---|
| plain | 14 | 0 | 7 | 0.900 to 0.915 | fail | 1.000 |
| CDF pooling | 1 | 0 | 2 | 0.893 to 0.912 | hold | 1.123 |
| repeated subsampling | 0 | 80 | 196 | 0.976 to 0.982 | fail | 2.026 |
| one τ rule | 6 | 7 | 8 | 0.909 to 0.925 | fail | 1.113 |

The information beside the items:

| Entry | Donor weighted: below 85%, above 95% | Donors' coverage over expressed pairs: lowest, median | Donors below 0.80 |
|---|---|---|---|
| plain | 17, 0 | 0.683, 0.884 | 11% |
| CDF pooling | 0, 0 | 0.719, 0.902 | 7% |
| repeated subsampling | 0, 80 | 0.882, 0.980 | 0% |
| one τ rule | 5, 3 | 0.734, 0.904 | 4% |

- **The pick by the rule is CDF pooling,** the only entry that meets items 1 to 4.
  - **Its one expressed pair below 85%** is NK CD314, at 0.848. Plain's 14 run from 0.722 (endothelial CD144) to
    0.847 (0.846 on Alpine).
  - **Its cutoffs** from all RA inner donors, over the expressed pairs:
    - The lower cutoff has median 0.0495, ranging from 0.007 to 0.102.
    - The upper cutoff has median 0.967, ranging from 0.909 to 0.992. Mostly the upper tail reaches further.
    - It narrows both sides in 119 of the 276 pairs and widens both in 47.
  - **Its ranges** are 1.12 times plain's at the median over expressed pairs (0.81 to 1.59).
  - **Its lowest donor** is 300-0221 at 0.719 (0.683 under plain), then 300-2660 at 0.797.
- **Repeated subsampling overcovers.** Coverage is about 0.98, with ranges about twice as wide. The conformal p value
  always counts the new cell, worth 1/(k + 1). With k calibration donors and B = 100, each cutoff is the value in
  position m, counting from that end of the B k pooled values, sorted, m = ceil(B (0.05 (k + 1) − 1)), so each tail
  aims at m / (B k). That is 99.5% coverage at 20 donors and 97.3% at 26, so the 0.976 to 0.982 seen is built in at
  this many donors.
- **The τ rule took 2.0, the top of its grid, in every round.** It counts only expressed pairs below 85%, so it can
  only move up the grid. It stays as committed. It would change the pick only if some factor met item 3, and it has 7
  unexpressed pairs outside at 1.0 and 8 at 2.0. At 2.0 it also fails item 2: one widening for all pairs misses on
  both sides, as 6 pairs stay below 85% while 7 go above 95%.

## Decisions for the user

The project lead left these decisions to the user on 2026-11-04.

1. Whether to adopt conformal calibration for new donors' ranges, with the contest's pick.
2. The held out pass line and its measure (the exact randomized PIT for all four items). Its donors are decided: the
   43 held out donors that are not RA inner donors in any fold (2026-11-04).
3. Later, separately: the Xenium ranges. That covers the CV+ refit on all 70 RA donors, and what a calibrated range
   means on Xenium, whose output is the background free value at γ = 1 without counting noise. It also covers plain
   against widened.

Items 1 and 2 are recorded in the README on 2026-11-05, in its section "Conformal calibration: recorded": CDF
pooling, the contest's pick, tested once on the held out donors by the pass line above. That check passed the same
day (job 35268342). Item 3 is open.

On 2026-11-05 the project lead also left stage A's own decision to the user, who decided that stage A goes ahead
with d 24 centered and these calibrated ranges, its item 1 staying failed as recorded (the README's stage A section,
"Decision (2026-11-05)").

## Code

- `synatlas/cvae.py`: `mixture_cdf`, `randomized_pit`, `mixture_quantile`, and `predict(exact_pit, tau_scales,
  parts_rows)`, all off by default. With them on, every existing output is unchanged; on the Mac all standard outputs
  came out identical on 3,000 of fold 0's inner cells. `mixture_cdf` matches `scipy.stats.nbinom` exactly and splits
  the draws over up to 8 threads without changing a value.
- `phase1/conformal_check.py --stage contest` (inner donors) and `--stage heldout --recorded <commit>`. Both
  re-predict a fold's cells with the run's seed and check every stored output against `inner_predictions.h5ad` or
  `predictions.h5ad`, entry by entry. On cuda a stage stops unless every one comes out identical; on mps and cpu, and
  with `--max-cells`, whose subsample changes the draws, it reports how many do.
  - **The held out guard** (`NOTE_COMMIT`, `MARKER`) refuses to run unless the commit meets the conditions above. On
    the Mac it asks git. Alpine's code pack has no git, so there it reads `CODE_VERSION`'s `conformal_records` line.
    `slurm/pack_code.sh` writes that line the same way: from `git log --ancestry-path dcb9f55..HEAD -- README.md`, the
    commits whose README.md diff adds the marker line. It packs each of those commits' README.md as
    `conformal_record_<full hash>.md`. In a throwaway clone on 2026-11-04, with a record and a README edit after it,
    the unpacked record read without git equals `git show <record>:README.md`; with no record the pack holds none.
    Both ran under macOS's bash 3.2.
  - **The record's checksums** (`record_checksums`, `calibration_files`) are read as above, and the two files are
    parsed from the same bytes that were hashed.
  - **The refusals** (`full_run`, `full_contest`) run after the guard, before anything loads.
  - **`--debug-inner`** runs the held out stage's code on the inner donors instead, without the guard or the
    refusals, for crash checks. It reads their stored `inner_predictions.h5ad`, asserts each fold's rows apart from
    its held out ones, never opens `predictions.h5ad`, and writes `heldout_debug_inner.csv` and
    `heldout_debug_inner_summary.json`. As in the contest, setup loads the reference panel, which holds every cell. On
    the Mac with `--max-cells 300` it ran on all five folds (2026-11-04). A rerun logging every HDF5 file opened found
    only the five `inner_predictions.h5ad` and `ref_panel.h5ad`.
  - **`--min-cells`** lowers the 20 cell rule, for crash checks on a few cells only.
- `tests/test_conformal.py`, on made up data:
  - `mixture_cdf` against `scipy.stats.nbinom`, with 1 thread and with 4;
  - `randomized_pit` and `mixture_quantile` on a single NB;
  - `pool_cutoffs` on toys with known donor weighted quantiles;
  - `subsample_cutoffs`: open at 19 donors, and at position m from each end at 20 and 26 donors (5 of 2,000 and
    35 of 2,600; computed plainly in floating point, m would come out 6 and 36, which the code's 1e-9 guard prevents);
  - the guard on a throwaway git repo and without git, and the record's text the same from git and from the pack;
  - the record's checksums and the files' check against them;
  - each of the held out stage's refusals, and through `main()`, that they come before anything loads.
- `slurm/conformal_check.sbatch`, on the 80 GB A100 with 8 CPUs for the CDF. The held out stage also runs
  `phase1/goal3_report.py`.
