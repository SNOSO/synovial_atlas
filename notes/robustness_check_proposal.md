# A robustness check for stage B: proposed numbers, for your approval

13 November 2026

**Decided by the user on 3 December 2026** (the project lead left the decisions to the user): approved as proposed,
with three additions; see "Decision" at the end.

**What the check is for.** On Xenium a cell's RNA is much sparser than in CITE-seq, and some of it comes from
neighboring cells. Our goals ask that the model's accuracy fall gradually as RNA gets sparser and not collapse when
a cell's RNA is mixed with a neighbor's. Stage B, which trains the model with a simulator of Xenium's RNA, needs
numbers for this before it runs. The check takes the held out donors' RNA, degrades it the way Xenium does (fewer
counts per cell, some RNA from a neighbor, false detections), gives totalVI the same RNA, and compares the two
methods within bins of cells, by depth and by mixing.

**The proposed numbers.** I wrote these on 22 October; the user approved them on 3 December (Decision, at the end).

- Bins by depth: under 100, 100 to 249, 250 to 499, and 500 or more RNA counts per cell. Bins by mixing: no RNA
  from a neighbor, up to 10%, 10% to 25%, and over 25%.
- A bin counts when it holds at least 2,000 cells from at least 10 donors; smaller bins are reported only.
- In each bin, the same comparison as our main accuracy test: for each cell type, how well each method ranks cells
  (its median Spearman over the proteins that type expresses), the model minus totalVI, then the median over cell
  types, with a 90% interval from resampling donors.
- The guard: in every bin that counts, that difference must be at or above −0.04. The guard applies to the
  difference itself; the interval is reported for information. Asking every bin's interval to clear −0.03, as the
  main test asks once overall, would be far stricter: over many bins, a model as good as totalVI could fail a small
  bin by chance. The −0.04 matches the floor the main test already sets for each cell type.
- Mixing: in the most mixed bin, the model's accuracy must be at least half of its accuracy without mixing.
- Described, not a rule: how far accuracy drops from one depth bin to the next, for both methods side by side.

**Timing.** You would be approving these after seeing how the stage A model, trained on CITE-seq alone, does on
sparse RNA (below), so I will record them as set after those results.

**Where stage A stands.** Figure 1 shows the held out RNA thinned to the depth of each of our two PsA slides
(median 462 and 289 counts per cell). The thinning lowers counts gene by gene, at the rate each gene is detected on
the slide compared with CITE-seq, not only overall. Mixing and false detections are not built yet, so the mixing
bins can't be filled in.

- Every depth bin under 500 counts falls below −0.04 on both slides: −0.064 to −0.092 against totalVI stopped on
  the same validation donors as our model, and −0.056 to −0.106 against the original totalVI from our first
  benchmark.
- At 500 counts or more it clears the guard: −0.039 and −0.015 (−0.003 and −0.009 against the original totalVI).
- Most cells are in the bins under 500: 55% at the first slide's depth and 79% at the second's.

These bin results were computed on my laptop from the cluster's saved predictions, and they reproduce the cluster's
overall results exactly. I will rerun them on the cluster before they go into anything formal.

Figure 2 gives the context. At full depth the model ranks cells better than totalVI (median 0.513 against 0.498).
At the slides' depths it falls to 0.407 and 0.305, while totalVI falls less, to 0.445 and 0.416.

**What stays as written.** Stage B's main pass line, set on 16 October before the model had produced any numbers:
on RNA thinned to each slide's depth, the stage B model must beat totalVI, with the 90% interval above zero, on
both slides. The written line reports both versions of totalVI but doesn't say which one decides; I would read it
against both, as our stage A accuracy test was. Stage A is at −0.041 and −0.097 against totalVI stopped on the same
validation donors, and −0.032 and −0.099 against the original totalVI, so stage B has to close that gap. The
robustness check only adds guards for each bin beside it.

**The −0.04 and chance.** Checked on my laptop the way our main test's margin was set, a model exactly as good as
totalVI would fall below −0.04 in at least one bin about one time in eight across both slides (12%, 13% with four
imitated mixing bins added, which I'll redo once the real mixing is built), less often than the one time in five
that standard allows, so −0.04 is not too strict.

**What I need from you.**

- Approve these numbers or tell me what to change: the bins and the rule of 2,000 cells from 10 donors, the −0.04
  guard on each bin's difference, and the rule of half the accuracy for mixing.
- Confirm that stage B's main pass line must be met against both versions of totalVI, the stricter reading, settled
  before stage B runs.

Our goals also ask for agreement with COMET by depth and by mixing; this proposal has no numbers for that part yet.

![Figure 1: by depth bin, the model minus totalVI on thinned RNA, against the proposed guard](../figures/talk/results3b_depth_test.png)

![Figure 2: each method's accuracy at full depth and thinned to each slide's depth](../figures/talk/results2_thinned.png)

## Decision, 3 December 2026

The project lead left the decisions to the user, who approved the proposal on 3 December with three additions. Their
details were settled on 4 December, the last ones before the cluster's numbers for the guard.

- The numbers above are approved as proposed.
- The most mixed bin is the most mixed bin that counts.
- The chance check is redone once round 2 sets the real mixing, on the same thinned held out predictions, with each
  cell put in a mixing bin by a share drawn the way round 2's simulator draws it. It never uses the degraded RNA the
  check will score, so it misses any extra noise that mixing adds to the predictions. If a model as good as totalVI
  would then fall below −0.04 somewhere more than one time in five, every bin's guard becomes the limit such a model
  clears everywhere four times in five, rounded away from zero to the next 0.005.
- The guard applies against both versions of totalVI. Before the guard is recorded, the chance check runs on the
  cluster, counting a model as good as totalVI as failing when it falls below −0.04 in any bin against either
  version. One reading decides, chosen before the cluster's numbers: both slides' sixteen bins, with the mixing bins
  imitated at the sizes of the depth bins. If such a model fails there more than one time in five, every bin's guard
  becomes the limit it clears everywhere four times in five, rounded the same way; otherwise the guard stays at
  −0.04. On the laptop, as debugging, this reading gave 19%, just under one time in five. The cluster's run on
  4 December gave exactly the same numbers, so the guard stays at −0.04. The readings with mixing bins rest on
  imitated bins and are redone with the real mixing, as above.
- Stage B's main pass line must be met against both versions of totalVI.
- Agreement with COMET by depth and by the mixed flag is described only, with no rule (decided on 4 December; main
  README, goal 5).
