# Imputation model, stage A: results

Everything stage A of the imputation model produces, from the runs on Alpine. Runs on a Mac are for
debugging and are not kept here. Tracked in git, as `results/phase1/` is; the method, the pass criteria
and the commands are in the main README, section "Imputation model, stage A".

| Path | What | Made by |
|---|---|---|
| `logs/` | Alpine job logs: `synatlas_p1_cvae_prep_<job>` (preprocessing, with the work folder's fingerprints), `synatlas_p1_margin_<job>` (the margin), `synatlas_p1_cvae_<array>_<fold>` (training, one per fold) | the stage A job files write here when submitted from the repo folder |
| `margin/` | `margin_noise.csv`, `margin_noise_by_type.csv`, `margin_noise.json`: the pass test's noise on phase 1's own predictions and the margin the agreed rule picks | `phase1/margin_noise.py` |
| `grid/` | the choice of d and width (`selection.csv`), with each grid run's calibration and Spearman | `phase1/evaluate_cvae.py --out results/phase1_cvae/grid` |
| `final/` | the chosen setting: coverage, PIT, CRPS, the prior gap, seeds, the stress test and L_own | `phase1/evaluate_cvae.py --out results/phase1_cvae/final` |
| `compare_<run>/` | within cell type Spearman next to totalVI and the baselines, with `noninferiority.csv` (the pass test) | `phase1/evaluate.py --add-run <run>` |
| `compare_inner_<run>/` | the same against totalVI stopped on the same inner validation donors | `phase1/evaluate.py --run inner --add-run <run> --out ...` |
| `compare_thin_<slide>/` | the stress test against totalVI's runs thinned to the same slide | `phase1/evaluate.py --run thin_<slide> --add-run <run>_thin_<slide> --out ...` |

On Alpine the scripts write into this folder of the code checkout
(`/projects/$USER/synovial_atlas/results/phase1_cvae/`); copy it from there into this one to keep it.

## Record

- `logs/synatlas_p1_cvae_prep_34356725.out` (2026-10-16): preprocessing on Alpine. The work folder's
  fingerprints match the copy rebuilt from the same reference and panels (cells `ad8da500d0e36fa0`,
  genes `9c40c48362f1353a`, proteins `41c24d9b96db9fa3`, splits `f2a54db2a083c320`), and every number
  matches the rebuilt copy's run: 226,356 cells fitted by the mixture, 87,408 with one mode and 247 with
  the lower component under 10%; the depth factor's median by cell type 0.88 to 0.97 outside myeloid
  cells and 1.26 in them; 7 inner validation donors per fold; 9 OA donors dealt into the folds
  2, 2, 2, 2 and 1. The log's code line is blank (the job could not read the checkout's git commit).
- `logs/synatlas_p1_margin_34356513.out` (2026-10-16): the pass test's noise on phase 1's own
  predictions (270,422 held out cells, 70 donors, 1,000 draws), before any run of the model. totalVI
  against knn_mean: SD 0.0079, 90% half width 0.0127, a tied pair passes at -0.02 81% of the time
  (-0.0197 needed for 80%); against state_mean_pred: SD 0.0123, half width 0.0196, passes 51% of the
  time (-0.0292 needed). The agreed rule gives the margin **-0.03**. Its tables are in `margin/`.
- `logs/default_repeats_20261016/` (2026-10-16 and 17): the first grid submission. Alpine does not pass
  the submitting shell's variables to a job unless asked (`--export=ALL`, now in the job files), so
  every array lost its CVAE_ARGS and trained the default setting (d 16, width 256, seed 0) into the same
  folder, `donor_k5_cvae`, each overwriting the last (4 arrays seen, folds 0 to 4, the fourth only to
  fold 2). Not a grid result: the folder on Alpine mixes runs and should not be scored. Read as repeats
  of one setting, they show that GPU arithmetic alone moves the stopping epoch widely (fold 0 stopped
  at 53 to 104) while the scores barely move: the best inner validation importance weighted log
  likelihood differs by 0.13 to 0.60 per cell between repeats, and held out 90% count coverage stays
  between 0.907 and 0.935. About 15 to 19 minutes per fold on an A100. The commit line reads "not a
  git repository": the Alpine folder is not a git clone.
- 2026-10-19, second submission (job 34671397 and its arrays): `--export=ALL` in the job file did not
  help (an `SBATCH_EXPORT` setting in the login environment overrides lines in the file), so the arrays
  again trained the default setting into `donor_k5_cvae` (fold 0: 66 epochs, held out 90% coverage
  0.921). Settings now go after the job file's name, which sbatch always passes to the job. Not a grid
  result either.
- 2026-10-19 to 21, the grid (arrays 34671858 to 34671863: d 10, 16 and 20, each at width 256 then 512;
  each log prints the arguments it received), copied on 2026-10-21: d 10 and d 16 at both widths
  complete (5 folds each), d 20 at width 256 through fold 0 (fold 1 was still training, so its log is
  left out until it finishes), d 20 at width 512 not started. No errors. Held out 90% count coverage is
  0.913 to 0.940 in all 21 finished folds, the inner validation importance weighted estimate sits 2.5 to
  4.1 per cell above the ELBO at the kept epoch, and folds took 7 to 19 minutes. The grid's d 16, width
  256 run lands inside the range of the 2026-10-16 repeats of that setting in every fold (their spread
  is 0.24 to 0.60 per cell per fold), so the code on Alpine reproduces them. Every commit line reads
  unknown (no `CODE_VERSION` on Alpine). `logs/synatlas_p1_cvae_eval_34678835` is the choice of settings
  submitted on 2026-10-20 before the d 20 runs had predictions; `grid/` stays empty until it runs
  again. Still open: whether the highest inner validation score wins, or the smallest setting within
  the repeat spread of the best.
