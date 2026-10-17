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
  time (-0.0292 needed). The agreed rule gives the margin **-0.03**. The job's tables were written to
  the Alpine checkout's `results/phase1_cvae/` (before outputs moved to `margin/`).
