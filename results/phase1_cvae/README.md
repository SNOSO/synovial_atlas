# Imputation model, stage A: results

Everything stage A of the imputation model produces, stage B's round 1 and round 2's calibration
(`notes/stage_b_simulator.md`) and the per protein work (the rule of 2026-12-02), from the runs on Alpine. Runs on a
Mac are for debugging and are not kept here, apart from tables made on the Mac from Alpine's outputs, which say so
(`depth_bins_<run>/`, `per_protein_<run>/`). Tracked in git, as `results/phase1/` is; the method, the pass criteria
and the commands are in the main README, section "Imputation model, stage A".

Figures meant for readers and talks go in `figures/`, drawn by the rules in `figures/README.md`; analysis outputs
stay in `results/`.

| Path | What | Made by |
|---|---|---|
| `logs/` | Alpine job logs: `synatlas_p1_cvae_prep_<job>` (preprocessing, with the work folder's fingerprints), `synatlas_p1_margin_<job>` (the margin), `synatlas_p1_cvae_<array>_<fold>` (training, one per fold), `synatlas_p1_cvae5_<job>` with `_fold<k>.out` and `.err` (the five folds of one setting on one GPU, since 2026-10-26), `synatlas_p1_inner_<job>` (inner checks), `synatlas_p1_cvae_folds_<job>` (per fold inputs), `synatlas_p1_cvae_eval_<job>` (summaries), `synatlas_p1_conformal_<job>` (conformal calibration), `synatlas_p1_totalvi_<array>_<fold>` (totalVI, one per fold, with no `_gpu.csv`: `inner_e1000`, its rerun on the inner split, and the stress test's runs on thinned RNA, `thin_<slide>` and `inner_e1000_thin_<slide>`), `synatlas_p1_profile_<job>` (the slides' thinning profiles, `xenium_profile.sbatch`), `synatlas_p1_evaluate_<job>` (the scores against totalVI, `evaluate.sbatch`), `synatlas_p1_profile_b_<job>` (stage B's profiles and the jitter check, `stage_b_profile.sbatch`), `synatlas_p1_inner_cmp_<job>` (stage B round 1's scoring on the inner validation donors, `compare_inner_models.sbatch`), `synatlas_p1_reliability_<job>` (the per pair reliability of the measured protein, `protein_reliability.sbatch`), `synatlas_p1_reliability_left_out_<job>` (the same for the 12 antibodies left out of the model, `protein_reliability_left_out.sbatch`), `synatlas_p1_guard_noise_<job>` (the guard against chance, `guard_noise.py` then `guard_noise_either.py`, `guard_noise.sbatch`), `synatlas_p1_mixing_calibration_<job>` (stage B round 2's calibration, `mixing_calibration.sbatch`); GPU jobs since 2026-10-26 also write `<log name>_gpu.csv`, the GPU's use and memory every 5 s, and print the mean use and the most memory used at the end of their log | the stage A and stage B job files, the reliability jobs and the guard noise job write here when submitted from the repo folder, and `inner_e1000`'s `train_fold.sbatch` line in the main README sends its logs here; the profile job, the stress test's totalVI runs and `evaluate.sbatch` write theirs to the repo folder, and they are moved here (since 2026-11-13) |
| `margin/` | `margin_noise.csv`, `margin_noise_by_type.csv`, `margin_noise.json`: the pass test's noise on phase 1's own predictions and the margin the agreed rule picks | `phase1/margin_noise.py` |
| `grid/` | the choice of d and width (`selection.csv`: the smallest d, then width, within 0.15 of the best 5 fold mean inner validation score), with each grid run's calibration and Spearman | `phase1/evaluate_cvae.py --out results/phase1_cvae/grid` |
| `grid_ext/` | the choice redone over all 8 settings after d 24 and d 32 were added at width 256 (same rule and tolerance; `grid/` stays as the first grid's record) | `phase1/evaluate_cvae.py --out results/phase1_cvae/grid_ext` |
| `grid_fixbg/`, `grid_fixbg_ext/` | the choice of d and width redone with the fixed background (option (a), 2026-10-22; same rule and tolerance), the six settings and then all eight | `phase1/evaluate_cvae.py --out results/phase1_cvae/grid_fixbg` |
| `grid_comb/` | the choice of d under the combined term (d 20, 24 and 32 at width 256 and λ = 0.1, 2026-10-30; same rule and tolerance) | `phase1/evaluate_cvae.py --out results/phase1_cvae/grid_comb` |
| `grid_combc/` | the same choice under the centered term (`--center-gamma`, 2026-10-31; same settings, rule and tolerance) | `phase1/evaluate_cvae.py --out results/phase1_cvae/grid_combc` |
| `seeds_fixbg/` | d 16 and d 20 at width 256 with seeds 0 and 1 (no choice): how far a run's inner score moves with its starting weights | `phase1/evaluate_cvae.py --out results/phase1_cvae/seeds_fixbg` |
| `seeds_combc/` | d 24 centered with seeds 0, 1 and 2 (no choice): what the seeds report under the stage A decision of 2026-11-05, the spread of each cell type's median Spearman across the seeds beside its spread across held out donors (`spread.csv`); each run's own calibration and scores are information only | `phase1/evaluate_cvae.py --out results/phase1_cvae/seeds_combc --reference <run> --seed-runs <run>_s1 <run>_s2 --runs <run>` |
| `lambda_fixbg/` | the λ choice for the fixed background's chosen setting (`lambda_choice.csv`) | `phase1/evaluate_cvae.py --out results/phase1_cvae/lambda_fixbg` |
| `depth_test/` | the direct test of the depth factor: per held out antibody and pool, the Spearman between four depth factors built without it and its count in its floor cells (`heldout_scores.csv`, `summary.json`); the 60% floor rule across folds and the sources of the depth factor's variation across folds | `phase1/depth_heldout_test.py`, `phase1/floor_rule_checks.py` |
| `depth_reliability/` | step 0, data only: how reliable each cell's depth factor is, from split halves of its antibodies, per fold and pool (`reliability_by_pool.csv`), per fold and cell type within donors (`reliability_by_type.csv`, which βᵢ is read against), per split (`reliability_by_split.csv`) and per fold (`summary.json`) | `phase1/depth_reliability.py` (`slurm/depth_reliability.sbatch`) |
| `final/` | the chosen setting: coverage, PIT, CRPS, the three log likelihood estimates, seeds, the stress test and L_own (`lambda_choice.csv`) | `phase1/evaluate_cvae.py --out results/phase1_cvae/final` |
| `inner_<run>/` | the run's inner validation donors, predicted from each fold's `model.pt`: calibration per protein and cell type (`calibration_inner.csv`, `pit_inner.csv`), the clustering of extreme PITs within cells (`pit_clustering.csv`) and the share of negative own gene slopes (`inner_summary.json`); calibration fixes and λ are chosen here. From 2026-10-30 also the x check on their floor cells (`x_check_inner.csv`), the donor checks, measured and on the model's own counts (`donors_inner.csv`), the ℓ trend split within and between donors (`ell_trend_inner.csv`), the combined term's pass line items 1 to 4 (`inner_summary.json`) and, as a job of its own, how often those items hold on fresh draw sets (`draw_sets_inner.csv`) | `phase1/inner_checks.py --run <run>`; `--draw-sets 5` |
| `beta_<run>/` | a combined term run's depth exponents βᵢ read against step 0's within donor reliability (`beta_reading.csv`) | `phase1/beta_reading.py --run <run> --reliability ...` |
| `x_check_inner_<run>/` | the x check on the run's inner donors' floor cells (`x_check_inner.csv`), computed apart from its inner checks job from the inner predictions that job wrote, with `log.txt` saying where it was computed | `phase1/inner_checks.py --run <run> --x-check-only --out ...` |
| `goal3_<run>/` | goal 3 on the held out donors as written: 90% count coverage per pair and overall, split by expressed and unexpressed pairs, PIT flatness within each type, and coverage by randomized PIT beside it as information (`calibration_heldout.csv`, `pit_flatness_by_type.csv`, `summary.json`) | `phase1/goal3_report.py --run <run>` |
| `conformal_<run>/` | conformal calibration of new donors' ranges (`notes/conformal_calibration.md`), the contest on the RA inner donors: each entry's coverage per pair on the donors left out (`contest.csv`), each left out donor's coverage over its expressed pairs (`donors.csv`), each entry's cutoffs per pair from all the calibrating donors (`calibration.csv`), and the settings, the check against the stored outputs and the items (`summary.json`); after the main README's record, the held out check (`heldout.csv`, `heldout_summary.json`) | `phase1/conformal_check.py --run <run> --stage contest`; `--stage heldout --recorded <commit>` |
| `pool_background_<run>/` | the background per pool and antibody in the data's floor cells (types with median CLR 0), and the run's starting, learned and expected backgrounds against its held out donors, split into background and protein value (`pool_background.csv`); the optimizer steps per fold and each background's move (`steps_by_fold.csv`, `background_by_fold.csv`); an untrained model's x / c_i with the run's settings (`decoder_start.csv`); held out coverage per pool, cell type and antibody (`coverage_by_pool.csv`); `fig_pool_background.png` for the PI | `phase1/pool_background.py --run <run>` |
| `compare_<run>/` | within cell type Spearman next to totalVI and the baselines, with `noninferiority.csv` (the pass test) | `phase1/evaluate.py --add-run <run>` |
| `compare_inner_<run>/` | the same against totalVI stopped on the same inner validation donors | `phase1/evaluate.py --run inner_e1000 --add-run <run> --out ...` (1,000 epoch caps; `inner_e500`, with 500, until 2026-11-06) |
| `compare_thin_<slide>/` | the stress test against totalVI's runs thinned to the same slide | `phase1/evaluate.py --run thin_<slide> --add-run <run>_thin_<slide> --out ...` |
| `compare_inner_thin_<slide>/` | the same against `inner_e1000`'s runs thinned to the same slide (added on 2026-10-29; `inner_e500`'s until 2026-11-06) | `phase1/evaluate.py --run inner_e1000_thin_<slide> --add-run <run>_thin_<slide> --out ...` |
| `depth_bins_<run>/` | **computed on the Mac from Alpine's thinned predictions** (Mac debugging, 2026-11-13): the stress test's difference by depth bin, each cell's panel transcripts after thinning in the bins of the main README's goal 5 proposal, per slide against both totalVI baselines (`depth_bins.csv`), each cell type's difference per bin (`depth_bins_by_type.csv`) and each fold's redone thinning report against the stored one (`thinning_check.csv`), with `log.txt` | `phase1/stress_depth_bins.py --run <run> --slides <slide> --out ...`, on a Mac with the thinned runs' predictions and the profiles in its work folder |
| `inner_compare_<run>/` | stage B's round 1 against stage A's model on the inner validation donors (`notes/stage_b_simulator.md`), at full depth and thinned to each slide with stage A's profiles: the three comparisons (`comparisons.csv`), each cell type's difference (`by_type.csv`), each fold and slide's thinning report (`thinning.csv`), the checks made before any score (`checks.json`), `summary.json` and `log.txt`; no held out donor and no totalVI | `phase1/compare_inner_models.py --run <run>` (`slurm/compare_inner_models.sbatch`) |
| `stage_b_round1/` | stage B's round 1, from Alpine's work folder: each fold's `gap.json` (`fold<k>_gap.json`: the kept epoch, τ, the simulator's settings and seeds, the stopping draw's and first training draw's reports, the draw times and waits, the batch checks) and the profile job's summaries of stage B's profiles (`profile_stageb_<slide>.json`) and of the jitter rule (`profile_stageb_sigma.json`) | `phase1/train_cvae.py --simulate ... --skip-held-out` (`slurm/train_cvae_folds.sbatch`); `phase1/xenium_profile.py --stage-b`, `--sigma-check` (`slurm/stage_b_profile.sbatch`) |
| `protein_reliability/` | the per pair reliability of the measured protein, by the rule of 2026-12-02 (job 36734622): each cell type and protein pair's split half reliability, plain and floored, with both seeds, its ceiling, stable and group, and each stand in's distance from the truth (`reliability.csv`); own gene RNA from AMP's full transcriptome for the five proteins whose genes the Xenium panel lacks (`own_gene_full.csv`); the checks made before anything was written (`checks.json`), `summary.json` and `log.txt` | `phase1/protein_reliability.py` (`slurm/protein_reliability.sbatch`) |
| `protein_reliability_left_out/` | the same per pair reliability for the 12 antibodies left out of the model, information for a possible next model version (the plan of 2026-12-03; job 36821258): one row per cell type and left out antibody, with `protein_reliability/reliability.csv`'s columns apart from `own_gene_off_panel` and the antibody's full name (`reliability.csv`); the checks made before anything was written, among them that the 46's rows from the same pass equal `protein_reliability/reliability.csv` (`checks.json`); `summary.json` and `log.txt`. Its figures, the 12 by cell type and the 12 beside the 46, are in `figures/protein_reliability_left_out/` | `phase1/protein_reliability_left_out.py` (`slurm/protein_reliability_left_out.sbatch`); the figures `phase1/left_out_figures.py` |
| `per_protein_<run>/` | **made on the Mac from Alpine's committed outputs**, with no new runs (2026-12-03): every cell type and protein pair at full depth and thinned to each slide, with the model's, phase 1's totalVI's, `inner_e1000`'s and own gene RNA's within cell type Spearman and 95% donor intervals, the flags, reliability, ceiling and group, and the model's Spearman as a share of the ceiling (`pairs.csv`); one row per protein, the medians over its meaningful and stable types beside its Spearman across all cells, which pools the cell types (`proteins.csv`); `log.txt`. Its figures, the model's Spearman for each meaningful and stable pair as a dot chart, and the model minus `inner_e1000` and the model's Spearman as a share of the ceiling, both by cell type as bars, are in `figures/per_protein_<run>/` (redrawn on 2026-12-04) | `phase1/per_protein_tables.py` |
| `guard_noise_<run>/` | the guard against chance from Alpine, for goal 5's addition c (job 36827934, 2026-12-04): 1,000 resamplings of the 70 held out donors on the stress test's thinned predictions, every bin's chance values (each slide's four depth bins and its four imitated mixing bins, equal and bracket) against each version of totalVI (`bins.csv`, `draws.npz`), each family's share of resamplings below −0.04 and its 80% limit per version (`families.csv`), `summary.json` and `log.txt`; identical byte for byte to the Mac debugging run in `work/phase1/debug_guard_noise_<run>/` | `phase1/guard_noise.py` (`slurm/guard_noise.sbatch`) |
| `guard_noise_either_<run>/` | from the same resamplings, each family read against either version of totalVI, with the family that decides the guard marked (goal 5's addition c: both slides, sixteen, bracket mixing) and the guard it gives (`families_either.csv`, `summary.json`, `log.txt`) | `phase1/guard_noise_either.py` (`slurm/guard_noise.sbatch`) |
| `mixing_calibration/` | stage B round 2's step 1 from Alpine (job 36850852, 2026-12-04), per slide: the calibration of the mixed share (`calibration.csv`: per tolerance, type and contact stratum, s_slide, s_amp, s_partner, the guard, F and the F used, and the cap; `f_distribution.csv`), the partner mix from each type's excess (`partner_mix.csv`), round 2's efficiencies (`efficiency.csv`) and the other lineage genes (`other_lineage_genes.csv`), the neighbor frequencies as information (`neighbors.csv`), the checks (`checks.json`), `summary.json` (σ under round 2's rule among it) and `log.txt`; each cell's counts, contact and f in `cells.parquet`, kept on disk and not tracked (29 MB and 13 MB) | `phase1/mixing_calibration.py` (`slurm/mixing_calibration.sbatch`) |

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
  0.913 to 0.940 in all 21 finished folds, and folds took 7 to 19 minutes. The grid's d 16, width 256
  run lands inside the range of the 2026-10-16 repeats of that setting in folds 0 to 2 (4 repeats each)
  and just outside it in folds 3 and 4 (3 repeats each): -134.24 against -134.12 to -133.97, and
  -132.64 against -132.88 to -132.75. The repeats' own spread is 0.13 to 0.60 per cell per fold, so
  the code on Alpine reproduces them within noise. Every commit line reads unknown (no `CODE_VERSION`
  on Alpine). `logs/synatlas_p1_cvae_eval_34678835` is the choice of settings submitted on 2026-10-20
  before the d 20 runs had predictions; `grid/` stays empty until it runs again. (Corrected on
  2026-10-21: the first version of this entry said the grid run fell inside the repeats' range in every
  fold, with a spread of 0.24 to 0.60 that wrongly included the grid run, and listed the ELBO's distance
  below the importance weighted estimate, which measures the ELBO's slack, not whether the prior lags.)
- 2026-10-21, the rules for choosing d and width and for choosing λ, recorded in the main README after
  the logs had shown the d 10 and d 16 runs and d 20 at width 256's fold 0 (-135.74) and part of its
  fold 1. Settings: per setting, the 5 fold mean of the inner validation donors' importance weighted log
  likelihood at each fold's kept epoch; among those within 0.15 of the best, the smallest d, then the
  smallest width; held out numbers play no part. 0.15 is about 2 SD of the difference between two runs
  of one setting: four runs of d 16 at width 256 give 5 fold means of -136.44 to -136.55, SD 0.05. λ:
  the smallest λ whose inner validation share of negative own gene slopes is under 5%, with its 5 fold
  mean inner score within 0.15 of λ = 0's; if none qualifies, L_own stays off. Both are in
  `evaluate_cvae.py` (`selection.csv`, `lambda_choice.csv`). The 0.15 tolerance and keeping L_own off
  when no λ qualifies are the project lead's choices (confirmed the same day); λ = 0 is itself a
  candidate, so if its own share is under 5%, L_own stays off. The grid's runs predate the share in
  `gap.json`, so `inner_checks.py` computes it from each fold's `model.pt` before the choice.
- 2026-10-21, goal 3 on held out donors for d 16 at width 256 (the best complete setting so far; the
  final report uses the chosen setting), from its five folds' predictions as written on Alpine. Reported
  as written, it fails "most pairs": 133 of 276 (cell type, protein) pairs have 90% count coverage
  inside 85% to 95% (overall coverage 0.917 to 0.927 per fold). 111 pairs are above 95%, 107 of them
  proteins not expressed in the type, and all 111 are inside by the randomized PIT (the share of PIT
  in 0.05 to 0.95): an effect of inclusive intervals on discrete counts near background. 32 pairs are
  below 85% (37 by the PIT); in the 30 expressed ones both PIT tails exceed 5% (U shaped), within 0.03
  of each other in 25, so their intervals are too narrow rather than shifted. CD44 runs high in
  endothelial cells (coverage 0.61, 36% of PITs under 0.05 against 3% over 0.95) and in NK cells
  (0.83). By the PIT, 239 of 276 pairs pass. Any change to the criterion will be recorded as made after
  seeing these numbers, with the numbers under both versions; fixes are chosen on the inner validation
  donors (`inner_checks.py`), never on these.
- 2026-10-21, the grid complete: all 30 folds, and `grid/` from the choice of settings (job 34693645,
  commit ddf5edc). The d 20 runs took 7 to 22 minutes per fold, with held out 90% count coverage 0.909
  to 0.935. By the rule the choice is d 20 at width 256 (`cvae_d20_w256`): 5 fold mean -136.145, ahead
  of d 16 at width 256 by 0.401 (in every fold, by 0.21 to 0.85) and of d 20 at width 512 by 0.575 (in
  every fold, by 0.22 to 1.04); no other setting is within 0.15. The training logs give the same means.
  d 20 is the grid's largest d, and the gain shrank from 1.46 (d 10 to 16) to 0.40 (d 16 to 20). Its
  runs predate the inner validation share of negative own gene slopes, so `inner_checks.py` runs on it
  before the λ choice. The logs of d 20 at width 512's folds 2 to 4 carry commit ddf5edc (its training
  is unchanged); every other grid log reads unknown. `grid/fig_pit_cvae_d10_w256.png` is the first
  run's PIT, since the job named no `--reference`.
- 2026-10-21, recorded before any new run: the grid is extended in d. Its best setting, d 20 at width
  256, sat at its upper edge, with the gain per added dimension shrinking but still sizable (0.24 from
  d 10 to 16, 0.10 from d 16 to 20), so d 24 and d 32 are added at width 256; width 512 lost at every d
  and is not extended. Same rule and tolerance; the choice is redone over all 8 settings into
  `grid_ext/`, and `grid/` stays as the first grid's record. If neither beats d 20 by more than 0.15,
  d 20 stands. Held out numbers play no part. The seed, λ and thinning runs wait for the extended
  choice.
- 2026-10-21, recorded before any comparison of the VAE with totalVI: the totalVI rerun on the inner
  split allows 500 epochs (`--max-epochs 500 --query-epochs 500`), a second change beside the split, so
  that early stopping on the inner validation donors ends training. Phase 1's folds all stopped at the
  100 epoch cap; on fold 2's 14 donors the 300 epoch rerun, also run to its cap, beat the 100 epoch run
  by +0.014 to +0.031 in donor level versions of the pooled statistic. `evaluate.py` writes
  `baseline_epochs.csv` (epochs from each fold's `history.csv` against the run's caps) and warns about
  any fold that reached its cap. The grid's within cell type Spearman sits beside phase 1's totalVI
  tables, which come from 100 epoch runs. The rerun is named `inner_e500`: on Alpine, `inner` already
  held an earlier rerun on the inner split with the 100 epoch cap (its first submission refused to
  overwrite it, 2026-10-21), which stays as it was and is not the comparison's baseline.
- 2026-10-22, the pool background checked (`pool_background_cvae_d16_w256/`; Alpine's run of d 16 at width
  256, read on the Mac from its `model.pt` and `predictions.h5ad`, nothing trained or predicted there). In
  each antibody's floor cells (types with median CLR 0) the mean count per unit depth differs between
  pools: highest over lowest 2.35× (median over antibodies; 1.49× to 5.31×), pool 6 1.47× the average,
  pools 2 and 4 0.81×; ℓ_c's median is 0.96 to 1.07 in every pool. Within type deviations agree
  (Spearman 0.97), as do those with the top 5% of cells left out (0.76). Pools explain 57% of the
  variance between samples (trimmed means; median over antibodies, IQR 0.44 to 0.62). Against the held
  out donors the run's expected background is within 1.5× of the data's in 85% of 322 (pool, antibody)
  pairs and follows the pool deviations with Spearman 0.66 (0.68 without CD44); d 10 at width 256 gives
  84% and 0.67. The starting background (`cvae_bg_init.csv`) has two flaws, both kept by training: for
  CD44 in pools 3, 4, 6 and 7 the mixture's lower component is cells that carry CD44 (start 211 to 316
  against 11 to 16 in the floor cells), so the model expects 11 to 26× the counts of endothelial cells
  there and covers 5% of their CD44 counts (93% in pools 1, 2 and 5): the cause of the 0.61 above; and
  30 pairs of low count antibodies started near zero (CD20, CD127, CD21, CD1c, CD278, CD19, CD314);
  15 pairs are under a tenth of the data after training, 11 of them near zero starts (see the next
  entry). In 16 pairs, all in pools 2, 3 and 4, the model expects under half the data's mean; in the
  five checked, one or two samples' heavy tails drive it. Not changed; the proposal is in the next entry.
- 2026-10-22, the pool background check corrected and extended (nothing trained; `steps_by_fold.csv`,
  `background_by_fold.csv` and new columns in `pool_background.csv`). The 15 pairs whose learned
  background is under a tenth of the floor mean are 11 near zero starts and 4 that started away from
  zero and fell: HLA-DR and CD55 in pools 2 and 4 (HLA-DR in pool 2: 6.5 to 1.9, floor mean 30.2). The
  floor mean is only an upper bound on background, and these 4 have heavy tails (median raw count 3 to
  5, means of 7 to 30 per unit depth), so they may reflect the measure, not the model. Why CD44's start
  stuck: Adam moves bg_raw by at most about 1e-3 per step and softplus is linear at these values, so a
  background moves at most 1e-3 × the steps to the kept epoch. Per fold (steps, so the limit; CD44's
  falls in pools 3, 4, 6 and 7): fold 0, 28,396 (28.4; 24.6 to 26.5); fold 1, 28,143 (28.1; 23.8 to
  26.3); fold 2, 46,400 (46.4; 35.0 to 44.4); fold 3, 15,120 (15.1; 11.2 to 13.6); fold 4, 24,255
  (24.3; 20.4 to 22.3). No background in any fold fell further than its limit. CD14 in pool 2 fell
  25.3, 22.8, 32.6, 13.8 and 22.0 (42.9 to 18.6 over the folds, floor mean 12.6): 81% to 91% of the
  limit in four folds, and in fold 2 70% (32.6 of 46.4), ending at 10.3, below its floor mean, so the
  limit did not bind there. CD24, which needed smaller moves, reached or neared its floor (pool 1: 9.3 to 3.0, floor 3.0; pool 2: 21.7 to 3.8, floor
  2.8). The 30 near zero starts were not held by the limit (bg_raw rose by a median of 5.6, at most 52%
  of a fold's limit, and fell in 14 of 150 cases); they fit their floor counts through x (model over
  data 0.62 to 1.52): in their held out floor cells x's median is 0.52 of the floor mean (0.26 to 0.88
  per unit depth against floor means of 0.37 to 3.01) and x carries 76% of the expected value, against
  0.15 and 28% in the other pairs. So for CD127, CD19, CD1c, CD20, CD21, CD278 and CD314 the background
  free output carries some background in cells that lack the protein; panels C and D compare bg + x and
  cannot separate the two. CD44's endothelial coverage is 0.610 to 0.618 in all six grid settings, 0.616
  for the chosen d 20 at width 256, since all share the starting backgrounds. Proposed, not applied
  (revised in the next entry): start each pool's background at its floor cells' mean count per unit depth (at most 30.2) and
  parameterize it on the log scale (bg = exp(log_bg)) so Adam moves it in proportion; if adopted, before
  anything else trains (the λ sweep, and grid_ext if it has not run), with the grid rerun and recorded
  as a change made after seeing results.
- 2026-10-22, the background's level is not identified (nothing trained; `decoder_start.csv`, computed
  on the Mac: an untrained model's forward pass, which depends only on the settings, inputs and seed;
  `slurm/pool_background.sbatch` redoes it on Alpine for the chosen setting). The
  expected count ℓ_c (bg + x) is unchanged if every pool's bg for an antibody drops by a constant and x
  rises by it in every cell (both staying at or above 0); x has no pool input, so pool differences
  mostly fall to bg, but the level is set only by the start. An untrained model with d 16 at width
  256's settings and fold 0's inputs (seeds 0 to 2, 2,048 training cells × 8 prior draws) starts x at
  0.47 to 0.93 × c_i per protein (median 0.69, softplus(0); 5th to 95th percentiles 0.31 to 1.30),
  above every pool's floor mean for 37 of 46 proteins and at 1.4 to 11× the highest for the seven
  antibodies with near zero starts: training pulls x down to the floor counts, and where bg started near
  zero x stops there. `cvae_bg_init.csv` is computed over all cells, held out donors included, and
  starts every fold (the depth factor's negative centers too). The main README gives two options, both
  from each fold's training cells: (a) bg fixed at the floor cells' trimmed mean (top 5% left out); (b)
  bg learned from that start on the log scale, with a check on x in held out floor cells set before the
  rerun; optionally a per sample offset from each sample's floor cells, for the calibration checks only.
  `train_cvae.py` does not seed the initial weights (torch's starting seed differs per process); a rerun
  should seed them from `--seed`.
- 2026-10-22, option (a), the fixed background, set up and not run (recorded after seeing results, before
  any run with it; nothing runs on Alpine until the project lead confirms). From each fold's training
  cells (`phase1/prepare_cvae_folds.py`): the depth factor's centers and median, each antibody's floor
  types and the background per pool and antibody (the floor cells' trimmed mean of count / depth, top 5%
  left out), held fixed by `train_cvae.py --background fixed` (now the default), with c_i from it and the
  starting weights seeded from `--seed`; `--background learned` keeps the earlier design. On the Mac's
  CPU (debugging, fold 0, 3% of cells, 2 epochs): two runs with the same seed gave identical histories and
  weights, the background stayed equal to the fold's file, and c_i matched a recomputation from it.
  Fold 0's background runs from 0.28 to 17.6, none filled or at 1e-3. Its depth factor differs from the
  one over all cells (Spearman 0.95, median change 4%, 95th percentile 22%), not because of the 20,000
  cell sample (without it: 0.99 over all cells, 0.95 for fold 0; the sample's seed alone gives 0.98, so
  the per fold inputs use all training cells) but because some per pool mixtures move
  to another solution when a quarter of the cells is left out (CD24 in pool 4: lower component 99% of
  cells against 16%); centers from the floor cells would not flip, and whether to change them before the
  rerun is the project lead's call. Proposed x check, to approve or change before the rerun: x's median
  in held out floor cells at most 10% of the fixed background in at least 90% of pairs (18% of pairs
  under the learned background of d 16 at width 256). The rerun's commands are in the main README.
- 2026-10-22, before the rerun (nothing submitted): two more changes made after seeing results, and the
  x check recorded. The depth factor's centers are the floor cells' mean log1p count per pool and
  antibody (an antibody is used in a pool with at least 20 floor cells), replacing the mixture's lower
  component, which flipped with the cell sample (CD24 in pool 4: 99% of cells against 16%; CD44 in pool
  7: 4.03 against 1.93). Five folds on the Mac: each against all cells Spearman 0.967 to 0.981 (fold 0:
  0.978, against 0.950 with mixture centers); between folds 0.940 to 0.976; a training cell's factor
  varies across its folds by 6.5% (median) and 28% (95th percentile); against the old factor 0.90 to
  0.92; with total ADT 0.50 to 0.54 (old 0.56); myeloid median 1.20 to 1.25 (old 1.26). Floor types
  flip between folds for 11 antibodies (7 of the model's), every flipping type having 45% to 55% of its
  cells at CLR 0; IgM has none in folds 2 and 4. Fold 0's background 0.28 to 16.5; across folds a
  pair's background varies 1.26 fold (median) to 1.89 fold (95th percentile), most in pool 6 (4
  samples; CD68 4.8 to 18.7). The x check: per pool and antibody, x's median over c_i in held out floor
  cells at most 5%, in at least 90% of pairs; the learned d 16 at width 256 meets it in 71% (median
  1.9%, 90th percentile 9.2%; 72% with fold 0's c_i), with x against the background as a description
  (18% at most 10%, median ratio 0.29). Mac CPU checks repeated on fold 0's new inputs (identical
  histories and weights for the same seed; first epoch loss 390.0374374454838). The debug runs moved to
  `work/_superseded/` (with `move_log.csv`).
- 2026-10-22, recorded before computing it (all cells, no model): the direct test of the depth factor.
  The 58 antibodies in 5 groups (seeded permutation, seed 0; 12, 12, 12, 11, 11); per group, the depth
  factor from the other antibodies by (a) the old mixture centers, (b) floor centers at median CLR 0, (c)
  floor centers at 60% of cells at CLR 0, (d) the total count of the others; each held out antibody
  scored in its 60% rule floor cells, per pool with at least 20 cells, by the Spearman between the depth
  factor and its count. Reported: each method's median over (antibody, pool) pairs, and the share of
  pairs where (b) and (c) beat (a). The floor rule is chosen after it; nothing is submitted until then.
- 2026-10-22, added after (a) to (d) had run, before their results were read: the depth offset check
  (per antibody and pool, the mean log old depth factor over the floor cells; range across antibodies
  0.25 to 0.54 within pools, over 0.1 in all 7) and so, by the rule set with it, method (e): floor
  centers net of depth (mean of log1p(count) − log depth over the floor cells), started from (a) and
  iterated with the per cell step until the 99th percentile of the change in log depth falls under 0.01
  or stops falling (at most 10 rounds), scored in the same cells as (a) to (d).
- 2026-10-22, recorded before (e)'s results: the floor rule stays median CLR 0, per fold (the test, 399
  pairs from 57 antibodies: median Spearman (a) 0.440, (b) 0.466, (c) 0.465, (d) 0.293; (b) beats (a)
  in 89% of pairs, (c) beats (a) in 86%, (b) beats (c) in 70%), with CD68 in pool 6 the exception to
  watch (4.8 to 18.7 across folds, 3.5 to 8.1 with fixed floor types; fold 2 keeps one of its four
  samples). (e) replaces (b) only if its median Spearman is higher and it beats (b) in at least 60% of
  the 399 pairs; otherwise (b) and the current per fold inputs stand.
- 2026-10-22, (e)'s results and the choice: median Spearman 0.463 against (b)'s 0.466, beating (a) in
  90% of pairs, (b) in 47% and (c) in 58%; 4 rounds in every group, the 99th percentile of the change in
  log depth stopping at 0.023 to 0.032 (median change 0.001 to 0.003, a few cells still swinging, up to
  0.87). By the rule, (b) stands, and the per fold inputs stand as built. The test's results and the
  floor rule checks are in `depth_test/`. Nothing submitted.
- 2026-10-22, submitted from commit 5cf3588 after the project lead's confirmation: per fold inputs
  34790179; grid arrays 34790184 to 34790189 (d 10, 16, 20 at widths 256 and 512, in that order);
  seed 1 for d 16 and d 20 at width 256, 34790190 and 34790191; the choice 34790192 (`grid_fixbg/`) and
  the seeds' comparison 34790194 (`seeds_fixbg/`). Canceled, superseded by this rerun: the learned
  background's grid extension, d 24 (34740796, folds 2 to 4), d 32 (34740797) and its choice (34740798).
  totalVI's `inner_e500` (34743672) continues.
- 2026-10-22, stage B notes, nothing run: stage B's thinned RNA test stays as written and is the depth
  test; it thins with `synatlas/thin.py` (depth ranked across all cells, one slide's profile, no neighbor
  mixing, no false detections), unlike the planned training simulator, whose mixing and false detections
  are planned, not built. Goal 5's pass line has no numbers yet; a proposal (depth and mixing bins, each
  with stage A's margin against totalVI on the same degraded RNA) awaits the project lead.
- 2026-10-22, goal 5's proposal revised before approval, nothing run: each tested bin is guarded by
  the point difference (model minus totalVI, stage A's statistic) at or above −0.04, as stage A guards
  each cell type, with each bin's 90% donor interval reported (an interval clearing −0.03 in every bin
  would be far stricter than the pooled test, and a tied model could fail a small bin by chance). The
  fall between neighboring depth bins is described beside totalVI's, not a rule. The mixing collapse rule
  (the highest mixing bin at least half the unmixed value) and the bin rules (2,000 cells, 10 donors)
  stay.
- 2026-10-25, the fixed background grid (commit 5cf3588; per fold inputs 34790179, which reproduced the
  Mac's numbers exactly; arrays 34790184 to 34790191; the choice 34790192 into `grid_fixbg/`, the seeds
  34790194 into `seeds_fixbg/`). By the rule, d 20 at width 256 again: 5 fold mean −135.968; d 20 at
  width 512 is 0.073 behind (within the tolerance but wider), d 16 at width 256 0.205 behind, d 10 1.35
  to 1.52 behind; kept epochs 26 to 47, none near the cap. A second seed moves the 5 fold mean by 0.006
  (d 20) and 0.004 (d 16), far inside the 0.15 tolerance. Every setting's inner score is higher than
  with the learned background, by 0.18 (d 20 at width 256) to 1.04 (d 10 at width 512), on the same
  inner validation donors. Held out calibration for d 20 at width 256: overall coverage 0.927 to 0.932
  per fold; 127 of 276 pairs inside 85% to 95% (134 before), 130 above (126 of them proteins not
  expressed in the type, the discrete count effect), 19 below (18 expressed, against 34 of 83 before;
  19 pairs moved into range and 2 fell out); CD44 in endothelial cells 0.88 (0.62 before). The under
  coverage left is in highly expressed lineage markers: CD144 in endothelial cells (0.73), the CD45
  antibodies across immune types (0.80 to 0.83), myeloid markers (CD11b, CD14, CD163, CD206, CD11c,
  0.82 to 0.84) and endothelial ones (CD141, CD146, CD31, 0.82 to 0.85). λ = 0's inner share of
  negative own gene slopes is 8.5%, over 5%, so the λ sweep runs. Also copied: the learned design's
  inner checks for d 20 at width 256 (`inner_cvae_d20_w256/`, job 34740422: inner share 12.1%; 127 of
  276 pairs inside by interval, 236 by PIT), superseded. Next, per the README: d 24 and d 32 at width
  256 with the choice over all 8 (`grid_fixbg_ext/`), then the λ sweep.
- 2026-10-25, the pool background and x checks on the chosen fixed run (`pool_background_cvae_fixbg_d20_w256/`;
  Alpine's `model.pt` and `predictions.h5ad`, read on the Mac, nothing trained). The x check passes: in held
  out floor cells, x's median over c_i is at most 5% in 97.8% of the 322 pairs (98.1% with fold 0's c_i;
  the learned d 16 at width 256 reached 71%), median 0.5%, 90th percentile 2.4%, highest for CD56 (5%) and
  CD195, CD21 and CD24 (3%). As a description, x's median is at most 10% of the background in 78.6% of
  pairs (18% before; median ratio 0.06, 0.29 before), and x carries 14% of the expected value in the floor
  cells (in the learned d 16 run, 28% where the background started away from zero and 76% at the near zero
  starts). The model's expected background is within 1.5× of the data's in 87.6% of pairs (85.4% before)
  and follows the pools' deviations with Spearman 0.72 (0.66 before). CD44 is now 0.46 to 1.09× the data in
  every pool (11 to 26× in four pools before), with 90% coverage of 0.85 to 0.88 in every cell type.
- 2026-10-25, goal 3 on the held out donors for the chosen fixed run, as written (`goal3_cvae_fixbg_d20_w256/`;
  Alpine's predictions read on the Mac). Overall coverage 0.929 (0.927 to 0.933 per fold); by interval 127 of
  276 pairs inside 85% to 95%, 130 above and 19 below, so "most pairs" is not met. Expressed pairs (83): 61
  inside, 4 above, 18 below; unexpressed (193): 66 inside, 126 above, 1 below. The PIT is close to flat in
  each type (distance from flat 0.03 to 0.05; outer bins 18% to 21%). As information only, by randomized PIT:
  255 inside, none above, 21 below (20 expressed). The below pairs are the same lineage markers by either
  reading, with both PIT tails over 5% (intervals too narrow; CD144 in endothelial cells leans low, 16% of
  PITs under 0.05). The criterion is unchanged; reading it by randomized PIT would be a change made after
  seeing results. λ = 0's inner share is 8.5%, over 5%, so the λ sweep decides on L_own. The inner checks of
  the chosen setting (`sbatch slurm/inner_checks.sbatch --run cvae_fixbg_d20_w256`) run on Alpine beside the
  d 24 and d 32 extension. The untracked copy of Alpine's results in the repo root (`phase1_cvae/`, 184 files,
  all md5 identical to this folder after the merge) moved to `work/_superseded/phase1_cvae_copy_20261025`.
- 2026-10-25, submitted from commit 5cf3588: d 24 at width 256 (array 34904388) and d 32 at width 256
  (34904391) with the fixed background, the choice over all 8 settings into `grid_fixbg_ext/` (34904392,
  after both), and the inner checks of the chosen setting (34904646, into `inner_cvae_fixbg_d20_w256/`). A
  second, identical submission of the extension and its choice (34904649, 34904655, 34904657) was canceled
  before any of it started.
- 2026-10-26, the four jobs above were canceled before any had started (each fold asked for 8 hours and 64 GB,
  set before Alpine's measurements) and resubmitted from commit 78e0d2a with requests sized from those
  measurements (README, "Faster stage A jobs"): d 24 (array 34924055) and d 32 (34924056) at width 256, their
  choice into `grid_fixbg_ext/` (34924057, after both), and the inner checks of the chosen setting (34923995,
  into `inner_cvae_fixbg_d20_w256/`), all with `--data-path host`, the loader the six grid settings were trained
  with, so they compute what the canceled jobs would have. Beside them, the check run of the new loader: the
  chosen setting retrained as `cvae_fixbg_d20_w256_check`, its five folds at once on one GPU (34923998), to be
  compared with `cvae_fixbg_d20_w256`. A first resubmission of the extension as five-fold jobs (34923981 for
  d 24, 34923983 for d 32, the choice 34923984) was canceled before starting: whether several processes can
  share one of Alpine's GPUs is not known yet (a GPU in exclusive process mode takes one), and the check run
  shows it.
- 2026-10-27, the check run of the new loader (34923998, `cvae_fixbg_d20_w256_check`, its five folds at once on one
  GPU), compared on the Mac with `cvae_fixbg_d20_w256`: identical in all five folds (history apart from timings,
  the 29 weight tensors, the 7 prediction arrays, own gene slopes, `gap.json` apart from timings), and no value
  differing at the start check. The folds shared the GPU, with epochs of 5.1 to 5.3 seconds (8.9 to 11.8 for one
  fold alone on the old loader) and training of 230 to 314 seconds per fold (383 to 713). Its run folder and the
  d 24 and d 32 runs came back to the repo root and were moved into `work/phase1/`.
- 2026-10-27, the inner checks of d 20 at width 256 (34923995, old loader; `inner_cvae_fixbg_d20_w256/`, which came
  back as `results/inner_cvae_fixbg_d20_w256/` and was moved here). 90% count coverage 0.921 to 0.934 per fold; by
  interval 117 of 276 pairs inside 85% to 95% (expressed: 46 inside, 30 below, 2 above; unexpressed: 71 inside,
  127 above), by PIT 244. The 5 fold mean share of negative own gene slopes is 8.5%, as in `gap.json`. Extreme PITs
  fall on the same side within a cell more often than the null in every type (ratio 1.30 to 1.88 over all
  proteins, 1.84 to 2.76 for proteins expressed in the type) and on opposite sides less often (0.71 to 0.93 and
  0.29 to 0.71), which by the README's first diagnostic points to the depth factor ℓ rather than the prior over z.
  `spearman_high_minus_low_vs_log_ell` (per cell, high extremes minus low ones, against log ℓ) is −0.04 to 0.18
  over all proteins (positive in five of six types) and −0.08 to −0.28 for expressed proteins, negative in every
  type: in expressed proteins, cells of low ℓ carry more high extremes and cells of high ℓ more low ones. A lead for
  the calibration fix, with two readings to test on the inner donors: noise in ℓ, or protein signal that scales
  less than fully with ℓ.
- 2026-10-27, the extension in d with the fixed background: d 24 (array 34924055) and d 32 (34924056) at width 256, on
  the old loader, whose run folders came back to the repo root and were moved into `work/phase1/`, and their choice
  over all 8 settings (34924057, `grid_fixbg_ext/`). By the rule, d 24 at width 256: 5 fold means d 32 −135.782 (the
  best), d 24 −135.913 (0.131 behind, within 0.15), d 20 −135.968 (0.185 behind). Alpine's `selection.csv` (read on
  2026-10-29; the folder came back to the repo root and was moved here) makes this choice, with d 24's and d 32's
  means equal to the recompute on the Mac from each fold's `history.csv` and the six earlier settings exactly as in
  `grid_fixbg/`; its `fig_pit_cvae_fixbg_d10_w256.png` is the first run's PIT, since the job named no `--reference`.
  The gain per added dimension at width 256 is about 0.015 from d 20 to d 24 and from d 24 to d 32 (0.19 from d 10 to
  d 16, 0.05 from d 16 to d 20): flat since d 20, not still falling. d 24 at width 256 stands, with no second
  extension. Width 512 was not extended, under the rule recorded on 2026-10-21, whose reason came from the learned
  background grid; under the fixed background it trails width 256 by 0.07 to 0.17, and the rule's preference for the
  smaller setting keeps width 256. Goal 3 on the held out donors for d 24 at width 256, as written
  (`goal3_cvae_fixbg_d24_w256/`; run on the Mac from Alpine's predictions, as for d 20): overall coverage 0.930 (0.928
  to 0.933 per fold); by interval 126 of 276 pairs inside 85% to 95%, 132 above and 18 below (expressed: 60 inside, 5
  above, 18 below; unexpressed: 66 inside, 127 above), so "most pairs" is not met; the PIT's distance from flat 0.03
  to 0.05 per type, outer bins 18% to 21%; by randomized PIT, as information only, 254 inside and 22 below. λ = 0's
  inner share of negative own gene slopes is 8.6% (`gap.json`), over 5%, so the λ sweep decides on L_own.
- 2026-10-27, submitted from commit 78e0d2a with d 24 at width 256 (main README, the λ sweep as submitted): the λ sweep
  as five-fold jobs on the new loader (34982335 for λ = 0.1, 34982336 for 1, 34982337 for 10), its choice into
  `lambda_fixbg/` (34982338, after the three), d 24's inner checks (34982339) and its pool background and x check
  (34982340). On 2026-10-28 the GPU jobs waited on QOSGrpGRES (the QOS's limit on GPUs in use). Completed by then:
  34982340 in 5 minutes (4.9 GB at most) and totalVI's `inner_e500` (34743672), 2:06 to 2:40 per fold (5.9 to 6.6 GB
  at most); its scores wait for the final setting.
- 2026-10-29, the λ choice (34982338, `lambda_fixbg/`, which came back to the repo root with the three λ runs and was
  moved here; the runs were moved into `work/phase1/`). By the rule, λ = 0.1 (`cvae_fixbg_d24_w256_own0.1`). 5 fold
  means on the inner validation donors, share of negative own gene slopes and score: λ = 0, 8.60% and −135.913; λ =
  0.1, 2.38% and −135.859; λ = 1, 0.72% and −135.795; λ = 10, 0.22% and −135.605. λ = 0's share is over 5%; each λ
  above 0 is under 5% (λ = 0.1 in every fold, 1.7% to 2.6%) and within the tolerance of λ = 0, so the smallest, 0.1,
  is chosen. `evaluate_cvae.py` reads "within 0.15 of λ = 0's" as at most 0.15 below it; read as 0.15 either way,
  λ = 0.1 is still the choice. Recomputed on the Mac from each run's `gap.json` and `history.csv` (the row of the epoch
  in `gap.json`; λ = 0's from `work/phase1/donor_k5_cvae_fixbg_d24_w256/`), the table is the same. As a sensitivity
  result, not a change to the choice: every λ raised the inner score. λ = 10's gain on the 5 fold mean, 0.308, is more
  than the 0.15 tolerance, but its smallest fold gain, 0.140, is not (per fold +0.14 to +0.40), and λ = 10 is the
  sweep's top value; per fold, λ = 0.1 gained −0.16 to +0.18 and λ = 1 −0.09 to +0.30. A second seed moves a fold's
  inner score by −0.15 to +0.12 and the 5 fold mean by 0.004 (d 16) and 0.006 (d 20) (`seeds_fixbg/`). On the Mac,
  for debugging (`phase1/iw_draws.py`), d 24's 5 fold mean at λ = 0 runs from −135.902 to −135.879 across 8 fresh draw
  sets, and training's −135.913 sits below all eight, so the gains over λ = 0 may read about 0.01 to 0.03 high from λ =
  0's draws alone; none of this changes the choice. Held out numbers played no part. Training: 37 to 66 epochs (kept
  21 to 50), every fold on the new loader with no value
  differing at the start check; with L_own an epoch took about 37 to 40 seconds with five folds per GPU, against 5.1
  to 5.3 for the λ = 0 check run at d 20, so folds trained in 24 to 41 minutes. At that pace the five-fold job's 2
  hours cover about 180 epochs, under the 200 epoch cap, so the final setting's seeds ask for 3 hours. `own_slopes.csv`
  (held out donors, reporting only): 8.5% negative at λ = 0, 2.3% at λ = 0.1 (four proteins over 5%: CD112 17%, CD155
  9%, CD107a 8%, CD195 7%), 0.7% at λ = 1 and 0.2% at λ = 10. `selection.csv` here makes no choice (the four runs share
  one setting). Goal 3 on the held out donors, as written, reported beside the choice and playing no part in it
  (Alpine's predictions read on the Mac; `goal3_cvae_fixbg_d24_w256_own0.1/`, `goal3_cvae_fixbg_d24_w256_own10/`):
  λ = 0.1, overall coverage 0.931 (0.927 to 0.935 per fold), 125 of 276 pairs inside 85% to 95%, 135 above and 16
  below (expressed: 62 inside, 5 above, 16 below; unexpressed: 63 inside, 130 above), the PIT's distance from flat
  0.04 to 0.05 per type, outer bins 17% to 21%, by randomized PIT 259 inside and 17 below; λ = 10, 0.932 (0.927 to
  0.939), 130 inside, 132 above and 14 below (expressed: 64, 5 and 14; unexpressed: 66 and 127), distance from flat
  0.04 to 0.05, outer bins 18% to 20%, by randomized PIT 262 inside and 14 below. "Most pairs" is not met at either.
  The final setting's commands (two seeds, the inner checks of λ = 0.1 and λ = 10, the x check, the stress test on both
  profiles, the scores against totalVI) are in the main README, held until the λ decision is confirmed.
- 2026-10-29, the inner checks of d 24 at width 256 (34982339, `inner_cvae_fixbg_d24_w256/`, at λ = 0, which came back
  to the repo root and was moved here; the new loader, no value differing at the start check). 90% count coverage
  0.916 to 0.939 per fold; by interval 118 of 276 pairs inside 85% to 95% (expressed: 45 inside, 29 below, 4 above;
  unexpressed: 73 inside, 125 above), by PIT 247. The 5 fold mean share of negative own gene slopes is 8.6%, as in
  `gap.json`. As for d 20, extreme PITs fall on the same side within a cell more often than the null in every type
  (ratio 1.29 to 1.88 over all proteins, 1.86 to 2.83 for proteins expressed in the type) and on opposite sides less
  often (0.72 to 0.95 and 0.30 to 0.75), which points to ℓ; `spearman_high_minus_low_vs_log_ell` is −0.05 to 0.18
  over all proteins (positive in five of six types) and −0.09 to −0.29 for expressed proteins, negative in every type.
  Observation, inner donors at λ = 0, with no interpretation yet: the expressed pairs under 85% miss mostly high, with
  more PITs over 0.95 than under 0.05 in 27 of 29 (median 11% against 6%; d 20: 27 of 30). On the held out donors
  (reporting only) the two tails are close (d 24: the high one larger in 12 of 18, median 9% against 8%). The
  calibration fix will be chosen from λ = 0.1's inner checks. The inner checks' score, a 5 fold mean of −135.886, is
  the same importance weighted estimate as training's −135.913 (32 helper draws, the same cells and weights) on other
  random draws: training keeps one set for the whole run, the inner checks draw their own. Recomputed on the Mac for
  debugging (`phase1/iw_draws.py`), each fold gives both of Alpine's values to within 0.0005 on the matching draws, so
  the draws are the whole
  difference; a few cells per fold move by tens to hundreds of log likelihood units between draw sets (in fold 2, 10
  of its 17,524 cells account for 0.077 of its 0.079).
- 2026-10-29, λ = 0.1 confirmed. Submitted from commit 78e0d2a with the final setting (`cvae_fixbg_d24_w256_own0.1`):
  the inner checks of λ = 0.1 (35061035), from which the calibration fix is chosen, and of λ = 10 (35061036), reported
  beside the choice, and λ = 0.1's pool background and x check (35061037). Held: the two seeds, until the calibration
  fix is chosen (a fix that retrains the model would redo seeds run before it), and the stress test and the scores
  against totalVI, until it is settled which totalVI models the stress test thins.
- 2026-10-29, λ = 0.1's x check (35061037, commit 78e0d2a; 6 minutes 55 seconds, 4.9 GB at most;
  `pool_background_cvae_fixbg_d24_w256_own0.1/`, which came back to the repo root and was moved here). It passes: in
  held out floor cells, x's median over c_i is at most 5% in 99.1% of the 322 pairs (99.1% with fold 0's c_i for every
  fold), median 0.4%, 90th percentile 2.3%; the three pairs over 5% are CD195 in pool 6 (6.9%), CD56 in pool 6 (5.9%)
  and CD56 in pool 2 (5.1%). Beside it, in the order d 20 at λ = 0 (2026-10-25), d 24 at λ = 0 (34982340, from its
  log; its folder is still on Alpine) and d 24 at λ = 0.1: the x check 97.8%, 99.1% and 99.1% of pairs (98.1%, 99.4%
  and 99.1% with fold 0's c_i), median 0.5%, 0.4% and 0.4%, 90th percentile 2.4%, 2.3% and 2.3%; as descriptions, x's
  median at most 10% of the background in 78.6%, 80.4% and 78.6% of pairs (median ratio 0.06 in all three), x carrying
  14% of the expected value in all three, the model's expected background within 1.5 times the data's in 87.6%, 87.0%
  and 87.0% of pairs and following the pools' deviations with Spearman 0.724, 0.726 and 0.724, and CD44 at 0.5 to 1.1,
  0.4 to 1.0 and 0.4 to 1.1 times the data by pool, with 90% coverage of 0.85 to 0.88, 0.84 to 0.88 and 0.85 to 0.88
  by cell type. So the x check's gain over d 20 came with d 24 at λ = 0 (97.8% to 99.1%), and λ = 0.1 left it at 99.1%
  (with fold 0's c_i, 99.4% to 99.1%, one pair). CD195 and CD56 in pool 6 are the two highest pairs in both d 20 (7.5%
  and 7.2%) and λ = 0.1 (6.9% and 5.9%), which share the same fixed backgrounds and held out cells.
- 2026-10-29, the inner checks of λ = 0.1 (35061035) and λ = 10 (35061036) (commit 78e0d2a;
  `inner_cvae_fixbg_d24_w256_own0.1/` and `inner_cvae_fixbg_d24_w256_own10/`, which came back to the repo root and
  were moved here). Both waited on QOSGrpGRES, gpu-normal's 40 GB A100s being at their limit (18 of 18 in use), and
  were moved while pending to its 80 GB A100s (`scontrol update JobId=<job> TresPerNode=gres/gpu:a100_80gb:1`),
  keeping their job numbers; their logs name an NVIDIA A100 80GB PCIe, the chip of the A100-PCIE-40GB the other jobs
  ran on. In the order d 24 at λ = 0 (34982339, above), λ = 0.1 and λ = 10, on the inner validation donors (shares as
  in each run's `gap.json`, fold by fold; the new loader, no value differing at the start check): negative own gene
  slopes 8.60%, 2.38% and 0.22%; 90% count coverage 0.916 to 0.939, 0.924 to 0.941 and 0.928 to 0.937 per fold; by
  interval 118, 114 and 124 of 276 pairs inside 85% to 95% (expressed: 45, 46 and 51 inside, 29, 30 and 24 below, 4, 2
  and 3 above; unexpressed: 73, 68 and 73 inside, 125, 130 and 125 above), by PIT 247, 248 and 250. At λ = 0.1 and λ =
  10 as at λ = 0, extreme PITs fall on the same side within a cell more often than the null in every type (λ = 0.1:
  ratio 1.29 to 1.91 over all proteins, 1.85 to 2.91 for proteins expressed in the type; λ = 10: 1.31 to 1.90 and 1.85
  to 2.92) and on opposite sides less often (0.71 to 0.94 and 0.30 to 0.73; 0.72 to 0.94 and 0.30 to 0.73), which
  points to ℓ; `spearman_high_minus_low_vs_log_ell` is −0.04 to 0.20 over all proteins (positive in five of six types)
  and −0.28 to −0.08 for expressed proteins, negative in every type (λ = 10: −0.04 to 0.18 and −0.29 to −0.10).
  Observation, inner donors, with no interpretation yet: the expressed pairs under 85% still miss mostly high, with
  more PITs over 0.95 than under 0.05 in 26 of 30 at λ = 0.1 (median 11% against 6%) and 22 of 24 at λ = 10 (12%
  against 6%). The calibration fix is chosen from λ = 0.1's inner checks; λ = 10's are reported beside the choice.
- 2026-10-29, the logs of every stage A job since 2026-10-25, 102 files in `logs/`: the check run (34923998), the
  extension (34924055, 34924056) and its choice (34924057), the inner checks of d 20 (34923995) and d 24 (34982339),
  the λ sweep (34982335 to 34982337) and its choice (34982338), the pool backgrounds of d 24 (34982340) and λ = 0.1
  (35061037), and the inner checks above (the copy brought 156 more, identical to files already here, which stayed in
  the repo root's `logs/`, ignored by git). All ran from commit 78e0d2a, and none shows an error. GPU use, sampled
  every 5 seconds: the five-fold jobs on the new loader kept their A100 at a mean 73% (the check run) and 81% to 93%
  (the λ sweep), using at most 14.5 GB of its memory, against 10% to 18% and 2.4 GB for the extension's single folds
  on the old loader; the inner checks used theirs at 0% to 2% (at most 4.0 GB) for 2.6 to 4.3 minutes.
- 2026-10-29, recorded before any thinned result: stage B's test, and with it stage A's stress test, thins totalVI
  from both of stage A's baselines and reports both comparisons. Phase 1's models (run `thin_<slide>`) stopped on a
  random 10% of training cells, every fold at its 100 epoch caps; `inner_e500`'s (run `inner_e500_thin_<slide>`,
  `train_fold.py --ref-model-from donor_k5_inner_e500 --query-epochs 500`) stopped on the inner validation donors as
  the model does. `train_fold.py` reuses each fold's `model_ref`, which it has saved in every fold it trained since
  its first version (03c31d8), and redoes only the query mapping, so `--query-epochs 500` matches `inner_e500`'s own
  query cap. Its thinning is the same code as `train_cvae.py`'s with the same seed (0 + 1,000 × fold), and on the Mac
  the two scripts' held out matrices are identical in every fold (cells, order and counts), so all three runs thin the
  same counts. Before any submission, three checks of `inner_e500` on Alpine: a `model_ref` in each fold, scvi-tools
  1.4.1 in its logs, and its reference and query epochs under the 500 caps. The commands, written out in full, are in
  the main README; the stress test and the scores stay held until the checks are done and the submission is confirmed.
- 2026-10-30, λ = 0.1's inner predictions and the x check on its inner donors. The five fold folders of
  `cvae_fixbg_d24_w256_own0.1` came back from Alpine to the repo root; their new `inner.json` and
  `inner_predictions.h5ad` (written by 35061035) were moved into `work/phase1/donor_k5_cvae_fixbg_d24_w256_own0.1/`,
  and the other 25 files, each SHA-256 identical to its copy there, to `work/_superseded/fold_copy_20261030/`
  (`work/_superseded/move_log.csv`). Each `inner.json` is identical to its fold's entry in
  `inner_cvae_fixbg_d24_w256_own0.1/inner_summary.json`, and each `inner_predictions.h5ad` holds its fold's inner split
  cells in order and reproduces the recorded coverage. The x check on the inner donors' floor cells, computed on the
  Mac from Alpine's inner predictions (nothing trained or predicted there; `inner_checks.py --x-check-only`,
  `x_check_inner_cvae_fixbg_d24_w256_own0.1/`), passes: x's median over c_i is at most 5% in 320 of the 322 pairs
  (99.4%), median 0.4%, 90th percentile 2.3%. The two over 5% are CD195 (5.6%) and CD56 (5.2%) in pool 6, whose floor
  cells come from its two inner donors, 300-0416 and 300-0507, each inner in two folds (as are 300-0529 in pool 7 and
  301-1469 in pool 1; a cell inner in two folds counts once per fold, a donor once). Unique donors per pair, by pool 1
  to 7: 6, 4, 3, 3, 6, 2 and 8 (300-0464 has floor cells in pools 1 and 2); floor cells per pair 314 to 45,541. The
  floor types are each fold's training cells' from the Mac's `cvae_folds_donor_k5/`, whose backgrounds equal, rounded to
  float32, the ones Alpine's models trained with in all 1,610 fold, pool and antibody values. Beside the held out
  version (99.1%): the same pass or fail in 321 of the 322 pairs, and a Spearman of 0.895 between the two versions' pair
  medians; CD56 in pool 2 is 5.1% held out and 4.6% inner. The held out x check computed the same way on the Mac from
  Alpine's predictions matches Alpine's recorded values in all 322 pairs.
- 2026-10-30, the calibration fix, recorded in the main README before any run: the combined term, ℓ_c bg + ℓ_c^βᵢ γₛ x
  (an exponent on the depth factor per protein, and a scale per training sample with log γₛ ~ N(0, τ²), τ learned;
  a new sample's γ integrated over N(0, τ²), drawn once per prior draw for the predictive counts and integrated inside
  each draw for the scores by adaptive Gauss–Hermite; x itself unchanged); its pass line on the inner donors, seven
  items with the inner x check above as item 6, and the readouts reported beside it, βᵢ's reading among them; and the
  d and λ rule (d 20, d 24 and d 32 at width 256 and λ = 0.1, the rule of 2026-10-21 unchanged, no extension beyond
  d 32; if the chosen setting's share of negative own gene slopes reaches 5%, λ = 0, 1 and 10 at its d under the λ
  rule as written, and otherwise λ = 0 is not retested). The code (`synatlas/cvae.py`, `train_cvae.py --sample-term`,
  the null and the donor checks in `inner_checks.py`), step 0 (`phase1/depth_reliability.py`,
  `slurm/depth_reliability.sbatch`) and the Mac debugging scripts the record cites (`phase1/calibration_probe.py`,
  `phase1/depth_draw_check.py`, `phase1/scale_repeat.py`, `phase1/z_donor_check.py`) are committed with it; nothing is
  submitted until the γ integration is reviewed.
- 2026-10-30, after the review of the γ integration (approved): item 5 is judged on the run's `best_val_iw_ll`, the 5
  fold mean of training's stopping score at each fold's kept epoch, the same quantity as the −135.859 reference and the d
  choice, with the inner checks' re-estimate on their own draws beside it (for λ = 0.1 now, −135.845). The scores
  integrate γ rather than sample it: on the Mac (`phase1/gamma_integral_check.py`, debugging, not reported), on 3,000 of
  fold 0's inner cells with λ = 0.1's weights and the term added untrained at βᵢ = 1, and τ set by hand to 0.1 to 0.3,
  sampling γ put the inner score 0.20 to 0.41 nats per cell below integrating it. The z check's 23 figures (Mac
  debugging, `phase1/z_donor_check.py` from λ = 0.1's `model.pt`) are kept out of git in
  `figures/z_check_cvae_fixbg_d24_w256_own0.1/`.
- 2026-10-30, submitted from commit a016335 (the pack built from it after the push): step 0
  (`slurm/depth_reliability.sbatch`) and the three combined term settings, d 20, d 24 and d 32 at width 256 and λ = 0.1
  (`cvae_fixbg_comb_d<d>_w256_own0.1`), with their choice (`grid_comb/`); check 3 of `inner_e500` run beside them. Job
  numbers to follow. The chosen setting's inner checks and pool background are to run from the pack of the commit that
  adds `phase1/beta_reading.py`, which adds the readouts' code: the fresh draw sets (`inner_checks.py --draw-sets`), the
  ℓ trend split and items 1 to 4 in every inner checks run, βᵢ's reading (`phase1/beta_reading.py`), the per sample term
  in `pool_background.py`'s expected counts (ℓ^(βᵢ−1) E[γ] x) and in the four Mac debugging scripts (one γ per prior
  draw in their predictive counts, `cvae.predict`'s; one per sample in their nulls, `cvae.draw_log_gamma`). Checked on
  the Mac, as debugging: for runs without the term every output of those scripts, of `pool_background.py` and of the
  inner checks is the same as before (the scripts on 600 of fold 0's inner cells; `pool_background.py`'s PDF apart,
  which carries its creation date); with the term, on a 3 epoch fold 0
  run trained from a016335's pack, the new code gives that model's held out and inner predictions, scores, null PITs and
  inner checks files bit for bit, and `calibration_probe.py`'s now reproduces the inner checks' PITs; a draw set scored
  at the run's own seed reproduces `calibration_inner.csv` byte for byte.
- 2026-10-30, what ran from that submission (`sacct`, and the code line of each log in `logs/`): step 0, 35116115
  (46 min on CPU, at most 2.1 GB); the three settings, 35116116 (d 20), 35116117 (d 24) and 35116118 (d 32) (39, 36
  and 30 min, five folds per GPU, at most 26.3 to 28.5 GB of the 40 GB asked); their choice, 35116119 (5 min); and, on
  d 24, submitted before the choice was known, the inner checks 35117422 (4 min, at most 5.5 GB) and pool background
  35117496 (1 min, at most 4.3 GB). The trainings and the inner checks were moved while pending to gpu-normal's 80 GB
  A100s (`scontrol update JobId=<job> TresPerNode=gres/gpu:a100_80gb:1`), keeping their job numbers; their logs name an
  NVIDIA A100 80GB PCIe. Every log but step 0's names commit 94a83fe: the trainings were still pending when 94a83fe's
  pack was unpacked on Alpine. Training from 94a83fe's pack gives the same model as from a016335's: on the Mac, as
  debugging, a 3 epoch fold 0 run trained from each pack has the same weights (every entry of `model.pt` but the run
  name), the same history apart from its seconds and the same held out predictions, and their `gap.json` differ only
  in the run name and timings. Step 0's log names 78e0d2a, the commit in Alpine's `CODE_VERSION` when it started,
  which has no `phase1/depth_reliability.py`; its files equal, fold by fold, the Mac's debugging run of the script
  (2026-10-29) to within 6e-15 in every value, and the modules it imports (`synatlas/depth.py`, `synatlas/splits.py`,
  `phase1/depth_heldout_test.py`) are the same in 78e0d2a and 94a83fe, so it computed what the committed script
  computes. Canceled while pending: the inner checks 35116961 and 35116982, and a second choice, 35117421. Failed: pool
  background 35116981 and 35117423, which started before any d 24 model existed (`pool_background.py` stops on a fold
  without `model.pt` with an UnboundLocalError, not a message); their logs did not come back with the others. Check 3
  of `inner_e500`: its result is in the entry of 2026-11-06 on the three checks.
- 2026-10-30, step 0 (`depth_reliability/`, 35116115): the per cell step recomputed from the stored centers gives the
  stored depth factors in every fold (to within 4.3e-13). Per fold, over the training cells: SD of log ℓ_c 0.367 to
  0.388, 10.9% to 14.3% of it between cell types within pools, and 10.7% to 13.0% of cells falling back to the densest
  half; split half r 0.812 to 0.829 within pools, raised to all 58 antibodies 0.896 to 0.906 (0.884 to 0.900 within
  pools and types, and 0.820 to 0.841 within donors and types; βᵢ is read against the last by cell type,
  `reliability_by_type.csv`).
- 2026-10-30, the choice under the combined term (`grid_comb/`, 35116119): d 32 has the best 5 fold mean (−135.477),
  d 24 is 0.134 behind it and d 20 0.145, so d 20 is the smallest d within 0.15, and under the rule recorded before
  the runs it replaces d 24: the inner checks, the x check and the seeds follow on `cvae_fixbg_comb_d20_w256_own0.1`.
  Its inner share of negative own gene slopes is 1.70%, under 5%, so λ stays at 0.1 and λ = 0 is not retested. Item 5
  holds on its `best_val_iw_ll`: −135.622, 0.237 above the −135.859 reference, against a line at −136.009; its inner
  checks' re-estimate will be reported beside it. The median kept epoch is 21 for all three settings.
- 2026-10-30, d 24's inner checks (35117422) and pool background (35117496), which ran on d 24 because they were
  submitted before the choice; since the choice kept d 20, they are d 24's readouts, not the pass line's
  (`inner_cvae_fixbg_comb_d24_w256_own0.1/`, `pool_background_cvae_fixbg_comb_d24_w256_own0.1/`, the fold folders in
  `work/phase1/donor_k5_cvae_fixbg_comb_d24_w256_own0.1/`). On the pass line's counts, with λ = 0.1 under the current
  likelihood in brackets: 22 of the 78 expressed pairs below 85% by interval (30), 3 above 95% (2), all 198
  unexpressed pairs inside by randomized PIT, 90% coverage 0.919 to 0.937 per fold (0.924 to 0.941), the inner x check
  at most 5% in all 322 pairs (320), and an inner own gene share of 1.72% (2.38%); 122 of the 276 pairs inside 85% to
  95% by interval (114). Held out, the x check holds in 99.7% of the 322 pairs (99.1%).
- 2026-10-30, d 20's inner checks (35122483), its five fresh draw sets (35122492, queued behind them) and its pool
  background (35122484), all from commit 94a83fe, the GPU jobs on an NVIDIA A100 80GB PCIe (asked with
  `--gres=gpu:a100_80gb:1`); `inner_cvae_fixbg_comb_d20_w256_own0.1/`,
  `pool_background_cvae_fixbg_comb_d20_w256_own0.1/`, the fold folders in
  `work/phase1/donor_k5_cvae_fixbg_comb_d20_w256_own0.1/`. The pass line as written does not hold: item 1 fails, with
  27 of the 78 expressed pairs below 85% by interval (at most 10; 30 for λ = 0.1 under the current likelihood). The
  other six hold: 3 expressed pairs above 95% (at most 5), 196 of the 198 unexpressed pairs inside by randomized PIT (at
  least 194), 90% coverage 0.914 to 0.938 per fold, item 5's `best_val_iw_ll` −135.622 (at least −136.009), the inner x
  check at most 5% in all 322 pairs, and an inner own gene share of 1.70%. Beside it: the inner checks' re-estimate of
  item 5's score, −135.614; the held out x check, 99.7% of the 322 pairs; on the five fresh draw sets, items 1 to 4 hold
  on none, item 1 failing on each (26 to 28 expressed pairs below 85%) and items 2 to 4 holding on each; the donor
  checks, 26 of the 31 inner donors with their expressed pairs on one side (25 on the model's own counts), and an SD of
  the donors' mean shift of 0.095 on expressed proteins (0.119 on the model's own counts) and 0.056 on unexpressed ones
  (0.020); the ℓ_c trend of expressed proteins per type, −0.095 to −0.246 over all cells, −0.010 to −0.222 within
  donors and −0.274 to −0.595 between donors, with 26% to 55% of log ℓ_c's variance between donors; τ 0.455 to 0.568
  per fold; and βᵢ's reading (computed on the Mac from Alpine's files, `beta_cvae_fixbg_comb_d20_w256_own0.1/`, with
  `log.txt`): of the 46 proteins, 5 overlap the reliability (noise in ℓ_c), 16 lie above it up to 1, 25 above 1 and
  none below; βᵢ's median 1.072 (0.689 to 1.845), the expressing types' reliability's median 0.836. The z check rerun
  is held until the fixed model.
- 2026-10-30, d 20's per sample scales and τ, after the review of its inner checks (each fold's `sample_scale.csv`,
  `gap.json` and `history.csv`). The training samples' fitted log γ sit above 0: per fold their mean is 0.39 to 0.53
  and their SD 0.21 to 0.23; every training sample's log γ is above 0 in folds 0, 1, 2 and 4, and fold 3 has one below
  0. τ is their root mean square in every fold (0.455 to 0.568 at the kept epoch), so most of it is that offset. τ
  never settles: it rises in every epoch of every fold, from about 0.08 after epoch 0 to 0.46 to 0.57 at the kept epoch
  and 0.67 to 0.77 at the last, gaining 0.014 to 0.019 per epoch on average after epoch 20. Raising every γₛ and
  lowering x by the same factor leaves the expected counts nearly unchanged, so only the prior pulls the level back
  toward γ = 1, and it enters divided by the training cells: the level drifts, and the kept epoch decides how far it
  got. A new sample integrates γ over N(0, τ²), centered below the training samples: E[γ] = e^(τ²/2) is 1.11 to 1.18,
  against a mean γ of 1.52 to 1.73 over the training samples. The misses point the same way: of the 27 expressed
  pairs below 85%, 26 miss on the high side only and 1 on both (the one side rule of 2026-10-31 below; a median of 13%
  of their cells over 0.95 and 2% under 0.05), where λ = 0.1 under the current likelihood missed on both sides in 21
  of its 30 and on the high side only in 9; over the 78 expressed pairs a median of 10.8% of cells over 0.95 and 2.3%
  under 0.05 (7.9% and 4.5%); at d 24, 21 of the 22 miss on the high side only and 1 on both (first recorded as all
  22 on the high side, by another rule). So do the donor checks: 25 of the 26 one sided donors sit above the predictions,
  against 15 of the 25 on the model's own counts, and the donors' mean shift averages +0.137, against +0.033 on the
  model's own counts, so 26 against 25 is the same offset, not agreement. The offset also flatters item 6: x sits near
  e^(−m) of a typical training sample's protein part (m the fold's mean log γ; about 0.64 at m = 0.45), so the 5% line
  on x / c_i is 7.4% to 8.5% of that part by fold. It lowers `pool_background.py`'s E[γ] (its median ratio of model
  over data is 0.88, against 0.91 for λ = 0.1 without the term), and it shifts the scores that stopped training and
  chose d.
- 2026-10-30, the centering fix, recorded in the main README ("Centering the per sample scales") after seeing d 20's
  inner checks and before any rerun, in a commit of its own: log γₛ = gₛ − ḡ over the fold's training samples, the
  prior N(0, τ²) on the centered values, τ learned as before; a new sample still integrates over N(0, τ²), now centered
  on the training samples, and x carries the level; `history.csv` logs the raw g's mean and SD beside τ; nothing else
  changes (`train_cvae.py --sample-term --center-gamma`). Before it, a Mac diagnostic (debugging, not reported;
  `phase1/gamma_center_check.py`, `work/phase1/debug_gamma_center_cvae_fixbg_comb_d20_w256_own0.1/` with its
  `log.txt`) rescored d 20's inner donors from its five models without retraining, with a new sample's log γ around
  the training samples' center, against its own rescoring as trained (27 expressed pairs below 85%, 26 on the high
  side only and 1 on both; 2 above 95%; the donors' mean shift +0.136, +0.031 on the model's own counts): with
  N(mₖ, sₖ²), 6 below (all two sided; first recorded as none on the high side, by another rule), 8 above,
  endothelial's from 10 of 12 to 2, and a mean shift of +0.020 (+0.018), with 11 of the 17
  one sided donors above the predictions (15 of the null's 24); with N(mₖ, τₖ²), 1 below, 22 above and one fold's
  coverage at 0.954. Without `--center-gamma` a run computes what it did before (on the Mac, as debugging: short runs
  without the term and with the uncentered term, and d 20's fold 0 model rescored by the inner checks, give the same
  numbers under 94a83fe's pack and under this code). A short Mac run (debugging; fold 0 on 25% of its training cells,
  80 epochs without early stopping, d 20's settings and seed; `work/phase1/donor_k5_debug_tau_combc/`, beside the
  uncentered `donor_k5_debug_tau_comb/`): centered, τ follows the raw g's SD from epoch 10 on (within 2%) and levels
  off, gaining 0.0026, 0.0017 and 0.0007 per epoch over epochs 20 to 40, 40 to 60 and 60 to 80, to 0.266, with the raw
  mean within 0.035 of 0; uncentered, τ rises in every epoch after epoch 10, and faster, by 0.0038, 0.0056 and 0.0070,
  to 0.500, its samples' log γ at the kept epoch averaging 0.39 (SD 0.28), the drift of d 20's run. The rerun's
  commands (the same grid as `cvae_fixbg_combc_d<d>_w256_own0.1`, its choice in `grid_combc/`) are in the main README.
- 2026-10-31, the centered grid, from 7d2acf9's pack (every log names it): the three settings with `--sample-term
  --center-gamma`, 35125338 (d 20), 35125339 (d 24) and 35125340 (d 32), each with its five folds on an NVIDIA A100
  80GB PCIe (asked for on the command line), the folds taking 44 to 51, 32 to 48 and 31 to 40 min at 85% to 89% mean
  GPU use and at most 14.8 GB of GPU memory, none with an error; their choice, 35125341 (`grid_combc/`). d 32 has the
  best 5 fold mean (−135.063), d 24 is 0.088 behind it and d 20 0.207, so d 24 is the smallest d within 0.15 and,
  under the rule recorded before the runs, it stands. Its inner share of negative own gene slopes is 2.51%, under 5%,
  so λ stays at 0.1 and λ = 0 is not retested. Item 5 holds on d 24's `best_val_iw_ll`, −135.151 (at least −136.009;
  −135.611 for d 24 uncentered). τ settles in every fold of every setting (the fold logs print it each epoch beside
  the raw g's mean and SD; the models and their `history.csv` stay on Alpine): from about 0.08 after epoch 0 it
  follows the raw g's SD to within 0.5% from epoch 10 on, peaks near 0.19 to 0.22 and then eases, by 0.0002 to 0.0006
  per epoch on average after epoch 20, while the raw g's mean stays between −0.058 and −0.008. At d 24, τ is 0.195 to
  0.212 at the epoch with the best inner score, and the median kept epoch is 38 (21 uncentered). d 24's inner checks,
  fresh draw sets and pool background follow. With this copy came the folder of the pool background of d 24 at λ = 0
  (34982340), which had stayed on Alpine (2026-10-29 above): `pool_background_cvae_fixbg_d24_w256/`.
- 2026-10-31, submitted from 7d2acf9's pack: d 24's inner checks (35137655) and its five fresh draw sets queued behind
  them (35137656), both moved while pending from gpu-normal's 80 GB A100s, at their limit (QOSGrpGRES), to its 40 GB
  ones (`scontrol update JobId=<job> TresPerNode=gres/gpu:a100-40gb:1`), keeping their job numbers; and d 24's pool
  background (35137657, completed in 40 s, at most 4.3 GB). Also submitted, from the main README's example on d 20:
  d 20's inner checks (35137635) and draw sets (35137636), canceled while pending, and d 20's pool background
  (35137637, completed in 3 min, at most 4.9 GB), d 20's readout and not the pass line's.
- 2026-10-31, d 24 centered's inner checks (35137655, 6.5 min) and fresh draw sets (35137656, 16 min), both moved
  back while pending to the 80 GB A100s (`scontrol update JobId=<job> TresPerNode=gres/gpu:a100_80gb:1`; their logs
  name an NVIDIA A100 80GB PCIe), and the pool backgrounds of d 24 (35137657) and d 20 (35137637), all from 7d2acf9
  with no error (`inner_cvae_fixbg_combc_d24_w256_own0.1/`, `pool_background_cvae_fixbg_combc_d24_w256_own0.1/`,
  `pool_background_cvae_fixbg_combc_d20_w256_own0.1/`; the run's fold folders in
  `work/phase1/donor_k5_cvae_fixbg_combc_d24_w256_own0.1/`). The pass line as written does not hold: item 1 fails,
  with 14 of the 78 expressed pairs below 85% by interval (at most 10; 22 for d 24 uncentered, 30 for λ = 0.1 under
  the current likelihood). The other six hold: 4 expressed pairs above 95% (at most 5), 197 of the 198 unexpressed
  pairs inside by randomized PIT, 90% coverage 0.926 to 0.942 per fold, item 5's `best_val_iw_ll` −135.151 (at least
  −136.009), the inner x check at most 5% in 99.4% of the 322 pairs, and an inner own gene share of 2.51%. Computed on
  the Mac from Alpine's inner predictions before this folder came back, the same tables came out identical
  (`calibration_inner.csv` and `x_check_inner.csv`, every value). Beside it: the inner checks' re-estimate of item
  5's score, −135.156; the held out x check, 98.4% of the 322 pairs, with the median ratio of model over data at 0.91
  (0.88 for d 20 uncentered); on the five fresh draw sets, items 1 to 4 hold on none, item 1 failing on each (14, 14,
  15, 14 and 14 below 85%) and items 2 to 4 holding on each (item 2 at 4 or 5); the donor checks, 16 of the 31 inner
  donors with their expressed pairs on one side, 11 of them above the predictions (24 and 15 on the model's own
  counts), the donors' mean shift averaging +0.020 (+0.018), and its SD 0.116 on expressed proteins (0.065) and 0.054
  on unexpressed ones (0.011); the ℓ_c trend of expressed proteins per type, −0.108 to −0.249 over all cells, −0.014
  to −0.206 within donors and −0.268 to −0.570 between donors, with 26% to 55% of log ℓ_c's variance between donors;
  τ 0.195 to 0.212 at the kept epochs, equal there to the centered log γ's SD; and βᵢ's reading (computed on the Mac
  from Alpine's files, `beta_cvae_fixbg_combc_d24_w256_own0.1/`, with `log.txt`): of the 46 proteins, 5 overlap the
  reliability, 1 lies below it (CD55), 14 above it up to 1 and 26 above 1; βᵢ's median 1.069 (0.700 to 1.998). d 20
  centered's pool background, d 20's readout: the held out x check 97.8%, median ratio 0.92. The z check rerun is
  held until the decision below.
- 2026-10-31, the sides of a failing pair, one rule for every run from now on: a tail counts when more than 5% of the
  pair's cells fall in it (PIT over 0.95, PIT under 0.05), so a pair below 85% is two sided, high only or low only.
  Recounted with it, the expressed pairs below 85% by interval: λ = 0.1 under the current likelihood, 21 two sided and
  9 high only of its 30 (λ = 0, 20 and 9 of 29; λ = 10, 16 and 8 of 24); d 20 uncentered, 1 two sided and 26 high only
  of 27; d 24 uncentered, 1 and 21 of 22; d 24 centered, 13 two sided and 1 high only (Myeloid CD45(2D1)) of 14, none
  low only; and d 20's Mac rescorings, as trained 1 and 26 of 27, with N(mₖ, sₖ²) all 6 two sided, with N(mₖ, τₖ²) 1 low
  only. The first counts used other rules: "missing mostly high" in the calibration fix of 2026-10-30 (main README)
  counted the pairs with more PITs over 0.95 than under 0.05 (26 of λ = 0.1's 30), and the entries since counted a
  pair high when it had more than twice as many, which put all 22 of d 24 uncentered on the high side and none of the
  rescoring's 6; those entries now give the one rule's counts. `phase1/gamma_center_check.py` uses the rule, and its
  folder's `log.txt` records the recount.
- 2026-10-31, from a separate check on Sam's machine from Alpine's inner predictions (debugging), which
  reproduce items 1 to 3 and the donor checks above. The donors' spread: the means agree, the spread does not. Around
  each pair's mean, the donors' median PIT shift has SD 0.180 against 0.082 on the model's own counts; a part shared
  by all of a donor's expressed pairs, 0.105 against 0.064; a part shared within a donor's cell type, 0.051 against
  0.017; and a protein specific part within the donor and type, 0.137 against 0.047. The same donor and protein's
  protein specific part correlates 0.42 across cell types (0.37 on the model's own counts), so less than half of it
  looks shared across types. The 14 failing pairs are that spread: in each, the SD of the donors' median PIT shift is
  1.5 to 4.2 times the null's (0.166 to 0.298 against 0.050 to 0.129), while within donors the miss is mostly one
  sided, with both tails above 5% in 0 to 9 of the 23 to 30 donors with at least 20 cells (T cell CD45RO apart, 14 of
  29). The pairs miss on both sides because donors are pulled in opposite directions, not because each donor's
  interval is too narrow. Endothelial CD144 is the extreme case (SD 0.298 against 0.115; 8 of 27 donors two sided),
  not a separate problem, and no failing pair is one donor's doing (9 to 24 donors below 85% in each, no donor above
  25% of a pair's cells). The line is attainable: on the model's own counts no expressed pair falls below 85% by PIT
  (lowest 0.889), against 15 in the data, so the 14 are a gap in the model. Confirmed on 19 new null draws (Mac
  debugging, `phase1/null_draws_check.py`, `work/phase1/debug_null_draws_cvae_fixbg_combc_d24_w256_own0.1/` with its
  `log.txt`): no expressed pair below 85% in 18 of them and one in the other (NK CD45(2D1), 0.849), the lowest share
  inside 0.849 to 0.891 by draw; the Mac's replays of the stored PITs differ from them by at most 0.0069 (measured) and
  0.0112 (draw 0) in a pair's share. The rescoring of d 20 with N(mₖ, sₖ²) (6 below 85%) was optimistic against the
  retrained d 24 (14): a different d, and a retrained model rather than rescored weights. No rerun and no change to
  the term or the line until the project lead and I decide. For that decision, a design note for a per sample
  and protein term, a proposal not adopted (`notes/per_sample_protein_term.md`), with two further Mac checks
  (debugging): each inner sample's likelihood log γ with z from the prior against τ (`phase1/inner_log_gamma_check.py`,
  `work/phase1/debug_inner_log_gamma_cvae_fixbg_combc_d24_w256_own0.1/`), and the cells with several expressed
  proteins above all predictive draws (`phase1/tail_cells_check.py`,
  `work/phase1/debug_tail_cells_cvae_fixbg_combc_d24_w256_own0.1/`).
- 2026-11-02, the z check of 2026-10-30, recorded now (Mac debugging on λ = 0.1 under the current likelihood:
  `phase1/z_donor_check.py`, committed in 52c70b5, from that run's `model.pt`; its figures are kept out of git in
  `figures/z_check_cvae_fixbg_d24_w256_own0.1/`, its tables were written outside the repo and are not kept, and the
  numbers are from its printed output). Within a cell type, the share of z's variance between donors, all 24
  dimensions together, with z from RNA alone (the prior's mean, m_p): 8% to 26% among fold 0's inner donors (T cells
  0.077 to myeloid cells 0.260), against 0.000 to 0.005 for a random grouping of the same cells; 3% to 33% among each
  fold's inner donors, and 18% to 48% on a subsample of each fold's training cells. With the protein (the encoder's
  mean, m_q) the share is above the null's, m_q on the model's own counts, in all 60 combinations of type, fold and
  cells (inner or training), and the null's share is below m_p's in all 60. Per inner donor, the mean move from m_p to
  m_q has a median norm of 0.68, against 0.33 on the null: 2.6 to 6.0 times the null's for the three largest upward
  shifts (300-2660, 301-1468 and 300-0221) and 1.4 times for 300-0469. The protein that move decodes to tracks the
  donor's mean PIT shift (Spearman 0.91), close to built in, since both set the donor's protein against its RNA
  prediction. Log RNA depth explains 3% to 18% of m_p within a type on the training cells (3% to 22% on the inner
  cells). At the donor level, on the training cells, it explains 18% to 38% of the spread of donors' mean m_p in B
  cells, 9% to 19% in endothelial cells, 7% to 18% in NK cells and 8% to 19% in T cells, against 2% to 8% by chance;
  it is about chance in fibroblasts (2% to 5%, against 3%) and a little above it in myeloid cells (4% to 7%, against
  2%). The z check's rerun on the current model was held until the decision; it ran on 2026-11-05 at my
  request (the entry of that date).
- 2026-11-02, the donor effect: where the inner donors' departures from their predictions come from, read from the
  checks so far. Labels: d 24 centered is the current model (`cvae_fixbg_combc_d24_w256_own0.1`); its donor table
  (`inner_cvae_fixbg_combc_d24_w256_own0.1/donors_inner.csv`) and each fold's `sample_scale.csv` are Alpine's, and
  what is computed from them on the Mac is debugging (`phase1/donor_effect_check.py`,
  `work/phase1/debug_donor_effect_cvae_fixbg_combc_d24_w256_own0.1/` with its `log.txt`; each inner cell counted once,
  and a donor's depth factor the median over its inner cells of ℓ_c over their type's median). λ = 0.1 is the run of
  that name under the current likelihood, before the per sample term, read by Mac debugging on 2026-10-30
  (`phase1/calibration_probe.py --combine`, section (d), committed in 52c70b5; its tables were not kept). The z check
  is the entry above.

  These data can't fully separate biology from handling. A donor here is almost always a single sample, so a donor
  effect is a difference between samples, from biology, handling or both.

  In z, from RNA alone, most of the donor separation is already there (the z check, λ = 0.1, Mac debugging). Part of
  it is RNA depth, which is largely technical, though it also reflects how much RNA a cell holds: at the donor level
  up to 38% of donors' mean RNA only z in B cells, against 2% to 8% by chance, about chance in fibroblasts and a
  little above it in myeloid cells. The rest could be biology or other handling. Prediction already uses what the RNA
  carries, so the misses are the part beyond it.

  In the protein, beyond what the RNA predicts, it leans technical, without settling it.
  - It is real, and larger than the model's own counts give, though on d 24 centered the sign test no longer separates
    the two: 16 of the 31 inner donors have their expressed pairs on one side (p < 0.01), against 24 of 31 on the
    model's own counts, which now draw one γ per sample (Alpine). The size still separates them: the donors' mean
    shift on expressed pairs has SD 0.116, against 0.065 (Alpine). On λ = 0.1, before the term, 18 of 31 against 1 of
    31 (Mac debugging).
  - Background and specific signal vary separately between samples. On d 24 centered a donor's mean shift on its
    unexpressed pairs follows its depth factor across the 31 inner donors (Spearman 0.95, Mac debugging) and is below
    0 in 22 of them, whichever way their expressed pairs go: 300-0469 at −0.10, whose expressed pairs run lowest
    (−0.22), and 300-0413 at −0.18, expressed +0.02 (Alpine). The expressed shift doesn't follow the depth factor;
    donors with a low one run somewhat high (Spearman −0.37, Mac debugging; λ = 0.1: −0.41 against the median log ℓ,
    Mac debugging). So the three largest upward shifts' unexpressed proteins moving the other way (expressed +0.22 to
    +0.25, unexpressed −0.06 to −0.11, Alpine) doesn't single them out. It points toward staining or capture, less
    strongly than it first read.
  - Depth explains part of the large shifts. On d 24 centered, a least squares line of the expressed shift on the log
    depth factor, one point per donor, takes the shifts' SD from 0.116 to 0.107 and accounts for 15% to 32% of the
    three upward shifts' departures from the donors' mean shift (+0.020): 300-2660 15%, 300-0221 22% and 301-1468 32%
    (Mac debugging). λ = 0.1's line, on the median log ℓ with its value as a share of the shift, gave about a quarter
    to a third (+0.07 to +0.09, Mac debugging); redone that way on d 24 centered, 26% to 34% (+0.06 to +0.09, Mac
    debugging).
  - Pool 7's samples may vary more than other pools', both ways. On d 24 centered it holds four of the six standouts
    (Alpine): the three largest upward shifts, 300-0221 (T + B), 301-1468 (OA, arthroplasty) and 300-2660 (T + F),
    from three disease groups, and 300-0149 (−0.18), one of the three largest downward shifts. Its eight inner donors'
    shifts have SD 0.16, against 0.02 to 0.13 in the other pools, where pools 2 and 3 hold the other two downward
    standouts (Mac debugging, from that folder's `donors.csv`). Those spreads mostly follow where the standouts sit,
    so they add little to the count. Three inner donors drawn at random share a pool 2.3% of the time (102 of the
    4,495 triples; inner donors per pool 1 to 7: 6, 4, 3, 3, 6, 2 and 8, with 300-0464 in pools 1 and 2; Mac
    debugging), but that was computed after the pattern was noticed, so it is a weak hint. Beside the three upward
    shifts, its other five inner donors run both ways, from −0.18 (300-0149) to +0.13 on d 24 centered (Alpine), as
    from −0.18 to +0.11 on λ = 0.1 (Mac debugging), so whatever happened touched some of its samples and not others.

  The tail check (d 24 centered, Mac debugging from Alpine's inner predictions; `notes/per_sample_protein_term.md`)
  points the same way. Cells with several expressed proteins above every predictive draw gather in the same three
  donors: 28% of 301-1468's inner cells, 26% of 300-0221's and 10% of 300-2660's. Their antibody counts run 1.6 to 2.7
  times their type's median while their panel RNA is about the same (1.0 to 1.2 times), and their low depth factor is
  their donors'. That leans away from doublets and from antibody aggregates, toward a donor level difference between
  background and specific staining, or biology. Leaving them out, for reading only, takes item 1 from 14 to 7 and item
  2 from 4 to 5.

  There is still room for biology.
  - A shift shared across a donor's proteins could come from biology that changes surface protein broadly without
    showing in the RNA, such as activation. Cell size fits poorly: bigger cells would carry more RNA, and the tail
    cells' panel RNA is about their type's (1.0 to 1.2 times); they would also bind more background, raising the depth
    factor, and these donors have a low one.
  - The repeat biopsies are the one handle within a donor: three donors, each with two samples from different visits,
    the original sequenced in pool 1 and the repeat in pool 2. Their log γ in d 24 centered's `sample_scale.csv`
    (Alpine), across the folds that train both samples: 300-0464, BRI-635 +0.16 to +0.17 and BRI-637R +0.19 to +0.23;
    300-0462, BRI-631 +0.25 to +0.28 and BRI-633R +0.44 to +0.54; 300-0251, BRI-627 +0.12 to +0.15 and BRI-629 −0.26
    to −0.33. Two training samples of the same fold differ by 0.19 to 0.21 at the median (Mac debugging). Two pairs
    keep their side of the average and one flips, so part of the scale may stay with the donor, but three pairs can't
    settle it, and BRI-633R (179 training cells) and BRI-637R (496) are small, so their γ is less certain. Visit and
    pool change together in all three pairs, so the two that keep their side do so across pools, and the flip could
    come from either.
  - Without repeat staining or spike-ins, these data can't settle it.

  For the model: the per sample scale γₛ absorbs one shared shift per training sample. A new donor has no γ of its
  own, so the model can widen its interval but not move it. The antibody depth factor, the one partial predictor of
  the shift, exists only on CITE-seq, so it can't set a new sample's γ on Xenium. Proposed on 2026-10-30, pending the
  project lead: if the per sample term is adopted, the main Xenium intervals leave out τ under the technical reading,
  with τ widened intervals reported beside them.
- 2026-11-05, the conformal contest (`logs/synatlas_p1_conformal_35266116.out`, from f521185's code pack;
  `conformal_cvae_fixbg_combc_d24_w256_own0.1/`). The design is in `notes/conformal_calibration.md`, whose method,
  entries, items and pick rule were committed in 96dc60b before the full contest's results were read (the note
  describes the laptop preview and the crash check that came before). On d 24 centered's inner donors only, at the
  default settings (cuda, all five folds, B 100, the τ grid 1.0 to 2.0, 20 cells per type, seed 0; 1,335 s). Each
  fold's inner cells, predicted again, matched every stored output exactly (44,360,008 entries). 27 RA inner donors,
  with 80 expressed pairs on their cells (78 on all 31). The calibrating donors per
  type, those with at least 20 cells counting each fold's cells: B cell 23, endothelial 23, fibroblast 26, myeloid
  26, NK 21 and T cell 26. Counting each cell once NK has 20, as 300-0529 qualifies only through its two folds (17
  cells, 34 entries). No round fell under 20. The exact PIT against the stored one: Pearson 0.963, with 67% of
  entries differing by more than 0.02 (the stored PIT carries 100 count draws' noise). Each entry calibrated on the
  other RA inner donors and scored on the one left out, every donor in turn, by exact PIT, over 80 expressed and 196
  unexpressed pairs:

  | Entry | Expressed below 85% | Above 95% | Unexpressed outside | Folds | Items 1 to 4 | Median width ratio |
  |---|---|---|---|---|---|---|
  | plain | 14 | 0 | 7 | 0.900 to 0.915 | fail | 1.000 |
  | CDF pooling | 1 | 0 | 2 | 0.893 to 0.912 | hold | 1.123 |
  | repeated subsampling | 0 | 80 | 196 | 0.976 to 0.982 | fail | 2.026 |
  | one τ rule | 6 | 7 | 8 | 0.909 to 0.925 | fail | 1.113 |

  The pick by the rule is CDF pooling, the only entry that meets items 1 to 4. Its one expressed pair below 85% is NK
  CD314 (0.848); plain's 14 run from 0.722 (endothelial CD144) to 0.846 (fibroblast CD90). Its two unexpressed pairs
  outside are myeloid CD314 (0.829) and fibroblast FR-beta (0.8497). Beside the items, for information: donor
  weighted, the expressed pairs below 85% are 17 under plain, 0 under CDF pooling and under subsampling and 5 under
  the τ rule, and those above 95% 0, 0, 80 and 3. Each left out donor's coverage over its expressed pairs, lowest and
  median: plain 0.683 and 0.884, CDF pooling 0.719 and 0.902 (300-0221 lowest, then 300-2660 at 0.797 and 300-0502
  at 0.837), subsampling 0.882 and 0.980, the τ rule 0.734 and 0.904. The τ rule took 2.0, the top of its grid, in
  every round and on all donors. Plain under the other measures, on the RA donors (all 31 in brackets): by interval
  10 expressed pairs below 85%, 6 above 95% and 123 of 196 unexpressed outside (14, 4 and 124 of 198); by the stored
  PIT 14, 0 and 2 (15, 0 and 1); by exact PIT on all 31, 16, 0 and 3; and as the combined term's pass line scores it,
  on all 31, 14 of 78, 4 and 1, with folds at 0.926 to 0.942, as recorded. The Mac's debugging contest of 2026-11-04
  (the note) gave the same table and information. The method, the pick and the held out pass line are recorded in
  the main README's section "Conformal calibration: recorded".
- 2026-11-05, the z check rerun on d 24 centered (`cvae_fixbg_combc_d24_w256_own0.1`), held in the entries of
  2026-10-30 and 2026-11-02 until the decision and run now at my request (Mac debugging:
  `phase1/z_donor_check.py --views` from all five folds' `model.pt`, as committed with this entry, which names the
  model in the figures' titles and reads the PIT shifts from Alpine's
  `inner_cvae_fixbg_combc_d24_w256_own0.1/donors_inner.csv`; it ran with this change before the commit, and its
  diff is kept with `log.txt`, the tables and the 21 figures in
  `work/phase1/debug_z_check_cvae_fixbg_combc_d24_w256_own0.1/`; the figures are also kept out of git in
  `figures/z_check_cvae_fixbg_combc_d24_w256_own0.1/`). The cells are λ = 0.1's check's (both runs at seed 0 on the
  default inner split: each fold's inner donors and the same 30,000 training cells), and the four donors marked are
  the same, which are also d 24 centered's four largest mean PIT shifts (Alpine). With the term, the null's counts
  take one log γ per inner sample, drawn from N(0, τ²), and each training sample's fitted γ. Against λ = 0.1's
  check (the entry of 2026-11-02, Mac debugging; its share table as printed on 2026-10-30, which that entry's
  numbers come from, is kept beside the rerun as `lambda0.1_donor_share_of_z_2026-10-30.txt`):

  | | λ = 0.1, before the per sample term | d 24 centered |
  |---|---|---|
  | Donor share of z within a type, RNA alone (m_p), each fold's inner donors | 3% to 33% | 3% to 35% |
  | Same, fold 0's inner donors | 8% (T cells) to 26% (myeloid) | 7% (T cells) to 26% (fibroblasts) |
  | Same, training sample | 18% to 48% | 16% to 47% |
  | With the protein (m_q), the share above the null's | 60 of 60 | 58 of 60 |
  | Inner donors' median move from m_p to m_q | 0.68, null 0.33 | 0.68, null 0.41 |
  | The three largest upward shifts' move, times the null's | 2.6 to 6.0 | 2.1 to 5.1 |
  | 300-0469's move, times the null's | 1.4 | 2.0 |
  | Decoded move against the donor's mean PIT shift (Spearman) | 0.91 | 0.88 |
  | Log RNA depth's share of m_p within a type, training cells (inner cells) | 3% to 18% (3% to 22%) | 3% to 17% (2% to 23%) |
  | Log RNA depth's share of the spread of donors' mean m_p, B cells (chance about 3%) | 18% to 38% | 19% to 40% |

  - With the protein the donor share falls on the training sample, in 24 of the 30 rows of type and fold (it rises
    in T cells and in fold 4's B cells), and rises on the inner cells, in 23 of 30. The 2026-11-02 entry didn't
    record this comparison, but λ = 0.1's printed table has it: 24 of 30 on the training sample, the same rows, and
    20 of 30 on the inner cells, with one more tied at three decimals. So the fall on the training sample isn't the
    per sample term's doing.
  - The null moves more than before, a median of 0.41 against 0.33, since its counts now carry one γ per inner
    sample; 5 of the 31 inner donors move less than their null.
  - The two of the 60 where m_q's share is not above the null's are fold 1's inner B and T cells. Per dimension,
    m_q's share between the inner donors is above the null's on 21 to 24 of the 24 dimensions per fold.
  - The random grouping's share stays near 0: 0.000 to 0.008 on the inner cells, up to 0.033 on the training
    sample's smaller groups. At the donor level, log RNA depth explains 9% to 16% in endothelial cells, 8% to 19% in
    NK cells and 8% to 16% in T cells, against 2% to 8% by chance; it is about chance in fibroblasts (2% to 5%,
    against 3%) and a little above it in myeloid cells (4% to 7%, against 2%), as on λ = 0.1.

  So with the per sample term the picture is the one λ = 0.1 gave: most of the donor separation in z is already in
  the RNA alone, part of it RNA depth, and a new donor's protein still pulls z away from its RNA prediction, most in
  the same four donors.
- 2026-11-05, the conformal held out check (`logs/synatlas_p1_conformal_35268342.out`, its `.err` empty; from
  7968054's code pack with `--recorded 7968054`; `conformal_cvae_fixbg_combc_d24_w256_own0.1/heldout.csv` and
  `heldout_summary.json`, and goal 3 as written in `goal3_cvae_fixbg_combc_d24_w256_own0.1/`). Run once, on cuda at
  the contest's settings, after the guard found the record in 7968054 and both contest files' SHA256 as it lists
  them (`heldout_summary.json` repeats both). Each fold's held out cells, predicted again, matched every stored
  output exactly (270,422 cells, 87,075,884 entries; 708 s). The expressed pairs are one set from all 70 held out
  donors' measured CLR, as `goal3_report.py` defines it: 83 expressed and 193 unexpressed. The pass line is scored on
  the 43 held out donors that are not RA inner donors in any fold (166,591 cells); those with at least 20 cells per
  type: B cell 37, endothelial 40, fibroblast 39, myeloid 43, NK 33 and T cell 43 (of all 70: 60, 63, 65, 69, 53 and
  69).

  | Reading | Expressed below 85% | Above 95% | Unexpressed outside | Folds | Items 1 to 4 | Donors' coverage, lowest and median |
  |---|---|---|---|---|---|---|
  | pass line: the 43 donors, CDF pooling | 1 | 0 | 3 | 0.891 to 0.914 | hold | 0.774, 0.902 |
  | the 43 donors, plain | 12 | 0 | 15 | 0.902 to 0.922 | fail | 0.745, 0.889 |
  | all 70, CDF pooling | 0 | 0 | 0 | 0.894 to 0.908 | hold | 0.761, 0.905 |
  | all 70, plain | 11 | 0 | 2 | 0.903 to 0.913 | fail | 0.703, 0.887 |

  The pass line holds. Its one expressed pair below 85% is NK CD45(2D1) (0.825), and its three unexpressed pairs
  outside are all just over 95%: fibroblast CD141 (0.951), T cell CD163 (0.951) and fibroblast CD163 (0.954).
  Plain's 12 on the 43 run from 0.763 (endothelial CD144) to 0.8498 (endothelial CD141), and its 15 unexpressed
  pairs outside are all above 95% (0.9501 to 0.9594); on all 70, plain's 11 run from 0.752 (endothelial CD144) to
  0.844 (myeloid CD45(2D1)), and its 2 unexpressed pairs outside are NK CD144 (0.953) and T cell CD64 (0.954). The
  lowest donors over their expressed pairs: on the 43, 300-0310 (0.774) and 300-1881 (0.799) under CDF pooling, and
  300-1881 (0.745) and 300-0310 (0.754) under plain; on all 70, 300-0221, a calibrating donor, under both (0.761 and
  0.703). Donors below 0.80: on the 43, 2 under CDF pooling and 3 under plain; on all 70, 4 and 6. Goal 3 as
  written, on all 70 donors and the model's own ranges by interval: overall coverage 0.933 (0.929 to 0.937 per
  fold); 136 of 276 pairs inside 85% to 95%, 130 above (125 of them unexpressed) and 10 below (all expressed), so
  "most pairs" is not met; the PIT is close to flat in each type (distance from flat 0.039 to 0.052, outer bins
  17.5% to 20.3% against 20%); by randomized PIT, as information, 264 inside, none above and 12 below. The
  calibration doesn't change goal 3, which scores the model's own ranges.
- 2026-11-05, stage A's decision, mine (the project lead left it to me that day): stage A goes ahead
  with d 24 centered (`cvae_fixbg_combc_d24_w256_own0.1`), with new donors' ranges from the conformal calibration
  (the entries above). Item 1 of its own pass line stays failed as recorded (14 of 78, the entry of 2026-10-31), and
  the pass line is not changed. A fix replaces d 24 centered only if that fix, recorded in advance, passes the
  combined term's full pass line on the validation donors, item 1 included, with no parameter of the fix, such as τ,
  fitted or chosen on the validation donors (early stopping and the choice of d and λ on them, as in every run, are
  allowed); the held runs are then redone on it.
  Recorded in the main README's stage A section, "Decision (2026-11-05)", with the
  reason, what the two extra seeds report (accuracy only; the reported ranges stay the recorded run's calibrated
  ones) and the held commands as they would run: the seeds, then, once the checks of `inner_e500` are in, the stress
  test and the scores against totalVI. Nothing is submitted yet.
- 2026-11-06, d 24 centered's two extra seeds, as the stage A decision of 2026-11-05 records them, and their scoring.
  - **The runs:** seed 1 is `logs/synatlas_p1_cvae5_35274510*` and seed 2 `logs/synatlas_p1_cvae5_35274511*`, both
    from d9ca398's code pack on A100 80GB cards; their main `.err` files were empty and are not kept. Each trained all
    five folds with the recorded run's settings and its own seed (d 24, width 256, λ = 0.1, `--sample-term
    --center-gamma`), keeping epochs 23 to 45 (seed 0: 26 to 50).
  - **The stopping score's 5 fold mean:** seed 0 −135.151, seed 1 −135.219 and seed 2 −135.172. Per fold, seed 1 lies
    −0.19 to +0.03 from seed 0 and seed 2 −0.16 to +0.07. The inner share of negative own gene slopes is 2.1% and 2.8%
    (seed 0: 2.5%).
  - **What the seeds report, accuracy** (`seeds_combc/`, `logs/synatlas_p1_cvae_eval_35298778.out`, the same pack):
    each cell type's median within cell type Spearman over its expressed proteins varies across the three seeds with
    an SD of 0.001 (fibroblasts) to 0.008 (NK), against 0.065 (myeloid) to 0.134 (B cells) across the held out donors
    (`spread.csv`), so 1% to 10% of the donors' spread. The medians by type move by at most 0.016 across the seeds
    (NK). The scoring job's `.err` held only torch's warning that it can't initialize NVML (the job runs on a CPU
    node) and is not kept.
  - **Where:** the decision record names `final/`'s `spread.csv`. The same computation ran first in a folder of its
    own, `seeds_combc/`, since `final/` waits on the stress test.
  - **Information only:** the seeds' own 90% coverage and the folder's other tables. The reported ranges stay the
    recorded run's calibrated ones.
- 2026-11-06, the three checks of `inner_e500` that the entry of 2026-10-29 sets before the stress test and the
  scores against totalVI, run on Alpine with the main README's commands.
  - **Checks 1 and 2 (2026-10-29), passed:** each of the five folds of `donor_k5_inner_e500` has a `model_ref`, and
    each fold's log (array 34743672) shows scvi-tools 1.4.1 with torch 2.4.0+cu121 on CUDA, in the job's environment
    line and in `train_fold.py`'s own.
  - **Check 3 (read on 2026-11-06), not met:** the epochs in each fold's `history.csv`, counted as `evaluate.py`
    counts them. The query stopped under its 500 cap in every fold (folds 0 to 4: 425, 377, 360, 291 and 316
    epochs). The reference stopped under its cap in folds 1, 2 and 4 (450, 436 and 492) but reached it in folds 0
    and 3 (500), so in those two folds the cap ended its training, not early stopping on the inner validation donors,
    which the 500 epoch caps were set to ensure (the entry of 2026-10-21).
  - **The reference's validation curve** (read on 2026-11-06 from the same files: totalVI's own `elbo_validation`,
    which says nothing about the comparison). In folds 1, 2 and 4 the best epoch lies 45 before the end (405 of
    450, 391 of 436 and 447 of 492), so the early stopping patience is 45 epochs. In fold 0 the best is at epoch 475,
    25 before the cap, and in fold 3 at 495, 5 before it, so without the cap they would have stopped at epochs 520
    and 540 at the earliest. Over the 100 epochs up to its best, the best value improved by 0.67 in fold 0 and 1.28
    in fold 3, against 1.14 to 1.29 in the folds that stopped on their own; from one epoch to the next it moved by
    a median of 0.11 to 0.22 over the last 50 epochs.
  - **Next:** the rerun recorded in the next entry. The stress test and the scores against totalVI stay held, and
    none of them has been submitted.
- 2026-11-06, recorded before any comparison of the VAE with totalVI: totalVI on the inner split is rerun with 1,000
  epoch caps for the reference and the query, as `inner_e1000`, because check 3 of `inner_e500` was not met (the
  entry above). I decided this on 2026-11-06.
  - **The run:** `inner_e500`'s command but for the caps, the job's time and its logs (`train_fold.py --inner-split
    splits_donor_k5_inner.csv --max-epochs 1000 --query-epochs 1000`, seed 0, scvi-tools 1.4.1), on the 80 GB card
    for 8 hours, since 1,000 reference epochs alone take about 4 hours at about 15 seconds each (the main README).
    Its logs come here (`logs/synatlas_p1_totalvi_<array>_<fold>`). `train_fold.py` has not changed since
    2026-10-17, so no new code pack.
  - **Submitted** on 2026-11-06, before this record was committed, as array 35302756 from d9ca398's code pack, on
    A100 80GB cards (`logs/synatlas_p1_totalvi_35302756_<fold>`, which name both). Its five folds all finished that
    day, in 2:46 to 3:24 each; their `.err` files, the same in every fold, hold only the libraries' warnings. A
    second submission of the same command on 2026-11-11, array 35597058, stopped in every fold at `train_fold.py`'s
    guard, which refuses a fold that already holds a `predictions.h5ad`, before writing anything
    (`logs/synatlas_p1_totalvi_35597058_<fold>`, whose `.err` files give the refusal); the run folder is 35302756's
    alone.
  - **All five folds:** `evaluate.py` reads every fold of one run folder. In folds 1, 2 and 4 early stopping ended
    `inner_e500` under its caps, so for them the new caps change nothing in the rule.
  - **`inner_e500`** stays on Alpine as it is and is not the comparison's baseline, as with `inner` before it.
  - **Checks and hold:** the three checks are repeated on `inner_e1000`, check 3 against its 1,000 caps; if a fold
    reaches a cap, nothing is scored until I decide. The stress test and the scores against totalVI,
    phase 1's and `inner_e1000`, stay held until the checks are done and the submission is confirmed. In the stress
    test, `inner_e1000`'s thinned runs (`inner_e1000_thin_<slide>`, `--ref-model-from donor_k5_inner_e1000
    --query-epochs 1000`) take the place of `inner_e500`'s. The commands are in the main README's stage A section,
    "totalVI's rerun on the inner split (2026-11-06)".
- 2026-11-11, the three checks of `inner_e1000` (the entry above), on Alpine with the main README's commands: all
  three passed.
  - **Check 1:** each of the five folds of `donor_k5_inner_e1000` has a `model_ref`.
  - **Check 2:** each fold's log (array 35302756) shows scvi-tools 1.4.1 with torch 2.4.0+cu121 on CUDA, in the
    job's environment line and in `train_fold.py`'s own.
  - **Check 3:** the reference stopped at 572, 450, 436, 583 and 492 epochs in folds 0 to 4 and the query at 411,
    377, 360, 322 and 316, all under the 1,000 caps, so early stopping ended training in every fold; each fold's log
    has scvi-tools' early stopping message for both, after 45 epochs without a new best. Folds 1, 2 and 4 stopped at
    the same reference and query epochs as `inner_e500`. Folds 0 and 3 went on past 500 to 572 and 583, later than
    the earliest stops their `inner_e500` curves implied (epochs 520 and 540, the entry of 2026-11-06 on the three
    checks), and their queries, mapped onto the new references, stopped at 411 and 322 (`inner_e500`: 425 and 291).
  - **Next:** the stress test and the scores against totalVI, phase 1's and `inner_e1000`, once the submission is
    confirmed; none of them has been submitted.
- 2026-11-12, the stress test submitted as the main README's stage A section lists it, with my go-ahead of
  2026-11-12 after `inner_e1000`'s checks. Neither slide's profile existed on Alpine and no thinned run did, so the
  profile job runs first (35616743; `LABEL_KEY` unset, so each slide is compared whole with the whole reference) and
  every thinned run waits on it: phase 1's totalVI (`thin_<slide>`, arrays 35616745 for 100153F1S and 35616746 for
  PSRGEN_051_023PA4), `inner_e1000`'s (`inner_e1000_thin_<slide>`, 35616757 and 35616758) and the model's, loaded
  and not retrained (`cvae_fixbg_combc_d24_w256_own0.1_thin_<slide>`, 35616760 and 35616761). Before any score is
  read, each of the model's thinned folds' `gap.json` is checked against the recorded run's for that fold: the per
  sample term and its centering on, and the same number of training samples and the same τ (my condition,
  2026-11-12). The scores follow once every run is in and the check is reported.
- 2026-11-13, the model's ten thinned folds finished (35616760 and 35616761, on Alpine's clock between 01:34 and
  01:49, each in under 3 minutes; logs here). Each log shows d9ca398's pack, the 80 GB card, the model loaded from the
  recorded run's fold and not retrained (epochs 50, 40, 26, 38 and 26 in folds 0 to 4, each 15 epochs, the patience,
  before that fold's last epoch in `synatlas_p1_cvae5_35125339_fold<k>.out`) and all of the fold's held out cells
  predicted. The thinning reached the slide's median in every fold: 462 counts for 100153F1S (target 462) and 289
  for PSRGEN_051_023PA4 (target 290). Each `.err` holds only anndata's FutureWarning about `__version__`. A loaded
  model's log doesn't print the per sample term or τ, so the `gap.json` check still has to be run on Alpine. The
  held out summary line each log prints waits for the report with the check and the scores.
- 2026-11-13, the profile job and totalVI's twenty thinned folds finished too, all from d9ca398's pack:
  - **Profiles** (35616743, on a CPU node; its `.err` holds only torch's warning that it can't initialize NVML). For
    100153F1S, 565,194 of 566,756 cells have 10 or more transcripts, with a median of 462 transcripts and 341 genes
    per cell; for PSRGEN_051_023PA4, 273,376 of 279,529, with 290 and 230. Both slides match 5009 genes to the
    reference (6 unmatched).
  - **totalVI** (`thin_<slide>`: 35616745 for 100153F1S and 35616746 for PSRGEN_051_023PA4;
    `inner_e1000_thin_<slide>`: 35616757 and 35616758; logs here). Every fold ran on the 80 GB card, loaded its
    reference and wrote `predictions.h5ad`, in 7 to 10 minutes for `thin_<slide>` and 19 to 37 for
    `inner_e1000_thin_<slide>`. The thinning gave the same median counts as the model's (462 and 289), median genes
    of 337 to 342 against 341 for 100153F1S and 228 to 236 against 230 for PSRGEN_051_023PA4, and left at most 0.1%
    of cells short of their target depth. The `thin_<slide>` queries ran to the 100 epoch cap in every fold, as
    phase 1's own queries did (`results/phase1/README.md`); the `inner_e1000_thin_<slide>` queries stopped early,
    at 383, 345, 350, 460 and 228 of 1,000 epochs in folds 0 to 4 on 100153F1S and 317, 342, 372, 385 and 228 on
    PSRGEN_051_023PA4 (the last epoch in each log, the same as `baseline_epochs.csv` counts from `history.csv`).
    Each `.err` holds the same scvi-tools and Lightning messages and anndata's FutureWarning.
  - **Next:** the `gap.json` check, then the scores.
- 2026-11-13, the `gap.json` check, run on Alpine before any score was read (my condition of 2026-11-12):
  all ten of the model's thinned folds are the same as the recorded run's fold. `sample_term` and `center_gamma` are
  true in each, and `training_samples` and `tau` equal the recorded run's to every printed digit: 60, 60, 61, 60 and
  60 training samples and τ 0.19479359686374664, 0.2074977308511734, 0.20979245007038116, 0.211858868598938 and
  0.2057655304670334 in folds 0 to 4, for both slides.
  - **Scores,** submitted the same day as the main README's stage A section lists them, after `ls -d` showed all
    seven output folders free on Alpine (both scoring scripts write into a folder that already exists): the model
    against phase 1's totalVI (`compare_cvae_fixbg_combc_d24_w256_own0.1/`, 35654640) and against `inner_e1000`
    (`compare_inner_cvae_fixbg_combc_d24_w256_own0.1/`, 35654643); on thinned RNA against phase 1's
    (`compare_thin_<slide>/`, 35654644 for 100153F1S and 35654645 for PSRGEN_051_023PA4) and against `inner_e1000`'s
    (`compare_inner_thin_<slide>/`, 35654650 and 35654651); and the summary (`final/`, 35654676).
- 2026-11-13, the scores: six of the seven folders, copied here the same day (`final/` and the seven jobs' logs are
  not back yet), reported with the `gap.json` check above as I asked on 2026-11-12. All six score the same
  270,422 held out cells of 70 donors.
  - **Accuracy (goal 1), the pass criterion written before the first run** (main README): per cell type, the model
    minus totalVI in median within cell type Spearman over the proteins expressed in the type; the pooled statistic
    is the median over the six types, and the lower end of its 90% donor bootstrap interval (1,000 draws) must be at
    or above −0.03, with no cell type's difference below −0.04. **Passed against both baselines**
    (`noninferiority.csv`): against phase 1's totalVI, +0.043 (90% interval +0.024 to +0.056), the cell types from
    +0.011 (T cell) to +0.080 (endothelial); against `inner_e1000`, +0.021 (+0.006 to +0.033), the cell types from
    −0.001 (endothelial) to +0.066 (NK). Both intervals also lie above 0. Phase 1's totalVI ran to its 100 epoch
    caps in every fold, as recorded for phase 1 (`baseline_epochs.csv` flags each fold); `inner_e1000` stopped
    early in every fold, at the epochs its checks recorded.
  - **Stress test** (stage A's, which the main README reports as a starting point only): the same statistic on the
    held out RNA thinned to each slide, with totalVI given the same thinned RNA. The held out RNA's median panel
    counts were 1,074 to 1,302 per fold before thinning, and 462 on 100153F1S (target 462) and 289 on
    PSRGEN_051_023PA4 (target 290) after (the thinned runs' logs). Stage B's test asks the stage B model's 90%
    interval to lie above 0 for both slides; for stage A there is no pass line. All four intervals lie below 0:
    against phase 1's thinned totalVI, −0.032 (90% interval −0.050 to −0.012) on 100153F1S and −0.099 (−0.111 to
    −0.064) on PSRGEN_051_023PA4; against `inner_e1000`'s, −0.041 (−0.060 to −0.023) and −0.097 (−0.119 to
    −0.065). Every cell type's difference is below 0 in all four comparisons (−0.011 to −0.162). On thinned RNA the
    model ranks proteins within cell types below totalVI given the same RNA; the pooled difference on
    PSRGEN_051_023PA4 is 3.1 times that on 100153F1S against phase 1's totalVI and 2.4 times against
    `inner_e1000`'s. The `passed` column in these four folders compares with the default margin, −0.03, and guard,
    −0.04, since the stage A commands leave out `--margin 0`; neither is this test's line, and the interval doesn't
    depend on them.
  - **PSRGEN_051_023PA4's median: 290 here, 285 in the main README's stage B bins.** 285 is the median of
    Xenium's own transcript counts per cell over the 279,098 cells phase 2 keeps after its QC
    (`xenium_transcript_counts` in `PSRGEN_051_023PA4/imputed.h5ad`), which also gives the bins' 15% of cells under
    100 (15.2%). 290 is the thinning profile's (`profile_PSRGEN_051_023PA4.npz`, job 35616743): counts on the 5,009
    genes matched to the reference, over the cells of the slide's whole matrix with at least 10 (273,376 of 279,529;
    `xenium_profile.py`'s `--min-counts 10`). They differ mostly by that floor: without phase 2's 5,577 cells under
    10 transcripts (2.0%), its median is 291, the last transcript coming from the 6 genes the profile leaves out and
    the different cell sets (computed on the Mac from phase 2's output). On 100153F1S the floor drops 0.2% of cells
    and both read 462 (463 on phase 2's cells with the floor). The profile did not use the QC filtered cells, as the
    main README's simulated Xenium paragraph says it does: its log has no "cells kept from" line, which
    `xenium_profile.py` prints only with `--cells`, and the job file passes `--cells` only when
    `processed/anndata/<run>_qc_filtered.h5ad` exists, so it read every cell in the matrix. On Alpine no
    `*qc_filtered*.h5ad` exists anywhere under either slide's Xenium folder (`find`, 2026-11-13).
  - **The model's own summary line on thinned RNA** (each training log; information only): the overall 90% count
    coverage of held out ADT counts per fold is 0.887 to 0.912 on 100153F1S and 0.840 to 0.882 on
    PSRGEN_051_023PA4, against 0.929 to 0.937 for the recorded run on the full RNA (`synatlas_p1_cvae5_35125339.out`).
  - **Still to come:** `final/` (35654676), with the stress test's own summary and the seeds, and the logs of all
    seven jobs.
- 2026-11-13, `final/` (35654676) and the seven scoring jobs' logs (`logs/synatlas_p1_evaluate_<job>` for the six
  `evaluate.sbatch` jobs, `logs/synatlas_p1_cvae_eval_35654676`), copied here the same day. All seven ran from
  d9ca398's pack on CPU nodes, with the arguments of the main README's score commands.
  - **The six scoring logs** print the pooled line of each `noninferiority.csv` above. The three against phase 1's
    totalVI, on full and on thinned RNA, warn that it reached its epoch caps in all five folds, as recorded for
    phase 1. For the four thinned comparisons they print "margin −0.03: NOT met; guard −0.04: NOT met": that is the
    default margin and guard, not the stress test's line, as for the `passed` column. Each `.err` holds torch's
    warning that it can't initialize NVML (a CPU node) and two numpy "All-NaN slice encountered" warnings, the same
    in all six. These are untraced. They don't affect the four thinned comparisons, which the Mac reproduced without
    the warning (the next entry); the two full depth jobs (35654640 and 35654643) carry the same two warnings and
    weren't rerun on the Mac.
  - **`final/`:** the seeds' `spread.csv` is byte for byte `seeds_combc/`'s, so the seeds' result stands as recorded
    (58315a8). The stress test's own summary: the overall 90% count coverage of held out ADT counts per fold
    (`gap.csv`) is 0.887, 0.895, 0.909, 0.912 and 0.907 on 100153F1S and 0.840, 0.849, 0.880, 0.882 and 0.868 on
    PSRGEN_051_023PA4, against 0.932, 0.931, 0.937, 0.929 and 0.937 for the recorded run on the full RNA, the same as
    the training logs' summary lines; `gap.csv` also carries each thinned fold's `gap.json`, with the recorded run's
    τ and training samples. Per cell type, the median within cell type Spearman over the expressed proteins
    (`summary_by_run.csv`) runs from 0.364 (endothelial) to 0.605 (B cell) for the recorded run, 0.239 (endothelial)
    to 0.529 (B cell) on 100153F1S and 0.211 (NK) to 0.363 (fibroblast) on PSRGEN_051_023PA4. `selection.csv` makes
    no choice, since the runs are not one per setting. The job's `.err` holds torch's NVML warning and a pandas
    FutureWarning about concatenating empty or all NA entries (`evaluate_cvae.py` line 240).
- 2026-11-13, the stress test by depth bin, **computed on the Mac from Alpine's thinned predictions** (Mac debugging,
  at my request; nothing was trained or predicted on the Mac; `depth_bins_<run>/`,
  `phase1/stress_depth_bins.py`). The predictions of the six thinned runs and the two thinning profiles were copied
  from Alpine into `work/phase1/`. Each cell's panel transcripts after thinning are not stored, so each fold's
  thinning was redone as `train_cvae.py` did it on Alpine, with the same profile, code and seed. The check compares
  the stored summary report: the redone thinning's report (median counts and genes before and after, their targets,
  the share of cells short of their target depth and the share of genes without an efficiency) equals the one in the
  model's thinned predictions in all ten folds (`thinning_check.csv`). Over all cells the same statistic reproduces
  each of the four thinned comparisons' `noninferiority.csv` in its pooled point and every cell type's difference, to
  within 1e−16, and for 100153F1S against phase 1's totalVI also in its 1,000 draw interval. The bins are the panel
  transcripts per cell of the main README's goal 5 proposal (under 100, 100 to 249, 250 to 499, 500 and over), and
  each bin's statistic is the stress test's, with its 90% donor interval (1,000 draws) and the pooled test's expressed
  proteins from all held out cells. Every bin holds at least 2,000 cells from at least 10 donors (69 or 70). The all
  cells rows show Alpine's intervals:

  | 100153F1S | Cells | Against phase 1's totalVI | Against `inner_e1000` |
  |---|---|---|---|
  | under 100 | 13,550 | −0.075 (−0.110 to −0.030) | −0.082 (−0.113 to −0.037) |
  | 100 to 249 | 43,893 | −0.105 (−0.120 to −0.054) | −0.092 (−0.115 to −0.057) |
  | 250 to 499 | 90,827 | −0.056 (−0.071 to −0.022) | −0.064 (−0.076 to −0.025) |
  | 500 and over | 122,152 | −0.003 (−0.021 to +0.032) | −0.039 (−0.047 to −0.002) |
  | all cells | 270,422 | −0.032 (−0.050 to −0.012) | −0.041 (−0.060 to −0.023) |

  | PSRGEN_051_023PA4 | Cells | Against phase 1's totalVI | Against `inner_e1000` |
  |---|---|---|---|
  | under 100 | 36,831 | −0.084 (−0.120 to −0.051) | −0.086 (−0.110 to −0.047) |
  | 100 to 249 | 78,582 | −0.106 (−0.132 to −0.069) | −0.080 (−0.106 to −0.050) |
  | 250 to 499 | 97,534 | −0.077 (−0.102 to −0.054) | −0.077 (−0.120 to −0.053) |
  | 500 and over | 57,475 | −0.009 (−0.079 to −0.009) | −0.015 (−0.062 to −0.001) |
  | all cells | 270,422 | −0.099 (−0.111 to −0.064) | −0.097 (−0.119 to −0.065) |

  - **Where the gap sits:** not only in the shallowest cells. In all four comparisons every bin under 500
    transcripts has its interval below 0, and the gap is largest at 100 to 249 in three of the four (on
    PSRGEN_051_023PA4 against `inner_e1000` it is largest under 100, −0.086 against −0.080). At 500 and over the gap
    is smaller, and only 100153F1S against phase 1's totalVI has an interval including 0.
  - **The slides' depth mix:** against phase 1's totalVI, weighting each bin by its cells gives about −0.041 on
    100153F1S and −0.072 on PSRGEN_051_023PA4, against −0.032 and −0.099 over all cells, so by that rough measure
    the depth mix accounts for roughly half of the difference between the slides. Against `inner_e1000` the same
    measure gives −0.058 and −0.066, against −0.041 and −0.097 over all cells, about a seventh of the difference.
    Ranking all depths together goes opposite ways on the two slides: on 100153F1S the all cells gap is smaller than
    the weighted bins, on PSRGEN_051_023PA4 larger than every bin but 100 to 249 (against `inner_e1000`, larger
    than every bin). The statistic isn't a weighted average of the bins, so this is a reading.
  - **Cell types:** a cell type with fewer than 50 cells in a bin drops out of it: endothelial in every under 100
    bin, NK in PSRGEN_051_023PA4's 500 and over, so those bins' medians are over five cell types
    (`depth_bins_by_type.csv`). In PSRGEN_051_023PA4's 500 and over against phase 1's totalVI the five run from
    −0.090 to +0.086, and the point, −0.0095 to four decimals, sits just below the interval's upper end, −0.0092;
    that interval is read loosely.
  - **Query epochs, for information** (the logs and `history.csv`): phase 1's thinned totalVI ran its query to the
    100 epoch cap in all 10 folds (35616745 and 35616746, 100 of 100 in each); `inner_e1000`'s thinned query stopped
    early in all 10 (35616757 and 35616758), at 383, 345, 350, 460 and 228 of 1,000 epochs in folds 0 to 4 on
    100153F1S and 317, 342, 372, 385 and 228 on PSRGEN_051_023PA4, each log ending its query with scvi-tools' early
    stopping message.
- 2026-11-23, the pass lines of goals 2 and 4, written into the main README's pass criteria after stage A's results
  and committed with this entry. Seen before they were written: the model against own gene RNA on the 67
  combinations (talk slide 4, `figures/talk/slide4_accuracy` and `slide4_accuracy_detail`, made for the 2026-11-05
  group meeting and computed on the Mac from Alpine's held out predictions: the model ahead in 62 of the 67, and the
  medians over the six types 0.53 against 0.31), each cell type's within cell type Spearman (stage A's accuracy
  result) and the comparison with totalVI (goal 1). Not read before the commit, in `compare_<run>/` and
  `compare_inner_<run>/`: the model against the state means and the neighbor mean, against the type mean across all
  cells, and its within state Spearman; neither folder's `summary.md` was opened. To write the lines, those folders'
  files were opened for column and method names only, to count what the lines use (83 expressed combinations, 67 of
  them with own gene RNA, and 76 states with at least 50 held out cells), and for a check that printed no score: the
  two folders hold the same values for the model, own gene RNA, the type mean and the state mean, and different ones
  for `state_mean_pred`, the neighbor mean and totalVI, which come from each totalVI run's latent. Goal 4's two
  parts and the neighbor mean's interval need donor bootstraps the committed scores don't have; they will run on
  Alpine from a script and a code pack made after this record.
- 2026-11-24, the plan to check the proposed robustness check's limit of −0.04 against chance, written on
  2026-11-24 before the check ran: first into `notes/robustness_check_proposal.md` (uncommitted), then moved here the
  same day at my request, while the check was running and before its result was read. The plan is as it
  was written there; only the checks, from the script's docstring (also written before the run), are added. Mac
  debugging, `phase1/guard_noise.py`, from Alpine's saved predictions. The main test's −0.03 margin was set from
  the test's chance noise (`phase1/margin_noise.py`); this does the same bin by bin, for the limit on each bin's
  difference.
  - **Data:** the stress test's thinned predictions on the held out donors (stage A's model, `<run>_thin_<slide>`,
    and totalVI on the same thinned RNA, `inner_e1000_thin_<slide>` and phase 1's `thin_<slide>`), each slide
    separately, each cell's depth after thinning rebuilt as `phase1/stress_depth_bins.py` rebuilds it.
  - **Chance:** 1,000 resamplings of the 70 held out donors (seed 0), the same donors for every bin, slide and
    baseline in a resampling. In each, every bin's statistic is recomputed as the stress test computes it; a bin's
    resampled values, centered at their mean, are what a model tied with totalVI would show there
    (`metrics.tied_pass_rate`'s reading).
  - **Bins:** each slide's four depth bins, and eight with the four mixing bins added. Stage A's RNA has no mixing,
    so the mixing bins are imitated: each cell goes at random into one of four bins of equal size, and, as a
    bracket, into four bins of the sizes of that slide's depth bins (the smallest then 5% of the cells on 100153F1S
    and 14% on PSRGEN_051_023PA4). A bin counts with at least 2,000 cells from at least 10 donors.
  - **Reported,** for one slide's four bins, its eight (either imitation) and both slides together (eight and
    sixteen bins): the share of resamplings in which a tied model falls below −0.04 in at least one counted bin, and
    the limit closest to 0 that a tied model clears in every bin 80% of the time, rounded away from zero to the next
    0.005 (`margin_noise.py`'s power and rounding). The main test asks its interval's lower end to clear the margin
    (`metrics.margin_for_power`); the limit asks only the bin's difference, so its 80% limit is the 20th percentile
    of a tied model's lowest bin. Against both versions of totalVI; the noisier one (the lower 80% limit) decides,
    as `margin_noise.py`'s rule takes the noisier pair.
  - **Checks:** each depth bin's difference must reproduce `depth_bins_<run>/depth_bins.csv`, and so must the 90%
    intervals of the depth bins holding all 70 donors (the same resamplings); otherwise the script stops.
  - **Reading, written before the run:**
    - a tied model clearing −0.04 in every bin at least 80% of the time: the limit asks no more than the margin's
      standard, and −0.04 stands;
    - less often: −0.04 would fail a model as good as totalVI more often than that standard allows; the 80% limit is
      what the same standard gives, and the choice between it, fewer bins and another rule is the project lead's;
    - the limit applies on both slides, so the both slides numbers say how often a tied model fails somewhere in the
      whole check, and one slide's say it for that slide alone;
    - the eight bin numbers rest on imitated mixing bins, and are to be redone once stage B's round 2 sets the real
      mixing.
  - **Limits:** stage A's model is behind totalVI on thinned RNA. Only the spread of its differences is used, not
    their level, but a model as good as totalVI could have a somewhat different spread. Not a reported number.
- 2026-12-01, the result of that check (the plan above), written after its rerun. The result was first read on
  2026-11-24, when the note to the project lead got its one sentence. That run's files were lost to the Mac's /tmp
  cleanup; the check was rerun on 2026-11-30 with the same code, inputs and seeds, and all 18 families came out as the
  first run's log printed them. Mac debugging, not a reported number, as the plan says; the files are in
  `work/phase1/debug_guard_noise_cvae_fixbg_combc_d24_w256_own0.1/` (`families.csv`, `bins.csv`, `draws.npz`,
  `log.txt`).
  - **Checks:** passed. The depth bins' differences, and the 90% intervals of the 14 depth bins holding all 70
    donors, reproduce `depth_bins.csv` (largest difference 1.4e−17).
  - **How often a tied model falls below −0.04 in at least one tested bin**, against phase 1's totalVI and
    `inner_e1000`:
    - one slide's four depth bins: 6.2% and 5.0% on 100153F1S, 6.4% and 4.1% on PSRGEN_051_023PA4;
    - one slide's eight bins, with the equal mixing bins (with the bracket in brackets): 6.3% and 5.0% (6.5% and 5.3%)
      on 100153F1S, 6.9% and 5.1% (7.1% and 4.9%) on PSRGEN_051_023PA4;
    - both slides together: 12.0% and 8.6% over the eight depth bins, 12.6% and 9.6% over all sixteen (12.8% and
      9.6%).
  - **The 80% limits,** exact and rounded away from zero to 0.005, against phase 1's totalVI and `inner_e1000`:
    - one slide's four depth bins: −0.0295 (−0.030) and −0.0272 (−0.030) on 100153F1S, −0.0296 (−0.030) and −0.0288
      (−0.030) on PSRGEN_051_023PA4;
    - one slide's eight bins: −0.0298 (−0.030) and −0.0276 (−0.030) on 100153F1S, with the bracket −0.0302 (−0.035)
      and −0.0280 (−0.030); −0.0310 (−0.035) and −0.0305 (−0.035) on PSRGEN_051_023PA4, with the bracket −0.0310
      (−0.035) and −0.0307 (−0.035);
    - both slides together: −0.0354 (−0.040) and −0.0331 (−0.035) over the eight depth bins; −0.0359 (−0.040) and
      −0.0339 (−0.035) over all sixteen, with the bracket −0.0361 (−0.040) and −0.0342 (−0.035).

    Phase 1's totalVI is the noisier baseline in every family, so it decides.
  - **Reading, the plan's first:** in every family a tied model clears −0.04 in every bin at least 80% of the time (at
    least 87%, the lowest being both slides' sixteen bins with the bracket, against phase 1's totalVI (87.2%)), so the
    limit asks no more than the margin's standard and −0.04 stands. Over both slides the rule's own limit rounds to
    −0.040, and one slide's to −0.030 or −0.035.
  - **On the mixing bins,** the plan's caveat: the imitated mixing bins vary less from resampling to resampling than
    the depth bins (SD 0.010 to 0.018, against 0.014 to 0.025, the under 100 bins the most), since a random bin holds
    cells of every depth. Real mixing bins that gather shallow cells could vary more; the eight and sixteen bin
    numbers are to be redone once stage B's round 2 sets the real mixing.
- 2026-12-02, stage B's round 1 (`notes/stage_b_simulator.md`, run `cvae_fixbg_combc_sim1_d24_w256_own0.1`): a
  development run scored on the inner validation donors against stage A's model, with no held out donor and no
  totalVI, as the project lead agreed (decision 5; I reported it on 2026-12-01). All four jobs ran on Alpine
  from 3e23e48's pack, on 2026-12-01 by Alpine's clock. On 2026-12-02 the checks were read before any score, then the
  scores. The outputs and logs were copied here the same day in one OnDemand download, whose SHA256 matched
  Alpine's, and each fold's `gap.json` and the profile job's JSON files in a second, each file's SHA256 checked on
  Alpine against the copy here.
  - **Jobs:**
    - **Stage B's profiles, 36674382** (`stage_b_profile.sbatch`, CPU node c3cpu-c11-u11-1): each slide's cells,
      matched types with their medians, u (0.0610 and 0.1087), the cells left out, and the jitter rule's σ of 0.224,
      which rounds to the settled 0.22, all as on the Mac to the last digit (the job's log, and its JSON files in
      `stage_b_round1/`, against `work/phase1/debug_stage_b_round1/`). The profiles' arrays are the Mac's too: content
      hashes `ebe28f4b607da622` and `80de8d1982d507c1`, from a one line check (SHA256 over each array's name, dtype,
      shape and bytes, first 16 digits) run on Alpine by me and on the Mac on 2026-12-01, whose output is in no
      file here. The `.npz` files' SHA256 differ (`999d2f6f3b9f…` and `a4b7cc578092…` on Alpine, in `summary.json`;
      `4e069412d185…` and `20d8ebb59e51…` on the Mac, computed there on 2026-12-01), probably from the numpy versions
      (2.3.5 in the jobs' environment, as that check printed, and 1.26.4 on the Mac). The `.err` holds torch's NVML
      warning (a CPU node).
    - **Training, first try, 36691475:** stopped at setup on c3gpu-a9-u31-1 before any fold started, as `config.sh`
      found no `gene_panel.json`. The panel files were in place (my `ls` before the resubmission,
      2026-12-01), and the resubmission found them on the same node with nothing changed, so the cause is untraced.
      Its scoring job, 36691504, was cancelled (`squeue` and `scancel`, 2026-12-01).
    - **Training, 36709675:** `train_cvae_folds.sbatch` with `--gres=gpu:a100_80gb:1 --time=4:00:00
      --cpus-per-task=20 --mem=64G` (its submission line, 2026-12-01; sacct's AllocTRES shows the CPUs, card and
      memory) and d 24 centered's settings plus `--simulate profile_stageb_100153F1S.npz
      profile_stageb_PSRGEN_051_023PA4.npz --sim-threads 3 --skip-held-out` (σ at its default, 0.22): five folds on
      one A100 80GB PCIe on c3gpu-a9-u31-1, 1 h 53 min by sacct, its GPU log running from 21:11 to 23:02. Alpine
      allows at most 21 CPUs per 80 GB card (sbatch refused 32 on 2026-12-01), hence 20 CPUs and three draw threads
      per fold. Memory peaked at 47 GB (sacct's MaxRSS), above the job file's own 40 GB; the GPU held at most 16,466
      MiB and was busy 91% of the time.
    - **Scoring, 36709709:** `compare_inner_models.sbatch --run cvae_fixbg_combc_sim1_d24_w256_own0.1`, queued
      behind 36709675 with afterok (its submission line, 2026-12-01); the same node and card, 50 min by sacct, its
      GPU log running from 23:03 to 23:53. Alpine gave it 13 CPUs for the 8 asked (sacct's AllocTRES), likely to
      match its 48 GB. The bootstrap took 42 of its 50 minutes, on the CPU (the GPU was busy in 40 of 594 samples).
  - **Checks, read before any score: all passed.**
    - Each fold's `gap.json` (`stage_b_round1/fold<k>_gap.json`) is as round 1 needs: the sample term and its
      centering set, 60 training samples (61 in fold 2), τ reported, the simulator's block present, the held out
      predictions skipped and no `predictions.h5ad`.
    - One simulator in every fold: σ 0.22 and the profile job's two files, by SHA256.
    - The settings are stage A's apart from the simulator's (each fold's `model.pt` arguments).
    - Stage A's full depth predictions, made again on cuda by the scoring's code, equal its stored
      `inner_predictions.h5ad` in all 44,773,300 entries.
    - Batches were built on the GPU with the same bits as the host path, and in every fold no value differs after the
      stopping draw (the training logs) or after the first training draw (`gap.json`).
    - The draws: training made one draw per epoch (72 to 106 per fold) from seed 0 + 1000 × fold + 2, and the
      stopping draw came from 0 + 1000 × fold + 1. The ranges here cover the two draws each `gap.json` records, the
      stopping draw and the first training draw of each fold (10 in all); the training logs print only the stopping
      draw's shares of cells and median kept totals. 49.6% to 50.4% of cells per slide; Unassigned targets for 5.8% to
      6.4% of the cells drawing 100153F1S (u 6.1%) and 10.7% to 11.4% of those drawing PSRGEN_051_023PA4 (u 10.9%);
      jitter SD 0.218 to 0.226; at most 1.1% of cells short of their target; median kept totals 446 to 456 and 281 to
      287, within 2 of their targets.
    - Fold 0's stopping draw and first training draw: the per slide values of their reports in `fold0_gap.json`
      (shares of cells, Unassigned shares, jitter SD, shares short of target, median kept and target totals) and the
      efficiency's 5th and 95th percentiles equal those in the Mac smoke test's `gap.json`
      (`work/phase1/debug_stage_b_round1/`) to the last digit, compared on 2026-12-02. The per type medians were not
      compared.
    - The scoring thinned with stage A's profiles, the stress test's files (`summary.json`: SHA256 `d055f3a8510c…`
      and `bf1725f68df3…`, those of the copies brought to the Mac on 2026-11-13 for the depth bins, computed there on
      2026-12-02): medians 461 to 462 (target 462) and 288.5 to 290 (target 290), at most 0.33% of cells short of
      their target. Fold 0's rows of `thinning.csv` equal the Mac smoke test's (`work/phase1/debug_stage_b_round1/`)
      to the last digit, compared on 2026-12-02.
  - **Training:** every fold stopped 15 epochs after the epoch it kept, 80, 73, 65, 90 and 56, and every training
    `.err` is empty. τ 0.128, 0.133, 0.135, 0.125 and 0.143. The share of negative own gene slopes on the inner
    validation donors is 0.023, 0.020, 0.020, 0.032 and 0.020 at full depth and 0.023, 0.022, 0.021, 0.031 and 0.018
    on the stopping draw. Stage A's, from `final/gap.csv`: kept epochs 50, 40, 26, 38 and 26, τ 0.195, 0.207, 0.210,
    0.212 and 0.206, and negative own gene slopes 0.027, 0.024, 0.022, 0.033 and 0.019 at full depth. After the
    first, each training draw was made during the epoch before it, in a median of 45 to 51 s per fold (`gap.json`)
    against epochs of a median 62 to 72 s (the training logs), and the median wait for a draw was 0 s (`gap.json`);
    round 2's extra steps could change that.
  - **Result,** round 1 minus stage A on the same cells, goal 1's statistic: the median over the six types of each
    type's difference in median within cell type Spearman over its expressed proteins, with its 90% donor bootstrap
    interval (1,000 draws). 137,764 cells, 35 donor and fold entries from 31 donors, 78 expressed pairs.
    - Thinned to 100153F1S: +0.072 (90% interval +0.052 to +0.083), above 0.
    - Thinned to PSRGEN_051_023PA4: +0.082 (+0.068 to +0.107), above 0.
    - Full depth: +0.011 (−0.008 to +0.017), no clear difference.
  - **Reading, the note's first case** ("What round 1's result would mean", written before the run): thinned above 0
    on both slides and full depth not below 0, so training at Xenium depth helps on thinned RNA, with no clear cost
    at full depth.
  - **By cell type** (`by_type.csv`; information, since the reading uses the median over the types): thinned, every
    type's interval lies above 0 on both slides, from +0.039 (fibroblast, +0.015 to +0.080) to +0.129 (endothelial)
    on 100153F1S and from +0.025 (B cell, +0.016 to +0.081) to +0.133 (endothelial) on PSRGEN_051_023PA4. At full
    depth, myeloid's lies below 0, at −0.062 (−0.093 to −0.037); fibroblast reads −0.055 (−0.063 to +0.023), and the
    other four types' intervals include 0 (B cell +0.021, endothelial +0.023, NK +0.043, T cell +0.001).
  - **Limits, as the note sets them:** both models stopped on these donors, each on its own version of their RNA, so
    each comparison leans a little toward the model that stopped on RNA like the RNA scored: round 1 when thinned,
    stage A at full depth. 27 of the 31 inner donors are held out donors of another fold (the note's "One overlap"):
    developed on here, they also count in stage B's held out test, and decision 7's report of that test on the 43
    held out donors that are never inner donors is free of the overlap. totalVI is not in round 1, so these numbers
    don't say whether stage B closes the stress test's gap to totalVI; that is the held out stress test's question,
    for round 2's model (decision 4).
  - **Next, by the note:** round 2's mixing calibration and the line of the check against real Xenium go into the
    note before round 2 runs; goal 5's numbers, with the project lead, come before round 2's model meets the held
    out donors.
  - **Files:** `inner_compare_cvae_fixbg_combc_sim1_d24_w256_own0.1/`; the four jobs' logs in `logs/`
    (`synatlas_p1_profile_b_36674382`, `synatlas_p1_cvae5_36691475`, `synatlas_p1_cvae5_36709675` with its five
    folds' logs and `_gpu.csv`, `synatlas_p1_inner_cmp_36709709` with `_gpu.csv`); and `stage_b_round1/`, each
    fold's `gap.json` and the profile job's three JSON files. The fold models, the profiles' `.npz` files and
    `inner_compare.h5ad` stay in the work folder on Alpine.
- 2026-12-02, the rule for a meaningful and stable cell type and protein pair, written before any table or figure
  that groups pairs by it. It follows the project lead's answers for the per protein work, as I reported
  them: per protein means within each cell type; both the model's Spearman per protein per cell type and each gene's
  own RNA against its protein per cell type; and "biologically meaningful and stable" defined from the data.
  - **The rule:** a pair is meaningful and stable when both of these hold.
    - **Expressed in the type:** the type's mean measured CLR is at or above the protein's overall mean, over the
      held out cells pooled across folds. This is `phase1/evaluate.py`'s definition (`expressed_mask`), on AMP's
      values, the evaluation's truth.
    - **Stable:** on the held out cells of the type, each cell's ADT counts for all 58 antibodies are split in two at
      random (binomial, p = 0.5, seed 0), and each half is transformed as below. The Spearman r between the halves is
      taken within the type, over its held out cells pooled across folds, and corrected to full counts with
      2r / (1 + r) (for a Spearman, approximately). That is the pair's reliability, and the pair is stable when its
      floored reliability (below) is at least 0.5. A second split, with seed 1, is reported beside the first to show
      that the split doesn't matter.
  - **The ceiling:** the square root of the reliability, an upper bound (for a Spearman, approximately) on the best
    within type Spearman any method could reach against the truth. The split removes counting noise only. Anything
    else that reaches both halves (nonspecific binding, a cell's capture of an antibody) counts as signal although
    RNA can't predict it, so the real ceiling can only be lower. A reliability at or below 0 gives a ceiling of 0,
    and a pair whose floored reliability is at or below 0 is not stable. The ceiling is reported from both
    reliabilities; the tables use the floored one's, with the plain one's beside it.
  - **The transform is a stand in.** The truth (`obsm["protein_clr"]`) is AMP's
    `qc_protein_CLR_normalized_filtered_matrix_2023-03-12.rds`, copied unchanged.
    - AMP's notes (github.com/immunogenomics/RA_Atlas_CITEseq) name two steps: a CLR, then the removal of background
      with a global Gaussian mixture model. A commented out line in their code points to the per cell CLR
      (`singlecellmethods`' cellCLR). The background step's code isn't published.
    - No version tested from the counts rebuilds the file (Mac debugging, `work/phase1/debug_clr_check/`,
      2026-12-02). Each form of the per cell CLR, over the 58 antibodies, was tested as follows:
      - **The current form,** log1p(x / exp(the cell's mean of log1p(x))), was tested:
        - alone;
        - with a constant per antibody, also within each sequencing pool and within each sample;
        - with a free normalizer per cell and a constant per antibody;
        - with a constant per cell;
        - with a shift and scale per antibody, which rebuilds 34.6% of entries and AMP's zeros in 73.9%.
      - **The older form,** log1p(x) minus the cell's mean of log1p(x), was tested with a shift and scale per antibody
        (which includes a constant per antibody). It rebuilds 47.4% of entries and AMP's zeros in 86.5%.
      - **Not tried:** a shift and scale per antibody within each sample or pool.
    - **The stand in is the older form,** over the half's 58 antibodies. It was chosen because it is the closer of
      the two forms to AMP's file (47.4% against 34.6% of entries, and 86.5% against 73.9% of zeros), a choice made
      before any reliability was computed.
      - These tests could not confirm either form as AMP's step 1, so it is a stand in, not the truth's transform.
      - A shift and scale per antibody would not change a within type Spearman, so the stand in has none.
  - **The floored stand in.** AMP's file holds every zero count, and 54.7% of the positive counts, at 0, its lowest
    value, so the truth ties many cells at the bottom. In the older form, a zero count is neither 0 nor always among a
    type's lowest values. So in each half, within each pair:
    - every zero count goes to the floor first;
    - then the lowest remaining values go to the floor, until the share of the type's held out cells that AMP's file
      holds at 0 for that protein is reached, ties at the cut broken at random with the split's seed;
    - a half whose zero counts already reach that share gets nothing more;
    - the floor is one value below all the others in the type, so the floored cells tie at the bottom as AMP's zeros
      do. The older form has values below 0, so a floor at 0 would not be the lowest.

    Both reliabilities, plain and floored, are reported; the groups use the floored one.
  - **Each stand in's distance from the truth:** per pair, the within type Spearman between the stand in at full
    counts and AMP's values, and the same for the floored stand in.
  - **Nonspecific binding** shared by both halves counts as reproducible: an antibody that sticks to a cell type, or
    a cell that binds more of every antibody. The expression part only partly guards against it, since nonspecific
    binding can also lift a type's mean above the protein's overall mean.
  - **Groups:** meaningful and stable (both hold), expressed but not stable, stable but not expressed, and neither.
  - **Then:**
    - the script and its test, debugged on the Mac;
    - the reported numbers from an Alpine CPU job with both seeds, the script reviewed by me before its code pack.
      The same job computes own gene RNA against protein within each type for CD127, CD24, CD45(2D1), CD69 and
      HLA-DR, from AMP's full transcriptome (IL7R, CD24, PTPRC, CD69 and HLA-DRA), marked as not on the Xenium
      panel. CD45RA and CD45RO have none, since gene counts can't separate the isoforms;
    - the tables and figures, from that job's output.
- 2026-12-03, the per pair reliability of the measured protein, by the rule above (2026-12-02), from Alpine. Job
  36734622 (`slurm/protein_reliability.sbatch` with its defaults: seeds 0 and 1, stable at 0.5, at least 50 cells per
  type) ran cdad633's pack on CPU node c3cpu-c9-u26 on 2026-12-02, 23:49 to 23:53 by its files' times on Alpine, in
  226 s by the script's own clock (`summary.json`). Its outputs and both logs came here on 2026-12-03 in one OnDemand
  download (`protein_reliability_results.tar.gz`, SHA256 `7b8ed1e5d2aa…`), and on Alpine I checked the bundle
  and each of its seven files with `sha256sum -c` against the copies here.
  - **Checks, read before any number: all passed** (`checks.json` and the job's `.out`).
    - The job ran cdad633, as the pack's `CODE_VERSION` says.
    - AMP's file and `ref_panel.h5ad` hold the same cells in the same order, and the 270,422 held out cells, in 5
      folds, number per type as the check table's `n_cells` (27,323 B cells to 87,703 T cells).
    - The expressed flags equal the committed check table's
      (`compare_cvae_fixbg_combc_d24_w256_own0.1/spearman_by_type.csv`) in all 276 pairs, and the own gene RNA of the
      234 pairs with a panel gene equals its `rna` rows exactly (largest difference 0).
    - The inputs are the files the Mac debugging run read, by SHA256 (`summary.json`, against
      `work/phase1/debug_protein_reliability/summary.json`): `ref_panel.h5ad` `c48cef8601b3…`, AMP's h5ad
      `b84d1b2d2724…` and the check table `5e3de5745824…`, which I also found in Alpine's checkout.
    - Every pair has a floored reliability: no half came out constant.
    - The `.err` holds torch's NVML warning (a CPU node).
  - **Against the Mac debugging run** (`work/phase1/debug_protein_reliability/`, compared on 2026-12-03):
    `reliability.csv` is identical byte for byte. `own_gene_full.csv` differs in one Spearman, Myeloid HLA-DR, by
    1.1e-10 (0.3331989634965285 here, 0.3331989633835232 on the Mac), with numpy 2.3.5 in the job's environment
    (`summary.json`) and 1.26.4 on the Mac.
  - **Result** (`log.txt`, `reliability.csv`, `own_gene_full.csv`):
    - **Groups,** over the 276 pairs: meaningful and stable 80, expressed but not stable 3, stable but not expressed
      47, neither 146.
    - **Reliability,** median over the pairs: floored 0.468 with seed 0 and 0.471 with seed 1; plain 0.501 and
      0.506. Ceilings run from 0.244 (T cell CD64, neither) to 0.996, and none is 0.
    - **Seed 0 against seed 1:** the floored reliabilities are at most 0.045 apart (median 0.0025), the plain at most
      0.037. The stable call differs in 2 pairs, both not expressed: Fibroblast CD163 (0.4931 with seed 0, 0.5004
      with seed 1) and T cell CD14 (0.4975 and 0.5010). So the 80 meaningful and stable pairs are the same with
      either seed.
    - **Expressed but not stable:** Fibroblast CD304 (floored reliability 0.295), Fibroblast CD56 (0.463) and T cell
      CD56 (0.489).
    - **Each stand in against the truth** within type, median over the pairs: 0.806, and 0.961 floored.
    - **Own gene RNA** from AMP's full transcriptome for the five proteins whose genes the Xenium panel lacks,
      median over the six types: HLA-DR (HLA-DRA) +0.428, CD127 (IL7R) +0.142, CD45(2D1) (PTPRC) +0.126, CD24
      (CD24) +0.049 and CD69 (CD69) +0.047.
  - **Files:** `protein_reliability/` (`reliability.csv`, `own_gene_full.csv`, `checks.json`, `summary.json`,
    `log.txt`) and the job's logs, `logs/synatlas_p1_reliability_36734622.out` and `.err`.
- 2026-12-03, the per protein tables (`per_protein_cvae_fixbg_combc_d24_w256_own0.1/`) and figures
  (`figures/per_protein_cvae_fixbg_combc_d24_w256_own0.1/`), **made on the Mac from Alpine's committed outputs**,
  with no new runs (`phase1/per_protein_tables.py`, whose `log.txt` says so in its first line). Nothing was trained,
  predicted or scored. Every Spearman and interval is from stage A's
  comparisons of 2026-11-13 (`compare_cvae_fixbg_combc_d24_w256_own0.1/`,
  `compare_inner_cvae_fixbg_combc_d24_w256_own0.1/`, `compare_thin_<slide>/` and `compare_inner_thin_<slide>/`), and
  each pair's reliability, ceiling and group from the reliability job (above). The model is stage A's,
  `cvae_fixbg_combc_d24_w256_own0.1`.
  - **Checks, before anything was written: all passed.** Each comparison holds the 276 pairs for each of its 7
    methods; the model's and own gene RNA's Spearman are the same in a comparison and its inner comparison; the
    flags and cell counts are the same in all six folders and, for the expressed flags and counts, in
    `reliability.csv`; own gene RNA is missing at full depth exactly for the five proteins off the panel and the two
    isoforms.
  - **`pairs.csv`, one row per cell type and protein pair (276):**
    - the flags `expressed_in_type`, `comet_overlap`, `mostly_intracellular` and `own_gene_on_panel`, with where the
      own gene RNA comes from;
    - the floored and plain reliability (seed 0), the ceiling, stable and the group;
    - at full depth and thinned to each slide, the within cell type Spearman of the model, phase 1's totalVI,
      `inner_e1000` and own gene RNA, each with its 95% donor bootstrap interval from its folder's `bootstrap_ci.csv`
      (percentile, 200 draws of the held out donors within each type: `evaluate.py`'s defaults, with which those jobs
      ran);
    - the model's Spearman as a share of the ceiling, at each depth. The ceiling is the measured protein's, so it is
      the same at every depth of the RNA.

    The own gene RNA of the five proteins off the panel is `own_gene_full.csv`'s, at full depth only and with no
    interval; CD45RA and CD45RO have none. Thinned to PSRGEN_051_023PA4, two pairs with a panel gene have no own gene
    RNA Spearman, Endothelial CD278 and NK CD21, as in that comparison's own table.
  - **`proteins.csv`, one row per protein (46):** the types where the pair is meaningful and stable and their number,
    and at each depth the median over those types of the model's Spearman and of its share of the ceiling, beside
    the model's Spearman across all held out cells (`spearman_overall.csv`; the columns `model_all_cells_<depth>`).
    That one pools the cell types, which can move it either way from the medians within type.
  - **Figures,** in `figures/per_protein_cvae_fixbg_combc_d24_w256_own0.1/`, drawn for a reader new to the project in
    the talk figures' words and colors: the model's within cell type Spearman per cell type and protein
    (`fig_model_spearman.png`) and the model minus `inner_e1000` (`fig_model_minus_inner_e1000.png`), each at full
    depth and both thinned depths; and the model's Spearman against each pair's ceiling (`fig_model_vs_ceiling.png`).
    The figures call the meaningful and stable pairs "judged" (outlined, the others gray), `inner_e1000` totalVI and
    the ceiling the best possible, an upper bound, so the model's shares of it are lower bounds ("at least"). They
    group the proteins by the judged cell type in which the largest share of cells carry them (the fewest at 0 in
    AMP's values), and give full depth's RNA counts per cell as the five folds' medians. Where totalVI does better they
    use purple, which color blind readers can tell from the model's green; the talk figures' raspberry would merge
    with it for deuteranopes.
  - **Numbers** (`log.txt`, `pairs.csv`):
    - Every protein is meaningful and stable in at least one type.
    - No pair's Spearman is above its ceiling, at any depth. Over the 80 meaningful and stable pairs, the median share
      of the ceiling is 0.575 at full depth, 0.475 thinned to 100153F1S and 0.344 thinned to PSRGEN_051_023PA4.
    - Over the same pairs, the model minus `inner_e1000` has a median of +0.025 at full depth (the model higher in 70
      of 80), −0.026 thinned to 100153F1S (higher in 22) and −0.079 thinned to PSRGEN_051_023PA4 (higher in 13).
    - Pooling the types puts the Spearman across all cells above the protein's median over its meaningful and stable
      types for 19 proteins at full depth and below it for 27 (25 and 21 thinned to 100153F1S, 31 and 15 thinned to
      PSRGEN_051_023PA4).
    - One meaningful and stable pair is near 0 for every method: B cell CD56, the model −0.016 (95% −0.110 to
      +0.078), phase 1's totalVI −0.058, `inner_e1000` −0.036 and own gene RNA +0.051, against a ceiling of 0.727.
      CD56 is the one antibody kept below the cut on η² across AMP's 77 clusters (0.12, under 0.2; the other 45
      pass), kept as a COMET protein (the main README's "The 12 antibodies left out", and
      `results/dropped_antibodies/antibodies.csv`). That fits the rule's caveat about nonspecific binding but doesn't
      test it.
- 2026-12-03, the plan for the per pair reliability of the 12 antibodies left out of the model, written before any
  number: information for a possible next model version, beside the main README's own gene check of the 12 ("The 12
  antibodies left out", 2026-10-22), which names CD161 and PD-L2 as candidates for one, with PD-L1 and CCR6
  borderline. **It changes nothing about the 46:** their reliability, flags, ceilings and groups
  (`protein_reliability/`, job 36734622), the per protein tables and figures (`per_protein_<run>/`,
  `figures/per_protein_<run>/`) and every stage A and stage B result stay as they are, and no stage A or stage B pass
  line or comparison uses the 12's numbers.
  - **The 12:** AMP's 58 antibodies less the model's 46, each with η² across AMP's 77 clusters below 0.2
    (`results/dropped_antibodies/antibodies.csv`): CD119/IFN-gamma-R-alpha-chain, CD140a/PDGFR-alpha, CD161,
    CD196/CCR6, CD209/DC-SIGN, CD226/DNAM-1(11A8), CD273/B7-DC/PD-L2, CD274/B7-H1/PD-L1, CD309/VEGFR2, CX3CR1,
    IgG-Fc and IgM.
  - **The rule of 2026-12-02, as job 36734622 ran it for the 46,** on the same held out cells (270,422 in 5 folds,
    pooled in fold order as `evaluate.py` pools them):
    - **Expressed in the type:** `evaluate.py`'s `expressed_mask` on AMP's values for all 58, from AMP's h5ad
      (`obsm["protein_clr"]`, from which `phase1/prepare.py` copied the 46's into `ref_panel.h5ad`), cast to float32
      as `prepare.py` casts the 46's. It compares each antibody's type means with that antibody's own overall mean,
      so adding the 12 can't change the 46's flags; a check confirms that they are job 36734622's in all 276 pairs.
    - **The splits:** job 36734622's draws (seeds 0 and 1, one generator per seed over the held out cells' counts of
      all 58 antibodies at once), so the 12's halves come from the same splits as the 46's, and each half is
      transformed by the same stand in (the older per cell CLR over the 58).
    - **The floored stand in,** as for the 46: in each half, every zero count goes to the floor first, then the
      lowest remaining values, until the floor holds the share of the type's cells that AMP's file holds at 0 for the
      antibody. Ties at the cut are broken by generators seeded with the split's seed, the half, the type and the
      antibody's number. The 46 keep their numbers (0 to 45, in `ref_panel.h5ad`'s order) and the 12 follow (46 to
      57, in AMP's order), so the 46's generators stay job 36734622's.
    - **The ceiling, stable (the floored reliability with seed 0 at least 0.5), the four groups and each stand in's
      distance from the truth,** as for the 46. The rule's caveat holds here too: nonspecific binding shared by both
      halves counts as reproducible, and the expression part only partly guards against it.
    - **No own gene RNA:** the main README's own gene check covers the 12's genes.
  - **Checks, each stopping the job before anything is written:**
    - AMP's two protein tables (`protein_counts` and `protein_clr`) name the same 58 antibodies in the same order,
      the 46 among them;
    - AMP's file and `ref_panel.h5ad` hold the same cells in the same order;
    - AMP's values for the 46, cast to float32, equal `ref_panel.h5ad`'s in every entry;
    - the counts are whole, and each split's halves add up to them;
    - all 58 go through one pass, and the 46's rows from it, the flags included, equal job 36734622's
      `reliability.csv` in every row and column. That shows that the 12 went through the 46's computation and that
      nothing about the 46 moved.
  - **Then:**
    - the script (`phase1/protein_reliability_left_out.py`, which uses `phase1/protein_reliability.py`'s functions
      and leaves that script unchanged), its tests and its job file (`slurm/protein_reliability_left_out.sbatch`,
      CPU), debugged on the Mac (`work/phase1/debug_protein_reliability_left_out/`);
    - this entry and the script reviewed by me before the code pack;
    - the reported numbers from the Alpine job, into `protein_reliability_left_out/`: `reliability.csv` (one row per
      cell type and left out antibody, 72, with `protein_reliability/reliability.csv`'s columns apart from
      `own_gene_off_panel`, and the antibody's full name), `checks.json`, `summary.json` and `log.txt`, recorded in a
      later entry.
- 2026-12-04, the per pair reliability of the 12 antibodies left out of the model, by the plan above (2026-12-03),
  from Alpine: information for a possible next model version, which changes nothing about the 46. Job 36821258
  (`slurm/protein_reliability_left_out.sbatch` with its defaults, asked for by CPU model with
  `--constraint=epyc-9534`) ran 004f581's pack on c3cpu-c9-u19 on 2026-12-04, finishing at 12:40 by its files' times
  on Alpine, in 3 min 45 s by sacct (60 s by the script's own clock, `summary.json`). Its outputs and both jobs' logs
  came here on 2026-12-04 in one OnDemand download (`protein_reliability_left_out_results.tar.gz`, SHA256
  `601f8789cc2d…`), the bundle and each of its eight files checked against Alpine's `sha256sum`.
  - **The first try, job 36776649, stopped at the plan's last check and wrote nothing.**
    - It ran on c3cpu-a5-u21-1, an AMD EPYC 7713 (Milan) node; job 36734622 had run on c3cpu-c9-u26, an AMD EPYC 9534
      (Genoa) node (`sinfo`, 2026-12-04). Alpine's `acpu` partition holds both.
    - Its other checks passed. The 46's rows from its pass differed from job 36734622's table in the rank based
      columns only: the plain r and reliability in 177 of the 276 rows with seed 0 and 183 with seed 1, the floored
      in 95 and 94, the ceilings with them, `standin_vs_truth` in 65 and `floored_standin_vs_truth` in 5. The counts,
      the expressed flags, stable and the groups were equal in every row. Its log doesn't give the differences' size.
    - On the Mac (debugging, `work/phase1/debug_reliability_rounding/`, 2026-12-04), changing the stand in's rounding
      in its last bit moves seed 0's r for the 46 in as many pairs: with log1p one unit in the last place off for 30%
      of the integers, the plain r in 181 of the 276 pairs and the floored in 105; with each cell's mean summed in
      reversed order, in 213 and 124; by at most 8.7e−8. Ties among the stand in's values get average ranks, and
      rounding that differs between CPU types makes or breaks some of them.
    - The per seed medians it printed for the 12 before stopping are the rerun's to the third decimal.
    - So the rerun asked for job 36734622's CPU model, the EPYC 9534 (`--constraint=epyc-9534`).
  - **Checks, read before any number: all passed** (`checks.json` and the job's `.out`).
    - The job ran 004f581, as the pack's `CODE_VERSION` says.
    - AMP's two protein tables name the same 58 antibodies in the same order; AMP's file and `ref_panel.h5ad` hold
      the same 314,011 cells in the same order; AMP's values for the 46, cast to float32, equal `ref_panel.h5ad`'s in
      all 14,444,506 entries.
    - The 46's rows from the pass, the expressed flags included, equal job 36734622's `reliability.csv` in all 276
      rows and 21 columns, byte for byte.
    - The inputs are the files the Mac debugging run and job 36734622 read, by SHA256 (`summary.json`):
      `ref_panel.h5ad` `c48cef8601b3…`, AMP's h5ad `b84d1b2d2724…` and job 36734622's `reliability.csv`
      `1d736e01d71c…`.
    - The `.err` holds torch's NVML warning (a CPU node), the same file as job 36734622's by SHA256.
  - **Against the Mac debugging run** (`work/phase1/debug_protein_reliability_left_out/`, compared on 2026-12-04):
    `reliability.csv` and `checks.json` are identical byte for byte. `log.txt` differs in its first line's label and in
    how the check table's path is written, and `summary.json` in the label, the seconds, the versions (numpy 2.3.5 and
    scipy 1.16.3 here, 1.26.4 and 1.15.3 on the Mac) and the inputs' paths.
  - **Result** (`log.txt`, `reliability.csv`), over the 72 pairs of the 12 antibodies and the six cell types:
    - **Groups:** meaningful and stable 13, expressed but not stable 18, stable but not expressed 8, neither 33.
    - **Reliability,** median over the pairs: floored 0.300 with seed 0 and 0.301 with seed 1; plain 0.508 and
      0.505.
    - **Seed 0 against seed 1:** the floored reliabilities are at most 0.030 apart (median 0.0039), the plain at most
      0.030. The stable call differs in 1 pair, not expressed: T cell CD196/CCR6 (0.4969 with seed 0, 0.5001 with
      seed 1). So the 13 meaningful and stable pairs are the same with either seed.
    - **One pair has no floored reliability:** Endothelial CD226/DNAM-1(11A8). AMP's file holds every held out
      endothelial cell at 0 there, so both floored halves are constant; by the rule its ceiling is 0, and it isn't
      stable (neither).
    - **The meaningful and stable pairs,** floored reliability with seed 0 (ceiling): IgM in B cells 0.966 (0.983),
      NK cells 0.956 (0.978), T cells 0.951 (0.975) and fibroblasts 0.933 (0.966); IgG-Fc in myeloid cells 0.738
      (0.859), NK cells 0.702 (0.838) and B cells 0.675 (0.821); CD196/CCR6 in B cells 0.591 (0.769) and fibroblasts
      0.565 (0.752); CD274/B7-H1/PD-L1 in myeloid cells 0.572 (0.756); CD309/VEGFR2 in B cells 0.545 (0.738); CD161 in
      NK cells 0.510 (0.714); CD273/B7-DC/PD-L2 in myeloid cells 0.502 (0.709; 0.500 with seed 1).
    - **The stable but not expressed pairs,** floored reliability with seed 0: IgM in myeloid cells 0.941 and
      endothelial cells 0.915; IgG-Fc in endothelial cells 0.679, fibroblasts 0.669 and T cells 0.669; CD196/CCR6 in
      endothelial cells 0.625 and myeloid cells 0.532; CD309/VEGFR2 in myeloid cells 0.584.
    - IgM and IgG-Fc are stable in all six types, and CD309/VEGFR2 is expressed but not stable in endothelial cells
      (0.458).
    - **Meaningful and stable in no type:** CD119/IFN-gamma-R-alpha-chain, CD140a/PDGFR-alpha, CD209/DC-SIGN,
      CD226/DNAM-1(11A8) and CX3CR1.
    - **The main README's candidates** (the own gene check of 2026-10-22): CD161 is meaningful and stable in NK cells
      only, and expressed but not stable in T cells (0.467) and fibroblasts (0.390); PD-L2 in myeloid cells, at the
      line; PD-L1 in myeloid cells; CCR6 in B cells and fibroblasts, and not expressed in T cells.
    - **CD226/DNAM-1(11A8)** is expressed by the rule in myeloid and T cells although AMP's file holds all but 10 of
      the 66,654 held out myeloid cells and 50 of the 87,703 T cells at 0: floored reliability 0.182 and −0.001, plain
      0.989 and 0.974.
    - **Each stand in against the truth** within type, median over the pairs: 0.763, and 0.944 floored.
    - The rule's caveat holds for these numbers as for the 46's: nonspecific binding shared by both halves counts as
      reproducible.
  - **Figures,** in `figures/protein_reliability_left_out/`, drawn on the Mac from the committed tables with no new runs
    (`phase1/left_out_figures.py`), for a reader new to the project in the per protein figures' words and colors:
    - `fig_reliability_by_cell_type.png`: the 12 antibodies by cell type, each pair's floored reliability as a number,
      the square colored by it where the cell type expresses the protein and gray, with the number in muted text,
      where it doesn't (Endothelial CD226/DNAM-1(11A8), with no reliability, is blank); the judged pairs (meaningful
      and stable) outlined, and each antibody's judged types out of its expressed ones;
    - `fig_left_out_beside_kept.png`: all 58 antibodies, each at its highest floored reliability among the cell types
      that express it, the 46 kept in the model's green and the 12 left out in purple. Apart from IgM (0.966) and
      IgG-Fc (0.738), every left out antibody's highest reliability (0.143 to 0.591) is below every kept antibody's
      (0.640 to 0.993).

    The figures carry only their titles, legends and labels, with no subtitle and no text below them; what expressing
    means, the method and the caveats are here.
  - **Files:** `protein_reliability_left_out/` (`reliability.csv`, `checks.json`, `summary.json`, `log.txt`) and both
    jobs' logs, `logs/synatlas_p1_reliability_left_out_36776649.out` and `.err` (the first try) and
    `logs/synatlas_p1_reliability_left_out_36821258.out` and `.err`.
- 2026-12-04, the per protein figures (`figures/per_protein_cvae_fixbg_combc_d24_w256_own0.1/`) redrawn at my
  request, with no new numbers: `phase1/per_protein_tables.py` made the tables again identical byte for byte to the
  committed `pairs.csv` and `proteins.csv`, and only the figures changed.
  - All three carry only their titles, legends and labels, with no subtitle and no text below them; what judged,
    expressed and the best possible mean stays in the entries of 2026-12-02 and 2026-12-03 above.
  - `fig_model_spearman.png` is a dot chart in place of the heatmap: one row per meaningful and stable pair (80),
    grouped by cell type and sorted by the full depth value, with the model's within cell type Spearman at full depth
    and thinned to each slide as three dots on one axis, and a gray tick at the pair's best possible. The pairs not
    judged aren't drawn. Its title's claim, that the judged pairs' median falls at each sparser depth (0.534, 0.422
    and 0.312), is checked in the script.
  - `fig_model_minus_inner_e1000.png` is bars in place of the heatmap, which I found confusing too: the model's
    Spearman minus `inner_e1000`'s (totalVI on the figure), the median over the judged pairs, for all 80 and for each
    cell type at each depth, left or right of 0. All 80: +0.025, −0.026 and −0.079, the model ahead in 70, 22 and 13
    of them; NK cells +0.036, −0.020 and −0.030; endothelial cells +0.030, −0.053 and −0.052; fibroblasts +0.024,
    −0.028 and −0.041; myeloid cells +0.023, −0.032 and −0.102; B cells +0.021, +0.005 and −0.118; T cells +0.018,
    −0.034 and −0.118. Its title's claim (above 0 at full depth, with the model ahead in more than half the pairs, and
    below 0 at both sparser depths) is checked in the script.
  - `fig_model_vs_ceiling.png` is a bar chart of the median share of the best possible, overall and by cell type, at
    the three depths (full, then thinned to 100153F1S and to PSRGEN_051_023PA4), in place of the scatter against the
    ceiling, which I found confusing. A pair's share is the model's Spearman over its best possible; each bar is
    the median over the judged pairs, all 80 in the top row and each cell type's below, with a line at 100%. All 80:
    58%, 47% and 34%, as the title says; B cells 67%, 58% and 41%; fibroblasts 66%, 53% and 53%; T cells 63%, 48% and
    33%; myeloid cells 58%, 48% and 37%; NK cells 54%, 33% and 25%; endothelial cells 39%, 26% and 26%.
- 2026-12-04, the guard against chance on Alpine, for goal 5's addition c (the main README, goal 5; the family that
  decides and its rule were committed in 877564d before this job ran). Job 36827934 (`slurm/guard_noise.sbatch` with
  its defaults) ran 877564d's pack on c3cpu-c13-u7-2, an AMD EPYC 7713P (Milan) node (`sinfo`, 2026-12-04), in 1 h 07
  min by sacct, with a MaxRSS of 9,233,096 KiB (8.8 GiB). Its outputs and log came here on 2026-12-04 in one OnDemand
  download (`guard_noise_results_36827934.tar.gz`, SHA256 `bc641f6a93ba…`), the bundle and each of its ten files
  checked against Alpine's `sha256sum`.
  - **Checks:** passed, and read before any number. The job read the uploaded `depth_bins.csv` (SHA256 `8e3f5806…`,
    printed first in its log). `guard_noise.py`'s depth bins' differences, and the 90% intervals of the 14 depth bins
    holding all 70 donors, reproduce `depth_bins.csv` (largest difference 1.39e−17). `guard_noise_either.py`'s
    families, recomputed from the saved resamplings, equal `families.csv` exactly. The `.err` holds only torch's NVML
    warning and a pandas deprecation warning at `guard_noise.py:246`.
  - **Against the Mac debugging run** (2026-11-30, and 2026-12-03 for either version): `bins.csv`, `families.csv`
    and every resampled value in `draws.npz` are identical, and so is every number in `families_either.csv`. So the
    2026-12-01 entry's numbers per version are Alpine's too.
  - **Against either version of totalVI** (a resampling fails a family when its lowest centered bin, over both
    versions' tested bins, is below −0.04), the share of resamplings in which a tied model fails, and the 80% limit
    against both versions, exact and rounded away from zero to 0.005:
    - one slide's four depth bins: 10.4%, −0.0336 (−0.035) on 100153F1S; 9.3%, −0.0341 (−0.035) on
      PSRGEN_051_023PA4;
    - one slide's eight bins with the equal mixing bins: 10.5%, −0.0339 (−0.035) on 100153F1S; 10.4%, −0.0352
      (−0.040) on PSRGEN_051_023PA4; with the bracket: 10.8%, −0.0344 (−0.035) and 10.6%, −0.0355 (−0.040);
    - both slides, eight depth bins: 17.9%, −0.0391 (−0.040); sixteen with the equal mixing bins: 19.1%, −0.0397
      (−0.040);
    - both slides, sixteen with the bracket, the family that decides: 19.3%, −0.0398 (−0.040).
  - **Reading, by goal 5's addition c:** the deciding family is not over 20%, so the guard stays at −0.04 for every
    tested bin. The other eight families are reported only. Its mixing bins are imitated; goal 5's addition b redoes
    the check with round 2's real mixing.
  - Files: `guard_noise_cvae_fixbg_combc_d24_w256_own0.1/`, `guard_noise_either_cvae_fixbg_combc_d24_w256_own0.1/` and
    the job's log, `logs/synatlas_p1_guard_noise_36827934.out` and `.err`.
- 2026-12-04, stage B round 2's step 1 on Alpine, the mixing calibration (`notes/stage_b_simulator.md`, round 2's
  design, as decided and committed in dd2e3f7 before this job ran). Job 36850852 (`slurm/mixing_calibration.sbatch`)
  ran a4f47ce's pack on c3cpu-c15-u28-4, an AMD EPYC 7713P (Milan) node (`sinfo`, 2026-12-04), in 18 min 05 s by
  sacct, with a MaxRSS of 9,736,460 KiB (9.3 GiB). Its outputs and log came here on 2026-12-04 in one OnDemand
  download (`mixing_calibration_results_36850852.tar.gz`, SHA256 `aef4efd1de00…`), the bundle checked against
  Alpine's `sha256sum`. Each slide's `summary.json` gives the run time the job's log prints for it (555 s and 354 s),
  so the outputs are this job's. A second submission of the same job on a Genoa node (36850854) was cancelled before
  it started, since both would have written this folder; sacct shows it CANCELLED with no batch step.
  - **Checks:** passed on both slides (the 11 of `checks.json`), and read before any number. The Xenium files, the
    label tables and `ref_panel.h5ad` have the Mac's SHA256s; the stage B profiles are Alpine's own (`999d2f6f3b9f…`
    and `a4b7cc578092…`), the files round 1 trained with. The `.err` holds only torch's NVML warning.
  - **Against the Mac debugging run** (`work/phase1/debug_mixing_calibration_v3/`, the same code): `neighbors.csv`,
    `other_lineage_genes.csv` and `checks.json` are identical, and the other outputs differ only in the last bits of
    floating point numbers (at most 5.6e−16), from the Milan node's rounding. Every discrete result is the same (the
    strata, the guards, where each F came from, the partner dropped and the strata the cap binds), and so is σ, to
    the bit.
  - **σ under round 2's rule:** 0.2148 on the 3,644 genes with at least 1,000 transcripts on each slide (0.2896 on
    all genes, 0.1775 at 10,000), so round 2's σ is 0.215, Alpine's value to three digits (the stage B note's rule).
  - **The partner mix and F by stratum,** the numbers round 2's draw reads, are in the stage B note's record of step
    1. NK cells were dropped from PSRGEN_051_023PA4 fibroblasts' fit by the weight line (R² 0.825, the first fit's
    0.827), and every fit's R² is 0.701 to 0.995. Every estimate passes the guard and uses its own F, and no F_raw
    falls outside 0 to 1 at any tolerance.
  - **The cap at the ring share** binds one stratum, T cells touching 3 cells on 100153F1S (5,351 cells at 1 µm;
    5,928 at 0.5 µm and 4,262 at 2 µm), and none on PSRGEN_051_023PA4.
  - **f in goal 5's mixing bins** (1 µm). No cell's f is 0, so the "none" bin is empty (the main README, goal 5,
    addition d):

    | Slide | Type | Cells | Median f | Up to 10% | 10% to 25% | Over 25% |
    |---|---|---|---|---|---|---|
    | 100153F1S | B cell | 132,857 | 0.219 | 2% | 66% | 32% |
    | 100153F1S | Endothelial | 38,726 | 0.057 | 100% | 0% | 0% |
    | 100153F1S | Fibroblast | 142,672 | 0.207 | 8% | 63% | 29% |
    | 100153F1S | Myeloid | 142,479 | 0.303 | 1% | 28% | 71% |
    | 100153F1S | NK | 2,591 | 0.377 | 0% | 13% | 87% |
    | 100153F1S | T cell | 52,326 | 0.463 | 0% | 4% | 96% |
    | PSRGEN_051_023PA4 | B cell | 1,692 | 0.350 | 0% | 17% | 83% |
    | PSRGEN_051_023PA4 | Endothelial | 57,088 | 0.085 | 66% | 33% | 1% |
    | PSRGEN_051_023PA4 | Fibroblast | 135,885 | 0.131 | 35% | 64% | 1% |
    | PSRGEN_051_023PA4 | Myeloid | 28,050 | 0.400 | 0% | 6% | 94% |
    | PSRGEN_051_023PA4 | NK | 223 | 0.298 | 0% | 29% | 71% |
    | PSRGEN_051_023PA4 | T cell | 9,534 | 0.394 | 0% | 9% | 91% |

  - **Next, by the note's order:** step 2's code (the mixing draw, and what b needs), the flag check, then b's redo,
    after which the calibration is frozen.
  - Files: `mixing_calibration/` (each slide's `cells.parquet` kept on disk, not tracked) and the job's log,
    `logs/synatlas_p1_mixing_calibration_36850852.out` and `.err`.
