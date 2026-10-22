"""Stage A checks of the imputation model across its runs (phase1/train_cvae.py): count calibration,
the three log likelihood estimates, the choice of settings and of lambda, seeds, the degraded stress
test and the L_own ablation. The within cell type Spearman against totalVI and the baselines comes
from phase1/evaluate.py --add-run <run>.

    python phase1/evaluate_cvae.py --work work/ --runs cvae cvae_d10 cvae_d20 --reference cvae

Reads work/<scheme>_<run>/fold*/ (predictions.h5ad, history.csv, gap.json, own_slopes.csv) and writes
results/phase1_cvae/summary/ (or --out; the README's commands use grid/ for the choice of settings and
final/ for the chosen setting's checks):
    selection.csv         per run: d, width, and the inner validation donors' importance weighted log
                          likelihood (the stopping criterion) at the epoch each fold kept, averaged over
                          the 5 folds, with the prior draw estimate and the ELBO at that epoch, the
                          distance from the best run and the choice: the smallest d, then the smallest
                          width, within --tolerance (0.15) of the best (the rule of 2026-10-21; held out
                          numbers play no part). No choice unless every run has all folds and each run
                          is its own (d, width) setting
    lambda_choice.csv     when runs differ from a lambda 0 run only in --lambda-own: each lambda's inner
                          validation share of negative own gene slopes (gap.json, or inner.json from
                          phase1/inner_checks.py) and inner score, and the choice: the smallest lambda,
                          0 included, with a share under 5% and a 5 fold mean inner score within
                          --tolerance of lambda 0 (lambda 0 or none qualifying keeps L_own off; no
                          choice while lambda 0's share is missing)
    gap.csv               per run and fold: held out prior predictive log likelihood, ELBO and
                          importance weighted log likelihood, epochs, runtime
    coverage90.csv        per run, protein and cell type: share of held out counts inside their 90%
                          predictive interval (pass: 0.85 to 0.95), median width, median CRPS
    pit_by_type.csv       per run, cell type and protein: the randomized PIT in 10 bins
    spearman_by_type.csv  per run, cell type and protein: within cell type Spearman of the median
                          prediction with measured CLR, and whether the protein is expressed in the type
    summary_by_run.csv    per run and cell type: median Spearman over expressed proteins, coverage
    spread.csv            the spread across --seed-runs next to the spread across held out donors
    own_slopes.csv        per run and protein: share of held out cells with a negative own gene slope
    fig_pit_<run>.png     PIT histograms within cell types, all proteins pooled
"""
import argparse
import glob
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from synatlas import metrics as M  # noqa: E402

BINS = np.linspace(0, 1, 11)


def load_run(work, scheme, run):
    import anndata as ad
    files = sorted(glob.glob(os.path.join(work, f"{scheme}_{run}", "fold*", "predictions.h5ad")))
    if not files:
        raise SystemExit(f"no predictions under {work}/{scheme}_{run}")
    parts = [ad.read_h5ad(f) for f in files]
    a = ad.concat(parts, merge="first")
    folds = []
    for f, p in zip(files, parts):
        d = os.path.dirname(f)
        g = json.load(open(os.path.join(d, "gap.json"))) if os.path.exists(os.path.join(d, "gap.json")) else {}
        h = pd.read_csv(os.path.join(d, "history.csv")) if os.path.exists(os.path.join(d, "history.csv")) else None
        o = pd.read_csv(os.path.join(d, "own_slopes.csv")) if os.path.exists(os.path.join(d, "own_slopes.csv")) else None
        i = json.load(open(os.path.join(d, "inner.json"))) if os.path.exists(os.path.join(d, "inner.json")) else {}
        folds.append({"dir": d, "gap": g, "history": h, "own": o, "inner": i, "args": json.loads(p.uns.get("args", "{}"))})
    return a, folds


def inner_share(fold):
    """The fold's inner validation share of negative own gene slopes: gap.json's (runs trained since 2026-10-21),
    else inner.json's (phase1/inner_checks.py, from model.pt), else None."""
    v = fold["gap"].get("inner_share_negative_own_slope")
    return v if v is not None else fold["inner"].get("inner_share_negative_own_slope")


SETTINGS = ["d", "width", "seed", "lambda_own", "thin_profile", "model_from", "background"]


def choose_setting(selection, tolerance=0.15, n_folds=5):
    """The rule of 2026-10-21: per run, the 5 fold mean inner validation score (best_val_iw_ll); among runs
    within tolerance of the best, the smallest d, then the smallest width. Returns the table with each run's
    distance from the best and the choice, and a note; no choice unless every run has n_folds folds and each run
    is its own (d, width) setting."""
    s = selection.copy()
    s["distance_from_best"] = s.best_val_iw_ll.max() - s.best_val_iw_ll
    s["within_tolerance"] = s.distance_from_best <= tolerance + 1e-9
    s["chosen"] = False
    if (s.folds < n_folds).any():
        return s, f"no choice: {', '.join(s.index[s.folds < n_folds])} have fewer than {n_folds} folds"
    if s[["d", "width"]].isna().any().any() or s.duplicated(["d", "width"]).any():
        return s, "no choice: the runs are not one run per (d, width) setting"
    pick = s[s.within_tolerance].sort_values(["d", "width"]).index[0]
    s.loc[pick, "chosen"] = True
    return s, (f"chosen: {pick} (d {s.loc[pick, 'd']:g}, width {s.loc[pick, 'width']:g}), the smallest setting within "
               f"{tolerance} of the best ({s.best_val_iw_ll.idxmax()}, {s.best_val_iw_ll.max():.3f})")


def choose_lambda(selection, tolerance=0.15, max_share=0.05, n_folds=5):
    """The rule of 2026-10-21 for L_own: among a lambda 0 run and the runs that differ from it only in
    lambda_own, the smallest lambda (0 included) whose inner validation share of negative own gene slopes
    (5 fold mean) is under max_share and whose 5 fold mean inner score is within tolerance of lambda 0's; lambda 0
    qualifying, or none qualifying, keeps L_own off. No choice while lambda 0's share is missing (the grid's
    runs predate it in gap.json: run phase1/inner_checks.py on the run first). Returns None when no run has
    lambda above 0."""
    s = selection[selection.thin_profile.fillna("").eq("") & selection.model_from.fillna("").eq("")]
    base = s[s.lambda_own.fillna(0) == 0]
    rows = []
    for run, r in s[s.lambda_own.fillna(0) > 0].iterrows():
        b = base[(base.d == r.d) & (base.width == r.width) & (base.seed == r.seed)]
        if b.empty:
            continue
        for name, x in ((b.index[0], b.iloc[0]), (run, r)):
            rows.append({"run": name, "lambda_own": float(x.lambda_own or 0), "lambda0_run": b.index[0],
                         "folds": x.folds, "inner_share_negative_own_slope": x.inner_share_negative_own_slope,
                         "best_val_iw_ll": x.best_val_iw_ll,
                         "distance_from_lambda0": b.best_val_iw_ll.iloc[0] - x.best_val_iw_ll})
    if not rows:
        return None, ""
    t = pd.DataFrame(rows).drop_duplicates("run").set_index("run").sort_values("lambda_own")
    t["inner_share_negative_own_slope"] = pd.to_numeric(t.inner_share_negative_own_slope, errors="coerce")
    t["qualifies"] = ((t.folds >= n_folds) & (t.inner_share_negative_own_slope < max_share)
                      & (t.distance_from_lambda0 <= tolerance + 1e-9))
    t["chosen"] = False
    missing = t.index[(t.lambda_own == 0) & t.inner_share_negative_own_slope.isna()]
    if len(missing):
        return t, (f"L_own: no choice, lambda 0's inner validation share is missing for {', '.join(missing)} "
                   f"(run phase1/inner_checks.py on it first)")
    if t.qualifies.any():
        pick = t.index[t.qualifies][0]
        t.loc[pick, "chosen"] = True
        if t.loc[pick, "lambda_own"] == 0:
            return t, f"L_own: stays off (lambda 0, {pick}, already has under {max_share:.0%} negative slopes)"
        return t, f"L_own: lambda {t.loc[pick, 'lambda_own']:g} ({pick})"
    return t, "L_own: no lambda qualifies, so it stays off (lambda 0)"


def kept_row(h, gap, crit):
    """The history row of the epoch a fold kept: gap.json's best_epoch, chosen over the stopping rule's own
    window (from the last epoch of the beta ramp on, so possibly at beta just under 1); for runs that do not
    record it, the best epoch once beta reaches 1."""
    best = gap.get("best_epoch")
    if best is not None and (h["epoch"] == best).any():
        return h.index[h["epoch"] == best][0]
    w = int(h["beta"].ge(1).idxmax()) if (h["beta"] >= 1).any() else 0
    return h.iloc[w:][crit].idxmax()


def expressed(truth, cell_type, prots):
    overall = truth.mean(0)
    df = pd.DataFrame(truth, columns=prots).groupby(np.asarray(cell_type)).mean()
    return (df >= overall).stack().rename("expressed_in_type").rename_axis(["cell_type", "protein"]).reset_index()


def per_run(run, a, folds, min_cells):
    prots = list(a.var_names)
    ct = a.obs["cell_type"].astype(str).to_numpy()
    truth = np.asarray(a.X, dtype=np.float64)
    pred = np.asarray(a.obsm["cvae"], dtype=np.float64)
    sp = M.grouped_spearman(truth, {"cvae": pred}, pd.DataFrame({"cell_type": ct}), prots, min_cells)
    sp = sp.merge(expressed(truth, ct, prots), on=["cell_type", "protein"], how="left").assign(run=run)
    long = lambda k: pd.DataFrame(np.asarray(a.obsm[k], dtype=np.float64), columns=prots).assign(cell_type=ct)
    in90, width, crps = long("cvae_in90"), long("cvae_width90"), long("cvae_crps")
    cov = (in90.groupby("cell_type").mean().stack().rename("coverage90").to_frame()
           .join(width.groupby("cell_type").median().stack().rename("median_width90"))
           .join(crps.groupby("cell_type").median().stack().rename("median_crps"))
           .join(in90.groupby("cell_type").size().rename("cells")).reset_index()
           .rename(columns={"level_1": "protein"}).assign(run=run))
    cov["pass"] = cov.coverage90.between(0.85, 0.95)
    pit = np.asarray(a.obsm["cvae_pit"], dtype=np.float64)
    rows = []
    for t in np.unique(ct):
        m = ct == t
        for j, p in enumerate(prots):
            h = np.histogram(pit[m, j], BINS)[0]
            rows.append({"run": run, "cell_type": t, "protein": p, **{f"bin{k}": int(v) for k, v in enumerate(h)}})
    gap = pd.DataFrame([dict(f["gap"], run=run) for f in folds if f["gap"]])
    sel = []
    for f in folds:
        h = f["history"]
        if h is not None and len(h):
            crit = "val_iw_ll" if "val_iw_ll" in h else "val_pred_ll"
            i = kept_row(h, f["gap"], crit)
            sel.append({"run": run, "fold": f["gap"].get("fold"), "best_val_iw_ll": h.loc[i, crit],
                        "val_pred_ll_at_best": h.loc[i, "val_pred_ll"], "val_elbo_at_best": h.loc[i, "val_elbo"],
                        "best_epoch": int(h.loc[i, "epoch"]), "epochs": len(h),
                        "inner_share_negative_own_slope": inner_share(f),
                        **{k: f["args"].get(k) for k in SETTINGS}})
    own = pd.concat([f["own"].assign(fold=f["gap"].get("fold"), run=run) for f in folds if f["own"] is not None],
                    ignore_index=True) if any(f["own"] is not None for f in folds) else pd.DataFrame()
    by_donor = M.grouped_spearman(truth, {"cvae": pred}, pd.DataFrame({"cell_type": ct, "donor": a.obs["donor"].astype(str).to_numpy()}),
                                  prots, min_cells).merge(expressed(truth, ct, prots), on=["cell_type", "protein"])
    return sp, cov, pd.DataFrame(rows), gap, pd.DataFrame(sel), own, by_donor.assign(run=run)


def pit_figure(out, run, pit):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    types = sorted(pit.cell_type.unique())
    fig, axes = plt.subplots(1, len(types), figsize=(2.2 * len(types), 2.4), sharey=True)
    for ax, t in zip(np.atleast_1d(axes), types):
        h = pit[pit.cell_type == t][[f"bin{k}" for k in range(10)]].sum().to_numpy()
        ax.bar(BINS[:-1] + 0.05, h / h.sum() * 10, width=0.09, color="#6a3d9a")
        ax.axhline(1, color="#52514e", lw=0.8, ls="--")
        ax.set_title(t, fontsize=9, loc="left")
        ax.set_xlabel("PIT", fontsize=8)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    np.atleast_1d(axes)[0].set_ylabel("density (1 = calibrated)", fontsize=8)
    fig.suptitle(f"{run}: randomized PIT of held out ADT counts, all proteins pooled", fontsize=9, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(os.path.join(out, f"fig_pit_{run}.png"), dpi=160)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", required=True)
    ap.add_argument("--scheme", default="donor_k5")
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--reference", default="", help="the chosen run, the figures' run (default: the first)")
    ap.add_argument("--seed-runs", nargs="*", default=[], help="runs of the chosen setting with other seeds")
    ap.add_argument("--min-cells", type=int, default=50)
    ap.add_argument("--tolerance", type=float, default=0.15,
                    help="settings (and lambdas) whose 5 fold mean inner score lies within this of the best count as tied")
    ap.add_argument("--n-folds", type=int, default=5)
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    out = args.out or os.path.join(repo, "results", "phase1_cvae", "summary")
    os.makedirs(out, exist_ok=True)
    ref = args.reference or args.runs[0]

    parts = {k: [] for k in ["sp", "cov", "pit", "gap", "sel", "own", "donor"]}
    for run in dict.fromkeys(args.runs + args.seed_runs + [ref]):
        a, folds = load_run(args.work, args.scheme, run)
        for k, v in zip(parts, per_run(run, a, folds, args.min_cells)):
            parts[k].append(v)
        print(f"{run}: {a.n_obs:,} held out cells, {len(folds)} folds")
    sp, cov, pit, gap, sel, own, donor = (pd.concat(v, ignore_index=True) for v in parts.values())
    sp.to_csv(os.path.join(out, "spearman_by_type.csv"), index=False)
    cov.to_csv(os.path.join(out, "coverage90.csv"), index=False)
    pit.to_csv(os.path.join(out, "pit_by_type.csv"), index=False)
    gap.to_csv(os.path.join(out, "gap.csv"), index=False)
    own.to_csv(os.path.join(out, "own_slopes.csv"), index=False)
    selection = sel.groupby("run").agg(**{k: (k, "first") for k in SETTINGS},
                                       best_val_iw_ll=("best_val_iw_ll", "mean"),
                                       val_pred_ll_at_best=("val_pred_ll_at_best", "mean"),
                                       val_elbo_at_best=("val_elbo_at_best", "mean"), folds=("fold", "nunique"),
                                       median_best_epoch=("best_epoch", "median"),
                                       inner_share_negative_own_slope=("inner_share_negative_own_slope",
                                                                       lambda v: v.mean() if v.notna().all() else np.nan))
    selection, note = choose_setting(selection.sort_values("best_val_iw_ll", ascending=False), args.tolerance,
                                     args.n_folds)
    selection.to_csv(os.path.join(out, "selection.csv"))
    lam, lam_note = choose_lambda(selection, args.tolerance, n_folds=args.n_folds)
    if lam is not None:
        lam.to_csv(os.path.join(out, "lambda_choice.csv"))
    e = sp[sp.expressed_in_type.fillna(False)]
    summ = (e.groupby(["run", "cell_type"]).spearman.median().rename("median_spearman_expressed").to_frame()
            .join(cov.groupby(["run", "cell_type"]).coverage90.mean().rename("mean_coverage90"))
            .join(cov.groupby(["run", "cell_type"])["pass"].mean().rename("share_proteins_passing"))
            .reset_index())
    summ.to_csv(os.path.join(out, "summary_by_run.csv"), index=False)
    if args.seed_runs:
        runs = [ref] + [r for r in args.seed_runs if r != ref]
        s = summ[summ.run.isin(runs)].pivot(index="cell_type", columns="run", values="median_spearman_expressed")
        d = donor[(donor.run == ref) & donor.expressed_in_type].groupby(["cell_type", "donor"]).spearman.median()
        spread = pd.DataFrame({"seed_sd": s.std(axis=1), "seed_range": s.max(axis=1) - s.min(axis=1),
                               "donor_sd": d.groupby(level=0).std(), "donor_iqr": d.groupby(level=0).quantile(0.75)
                               - d.groupby(level=0).quantile(0.25)})
        spread.to_csv(os.path.join(out, "spread.csv"))
        print(spread.round(3).to_string())
    pit_figure(out, ref, pit[pit.run == ref])
    print(selection.drop(columns=["thin_profile", "model_from"]).round(3).to_string())
    print(note)
    if lam is not None:
        print(lam.round(3).to_string())
        print(lam_note)
    print(summ[summ.run == ref].round(3).to_string(index=False))
    if len(gap):
        print(gap[["run", "fold", "held_out_pred_ll", "held_out_elbo", "held_out_iw_ll", "epochs", "train_seconds"]]
              .round(2).to_string(index=False))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
