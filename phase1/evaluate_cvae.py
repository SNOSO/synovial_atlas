"""Stage A checks of the imputation model across its runs (phase1/train_cvae.py): count calibration,
the prior gap, the choice of settings, seeds, the degraded stress test and the L_own ablation. The
within cell type Spearman against totalVI and the baselines comes from
phase1/evaluate.py --add-run <run>.

    python phase1/evaluate_cvae.py --work work/ --runs cvae cvae_d10 cvae_d20 --reference cvae

Reads work/<scheme>_<run>/fold*/ (predictions.h5ad, history.csv, gap.json, own_slopes.csv) and writes
results/phase1_cvae/summary/ (or --out; the README's commands use grid/ for the choice of settings and
final/ for the chosen setting's checks):
    selection.csv         per run: the inner validation donors' importance weighted log likelihood
                          (the stopping criterion) at the epoch each fold kept, averaged over folds,
                          with the prior draw estimate and the ELBO at that epoch; the highest is chosen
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
    a = ad.concat([ad.read_h5ad(f) for f in files], merge="first")
    folds = []
    for f in files:
        d = os.path.dirname(f)
        g = json.load(open(os.path.join(d, "gap.json"))) if os.path.exists(os.path.join(d, "gap.json")) else {}
        h = pd.read_csv(os.path.join(d, "history.csv")) if os.path.exists(os.path.join(d, "history.csv")) else None
        o = pd.read_csv(os.path.join(d, "own_slopes.csv")) if os.path.exists(os.path.join(d, "own_slopes.csv")) else None
        folds.append({"dir": d, "gap": g, "history": h, "own": o})
    return a, folds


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
                        "best_epoch": int(h.loc[i, "epoch"]), "epochs": len(h)})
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
    selection = sel.groupby("run").agg(best_val_iw_ll=("best_val_iw_ll", "mean"),
                                       val_pred_ll_at_best=("val_pred_ll_at_best", "mean"),
                                       val_elbo_at_best=("val_elbo_at_best", "mean"), folds=("fold", "nunique"),
                                       median_best_epoch=("best_epoch", "median")).sort_values("best_val_iw_ll",
                                                                                              ascending=False)
    selection.to_csv(os.path.join(out, "selection.csv"))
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
    print(selection.round(3).to_string())
    print(summ[summ.run == ref].round(3).to_string(index=False))
    if len(gap):
        print(gap[["run", "fold", "held_out_pred_ll", "held_out_elbo", "held_out_iw_ll", "epochs", "train_seconds"]]
              .round(2).to_string(index=False))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
