"""Stage A checks on the inner validation donors, from each fold's trained model (model.pt, no retraining),
so that calibration fixes and the choice of lambda never use the held out donors.

    python phase1/inner_checks.py --work $WORK --run cvae_d16_w256

For each fold of work/<scheme>_<run>/, rebuilds the fold's inner validation donors (the run's own inner split)
and predicts them from RNA alone exactly as train_cvae.py predicts held out donors (S prior draws, decoded;
the count checks against each cell's measured ADT), and computes the share of negative own gene slopes over
up to 20,000 of them (cvae.own_slope_share, the same draw train_cvae.py makes). Writes, per fold,
inner_predictions.h5ad (train_fold.py's layout) and inner.json (the share, coverage, sizes), and across folds
results/phase1_cvae/inner_<run>/ (or --out):
    calibration_inner.csv  per cell type and protein: 90% interval coverage, the share of randomized PIT
                           inside 0.05 to 0.95 (coverage without the discreteness of counts), the PIT's
                           tails, median width and CRPS, cells, whether the protein is expressed in the type
    pit_inner.csv          per cell type and protein: the randomized PIT in 10 bins
    pit_clustering.csv     whether extreme PITs (under 0.05 or over 0.95) cluster within cells across
                           proteins, per cell type and pooled, for all proteins and for those expressed in
                           the type: pairs of a cell's extremes on the same side and on opposite sides,
                           against a null that shuffles each protein's PIT across the cells of its type (so
                           each protein keeps its rate of extremes), and the Spearman correlation of each
                           cell's extremes (high minus low) with its log depth factor
    inner_summary.json     per fold and overall: the share of negative own gene slopes, coverage, sizes
Reading pit_clustering.csv: extremes on the same side in excess (opposite sides near the null) point to the
depth factor l_c, which moves all of a cell's counts one way; opposite sides in excess point to the prior over
z, where a misplaced cell state pushes some proteins up and others down; neither in excess points to the per
protein dispersion. A cell held out by several folds' inner splits appears once per fold.
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
from synatlas import cvae, io  # noqa: E402
from synatlas.splits import inner_masks  # noqa: E402
import train_cvae as T  # noqa: E402

BINS = np.linspace(0, 1, 11)
LO, HI = 0.05, 0.95


def expressed_in_type(truth, cell_type, prots):
    """Per cell type and protein: the type's mean CLR at or above the protein's overall mean (as evaluate.py)."""
    return pd.DataFrame(truth, columns=prots).groupby(np.asarray(cell_type)).mean() >= truth.mean(0)


def calibration_table(pit, in90, width, crps, cell_type, prots, expressed):
    rows = []
    for t in np.unique(cell_type):
        m = cell_type == t
        for j, p in enumerate(prots):
            x = pit[m, j]
            rows.append({"cell_type": t, "protein": p, "expressed_in_type": bool(expressed.loc[t, p]),
                         "cells": int(m.sum()), "coverage90": float(in90[m, j].mean()),
                         "pit_inside": float(((x >= LO) & (x <= HI)).mean()), "pit_low": float((x < LO).mean()),
                         "pit_high": float((x > HI).mean()), "median_width90": float(np.median(width[m, j])),
                         "median_crps": float(np.median(crps[m, j]))})
    r = pd.DataFrame(rows)
    r["pass_interval"] = r.coverage90.between(0.85, 0.95)
    r["pass_pit"] = r.pit_inside.between(0.85, 0.95)
    return r


def pit_histograms(pit, cell_type, prots):
    rows = []
    for t in np.unique(cell_type):
        m = cell_type == t
        for j, p in enumerate(prots):
            h = np.histogram(pit[m, j], BINS)[0]
            rows.append({"cell_type": t, "protein": p, **{f"bin{k}": int(v) for k, v in enumerate(h)}})
    return pd.DataFrame(rows)


def _pairs(low, high):
    """Per cell: pairs of extremes on the same side and on opposite sides, high minus low, and all extremes."""
    L, H = low.sum(1).astype(float), high.sum(1).astype(float)
    return L * (L - 1) / 2 + H * (H - 1) / 2, L * H, H - L, L + H


def pit_clustering(pit, cell_type, log_ell, use=None, n_perm=20, seed=0):
    """Clustering of extreme PITs within cells across proteins, per cell type and pooled. use: cell types by
    proteins, which proteins count in each type (all by default). The null shuffles each protein's PIT across
    the cells of its type, n_perm times."""
    from scipy.stats import spearmanr
    rng = np.random.default_rng(seed)
    types = np.unique(cell_type)
    obs, null = {}, {t: [] for t in types}
    for t in types:
        m = cell_type == t
        keep = np.ones(pit.shape[1], dtype=bool) if use is None else use.loc[t].to_numpy(dtype=bool)
        P = pit[m][:, keep]
        obs[t] = _pairs(P < LO, P > HI)
        for _ in range(n_perm):
            Q = np.take_along_axis(P, np.argsort(rng.random(P.shape), axis=0), axis=0)
            s, o, _, _ = _pairs(Q < LO, Q > HI)
            null[t].append((s.sum(), o.sum()))
    rows = []
    for t in list(types) + ["all"]:
        ts = types if t == "all" else [t]
        n = sum(len(obs[u][0]) for u in ts)
        same = sum(obs[u][0].sum() for u in ts) / n
        opp = sum(obs[u][1].sum() for u in ts) / n
        ns = np.array([sum(null[u][i][0] for u in ts) / n for i in range(n_perm)])
        no = np.array([sum(null[u][i][1] for u in ts) / n for i in range(n_perm)])
        signed = np.concatenate([obs[u][2] for u in ts])
        ell_t = np.concatenate([log_ell[cell_type == u] for u in ts])
        rho = spearmanr(signed, ell_t).statistic if signed.std() > 0 else np.nan
        z = lambda x, null_draws: (x - null_draws.mean()) / null_draws.std(ddof=1) if null_draws.std(ddof=1) > 0 else np.nan
        rows.append({"cell_type": t, "cells": n,
                     "extremes_per_cell": float(np.concatenate([obs[u][3] for u in ts]).mean()),
                     "same_side_pairs": same, "same_side_null": ns.mean(),
                     "same_side_ratio": same / ns.mean() if ns.mean() > 0 else np.nan, "same_side_z": z(same, ns),
                     "opposite_pairs": opp, "opposite_null": no.mean(),
                     "opposite_ratio": opp / no.mean() if no.mean() > 0 else np.nan, "opposite_z": z(opp, no),
                     "spearman_high_minus_low_vs_log_ell": rho})
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", required=True)
    ap.add_argument("--scheme", default="donor_k5")
    ap.add_argument("--run", required=True, help="a finished train_cvae.py run (work/<scheme>_<run>/)")
    ap.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--s-pred", type=int, default=100, help="prior draws per cell, as for held out donors")
    ap.add_argument("--n-iw", type=int, default=32)
    ap.add_argument("--n-perm", type=int, default=20, help="shuffles for the clustering null")
    ap.add_argument("--device", default="auto", help="auto, cuda, mps or cpu (Mac runs are for debugging)")
    ap.add_argument("--data-path", choices=["device", "host"], default="device",
                    help="where batches are built, as train_cvae.py --data-path (the same bits either way)")
    ap.add_argument("--max-cells", type=int, default=0, help="debugging: at most this many inner cells per fold")
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    import torch
    torch.set_float32_matmul_precision("high")
    dev = T.pick_device(args.device)
    run_dir = os.path.join(args.work, f"{args.scheme}_{args.run}")
    out = args.out or os.path.join(os.path.dirname(HERE), "results", "phase1_cvae", f"inner_{args.run}")
    paths = {k: os.path.join(run_dir, f"fold{k}", "model.pt") for k in args.folds}
    missing = [k for k, p in paths.items() if not os.path.exists(p)]
    if missing:
        raise SystemExit(f"no model.pt for folds {missing} under {run_dir}")
    os.makedirs(out, exist_ok=True)

    _, ck0 = cvae.load(paths[args.folds[0]])
    split = ck0["args"].get("inner_split") or ""
    if split and not os.path.exists(split):
        split = io.in_work(os.path.basename(split), args.work)
    fixed = bool(ck0["config"].get("fixed_bg"))       # a fixed background run has each fold's own depth factors
    a, proteins, genes, inner, ell, _, pools, pool = T.load_inputs(args.work, args.scheme, split, args.folds[0],
                                                                    "fixed" if fixed else "learned")
    X = a.X.tocsr().astype(np.float32)
    A = a.obsm["protein_counts"][proteins].to_numpy(dtype=np.float32)
    data = cvae.Data(X, A, ell, pool, dev, on_device=args.data_path == "device")
    pairs = T.own_pairs(proteins, genes, dict(a.uns["encoding_gene"]))
    T.log(f"{args.run}: {len(args.folds)} folds, device {dev}, split {split or 'default'}; batches: {data.path()}")

    parts, summary = [], []
    for k in args.folds:
        t0 = time.time()
        model, ck = cvae.load(paths[k])
        model = model.to(dev)
        assert (ck["proteins"], ck["genes"], ck["pools"]) == (proteins, genes, pools), \
            f"fold {k}: model.pt was trained on other proteins, genes or pools than the work folder holds"
        seed = int(ck["args"].get("seed", 0))
        if fixed:
            ell = T.fold_depth(args.work, args.scheme, k, a.obs_names.astype(str), split)
            data.ell = ell.astype(np.float32)
        va_idx = np.flatnonzero(inner_masks(a.obs["sample"], inner, k)[1])
        if args.max_cells and len(va_idx) > args.max_cells:
            va_idx = np.sort(np.random.default_rng(seed).choice(va_idx, args.max_cells, replace=False))
        p = cvae.predict(model, data, va_idx, S=args.s_pred, seed=seed, n_iw=args.n_iw)
        share = cvae.own_slope_share(model, data, va_idx, pairs, seed=[seed, k])
        fold_out = T.prediction_adata(a, va_idx, proteins, p, ell)
        fold_out.uns.update({"fold": k, "run": f"{args.scheme}_{args.run}", "donors": "inner validation",
                             "best_epoch": ck.get("best_epoch"), "s_pred": args.s_pred})
        fold_out.write_h5ad(os.path.join(run_dir, f"fold{k}", "inner_predictions.h5ad"))
        info = {"fold": k, "run": f"{args.scheme}_{args.run}", "inner_val_cells": int(len(va_idx)),
                "inner_val_donors": int(a.obs["donor"].iloc[va_idx].nunique()),
                "inner_share_negative_own_slope": share, "coverage90": float(np.mean(p["in90"])),
                "pit_inside": float(np.mean((p["pit"] >= LO) & (p["pit"] <= HI))),
                "pred_ll": float(np.mean(p["pred_ll"])), "elbo": float(np.mean(p["elbo"])),
                "iw_ll": float(np.mean(p["iw_ll"])), "best_epoch": ck.get("best_epoch"), "s_pred": args.s_pred,
                "max_cells": args.max_cells, "seconds": round(time.time() - t0, 1),
                "data_path": "device" if data.on_device else "host", "data_check_differences": data.check_differences}
        with open(os.path.join(run_dir, f"fold{k}", "inner.json"), "w") as f:
            json.dump(info, f, indent=1)
        summary.append(info)
        parts.append(fold_out)
        T.log(f"fold {k}: {len(va_idx):,} inner validation cells; 90% count coverage {info['coverage90']:.3f}, "
              f"PIT inside 0.05 to 0.95 {info['pit_inside']:.3f}; negative own gene slopes {share:.3f}")

    import anndata as ad
    allc = ad.concat(parts, merge="first", index_unique="-")
    ct = allc.obs["cell_type"].astype(str).to_numpy()
    arr = lambda k: np.asarray(allc.obsm[k], dtype=np.float64)
    pit = arr("cvae_pit")
    expr = expressed_in_type(np.asarray(allc.X, dtype=np.float64), ct, proteins)
    cal = calibration_table(pit, arr("cvae_in90"), arr("cvae_width90"), arr("cvae_crps"), ct, proteins, expr)
    cal.to_csv(os.path.join(out, "calibration_inner.csv"), index=False)
    pit_histograms(pit, ct, proteins).to_csv(os.path.join(out, "pit_inner.csv"), index=False)
    log_ell = np.log(allc.obs["cvae_ell"].to_numpy(dtype=np.float64))
    clus = pd.concat([pit_clustering(pit, ct, log_ell, None, args.n_perm).assign(proteins="all"),
                      pit_clustering(pit, ct, log_ell, expr, args.n_perm).assign(proteins="expressed in the type")],
                     ignore_index=True)
    clus.to_csv(os.path.join(out, "pit_clustering.csv"), index=False)
    overall = {"run": f"{args.scheme}_{args.run}", "folds": args.folds,
               "inner_share_negative_own_slope": float(np.mean([s["inner_share_negative_own_slope"] for s in summary])),
               "pairs": len(cal), "pairs_inside_by_interval": int(cal.pass_interval.sum()),
               "pairs_inside_by_pit": int(cal.pass_pit.sum()), "per_fold": summary}
    with open(os.path.join(out, "inner_summary.json"), "w") as f:
        json.dump(overall, f, indent=1)
    side = lambda v: np.where(v < 0.85, "under 0.85", np.where(v > 0.95, "over 0.95", "inside"))
    print(pd.crosstab(cal.expressed_in_type, side(cal.coverage90)).to_string())
    print(f"pairs inside 0.85 to 0.95: {overall['pairs_inside_by_interval']} of {len(cal)} by the interval, "
          f"{overall['pairs_inside_by_pit']} by the PIT")
    print(clus.round(3).to_string(index=False))
    print(f"negative own gene slopes on inner validation donors (5 fold mean): "
          f"{overall['inner_share_negative_own_slope']:.3f}")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
