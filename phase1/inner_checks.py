"""Stage A checks on the inner validation donors, from each fold's trained model (model.pt, no retraining),
so that calibration fixes and the choice of lambda never use the held out donors.

    python phase1/inner_checks.py --work $WORK --run cvae_d16_w256

For each fold of work/<scheme>_<run>/, rebuilds the fold's inner validation donors (the run's own inner split)
and predicts them from RNA alone exactly as train_cvae.py predicts held out donors (S prior draws, decoded;
the count checks against each cell's measured ADT), and computes the share of negative own gene slopes over
up to 20,000 of them (cvae.own_slope_share, the same draw train_cvae.py makes). It also draws the model's own
counts for the same cells (cvae.simulate: one prior draw per cell and, with the per sample term, one log gamma
per sample, shared by all its cells) and their randomized PITs against the same predictive counts, the null of
the donor checks (on generators of their own, so no other output changes). Writes, per fold,
inner_predictions.h5ad (train_fold.py's layout, with cvae_pit_null) and inner.json (the share, coverage, sizes),
and across folds results/phase1_cvae/inner_<run>/ (or --out):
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
    x_check_inner.csv      the x check on the inner donors' floor cells, per pool and antibody: the floor
                           cells (a cell inner in two folds counts once per fold), the unique donors among them,
                           the median of x / c_i (x the median of the prior draws, each cell with its fold's c_i)
                           and whether it is at most 5%; it passes when at least 90% of the pairs are. The floor
                           types are each fold's training cells' (prepare_cvae_folds.py's fold<k>_floor.csv, the
                           fixed background's), so the check uses no held out donor
    donors_inner.csv       the donor checks, per inner donor over its cell types with at least 20 inner cells (a
                           donor inner in two folds pools both folds' cells): its expressed pairs (cell type and
                           protein), how many have their median PIT above 0.5 and a two sided sign test of that
                           count against half, the mean shift (median PIT minus 0.5) of its expressed and of its
                           unexpressed pairs; the same on the model's own counts (suffix _null)
    ell_trend_inner.csv    per cell type, the l_c trend of expressed proteins split within and between donors
                           (ell_trend): each cell's expressed PITs over 0.95 minus those under 0.05, its Spearman
                           correlation with log l_c over all cells, within donors and between donors (their means
                           against their median log l_c), and the share of log l_c's variance between donors
    inner_summary.json     per fold and overall: the share of negative own gene slopes, coverage, sizes, the x
                           check's share of pairs, the donor checks' counts and spreads, and the combined term's pass
                           line items 1 to 4 with their counts
With --x-check-only, only x_check_inner.csv, and with --ell-trend-only only ell_trend_inner.csv, from the
inner_predictions.h5ad files a run's inner checks already wrote (nothing predicted). With --draw-sets N, only
draw_sets_inner.csv: N fresh draw sets of the predictive counts (each its own prior draws, gammas, counts and PIT tie
breaks, from seeds the run's plus 1000, 2000 and so on), each scored as the inner checks score the run's own draws, with
items 1 to 4 per set and whether all four hold. Reading pit_clustering.csv: extremes on the same side in excess (opposite sides near the null) point to the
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
X_LIMIT, X_SHARE = 0.05, 0.90                         # the x check, recorded on 2026-10-22
ITEMS = {"expressed_below_85": 10, "expressed_above_95": 5, "unexpressed_inside_by_pit": 194}   # the combined term's
# pass line, items 1 to 3 (recorded on 2026-10-30); item 4 is every fold's 90% coverage within 85% to 95%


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


def x_check(xu, floor, pool, donor, pools, prots):
    """The x check's table: per pool and antibody, over the floor cells (floor: cells by antibodies), their count,
    the unique donors among them, the median of x / c_i (xu) and whether it is at most X_LIMIT. The check passes
    when at least X_SHARE of the pairs are; a pair without floor cells counts as not at most."""
    rows = []
    for k in pools:
        in_pool = pool == k
        for j, p in enumerate(prots):
            m = in_pool & floor[:, j]
            rows.append({"pool": k, "antibody": p, "floor_cells": int(m.sum()), "donors": len(set(donor[m])),
                         "median_x_over_unit": float(np.median(xu[m, j])) if m.any() else np.nan})
    t = pd.DataFrame(rows)
    t["at_most_5pct"] = t.median_x_over_unit <= X_LIMIT
    return t


def report_x_check(parts, pools, prots, out):
    """x_check on the folds' parts (x / c_i, floor, pool, donor per cell), written and printed; returns the share."""
    xu, floor, pool, donor = (np.concatenate(v) for v in zip(*parts))
    t = x_check(xu, floor, pool, donor, pools, prots)
    t.to_csv(os.path.join(out, "x_check_inner.csv"), index=False)
    share = float(t.at_most_5pct.mean())
    print(f"x check on the inner donors' floor cells: x's median over c_i at most 5% in {share:.1%} of the {len(t)} "
          f"(pool, antibody) pairs (pass: at least {X_SHARE:.0%}: {'passes' if share >= X_SHARE else 'fails'}); over "
          f"pairs, median {t.median_x_over_unit.median():.1%}, 90th percentile {t.median_x_over_unit.quantile(0.9):.1%}; "
          f"unique donors per pair {t.donors.min()} to {t.donors.max()} (median {t.donors.median():.0f}), floor cells "
          f"{t.floor_cells.min():,} to {t.floor_cells.max():,}")
    return share


def donor_pairs(pit, cell_type, donor, prots, expressed, min_cells=20):
    """Per donor and cell type with at least min_cells cells, per protein: the shift (the median PIT minus 0.5) and
    whether the type expresses the protein."""
    rows = []
    for (dn, t), idx in pd.Series(np.arange(len(cell_type))).groupby([donor, cell_type]):
        if len(idx) >= min_cells:
            rows.append(pd.DataFrame({"donor": dn, "cell_type": t, "protein": prots, "cells": len(idx),
                                      "expressed": expressed.loc[t, prots].to_numpy(dtype=bool),
                                      "shift": np.median(pit[idx.to_numpy()], axis=0) - 0.5}))
    return pd.concat(rows, ignore_index=True)


def donor_checks(pit, pit_null, cell_type, donor, prots, expressed, min_cells=20):
    """donors_inner.csv: per donor, its expressed pairs, how many have a shift above 0, the two sided sign test of that
    count against half and the mean shift, and the mean shift of its unexpressed pairs, from the measured PITs and
    (suffix _null) from those of the model's own counts."""
    from scipy.stats import binomtest
    parts = []
    for suffix, P in [("", pit), ("_null", pit_null)]:
        dp = donor_pairs(P, cell_type, donor, prots, expressed, min_cells)
        t = dp[dp.expressed].groupby("donor")["shift"].agg(pairs="size", above=lambda s: int((s > 0).sum()),
                                                           mean_shift="mean")
        t["p_sign"] = [binomtest(int(r.above), int(r.pairs), 0.5).pvalue for r in t.itertuples()]
        t["unexpressed_mean_shift"] = dp[~dp.expressed].groupby("donor")["shift"].mean()
        parts.append(t.add_suffix(suffix))
    return parts[0].join(parts[1], how="outer")


def donor_summary(t):
    """The donor checks' numbers: donors whose expressed pairs sit on one side (sign test p < 0.01), and the SD over
    donors of the mean shift of their expressed and their unexpressed pairs, measured and on the model's own counts."""
    out = {"donors": int(t.pairs.notna().sum())}
    for s in ("", "_null"):
        out[f"one_side_p01{s}"] = int((t[f"p_sign{s}"] < 0.01).sum())
        out[f"sd_mean_shift_expressed{s}"] = float(t[f"mean_shift{s}"].std())
        out[f"sd_mean_shift_unexpressed{s}"] = float(t[f"unexpressed_mean_shift{s}"].std())
    return out


def pass_items(cal, fold_coverage):
    """Items 1 to 4 of the combined term's pass line (recorded on 2026-10-30) from a calibration table (calibration_table)
    and each fold's 90% count coverage: the counts, and whether each item holds."""
    e = cal.expressed_in_type.to_numpy(dtype=bool)
    n1, n2 = int((e & (cal.coverage90 < 0.85)).sum()), int((e & (cal.coverage90 > 0.95)).sum())
    n3 = int((~e & cal.pass_pit).sum())
    cov = np.asarray(fold_coverage, dtype=np.float64)
    out = {"expressed_pairs": int(e.sum()), "expressed_below_85": n1, "expressed_above_95": n2,
           "unexpressed_pairs": int((~e).sum()), "unexpressed_inside_by_pit": n3,
           "fold_coverage_min": float(cov.min()), "fold_coverage_max": float(cov.max()),
           "item1": n1 <= ITEMS["expressed_below_85"], "item2": n2 <= ITEMS["expressed_above_95"],
           "item3": n3 >= ITEMS["unexpressed_inside_by_pit"], "item4": bool(((cov >= 0.85) & (cov <= 0.95)).all())}
    out["items_1_to_4"] = bool(out["item1"] and out["item2"] and out["item3"] and out["item4"])
    return out


def ell_trend(pit, cell_type, donor, log_ell, prots, expressed, min_cells=20):
    """The l_c trend of expressed proteins, within and between donors, per cell type over the donors with at least
    min_cells of its cells: per cell, its expressed proteins' PITs over 0.95 minus those under 0.05, and its Spearman
    correlation with log l_c over those cells (total), within donors (the cell's count minus its donor's mean, against
    its log l_c minus its donor's median) and between donors (the donors' mean counts against their median log l_c),
    with the share of log l_c's variance between donors (their medians)."""
    from scipy.stats import spearmanr
    rows = []
    for t in np.unique(cell_type):
        m = cell_type == t
        P = pit[m][:, expressed.loc[t, prots].to_numpy(dtype=bool)]
        g = pd.DataFrame({"donor": donor[m], "hl": (P > HI).sum(1).astype(float) - (P < LO).sum(1), "log_ell": log_ell[m]})
        g = g[g.groupby("donor")["donor"].transform("size") >= min_cells]
        by = g.groupby("donor")
        dmed = by["log_ell"].transform("median")
        dd = by.agg(hl=("hl", "mean"), ell=("log_ell", "median"))
        rows.append({"cell_type": t, "cells": len(g), "donors": len(dd), "total": spearmanr(g.hl, g.log_ell).statistic,
                     "within_donors": spearmanr(g.hl - by["hl"].transform("mean"), g.log_ell - dmed).statistic,
                     "between_donors": spearmanr(dd.hl, dd.ell).statistic,
                     "log_ell_variance_between_donors": float(((dmed - g.log_ell.mean()) ** 2).mean() / g.log_ell.var(ddof=0))})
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
    ap.add_argument("--x-check-only", action="store_true",
                    help="only the x check, from the run's existing inner_predictions.h5ad files")
    ap.add_argument("--ell-trend-only", action="store_true",
                    help="only the l_c trend within and between donors, from the run's existing inner_predictions.h5ad files")
    ap.add_argument("--draw-sets", type=int, default=0, metavar="N",
                    help="only N fresh draw sets of the predictive counts (seeds the run's plus 1000, 2000, ...) and how often "
                         "the pass line's items 1 to 4 hold on them (draw_sets_inner.csv)")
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
    full, pool_names = dict(a.uns["protein_full_name"]), [str(k) for k in pools]
    cell_type, donor = a.obs["cell_type"].astype(str).to_numpy(), a.obs["donor"].astype(str).to_numpy()
    pool_name = np.asarray(pool_names)[pool]

    def x_part(k, model, idx, median):
        """The fold's cells idx for the x check: x / c_i with the fold's c_i, and their floor cells by the floor
        types of the fold's training cells."""
        fl = pd.read_csv(os.path.join(T.fold_folder(args.work, args.scheme, split), f"fold{k}_floor.csv"),
                         keep_default_na=False).set_index("antibody").floor_types
        floor = np.column_stack([np.isin(cell_type[idx], fl[full[p]].split("; ")) for p in proteins])
        unit = model.x_scale.cpu().numpy().astype(np.float64)
        return np.asarray(median, dtype=np.float32).astype(np.float64) / unit[None, :], floor, pool_name[idx], donor[idx]

    if args.x_check_only:
        import anndata as ad
        pos = pd.Series(np.arange(a.n_obs), index=a.obs_names.astype(str))
        parts = []
        for k in args.folds:
            model, _ = cvae.load(paths[k])
            q = ad.read_h5ad(os.path.join(run_dir, f"fold{k}", "inner_predictions.h5ad"))
            parts.append(x_part(k, model, pos[q.obs_names.astype(str)].to_numpy(), q.obsm["cvae"][proteins].to_numpy()))
        report_x_check(parts, pool_names, proteins, out)
        print(f"wrote {out}")
        return
    if args.ell_trend_only:
        import anndata as ad
        q = ad.concat([ad.read_h5ad(os.path.join(run_dir, f"fold{k}", "inner_predictions.h5ad")) for k in args.folds],
                      merge="first", index_unique="-")
        ct_q = q.obs["cell_type"].astype(str).to_numpy()
        trend = ell_trend(np.asarray(q.obsm["cvae_pit"], dtype=np.float64), ct_q, q.obs["donor"].astype(str).to_numpy(),
                          np.log(q.obs["cvae_ell"].to_numpy(dtype=np.float64)), proteins,
                          expressed_in_type(np.asarray(q.X, dtype=np.float64), ct_q, proteins))
        trend.to_csv(os.path.join(out, "ell_trend_inner.csv"), index=False)
        print(trend.round(3).to_string(index=False))
        print(f"wrote {out}")
        return
    X = a.X.tocsr().astype(np.float32)
    A = a.obsm["protein_counts"][proteins].to_numpy(dtype=np.float32)
    data = cvae.Data(X, A, ell, pool, dev, on_device=args.data_path == "device")
    pairs = T.own_pairs(proteins, genes, dict(a.uns["encoding_gene"]))
    T.log(f"{args.run}: {len(args.folds)} folds, device {dev}, split {split or 'default'}; batches: {data.path()}")

    def inner_cells(k, seed):
        va = np.flatnonzero(inner_masks(a.obs["sample"], inner, k)[1])
        if args.max_cells and len(va) > args.max_cells:
            va = np.sort(np.random.default_rng(seed).choice(va, args.max_cells, replace=False))
        return va

    if args.draw_sets:       # each set its own prior draws, gammas, counts and PIT tie breaks, scored as the inner checks
        keys = ("pit", "in90", "width90", "crps")
        sets = {j: {**{key: [] for key in keys}, "coverage": []} for j in range(1, args.draw_sets + 1)}
        truth, cts = [], []
        for k in args.folds:
            model, ck = cvae.load(paths[k])
            model = model.to(dev)
            seed = int(ck["args"].get("seed", 0))
            if fixed:
                data.ell = T.fold_depth(args.work, args.scheme, k, a.obs_names.astype(str), split).astype(np.float32)
            va_idx = inner_cells(k, seed)
            truth.append(a.obsm["protein_clr"][proteins].to_numpy().astype(np.float32)[va_idx])
            cts.append(cell_type[va_idx])
            for j, v in sets.items():
                p = cvae.predict(model, data, va_idx, S=args.s_pred, seed=seed + 1000 * j, n_iw=0)
                for key in keys:                                     # stored as the inner checks store them
                    v[key].append(np.asarray(p[key], dtype=np.float32))
                v["coverage"].append(float(np.mean(p["in90"])))
            T.log(f"fold {k}: {len(va_idx):,} inner validation cells, {args.draw_sets} fresh draw sets")
        ct = np.concatenate(cts)
        expr = expressed_in_type(np.concatenate(truth).astype(np.float64), ct, proteins)
        rows = [{"set": j, "seed_offset": 1000 * j,
                 **pass_items(calibration_table(*(np.concatenate(v[key]).astype(np.float64) for key in keys), ct, proteins,
                                                expr), v["coverage"])} for j, v in sets.items()]
        t = pd.DataFrame(rows)
        t.to_csv(os.path.join(out, "draw_sets_inner.csv"), index=False)
        print(t.round(3).to_string(index=False))
        print(f"items 1 to 4 hold on {int(t.items_1_to_4.sum())} of {len(t)} fresh draw sets; wrote {out}")
        return

    parts, summary, xparts = [], [], []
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
        va_idx = inner_cells(k, seed)
        null, _ = cvae.simulate(model, data, va_idx, a.obs["sample"].astype(str).to_numpy()[va_idx], seed=seed + 31)
        p = cvae.predict(model, data, va_idx, S=args.s_pred, seed=seed, n_iw=args.n_iw, null=null)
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
        xparts.append(x_part(k, model, va_idx, p["median"]))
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
    x_share = report_x_check(xparts, pool_names, proteins, out)
    donor_all = allc.obs["donor"].astype(str).to_numpy()
    don = donor_checks(pit, arr("cvae_pit_null"), ct, donor_all, proteins, expr)
    don.to_csv(os.path.join(out, "donors_inner.csv"))
    ds = donor_summary(don)
    trend = ell_trend(pit, ct, donor_all, log_ell, proteins, expr)
    trend.to_csv(os.path.join(out, "ell_trend_inner.csv"), index=False)
    items = pass_items(cal, [s["coverage90"] for s in summary])
    overall = {"run": f"{args.scheme}_{args.run}", "folds": args.folds,
               "inner_share_negative_own_slope": float(np.mean([s["inner_share_negative_own_slope"] for s in summary])),
               "pairs": len(cal), "pairs_inside_by_interval": int(cal.pass_interval.sum()),
               "pairs_inside_by_pit": int(cal.pass_pit.sum()), "x_check_inner_share": x_share, "donor_checks": ds,
               "pass_line_items_1_to_4": items, "per_fold": summary}
    with open(os.path.join(out, "inner_summary.json"), "w") as f:
        json.dump(overall, f, indent=1)
    side = lambda v: np.where(v < 0.85, "under 0.85", np.where(v > 0.95, "over 0.95", "inside"))
    print(pd.crosstab(cal.expressed_in_type, side(cal.coverage90)).to_string())
    print(f"pairs inside 0.85 to 0.95: {overall['pairs_inside_by_interval']} of {len(cal)} by the interval, "
          f"{overall['pairs_inside_by_pit']} by the PIT")
    print(clus.round(3).to_string(index=False))
    print(f"donor checks ({ds['donors']} inner donors, cell types with at least 20 of their cells): expressed pairs on one "
          f"side (sign test p < 0.01) for {ds['one_side_p01']}, on the model's own counts {ds['one_side_p01_null']}; SD of "
          f"the donors' mean shift, expressed {ds['sd_mean_shift_expressed']:.3f} (own counts "
          f"{ds['sd_mean_shift_expressed_null']:.3f}), unexpressed {ds['sd_mean_shift_unexpressed']:.3f} "
          f"({ds['sd_mean_shift_unexpressed_null']:.3f})")
    print("l_c trend of expressed proteins (extremes high minus low against log l_c), within and between donors:")
    print(trend.round(3).to_string(index=False))
    print(f"pass line items 1 to 4: expressed pairs under 85% {items['expressed_below_85']} of {items['expressed_pairs']} "
          f"(at most 10), over 95% {items['expressed_above_95']} (at most 5), unexpressed pairs inside by PIT "
          f"{items['unexpressed_inside_by_pit']} of {items['unexpressed_pairs']} (at least 194), coverage per fold "
          f"{items['fold_coverage_min']:.3f} to {items['fold_coverage_max']:.3f} (each within 0.85 to 0.95): "
          f"{'all four hold' if items['items_1_to_4'] else 'not all hold'}")
    print(f"negative own gene slopes on inner validation donors (5 fold mean): "
          f"{overall['inner_share_negative_own_slope']:.3f}")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
