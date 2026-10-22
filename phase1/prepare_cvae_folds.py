"""Per fold inputs for the imputation model's fixed background (option (a), recorded on 2026-10-22 after seeing
results): everything set from each fold's training cells only, so no held out or inner validation donor shapes it,
and everything resting on the same cells, the floor cells.

    python phase1/prepare_cvae_folds.py --ref /path/amp_ra_synovium_citeseq_2023-03-12.h5ad --work work/

Per fold (synatlas/depth.py), from the fold's training cells:
  - each antibody's floor types, for all 58 antibodies: the cell types in which most training cells sit at AMP's
    CLR floor (median CLR 0);
  - the depth factor (depth_factor_floor): per pool and antibody, the negative center is the mean log1p count of
    the antibody's floor cells, and the antibody joins the pool's cell fits when it has at least 20 of them (a
    change from the mixture's lower component, made after seeing results: the mixture can jump between solutions
    when the cells change, as CD24 in pool 4 and CD44 in pool 7 did). The per cell step is unchanged: every cell,
    held out and inner validation ones included, gets its factor from its own ADT against those centers, divided
    by the training cells' median;
  - the fixed background per pool and antibody: the floor cells' trimmed mean of count / depth (top 5% of cells
    left out), at least 1e-3; a pool with under 20 such cells takes the antibody's median over the other pools.
train_cvae.py (--background fixed, the default) holds it fixed and sets the protein units c_i from it.

Reads <work>/ref_panel.h5ad, <work>/splits_<scheme>_inner.csv (phase1/prepare_cvae.py) and the counts and CLR of all
58 antibodies from --ref (the 12 the model leaves out help the depth factor). Writes <work>/cvae_folds_<scheme>/:
    fold<k>_depth.csv.gz      per cell: ell, mu1, n_antibodies, fallback (as cvae_depth.csv.gz)
    fold<k>_centers.csv       per pool and antibody: the floor cells' mean log1p count (mu1), their number, usable
    fold<k>_background.csv    per pool, the fixed background of each of the 46 antibodies (count per unit depth)
    fold<k>_floor.csv         per antibody (all 58): its floor types; for the 46, per pool, the training floor cells
                              behind the background and whether it was filled from other pools
    all_depth.csv.gz          the same depth factor with every cell as a training cell, for comparison only
    report.json               per fold and across folds: the checks printed below, and the settings
"""
import argparse
import itertools
import json
import os
import sys

import h5py
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from synatlas import depth, io  # noqa: E402
from synatlas.splits import inner_masks  # noqa: E402


def compare(x, y):
    """Spearman, and the median and 95th percentile of |log(x / y)|."""
    lr = np.abs(np.log(x / y))
    return {"spearman": round(float(spearmanr(x, y).statistic), 4), "median_abs_log_ratio": round(float(np.median(lr)), 4),
            "q95_abs_log_ratio": round(float(np.quantile(lr, 0.95)), 4)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ref", required=True, help="the AMP h5ad (all 58 antibodies' counts and CLR)")
    ap.add_argument("--work", required=True)
    ap.add_argument("--scheme", default="donor_k5")
    ap.add_argument("--inner-split", default="", help="default: <work>/splits_<scheme>_inner.csv")
    ap.add_argument("--folds", type=int, nargs="*", default=None, help="default: every fold of the split")
    ap.add_argument("--trim", type=float, default=0.05, help="share of floor cells with the highest counts left out")
    ap.add_argument("--min-cells", type=int, default=20,
                    help="floor cells a pool needs for an antibody's center (else it is left out of the pool's fits) "
                         "and for its background (else the median of the other pools)")
    args = ap.parse_args()

    import anndata as ad
    a = ad.read_h5ad(os.path.join(args.work, "ref_panel.h5ad"))
    names = a.obs_names.astype(str)
    used = list(a.obsm["protein_counts"].columns)
    full = dict(a.uns["protein_full_name"])
    counts46 = a.obsm["protein_counts"][used].astype(np.float64)
    clr46 = a.obsm["protein_clr"][used].astype(np.float64)
    ct = a.obs["cell_type"].astype(str).to_numpy()
    pools = a.obs["sequencing_pool"].astype(str).to_numpy()
    with h5py.File(args.ref, "r") as f:
        counts58 = io.read_obsm_frame(args.ref, "protein_counts").astype(np.float64)
        clr58 = io.read_obsm_frame(args.ref, "protein_clr").astype(np.float64)
        ref_names = f["obs"][f["obs"].attrs.get("_index", "_index")][:]
    ref_names = [x.decode() if isinstance(x, bytes) else str(x) for x in ref_names]
    assert ref_names == list(names), "ref_panel.h5ad and --ref hold different cells or order"
    assert list(clr58.columns) == list(counts58.columns)
    counts58.index = clr58.index = names
    split = args.inner_split or os.path.join(args.work, f"splits_{args.scheme}_inner.csv")
    inner = pd.read_csv(split)
    folds = args.folds if args.folds is not None else sorted(int(k) for k in inner["fold"].unique() if k >= 0)
    out = os.path.join(args.work, f"cvae_folds_{args.scheme}")
    os.makedirs(out, exist_ok=True)
    total = counts58.sum(1).to_numpy()

    old = None
    path_old = os.path.join(args.work, "cvae_depth.csv.gz")
    if os.path.exists(path_old):
        e = pd.read_csv(path_old, index_col=0)["ell"]
        old = e.set_axis(e.index.astype(str)).reindex(names).to_numpy()
    by_type = lambda v: {t: round(float(np.median(v[ct == t])), 3) for t in sorted(set(ct))}

    # the same depth factor with every cell as a training cell, for comparison only
    cells_all, _, types_all = depth.depth_factor_floor(counts58, clr58, ct, pools, None, args.min_cells)
    ell_all = cells_all["ell"].to_numpy()
    cells_all.index = names
    cells_all.index.name = "cell"
    cells_all[["ell", "mu1", "n_antibodies", "fallback"]].to_csv(os.path.join(out, "all_depth.csv.gz"))
    report = {"split": os.path.basename(split), "scheme": args.scheme, "trim": args.trim, "min_cells": args.min_cells,
              "centers": "floor cells' mean log1p count", "all_cells": {
                  "spearman_total_adt": round(float(spearmanr(ell_all, total).statistic), 4),
                  "median_by_type": by_type(ell_all)}, "folds": {}}
    if old is not None:
        report["all_cells"]["against_old_depth_factor"] = compare(ell_all, old)
        report["old_depth_factor"] = {"spearman_total_adt": round(float(spearmanr(old, total).statistic), 4),
                                      "median_by_type": by_type(old)}
    print(f"all cells: Spearman with total ADT {report['all_cells']['spearman_total_adt']}, median by type "
          f"{report['all_cells']['median_by_type']}" + (f"; against the old depth factor "
          f"{report['all_cells']['against_old_depth_factor']} (old: total ADT {report['old_depth_factor']['spearman_total_adt']}"
          f", by type {report['old_depth_factor']['median_by_type']})" if old is not None else ""), flush=True)

    ells, fits, types = {}, {}, {}
    for k in folds:
        fit = inner_masks(a.obs["sample"], inner, k)[0]
        cells, centers, types58 = depth.depth_factor_floor(counts58, clr58, ct, pools, fit, args.min_cells)
        ell = cells["ell"].to_numpy()
        types46 = {ab: types58[full[ab]] for ab in used}
        bg, _, n, filled = depth.floor_background(counts46, clr46, ct, pools, ell, fit, trim=args.trim,
                                                  min_cells=args.min_cells, types=types46)
        cells.index = names
        cells.index.name = "cell"
        cells[["ell", "mu1", "n_antibodies", "fallback"]].to_csv(os.path.join(out, f"fold{k}_depth.csv.gz"))
        centers.to_csv(os.path.join(out, f"fold{k}_centers.csv"), index=False)
        bg.to_csv(os.path.join(out, f"fold{k}_background.csv"))
        fl = pd.DataFrame({"antibody": list(counts58.columns),
                           "floor_types": ["; ".join(types58[ab]) for ab in counts58.columns]})
        short = {full[ab]: ab for ab in used}
        for p in bg.index:
            fl[f"cells_pool{p}"] = [n.loc[p, short[ab]] if ab in short else np.nan for ab in counts58.columns]
            fl[f"filled_pool{p}"] = [bool(filled.loc[p, short[ab]]) if ab in short else np.nan for ab in counts58.columns]
        fl.to_csv(os.path.join(out, f"fold{k}_floor.csv"), index=False)
        unusable = centers[~centers.usable].groupby("pool").antibody.apply(list).to_dict()
        r = {"training_cells": int(fit.sum()), "other_cells": int((~fit).sum()),
             "pools_without_training_cells": sorted(set(pools) - set(pools[fit])),
             "ell_median_training": round(float(np.median(ell[fit])), 4),
             "ell_median_other": round(float(np.median(ell[~fit])), 4),
             "against_all_cells": compare(ell, ell_all),
             "spearman_total_adt": round(float(spearmanr(ell, total).statistic), 4),
             "median_by_type": by_type(ell),
             "antibodies_left_out_of_fits_by_pool": unusable,
             "floor_types_differing_from_all_cells": [ab for ab in counts58.columns if types58[ab] != types_all[ab]],
             "background_min": round(float(bg.to_numpy().min()), 4),
             "background_max": round(float(bg.to_numpy().max()), 3),
             "background_max_at": "{} pool {}".format(*bg.stack().idxmax()[::-1]),
             "pairs_filled_from_other_pools": int(filled.to_numpy().sum()),
             "pairs_at_lowest": int((bg.to_numpy() <= 1e-3).sum()),
             "fewest_floor_cells_behind_a_background": int(n.to_numpy().min())}
        if old is not None:
            r["against_old_depth_factor"] = compare(ell, old)
        report["folds"][str(k)] = r
        ells[k], fits[k], types[k] = ell, fit, types58
        print(f"fold {k}: {r['training_cells']:,} training cells; against all cells {r['against_all_cells']}; total ADT "
              f"{r['spearman_total_adt']}; by type {r['median_by_type']}; background {r['background_min']} to "
              f"{r['background_max']} ({r['background_max_at']}), {r['pairs_filled_from_other_pools']} filled; floor "
              f"types differing from all cells': {r['floor_types_differing_from_all_cells'] or 'none'}; left out of "
              f"fits: {unusable or 'none'}", flush=True)

    if len(folds) > 1:
        pairs = [compare(ells[i], ells[j])["spearman"] for i, j in itertools.combinations(folds, 2)]
        stack = np.column_stack([np.where(fits[k], np.log(ells[k]), np.nan) for k in folds])
        n_train = np.isfinite(stack).sum(1)
        spread = np.exp(np.nanmax(stack, 1) - np.nanmin(stack, 1))[n_train >= 2] - 1
        differ = [ab for ab in counts58.columns if len({tuple(types[k][ab]) for k in folds}) > 1]
        report["across_folds"] = {
            "pairwise_spearman_min": min(pairs), "pairwise_spearman_max": max(pairs),
            "folds_per_cell_as_training_cell": {int(i): int(v) for i, v in pd.Series(n_train).value_counts().sort_index().items()},
            "spread_max_over_min_minus_1_median": round(float(np.median(spread)), 4),
            "spread_max_over_min_minus_1_q95": round(float(np.quantile(spread, 0.95)), 4),
            "floor_types_differing_between_folds": {ab: {str(k): "; ".join(types[k][ab]) for k in folds} for ab in differ}}
        s = report["across_folds"]
        print(f"across folds: pairwise Spearman {s['pairwise_spearman_min']} to {s['pairwise_spearman_max']}; a training "
              f"cell's depth factor varies across the folds it trains in by {s['spread_max_over_min_minus_1_median']:.1%} "
              f"(median) and {s['spread_max_over_min_minus_1_q95']:.1%} (95th percentile); floor types differing "
              f"between folds: {differ or 'none'}", flush=True)
    with open(os.path.join(out, "report.json"), "w") as f:
        json.dump(report, f, indent=1, default=str)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
