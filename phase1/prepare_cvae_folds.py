"""Per fold inputs for the imputation model's fixed background (option (a), recorded on 2026-10-22 after seeing
results): everything set from each fold's training cells only, so no held out or inner validation donor shapes it.

    python phase1/prepare_cvae_folds.py --ref /path/amp_ra_synovium_citeseq_2023-03-12.h5ad --work work/

Per fold (synatlas/depth.py):
  - the depth factor: the per pool negative centers and the median it is divided by come from the training cells,
    all of them (no 20,000 cell sample per pool, whose seed alone moves the factor: Spearman 0.98 between two
    seeds over all cells); every cell, held out and inner validation ones included, gets its factor from its own
    ADT against those centers, as before;
  - each antibody's floor types: the cell types in which most training cells sit at AMP's CLR floor (median 0);
  - the fixed background per pool and antibody: the floor cells' trimmed mean of count / depth (top 5% of cells
    left out), at least 1e-3; a pool with under 20 such cells takes the antibody's median over the other pools.
train_cvae.py (--background fixed, the default) holds it fixed and sets the protein units c_i from it.

Reads <work>/ref_panel.h5ad, <work>/splits_<scheme>_inner.csv (phase1/prepare_cvae.py) and the counts of all 58
antibodies from --ref (the 12 the model leaves out help the depth factor). Writes <work>/cvae_folds_<scheme>/:
    fold<k>_depth.csv.gz      per cell: ell, mu1, n_antibodies, fallback (as cvae_depth.csv.gz)
    fold<k>_centers.csv       per pool and antibody: the training cells' negative center, usable, filled
    fold<k>_background.csv    per pool, the fixed background of each of the 46 antibodies (count per unit depth)
    fold<k>_floor.csv         per antibody: its floor types; per pool, the training floor cells used and whether
                              the value was filled from other pools
    report.json               per fold: cells, the depth factor against the all cell one (cvae_depth.csv.gz), the
                              floor types against all cells', the background's range, filled pairs; the settings
"""
import argparse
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


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ref", required=True, help="the AMP h5ad (all 58 antibodies' counts)")
    ap.add_argument("--work", required=True)
    ap.add_argument("--scheme", default="donor_k5")
    ap.add_argument("--inner-split", default="", help="default: <work>/splits_<scheme>_inner.csv")
    ap.add_argument("--folds", type=int, nargs="*", default=None, help="default: every fold of the split")
    ap.add_argument("--min-negative", type=float, default=0.10)
    ap.add_argument("--trim", type=float, default=0.05, help="share of floor cells with the highest counts left out")
    ap.add_argument("--min-cells", type=int, default=20)
    ap.add_argument("--max-cells", type=int, default=0,
                    help="most training cells per pool for the centers' mixtures, a random sample above it (0: all)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    import anndata as ad
    a = ad.read_h5ad(os.path.join(args.work, "ref_panel.h5ad"))
    names = a.obs_names.astype(str)
    used = list(a.obsm["protein_counts"].columns)
    counts46 = a.obsm["protein_counts"][used].astype(np.float64)
    clr46 = a.obsm["protein_clr"][used].astype(np.float64)
    ct = a.obs["cell_type"].astype(str).to_numpy()
    pools = a.obs["sequencing_pool"].astype(str).to_numpy()
    with h5py.File(args.ref, "r") as f:
        counts58 = io.read_obsm_frame(args.ref, "protein_counts").astype(np.float64)
        ref_names = f["obs"][f["obs"].attrs.get("_index", "_index")][:]
    counts58.index = [x.decode() if isinstance(x, bytes) else str(x) for x in ref_names]
    assert list(counts58.index) == list(names), "ref_panel.h5ad and --ref hold different cells or order"
    split = args.inner_split or os.path.join(args.work, f"splits_{args.scheme}_inner.csv")
    inner = pd.read_csv(split)
    folds = args.folds if args.folds is not None else sorted(int(k) for k in inner["fold"].unique() if k >= 0)
    out = os.path.join(args.work, f"cvae_folds_{args.scheme}")
    os.makedirs(out, exist_ok=True)

    path_all = os.path.join(args.work, "cvae_depth.csv.gz")
    ell_all = None
    if os.path.exists(path_all):
        e = pd.read_csv(path_all, index_col=0)["ell"]
        ell_all = e.set_axis(e.index.astype(str)).reindex(names).to_numpy()
    med_all = clr46.groupby(ct).median()
    floor_all = {ab: sorted(med_all.index[med_all[ab] == 0]) for ab in used}

    report = {"split": os.path.basename(split), "scheme": args.scheme, "min_negative": args.min_negative,
              "trim": args.trim, "min_cells": args.min_cells, "max_cells": args.max_cells, "seed": args.seed,
              "folds": {}}
    for k in folds:
        fit = inner_masks(a.obs["sample"], inner, k)[0]
        cells, centers = depth.depth_factor(counts58, pools, args.min_negative, seed=args.seed, fit=fit,
                                            max_cells=args.max_cells or len(pools))
        ell = cells["ell"].to_numpy()
        bg, floor_types, n, filled = depth.floor_background(counts46, clr46, ct, pools, ell, fit, trim=args.trim,
                                                            min_cells=args.min_cells)
        cells.index = names
        cells.index.name = "cell"
        cells[["ell", "mu1", "n_antibodies", "fallback"]].to_csv(os.path.join(out, f"fold{k}_depth.csv.gz"))
        centers.to_csv(os.path.join(out, f"fold{k}_centers.csv"), index=False)
        bg.to_csv(os.path.join(out, f"fold{k}_background.csv"))
        fl = pd.DataFrame({"antibody": used, "floor_types": ["; ".join(floor_types[ab]) for ab in used]})
        for p in bg.index:
            fl[f"cells_pool{p}"] = n.loc[p].to_numpy()
            fl[f"filled_pool{p}"] = filled.loc[p].to_numpy()
        fl.to_csv(os.path.join(out, f"fold{k}_floor.csv"), index=False)
        held = ~fit
        r = {"training_cells": int(fit.sum()), "other_cells": int(held.sum()),
             "pools_without_training_cells": sorted(set(pools) - set(pools[fit])),
             "ell_median_training": round(float(np.median(ell[fit])), 4),
             "ell_median_other": round(float(np.median(ell[held])), 4),
             "floor_types_differing_from_all_cells": [ab for ab in used if floor_types[ab] != floor_all[ab]],
             "background_min": round(float(bg.to_numpy().min()), 4),
             "background_max": round(float(bg.to_numpy().max()), 3),
             "background_max_at": "{} pool {}".format(*bg.stack().idxmax()[::-1]),
             "pairs_filled_from_other_pools": int(filled.to_numpy().sum()),
             "pairs_at_lowest": int((bg.to_numpy() <= 1e-3).sum()),
             "fewest_floor_cells": int(n.to_numpy().min())}
        if ell_all is not None:
            r["spearman_ell_with_all_cells"] = round(float(spearmanr(ell, ell_all).statistic), 4)
            r["median_abs_log_ratio_ell"] = round(float(np.median(np.abs(np.log(ell / ell_all)))), 4)
        report["folds"][str(k)] = r
        print(f"fold {k}: {r['training_cells']:,} training cells; depth factor median {r['ell_median_training']} "
              f"(training), {r['ell_median_other']} (others)"
              + (f", Spearman {r['spearman_ell_with_all_cells']} with the all cell one" if ell_all is not None else "")
              + f"; background {r['background_min']} to {r['background_max']} ({r['background_max_at']}); "
              f"{r['pairs_filled_from_other_pools']} pairs filled, {r['pairs_at_lowest']} at 1e-3; floor types "
              f"differing from all cells': {r['floor_types_differing_from_all_cells'] or 'none'}", flush=True)
    with open(os.path.join(out, "report.json"), "w") as f:
        json.dump(report, f, indent=1)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
