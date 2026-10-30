"""Step 0 before a calibration fix is chosen (2026-10-29; data only, no model): how reliable each cell's depth factor
is, from its own antibodies split in two.

    python phase1/depth_reliability.py --ref /path/amp_ra_synovium_citeseq_2023-03-12.h5ad --work work/phase1

Per fold, from the fold's training cells only, like the other per fold inputs: the 58 antibodies are split at random
into two halves of 29 (--splits splits, seeded), and each half gives every cell a depth factor by the per cell step
of synatlas/depth.py (cell_background) against the fold's floor centers (<work>/cvae_folds_<scheme>/fold<k>_centers.csv),
with the other half's antibodies left out. Within each pool, the Pearson correlation of the two halves' log depth
factors over the training cells is the split half reliability, raised to all 58 antibodies by the Spearman-Brown
formula, 2 r / (1 + r). That is approximate: the per cell step takes the mean of a mixture's lower component (or of
the densest half of the cell's values), not an average over antibodies.

r is the share of the variance of log l_c between a pool's training cells that is not noise. Under a normal model,
with V that variance, the noise variance is (1 - r) V, the true log depth given the estimate has mean
c + r (log l_c - c) around the pool's center c, and variance r (1 - r) V. The pool's mean and median of log l_c are
both reported, since that center could be either.

Depth can differ between cell types for real, and shrinking toward the pool's center would then pull whole types
toward their pool. So per fold and pool the share of log l_c's variance that lies between cell types is reported
too, with the same reliability, noise and posterior SD around each type's mean within the pool instead (both
halves centered on their pool and type means): the numbers for centering on the pool and type.

Within a donor the noise is a larger share of log l_c's variance, since the variance between donors is gone, and a
fitted exponent on the protein term's depth (option B, l^beta) learns from within donor variation once a per sample
term takes the between donor part. So per fold and cell type the same reliability is computed within donors: both
halves centered on their donor and type means, correlated within the type and raised to all 58 antibodies, with the
share of the type's log l_c variance between donors (training cells of donors with at least --min-donor-cells of the
type) and the noise and posterior SD within donors.

Also per fold and pool, over every training cell: the share whose per cell step fell back to the densest half, the
SD of log l_c, and its mean and median. --max-cells caps the training cells per pool behind the split halves (a
seeded sample). First, the per cell step is recomputed from the stored centers with all 58 antibodies, which must
give the stored depth factors (fold<k>_depth.csv.gz).

Writes <out> (default results/phase1_cvae/depth_reliability/): reliability_by_pool.csv (per fold and pool),
reliability_by_type.csv (per fold and cell type, within donors), reliability_by_split.csv (per fold, pool and split)
and summary.json (per fold, the pools pooled).
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from synatlas import depth  # noqa: E402
from synatlas.splits import inner_masks  # noqa: E402
import depth_heldout_test as H  # noqa: E402

SEED = 0


def step(logc, pools, centers, keep):
    """Each cell's mu1 (its log depth factor before the division by the median) from the antibodies in keep only,
    and whether its per cell step fell back to the densest half."""
    c = centers.copy()
    c["usable"] = c["usable"].astype(bool) & c["antibody"].isin(keep)
    cells = depth.cell_background(logc, pools, c)
    return cells["mu1"].to_numpy(), (cells["fallback"] != "").to_numpy()


def spearman_brown(r):
    return 2 * r / (1 + r)


def centered(x, *groups):
    """x minus the mean of its group (the groups' labels zipped)."""
    return x - pd.Series(x).groupby(list(groups)).transform("mean").to_numpy()


def between_share(x, types):
    """The share of x's variance (about its mean) that lies between the types' means."""
    total = float(((x - x.mean()) ** 2).sum())
    return 1 - float((centered(x, types) ** 2).sum()) / total if total > 0 else np.nan


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ref", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--scheme", default="donor_k5")
    ap.add_argument("--folds", type=int, nargs="+", default=None)
    ap.add_argument("--splits", type=int, default=10, help="random splits of the 58 antibodies into two halves")
    ap.add_argument("--max-cells", type=int, default=10000, help="training cells per pool behind the split halves")
    ap.add_argument("--min-donor-cells", type=int, default=20, help="a donor's cells of a type needed in the within donor numbers")
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    import anndata as ad
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    out = args.out or os.path.join(repo, "results", "phase1_cvae", "depth_reliability")
    os.makedirs(out, exist_ok=True)
    folder = os.path.join(args.work, f"cvae_folds_{args.scheme}")

    counts, _, ct, pools = H.load(args.ref, args.work)
    a = ad.read_h5ad(os.path.join(args.work, "ref_panel.h5ad"), backed="r")
    sample = pd.Series(a.obs["sample"].astype(str).to_numpy())
    donor = a.obs["donor"].astype(str).to_numpy()
    a.file.close()
    names = list(counts.index)
    logc = np.log1p(counts)
    antibodies = list(counts.columns)
    half = len(antibodies) // 2
    perms = [np.random.default_rng([SEED, s]).permutation(len(antibodies)) for s in range(args.splits)]
    inner = pd.read_csv(os.path.join(args.work, f"splits_{args.scheme}_inner.csv"))
    folds = args.folds if args.folds is not None else sorted(int(k) for k in inner["fold"].unique() if k >= 0)

    by_pool, by_split, by_type, by_type_split = [], [], [], []
    summary = {"splits": args.splits, "max_cells": args.max_cells, "min_donor_cells": args.min_donor_cells, "seed": SEED, "folds": {}}
    for k in folds:
        fit = inner_masks(sample, inner, k)[0]
        centers = pd.read_csv(os.path.join(folder, f"fold{k}_centers.csv"))
        stored = pd.read_csv(os.path.join(folder, f"fold{k}_depth.csv.gz"), index_col=0)
        stored.index = stored.index.astype(str)
        stored = stored.reindex(names)
        log_ell = np.log(stored["ell"].to_numpy())
        fell_back = stored["fallback"].fillna("").astype(str).to_numpy() != ""

        rng = np.random.default_rng([SEED, 1000 + k])
        rows = []
        for p in depth.pool_order(pools[fit]):
            idx = np.flatnonzero(fit & (pools == p))
            rows.append(idx if len(idx) <= args.max_cells else np.sort(rng.choice(idx, args.max_cells, replace=False)))
        rows = np.concatenate(rows)
        lc, pl, tl, dl = logc.iloc[rows], pools[rows], ct[rows], donor[rows]
        # cells of donors with enough of their type among the training cells (the within donor numbers use these)
        enough = fit & (pd.Series(fit.astype(int)).groupby([donor, ct]).transform("sum").to_numpy() >= args.min_donor_cells)
        dok = enough[rows]
        full, _ = step(lc, pl, centers, antibodies)
        check = float(np.max(np.abs(full - stored["mu1"].to_numpy()[rows])))
        assert check < 1e-6, f"fold {k}: the per cell step from the stored centers differs from the stored depth ({check})"

        halves = []
        for s, perm in enumerate(perms):
            ma, fa = step(lc, pl, centers, [antibodies[i] for i in perm[:half]])
            mb, fb = step(lc, pl, centers, [antibodies[i] for i in perm[half:]])
            halves.append((ma, mb, (fa.mean() + fb.mean()) / 2))
            for p in depth.pool_order(pl):
                m = pl == p
                r = float(np.corrcoef(ma[m], mb[m])[0, 1])
                rt = float(np.corrcoef(centered(ma[m], tl[m]), centered(mb[m], tl[m]))[0, 1])
                by_split.append({"fold": k, "pool": p, "split": s, "cells": int(m.sum()), "r_half": r,
                                 "r_full": spearman_brown(r), "r_half_within_types": rt,
                                 "r_full_within_types": spearman_brown(rt)})
            for t in sorted(set(tl[dok])):
                m = dok & (tl == t)
                rd = float(np.corrcoef(centered(ma[m], dl[m]), centered(mb[m], dl[m]))[0, 1])
                by_type_split.append({"fold": k, "cell_type": t, "split": s, "cells": int(m.sum()),
                                      "donors": len(set(dl[m])), "r_half_within_donors": rd})
        splits = pd.DataFrame(by_split)
        splits = splits[splits.fold == k]

        for p in depth.pool_order(pools[fit]):
            m = fit & (pools == p)
            x, t = log_ell[m], ct[m]
            v = float(np.var(x, ddof=1))
            vt = float((centered(x, t) ** 2).sum() / (len(x) - len(set(t))))
            here = splits.pool == p
            r = spearman_brown(float(splits.loc[here, "r_half"].mean()))
            rt = spearman_brown(float(splits.loc[here, "r_half_within_types"].mean()))
            by_pool.append({"fold": k, "pool": p, "training_cells": int(m.sum()),
                            "cells_in_split_halves": int((pl == p).sum()), "fallback_share": float(fell_back[m].mean()),
                            "log_ell_mean": float(x.mean()), "log_ell_median": float(np.median(x)),
                            "log_ell_sd": float(np.sqrt(v)), "r_half": float(splits.loc[here, "r_half"].mean()),
                            "r_full": r, "r_full_min_over_splits": float(splits.loc[here, "r_full"].min()),
                            "r_full_max_over_splits": float(splits.loc[here, "r_full"].max()),
                            "noise_sd": float(np.sqrt(max(1 - r, 0) * v)),
                            "posterior_sd": float(np.sqrt(max(r * (1 - r), 0) * v)),
                            "between_type_share": between_share(x, t), "log_ell_sd_within_types": float(np.sqrt(vt)),
                            "r_full_within_types": rt, "noise_sd_within_types": float(np.sqrt(max(1 - rt, 0) * vt)),
                            "posterior_sd_within_types": float(np.sqrt(max(rt * (1 - rt), 0) * vt))})

        # within donors, per type: the halves' reliability around each donor's mean, and log l_c's variance in the
        # type split into between and within donors, over the training cells of donors with enough of the type
        tsplits = pd.DataFrame(by_type_split)
        tsplits = tsplits[tsplits.fold == k]
        for t in sorted(tsplits.cell_type.unique()):
            m = fit & enough & (ct == t)
            x = log_ell[m]
            vt = float(np.var(x, ddof=1))
            vd = float((centered(x, donor[m]) ** 2).sum() / (len(x) - len(set(donor[m]))))
            rd = spearman_brown(float(tsplits.loc[tsplits.cell_type == t, "r_half_within_donors"].mean()))
            by_type.append({"fold": k, "cell_type": t, "training_cells": int(m.sum()), "donors": len(set(donor[m])),
                            "between_donor_share": 1 - vd / vt, "log_ell_sd": float(np.sqrt(vt)),
                            "log_ell_sd_within_donors": float(np.sqrt(vd)), "r_full_within_donors": rd,
                            "r_full_within_donors_min_over_splits": float(spearman_brown(tsplits.loc[tsplits.cell_type == t, "r_half_within_donors"]).min()),
                            "r_full_within_donors_max_over_splits": float(spearman_brown(tsplits.loc[tsplits.cell_type == t, "r_half_within_donors"]).max()),
                            "noise_sd_within_donors": float(np.sqrt(max(1 - rd, 0) * vd)),
                            "posterior_sd_within_donors": float(np.sqrt(max(rd * (1 - rd), 0) * vd))})

        # the pools pooled: each half's values centered on its pool's mean (or its pool and type's) over the cells
        # behind the halves, and log l_c's variance within pools split into between and within the types
        rh_all = float(np.mean([np.corrcoef(centered(ma, pl), centered(mb, pl))[0, 1] for ma, mb, _ in halves]))
        rt_all = float(np.mean([np.corrcoef(centered(ma, pl, tl), centered(mb, pl, tl))[0, 1] for ma, mb, _ in halves]))
        rd_all = float(np.mean([np.corrcoef(centered(ma[dok], dl[dok], tl[dok]), centered(mb[dok], dl[dok], tl[dok]))[0, 1]
                                for ma, mb, _ in halves]))
        within = centered(log_ell[fit], pools[fit])
        within_types = centered(log_ell[fit], pools[fit], ct[fit])
        summary["folds"][str(k)] = {
            "training_cells": int(fit.sum()), "fallback_share": round(float(fell_back[fit].mean()), 4),
            "log_ell_sd": round(float(np.std(log_ell[fit], ddof=1)), 4),
            "log_ell_sd_within_pools": round(float(np.std(within, ddof=1)), 4),
            "between_type_share_within_pools": round(1 - float((within_types ** 2).sum() / (within ** 2).sum()), 4),
            "r_half_within_pools": round(rh_all, 4), "r_full_within_pools": round(spearman_brown(rh_all), 4),
            "r_full_within_pools_and_types": round(spearman_brown(rt_all), 4),
            "r_full_within_donors_and_types": round(spearman_brown(rd_all), 4),
            "fallback_share_halves": round(float(np.mean([h[2] for h in halves])), 4),
            "check_largest_difference_from_stored_depth": check}
        f = summary["folds"][str(k)]
        print(f"fold {k}: {f['training_cells']:,} training cells; fallback {f['fallback_share']:.1%}; SD of log l_c "
              f"{f['log_ell_sd']:.3f} ({f['log_ell_sd_within_pools']:.3f} within pools), "
              f"{f['between_type_share_within_pools']:.1%} of it between cell types; split half r "
              f"{f['r_half_within_pools']:.3f}, so r {f['r_full_within_pools']:.3f} for all 58 antibodies "
              f"({f['r_full_within_pools_and_types']:.3f} within types, {f['r_full_within_donors_and_types']:.3f} within "
              f"donors and types; halves fall back "
              f"{f['fallback_share_halves']:.1%}); recomputed depth off by at most {check:.1e}", flush=True)

    pd.DataFrame(by_pool).to_csv(os.path.join(out, "reliability_by_pool.csv"), index=False)
    pd.DataFrame(by_type).to_csv(os.path.join(out, "reliability_by_type.csv"), index=False)
    pd.DataFrame(by_split).to_csv(os.path.join(out, "reliability_by_split.csv"), index=False)
    with open(os.path.join(out, "summary.json"), "w") as fh:
        json.dump(summary, fh, indent=1)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
