"""Preprocessing for the imputation model (stage A): each reference cell's depth factor, the
starting background per pool and antibody, and the inner validation and OA test splits.

    python phase1/prepare_cvae.py --ref /path/amp_ra_synovium_citeseq_2023-03-12.h5ad --work work/

Reads <work>/ref_panel.h5ad and <work>/splits_donor_k5.csv from phase1/prepare.py, and the counts
of all 58 antibodies from --ref (ref_panel.h5ad keeps only the 46 the model uses; the other 12 are
mostly background, which helps the depth factor). Writes, under <work>:
    cvae_depth.csv.gz            per cell: ell (the depth factor, median 1), mu1, n_antibodies used,
                                 fallback (empty when the mixture fit was used, else why; a fallback
                                 is the median of all the cell's centered values)
    cvae_negative_centers.csv    per pool and antibody: the negative population's center, its share
                                 of cells and whether it is clear enough to use (synatlas/depth.py)
    cvae_bg_init.csv             per pool, the starting background of each of the 46 antibodies
                                 (counts per unit depth); the model learns bg from there
    splits_donor_k5_inner.csv    per fold and sample: test, train, inner_val or excluded (about 10% of
                                 each fold's training donor groups, per stratum, OA included, seeded)
    splits_donor_k5_oatest.csv   donor_k5 with the OA donors dealt into its test folds (goal 6); every
                                 RA donor keeps its fold
    cvae_prep_report.json        the checks below
Prints the checks: antibodies usable per pool, fallbacks, the depth factor by cell type and against
total ADT counts, and against the low signal antibodies outside the lineages where they carry signal.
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
from synatlas import depth, io, splits  # noqa: E402

# the low signal antibodies, each with the lineages where it carries real signal (left out of its check)
LOW_SIGNAL = {"CD309/VEGFR2": ["Endothelial"], "CD209/DC-SIGN": ["Myeloid"], "CD274/B7-H1/PD-L1": ["Myeloid"],
              "IgG-Fc": ["Myeloid"]}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ref", required=True, help="the AMP h5ad (all 58 antibodies' counts)")
    ap.add_argument("--work", required=True)
    ap.add_argument("--scheme", default="donor_k5")
    ap.add_argument("--min-negative", type=float, default=0.10,
                    help="an antibody joins a pool's cell fits when its negative population holds this share")
    ap.add_argument("--inner-frac", type=float, default=0.10)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    import anndata as ad
    a = ad.read_h5ad(os.path.join(args.work, "ref_panel.h5ad"), backed="r")
    obs = a.obs[["sample", "cell_type", "sequencing_pool", "donor", "stratum"]].copy()
    used = list(a.obsm["protein_counts"].columns)
    full = dict(a.uns["protein_full_name"])
    a.file.close()
    with h5py.File(args.ref, "r") as f:
        ref_cells = io.read_obsm_frame(args.ref, "protein_counts")
        names = f["obs"][f["obs"].attrs.get("_index", "_index")][:]
    ref_cells.index = [x.decode() if isinstance(x, bytes) else str(x) for x in names]
    assert list(ref_cells.index) == list(obs.index), "ref_panel.h5ad and --ref hold different cells or order"
    counts = ref_cells.astype(np.float64)
    pools = obs["sequencing_pool"].astype(str).to_numpy()

    cells, centers = depth.depth_factor(counts, pools, args.min_negative, seed=args.seed)
    bg = depth.pool_background(counts[[full[p] for p in used]].set_axis(used, axis=1), pools, cells["ell"],
                               seed=args.seed)
    cells.index.name = "cell"
    cells[["ell", "mu1", "n_antibodies", "fallback"]].to_csv(os.path.join(args.work, "cvae_depth.csv.gz"))
    centers.to_csv(os.path.join(args.work, "cvae_negative_centers.csv"), index=False)
    bg.index.name = "pool"
    bg.to_csv(os.path.join(args.work, "cvae_bg_init.csv"))

    sp = pd.read_csv(os.path.join(args.work, f"splits_{args.scheme}.csv"))
    inner = splits.inner_validation(sp, args.inner_frac, args.seed)
    inner.to_csv(os.path.join(args.work, f"splits_{args.scheme}_inner.csv"), index=False)
    oa = splits.deal_oa(sp, args.seed)
    oa.to_csv(os.path.join(args.work, f"splits_{args.scheme}_oatest.csv"), index=False)

    # checks
    ct = obs["cell_type"].astype(str)
    total = counts.sum(1)
    usable = centers.groupby("pool").usable.sum().astype(int)
    unusable = centers[~centers.usable].groupby("pool").antibody.apply(list)
    fb = cells["fallback"].replace("", "mixture").value_counts()
    fb_type = pd.crosstab(ct.to_numpy(), cells["fallback"].replace("", "mixture").to_numpy(), normalize="index").round(3)
    # the one mode estimate against the mixture's mu1 on cells with two modes, where both target the
    # background's center: the densest half (used) and, for comparison, the median of all values,
    # on all two mode cells and on those whose lower component holds most of their antibodies
    agree = {}
    two = (cells["fallback"] == "").to_numpy()
    for est in ("densest_half", "median_all"):
        for wmin in (0.0, 0.8, 0.9):
            m = two & (cells["w1"] >= wmin).to_numpy()
            diff = cells.loc[m, est] - cells.loc[m, "mixture_mu1"]
            agree[f"{est}, w1 >= {wmin}"] = {
                "cells": int(m.sum()), "spearman": round(float(spearmanr(cells.loc[m, est], cells.loc[m, "mixture_mu1"]).statistic), 3),
                "median_difference": round(float(diff.median()), 3)}
    rho_all = spearmanr(cells["ell"], total).statistic
    rho_type = {t: spearmanr(cells.loc[(ct == t).to_numpy(), "ell"], total[(ct == t).to_numpy()]).statistic
                for t in sorted(ct.unique())}
    by_type = cells["ell"].groupby(ct.to_numpy()).quantile([0.25, 0.5, 0.75]).unstack().round(3)
    low = {}
    for ab, signal in LOW_SIGNAL.items():
        low[ab] = {t: round(float(spearmanr(cells.loc[(ct == t).to_numpy(), "ell"],
                                            counts.loc[(ct == t).to_numpy(), ab]).statistic), 3)
                   for t in sorted(ct.unique()) if t not in signal}
    inner_sizes = (inner.drop_duplicates(["fold", "donor"]).groupby(["fold", "role"]).donor.nunique()
                   .unstack(fill_value=0))
    inner_cells = inner.merge(obs.groupby("sample", observed=True).size().rename("cells"), left_on="sample",
                              right_index=True).groupby(["fold", "role"]).cells.sum().unstack(fill_value=0)
    report = {
        "n_cells": int(len(cells)), "antibodies_in_depth_factor": int(counts.shape[1]),
        "usable_antibodies_per_pool": usable.to_dict(),
        "unusable_antibodies_per_pool": unusable.to_dict(),
        "fallback": fb.to_dict(), "fallback_share_by_type": fb_type.to_dict(orient="index"),
        "fallback_vs_mixture_on_separated_cells": agree,
        "ell_quantiles": cells["ell"].quantile([0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99]).round(3).to_dict(),
        "spearman_ell_total_adt": round(float(rho_all), 3),
        "spearman_ell_total_adt_by_type": {k: round(float(v), 3) for k, v in rho_type.items()},
        "ell_by_type_q25_median_q75": by_type.to_dict(orient="index"),
        "spearman_ell_low_signal_antibodies": low,
        "inner_split_donors": inner_sizes.to_dict(orient="index"),
        "inner_split_cells": inner_cells.to_dict(orient="index"),
        "oa_test_folds": oa[oa.stratum.eq("OA")].groupby("fold").donor.nunique().to_dict(),
        "min_negative": args.min_negative, "inner_frac": args.inner_frac, "seed": args.seed,
    }
    with open(os.path.join(args.work, "cvae_prep_report.json"), "w") as f:
        json.dump(report, f, indent=1, default=str)

    print(f"{len(cells):,} cells; antibodies usable per pool (of {counts.shape[1]}): {usable.to_dict()}")
    for p, abs_ in unusable.items():
        print(f"  pool {p} leaves out: {', '.join(abs_)}")
    print(f"fit: {fb.to_dict()}")
    print("fallback share by cell type:")
    print(fb_type.to_string())
    print("one mode estimates against the mixture's mu1 on cells with two modes (both target the background):")
    for k, v in agree.items():
        print(f"  {k}: {v}")
    print(f"depth factor quantiles 1/5/25/50/75/95/99%: {list(report['ell_quantiles'].values())}")
    print(f"Spearman with total ADT counts: {rho_all:.3f} overall; by cell type "
          + ", ".join(f"{k} {v:.2f}" for k, v in rho_type.items()))
    print("depth factor by cell type (25%, median, 75%):")
    print(by_type.to_string())
    print("Spearman with the low signal antibodies, outside the lineages where they carry signal:")
    for ab, d in low.items():
        print(f"  {ab}: " + ", ".join(f"{k} {v:.2f}" for k, v in d.items()))
    print("inner split, donors per fold:")
    print(inner_sizes.to_string())
    print("inner split, cells per fold:")
    print(inner_cells.to_string())
    print(f"OA donors per test fold in {args.scheme}_oatest: {report['oa_test_folds']}")


if __name__ == "__main__":
    main()
