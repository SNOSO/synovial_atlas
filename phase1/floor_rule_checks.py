"""Checks before the floor rule is chosen (2026-10-22; data only, no model): the 60% rule across folds, and where the
depth factor's and the fixed background's variation across folds comes from.

    python phase1/floor_rule_checks.py --ref /path/amp_ra_synovium_citeseq_2023-03-12.h5ad --work work/phase1

1. The 60% rule (a type is a floor type of an antibody when at least 60% of its cells sit at CLR 0), per fold from
   the training cells: the antibodies whose floor types change between folds (against the median rule's), the types
   within 5 points of 60%, and any of the model's 46 left without a floor type, with the fallback proposed for it
   (the type with the most cells at CLR 0).
2. The per cell step: the share of training cells that switch between one mode and two (the mixture across the
   cell's antibodies, or the densest half) across the folds they train in, and the spread of their depth factor
   (max over min, minus 1, across those folds) with and without them. From the per fold depth factors in
   <work>/cvae_folds_<scheme>/ (floor centers, median rule, phase1/prepare_cvae_folds.py). Then the other
   sources: the spread after removing each pool's median shift per fold; how far the floor centers move across
   folds; and, recomputing the per cell step under each fold's centers for 20,000 cells that train in at least 4
   folds (seed 0), how much the lower component's share of a cell's antibodies changes across folds and the spread
   of cells whose share holds against those whose share moves.
3. The fixed backgrounds' variation across folds (max over min) for pairs whose floor types stay the same in every
   fold against pairs whose floor types change, and for the changing pairs the same background recomputed with
   the floor types fixed at those common to all folds; CD68 in pool 6 in detail, with its training samples.

Writes results/phase1_cvae/depth_test/: floor_shares.csv (per antibody and type: the share of cells at CLR 0, over
all cells and per fold's training cells), floor_rule_60.csv (per fold and antibody: the floor types under each
rule), background_variation.csv (per pool and antibody: the range across folds, actual and with fixed floor
types), cd68_pool6.csv and checks.json.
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

SHARE, NEAR, TRIM = 0.60, 0.05, 0.05


def trimmed(v, trim=TRIM):
    v = np.sort(v)
    return v[: max(1, int(len(v) * (1 - trim)))].mean() if len(v) else np.nan


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ref", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--scheme", default="donor_k5")
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    import anndata as ad
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    out = args.out or os.path.join(repo, "results", "phase1_cvae", "depth_test")
    os.makedirs(out, exist_ok=True)
    folder = os.path.join(args.work, f"cvae_folds_{args.scheme}")

    counts, clr, ct, pools = H.load(args.ref, args.work)
    a = ad.read_h5ad(os.path.join(args.work, "ref_panel.h5ad"), backed="r")
    sample = a.obs["sample"].astype(str).to_numpy()
    used = list(a.obsm["protein_counts"].columns)
    full = dict(a.uns["protein_full_name"])
    a.file.close()
    inner = pd.read_csv(os.path.join(args.work, f"splits_{args.scheme}_inner.csv"))
    folds = sorted(int(k) for k in inner["fold"].unique() if k >= 0)
    fits = {k: inner_masks(pd.Series(sample), inner, k)[0] for k in folds}
    every = np.ones(len(ct), dtype=bool)
    checks = {}

    # 1. the 60% rule across folds
    zero = (clr == 0)
    shares = zero.groupby(ct).mean().stack().rename("all_cells").to_frame()
    for k in folds:
        shares[f"fold{k}"] = zero[fits[k]].groupby(ct[fits[k]]).mean().stack()
    shares.index.names = ["cell_type", "antibody"]
    shares = shares.reset_index()[["antibody", "cell_type", "all_cells"] + [f"fold{k}" for k in folds]]
    shares.to_csv(os.path.join(out, "floor_shares.csv"), index=False)
    t60 = {k: depth.floor_types(clr, ct, fits[k], min_share=SHARE) for k in folds}
    tmed = {k: depth.floor_types(clr, ct, fits[k]) for k in folds}
    all60 = depth.floor_types(clr, ct, every, min_share=SHARE)
    rows = [{"fold": k, "antibody": ab, "floor_types_60": "; ".join(t60[k][ab]), "floor_types_median": "; ".join(tmed[k][ab])}
            for k in folds for ab in clr.columns]
    pd.DataFrame(rows).to_csv(os.path.join(out, "floor_rule_60.csv"), index=False)
    changes = lambda tt: [ab for ab in clr.columns if len({tuple(tt[k][ab]) for k in folds}) > 1]
    model46 = {full[ab] for ab in used}
    near = shares[(shares.all_cells - SHARE).abs() <= NEAR]
    near_any_fold = shares[[f"fold{k}" for k in folds]].sub(SHARE).abs().le(NEAR).any(axis=1)
    no_type = {ab: [k for k in folds if not t60[k][ab]] for ab in clr.columns}
    no_type = {ab: v for ab, v in no_type.items() if v}
    fallback = {}
    for ab in no_type:
        s = shares[shares.antibody == ab].sort_values("all_cells", ascending=False).iloc[0]
        fallback[ab] = {"type": s.cell_type, "share_at_0_all_cells": round(float(s.all_cells), 3)}
    cd44 = shares[(shares.antibody == "CD44") & (shares.cell_type == "Endothelial")].iloc[0]
    checks["rule_60"] = {
        "antibodies_changing_between_folds_60": changes(t60),
        "antibodies_changing_between_folds_median": changes(tmed),
        "of_the_model_46_changing_60": [ab for ab in changes(t60) if ab in model46],
        "types_within_5_points_of_60_all_cells": [f"{r.antibody}: {r.cell_type} {r.all_cells:.3f}" for r in near.itertuples()],
        "types_within_5_points_of_60_in_some_fold": int(near_any_fold.sum()),
        "antibodies_without_a_type_60": {ab: {"folds": v, "in_model": ab in model46} for ab, v in no_type.items()},
        "fallback_proposed": fallback,
        "cd44_endothelial_share_at_0": {"all_cells": round(float(cd44.all_cells), 3),
                                        **{f"fold{k}": round(float(cd44[f"fold{k}"]), 3) for k in folds}},
        "cd44_floor_types_60": {str(k): t60[k]["CD44"] for k in folds}}

    # 2. the per cell step across folds
    ell, two = {}, {}
    for k in folds:
        d = pd.read_csv(os.path.join(folder, f"fold{k}_depth.csv.gz"), index_col=0, keep_default_na=False)
        d.index = d.index.astype(str)
        d = d.reindex(counts.index)
        ell[k] = d["ell"].to_numpy(dtype=np.float64)
        two[k] = (d["fallback"].astype(str) == "").to_numpy()
    L = np.column_stack([np.where(fits[k], np.log(ell[k]), np.nan) for k in folds])
    M = np.column_stack([np.where(fits[k], two[k].astype(float), np.nan) for k in folds])
    n = np.isfinite(L).sum(1)
    keep = n >= 2
    spread = np.exp(np.nanmax(L, 1) - np.nanmin(L, 1)) - 1
    switch = (np.nanmax(M, 1) != np.nanmin(M, 1)) & keep
    q = lambda v, p: round(float(np.quantile(v, p)), 4)
    checks["per_cell_step"] = {
        "training_cells_in_two_or_more_folds": int(keep.sum()),
        "share_switching_between_one_and_two_modes": round(float(switch[keep].mean()), 4),
        "spread_all": {"median": q(spread[keep], 0.5), "q95": q(spread[keep], 0.95)},
        "spread_switching": {"median": q(spread[switch], 0.5), "q95": q(spread[switch], 0.95)},
        "spread_not_switching": {"median": q(spread[keep & ~switch], 0.5), "q95": q(spread[keep & ~switch], 0.95)},
        "spread_by_pool_q95": {p: q(spread[keep & (pools == p)], 0.95) for p in depth.pool_order(pools)}}

    sp = lambda M: np.exp(np.nanmax(M, 1) - np.nanmin(M, 1))[keep] - 1
    pm = {k: pd.Series(np.log(ell[k])[fits[k]]).groupby(pools[fits[k]]).median() for k in folds}
    C = np.column_stack([np.where(fits[k], np.log(ell[k]) - pm[k].reindex(pools).to_numpy(), np.nan) for k in folds])
    cen = pd.concat([pd.read_csv(os.path.join(folder, f"fold{k}_centers.csv")).assign(fold=k) for k in folds])
    cen["pool"] = cen["pool"].astype(str)
    crange = cen.groupby(["pool", "antibody"]).mu1.agg(lambda v: v.max() - v.min())
    idx = np.sort(np.random.default_rng(0).choice(np.flatnonzero(np.column_stack([fits[k] for k in folds]).sum(1) >= 4),
                                                  20000, replace=False))
    logc = np.log1p(counts.iloc[idx])
    per = []
    for k in folds:
        ck = cen[cen.fold == k].drop(columns="fold")
        per.append(depth.cell_background(logc, pools[idx], ck))
    F = np.column_stack([fits[k][idx] for k in folds])
    mu = np.where(F, np.column_stack([r["mu1"].to_numpy() for r in per]), np.nan)
    tw = np.column_stack([(r["fallback"] == "").to_numpy() for r in per])
    w1 = np.where(F & tw, np.column_stack([r["w1"].to_numpy() for r in per]), np.nan)
    both = np.where(F, tw, True).all(1)
    dw = np.nanmax(w1, 1) - np.nanmin(w1, 1)
    spr = np.exp(np.nanmax(mu, 1) - np.nanmin(mu, 1)) - 1
    checks["per_cell_step"].update({
        "spread_after_removing_pool_median_per_fold": {"median": q(sp(C), 0.5), "q95": q(sp(C), 0.95)},
        "floor_center_range_across_folds_log1p": {"median": q(crange, 0.5), "q95": q(crange, 0.95),
                                                   "by_pool_median": {p: q(v, 0.5) for p, v in crange.groupby(level=0)},
                                                   "largest": {f"{a_} pool {p}": round(float(v), 3) for (p, a_), v in
                                                               crange.sort_values(ascending=False).head(6).items()}},
        "sample_of_20000_cells": {
            "two_modes_in_every_fold": round(float(both.mean()), 4),
            "lower_component_share_change": {"median": q(dw[both], 0.5), "q90": q(dw[both], 0.9)},
            "spread_q95_all": q(spr, 0.95),
            "spread_q95_share_change_at_most_005": q(spr[both & (dw <= 0.05)], 0.95),
            "spread_q95_share_change_over_010": q(spr[both & (dw > 0.10)], 0.95),
            "cells_share_change_over_010": int((both & (dw > 0.10)).sum())}})

    # 3. the fixed backgrounds across folds, and with the floor types held fixed
    bg = {k: pd.read_csv(os.path.join(folder, f"fold{k}_background.csv"), index_col=0) for k in folds}
    for k in folds:
        bg[k].index = bg[k].index.astype(str)
    ftypes = {k: pd.read_csv(os.path.join(folder, f"fold{k}_floor.csv"), keep_default_na=False).set_index("antibody")
              ["floor_types"] for k in folds}
    rows = []
    for ab in used:
        sets = [set(t for t in ftypes[k][full[ab]].split("; ") if t) for k in folds]
        common = sorted(set.intersection(*sets))
        stable = all(s_ == sets[0] for s_ in sets)
        y = counts[full[ab]].to_numpy()
        for p in bg[folds[0]].index:
            vals = np.array([bg[k].loc[p, ab] for k in folds])
            fixed = (np.array([trimmed((y / ell[k])[fits[k] & (pools == p) & np.isin(ct, common)]) for k in folds])
                     if not stable and common else vals)
            rows.append({"antibody": ab, "pool": p, "floor_types_stable": stable, "common_floor_types": "; ".join(common),
                         "range_actual": vals.max() / vals.min(), "range_fixed_types": np.nanmax(fixed) / np.nanmin(fixed),
                         **{f"fold{k}": vals[i] for i, k in enumerate(folds)},
                         **{f"fold{k}_fixed_types": fixed[i] for i, k in enumerate(folds)}})
    bv = pd.DataFrame(rows)
    bv.to_csv(os.path.join(out, "background_variation.csv"), index=False)
    st, ch = bv[bv.floor_types_stable], bv[~bv.floor_types_stable]
    checks["backgrounds"] = {
        "pairs_stable": int(len(st)), "pairs_changing": int(len(ch)),
        "range_stable": {"median": q(st.range_actual, 0.5), "q95": q(st.range_actual, 0.95)},
        "range_changing": {"median": q(ch.range_actual, 0.5), "q95": q(ch.range_actual, 0.95)},
        "range_changing_with_fixed_types": {"median": q(ch.range_fixed_types, 0.5), "q95": q(ch.range_fixed_types, 0.95)},
        "pool6_range_stable": {"median": q(st[st.pool == "6"].range_actual, 0.5)},
        "other_pools_range_stable": {"median": q(st[st.pool != "6"].range_actual, 0.5)}}

    # CD68 in pool 6, with its training samples per fold
    y = counts[full["CD68"]].to_numpy()
    in6 = pools == "6"
    common = bv[(bv.antibody == "CD68") & (bv.pool == "6")].common_floor_types.iloc[0].split("; ")
    rows = []
    for k in folds:
        types_k = [t for t in ftypes[k][full["CD68"]].split("; ") if t]
        m = fits[k] & in6 & np.isin(ct, types_k)
        mf = fits[k] & in6 & np.isin(ct, common)
        samples = sorted(set(sample[fits[k] & in6]))
        rows.append({"fold": k, "floor_types": "; ".join(types_k), "background_actual": bg[k].loc["6", "CD68"],
                     "background_fixed_types": trimmed((y / ell[k])[mf]), "floor_cells": int(m.sum()),
                     "training_samples_in_pool6": "; ".join(samples),
                     **{f"myeloid_share_of_floor_cells": round(float((ct[m] == "Myeloid").mean()), 3)}})
    per_sample = {s_: round(float(trimmed((y / ell[folds[0]])[in6 & (sample == s_) & np.isin(ct, common)])), 2)
                  for s_ in sorted(set(sample[in6]))}
    cd = pd.DataFrame(rows)
    cd.to_csv(os.path.join(out, "cd68_pool6.csv"), index=False)
    checks["cd68_pool6"] = {"common_floor_types": common, "per_fold": cd.round(3).to_dict(orient="records"),
                            "per_sample_trimmed_mean_common_types_fold0_depth": per_sample}
    with open(os.path.join(out, "checks.json"), "w") as f:
        json.dump(checks, f, indent=1, default=str)
    print(json.dumps(checks, indent=1, default=str))


if __name__ == "__main__":
    main()
