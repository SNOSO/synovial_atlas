"""Direct test of the depth factor, recorded on 2026-10-22 before computing it (all cells, no model).

A depth factor is meant to belong to the cell: how much of every antibody's background the cell shows. So it should
predict the background of antibodies it was not built from. The 58 antibodies are dealt into 5 groups (a permutation
seeded with 0, split in order: groups of 12, 12, 12, 11 and 11). For each group, the depth factor is computed from
the other antibodies, over all cells, four ways:
  (a) the old mixture centers (synatlas/depth.py depth_factor, as cvae_depth.csv.gz: a sample of 20,000 cells per
      pool, seed 0);
  (b) floor centers, floor types at median CLR 0 (depth_factor_floor);
  (c) floor centers, floor types where at least 60% of a type's cells sit at CLR 0;
  (d) the total count of the other antibodies.
Each held out antibody is scored in its floor cells under the 60% rule (an antibody with no such type is skipped),
per pool with at least 20 such cells: the Spearman between the depth factor and the antibody's count. Reported: the
median over (antibody, pool) pairs for each method, and the share of pairs where (b) and where (c) beat (a).

Added on 2026-10-22, after (a) to (d) had run but before their results were read: the depth offset check and, by
its rule, method (e). The check (--offsets, all cells, all 58 antibodies): per antibody and pool, the mean of log(old
depth factor) over the antibody's floor cells (median rule); its spread across antibodies within each pool (SD and
range). Floor types differ by antibody, so a floor center also carries its floor cells' average depth, an offset
that differs by antibody. Rule: if the range exceeds 0.1 in any pool, (e) is added (it did: 0.25 to 0.54).
  (e) floor centers net of depth (synatlas/depth.py depth_factor_floor_adjusted): each center is the mean of
      log1p(count) - log(depth) over the floor cells (median rule), starting from (a)'s depth factor for the group,
      then the depth is recomputed with the same per cell step, repeated until the 99th percentile of the change in
      log depth between rounds falls under 0.01 or stops falling (by less than 10% from the round before), at most
      10 rounds; the rounds are reported. (On a 6,000 cell smoke test it plateaued near 0.02 from round 3.) Scored
      in the same cells.

    python phase1/depth_heldout_test.py --ref /path/amp_ra_synovium_citeseq_2023-03-12.h5ad --work work/phase1 --group 0
    python phase1/depth_heldout_test.py --ref /path/amp_ra_synovium_citeseq_2023-03-12.h5ad --work work/phase1 --group 0 --method e
    python phase1/depth_heldout_test.py --ref /path/amp_ra_synovium_citeseq_2023-03-12.h5ad --work work/phase1 --offsets
    python phase1/depth_heldout_test.py --ref /path/amp_ra_synovium_citeseq_2023-03-12.h5ad --work work/phase1 --summarize

--group k (0 to 4) runs one group (they can run side by side), --method e its (e); --summarize combines them. Writes
results/phase1_cvae/depth_test/: group<k>.csv (per held out antibody and pool: its floor types and cells, the four
Spearmans), group<k>_e.csv and group<k>_e_rounds.csv, offsets.csv, and with --summarize heldout_scores.csv and
summary.json.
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

METHODS = {"a_mixture": "old mixture centers", "b_floor_median": "floor centers, median CLR 0",
           "c_floor_60": "floor centers, 60% at CLR 0", "d_total": "total count of the other antibodies"}
N_GROUPS, SEED, SHARE, MIN_CELLS = 5, 0, 0.60, 20


def load(ref, work):
    """All 58 antibodies' counts and CLR over all cells, with each cell's type and pool."""
    import anndata as ad
    a = ad.read_h5ad(os.path.join(work, "ref_panel.h5ad"), backed="r")
    names = list(a.obs_names.astype(str))
    ct = a.obs["cell_type"].astype(str).to_numpy()
    pools = a.obs["sequencing_pool"].astype(str).to_numpy()
    a.file.close()
    with h5py.File(ref, "r") as f:
        counts = io.read_obsm_frame(ref, "protein_counts").astype(np.float64)
        clr = io.read_obsm_frame(ref, "protein_clr").astype(np.float64)
        ref_names = f["obs"][f["obs"].attrs.get("_index", "_index")][:]
    assert [x.decode() if isinstance(x, bytes) else str(x) for x in ref_names] == names, "different cells or order"
    counts.index = clr.index = names
    return counts, clr, ct, pools


def groups(columns):
    perm = np.random.default_rng(SEED).permutation(len(columns))
    return [sorted(columns[i] for i in g) for g in np.array_split(perm, N_GROUPS)]


def run_group(g, counts, clr, ct, pools):
    held = groups(list(counts.columns))[g]
    keep = [c for c in counts.columns if c not in held]
    factors = {"a_mixture": depth.depth_factor(counts[keep], pools)[0]["ell"].to_numpy(),
               "b_floor_median": depth.depth_factor_floor(counts[keep], clr[keep], ct, pools)[0]["ell"].to_numpy(),
               "c_floor_60": depth.depth_factor_floor(counts[keep], clr[keep], ct, pools,
                                                      min_share=SHARE)[0]["ell"].to_numpy(),
               "d_total": counts[keep].sum(1).to_numpy()}
    types = depth.floor_types(clr[held], ct, np.ones(len(ct), dtype=bool), min_share=SHARE)
    rows = []
    for h in held:
        if not types[h]:
            rows.append({"group": g, "antibody": h, "pool": "", "cells": 0, "floor_types": "",
                         "skipped": "no type with 60% of cells at CLR 0"})
            continue
        m = np.isin(ct, types[h])
        y = counts[h].to_numpy()
        for p in depth.pool_order(pools):
            c = m & (pools == p)
            if c.sum() < MIN_CELLS:
                continue
            rows.append({"group": g, "antibody": h, "pool": p, "cells": int(c.sum()), "floor_types": "; ".join(types[h]),
                         "skipped": "", **{f"spearman_{k}": spearmanr(v[c], y[c]).statistic for k, v in factors.items()}})
    return pd.DataFrame(rows)


def offsets(counts, clr, ct, pools, work, out):
    """The depth offset check: per antibody and pool, the mean log(old depth factor) over the floor cells."""
    old = pd.read_csv(os.path.join(work, "cvae_depth.csv.gz"), index_col=0)["ell"]
    lo = np.log(old.set_axis(old.index.astype(str)).reindex(counts.index).to_numpy())
    types = depth.floor_types(clr, ct, np.ones(len(ct), dtype=bool))
    rows = []
    for ab in counts.columns:
        m = np.isin(ct, types[ab])
        for p in depth.pool_order(pools):
            c = m & (pools == p)
            if c.sum() >= MIN_CELLS:
                rows.append({"antibody": ab, "pool": p, "cells": int(c.sum()), "floor_types": "; ".join(types[ab]),
                             "mean_log_old_depth": float(lo[c].mean())})
    t = pd.DataFrame(rows)
    t.to_csv(os.path.join(out, "offsets.csv"), index=False)
    s = t.groupby("pool").mean_log_old_depth.agg(sd="std", low="min", high="max")
    s["range"] = s.high - s.low
    print(s.round(3).to_string())
    print(f"largest range {s['range'].max():.3f}; over 0.1 in {int((s['range'] > 0.1).sum())} of {len(s)} pools")
    return s


def run_group_e(g, counts, clr, ct, pools):
    """(e) for one group, scored in the same cells as (a) to (d)."""
    held = groups(list(counts.columns))[g]
    keep = [c for c in counts.columns if c not in held]
    start = depth.depth_factor(counts[keep], pools)[0]["ell"].to_numpy()               # (a), the starting point
    cells, _, _, rounds = depth.depth_factor_floor_adjusted(counts[keep], clr[keep], ct, pools, start)
    e = cells["ell"].to_numpy()
    types = depth.floor_types(clr[held], ct, np.ones(len(ct), dtype=bool), min_share=SHARE)
    rows = []
    for h in held:
        if not types[h]:
            continue
        m = np.isin(ct, types[h])
        y = counts[h].to_numpy()
        for p in depth.pool_order(pools):
            c = m & (pools == p)
            if c.sum() >= MIN_CELLS:
                rows.append({"group": g, "antibody": h, "pool": p, "cells": int(c.sum()),
                             "spearman_e_floor_adjusted": spearmanr(e[c], y[c]).statistic})
    return pd.DataFrame(rows), pd.DataFrame(rounds).assign(group=g)


def summarize(out):
    t = pd.concat([pd.read_csv(os.path.join(out, f"group{g}.csv"), keep_default_na=False, na_values=[""])
                   for g in range(N_GROUPS)], ignore_index=True)
    t["pool"] = t["pool"].astype(str).str.replace(".0", "", regex=False)
    have_e = all(os.path.exists(os.path.join(out, f"group{g}_e.csv")) for g in range(N_GROUPS))
    if have_e:
        e = pd.concat([pd.read_csv(os.path.join(out, f"group{g}_e.csv")) for g in range(N_GROUPS)], ignore_index=True)
        e["pool"] = e["pool"].astype(str)
        t = t.merge(e[["group", "antibody", "pool", "spearman_e_floor_adjusted"]], on=["group", "antibody", "pool"],
                    how="left")
    t.to_csv(os.path.join(out, "heldout_scores.csv"), index=False)
    methods = dict(METHODS, **({"e_floor_adjusted": "floor centers net of depth, iterated"} if have_e else {}))
    cols = [f"spearman_{k}" for k in methods]
    s = t.dropna(subset=cols)
    summary = {"pairs": int(len(s)), "antibodies_scored": int(s.antibody.nunique()),
               "antibodies_skipped": sorted(t.loc[t.skipped.fillna("") != "", "antibody"]),
               "pairs_with_a_missing_spearman": int(t[cols].isna().any(axis=1).sum() - t.skipped.fillna("").ne("").sum()),
               "median": {k: round(float(s[f"spearman_{k}"].median()), 4) for k in methods},
               "quartiles": {k: [round(float(s[f"spearman_{k}"].quantile(q)), 4) for q in (0.25, 0.75)] for k in methods},
               "share_b_beats_a": round(float((s.spearman_b_floor_median > s.spearman_a_mixture).mean()), 4),
               "share_c_beats_a": round(float((s.spearman_c_floor_60 > s.spearman_a_mixture).mean()), 4),
               "share_c_beats_b": round(float((s.spearman_c_floor_60 > s.spearman_b_floor_median).mean()), 4),
               "share_a_beats_d": round(float((s.spearman_a_mixture > s.spearman_d_total).mean()), 4),
               "held_out_groups": {str(g): sorted(t.loc[t.group == g, "antibody"].unique()) for g in range(N_GROUPS)}}
    if have_e:
        summary["share_e_beats_a"] = round(float((s.spearman_e_floor_adjusted > s.spearman_a_mixture).mean()), 4)
        summary["share_e_beats_b"] = round(float((s.spearman_e_floor_adjusted > s.spearman_b_floor_median).mean()), 4)
        summary["share_e_beats_c"] = round(float((s.spearman_e_floor_adjusted > s.spearman_c_floor_60).mean()), 4)
        r = pd.concat([pd.read_csv(os.path.join(out, f"group{g}_e_rounds.csv")) for g in range(N_GROUPS)])
        summary["e_rounds"] = {str(g): {"rounds": int(d["round"].max()), "last_q99_change": round(float(d.q99_change.iloc[-1]), 4)}
                               for g, d in r.groupby("group")}
    with open(os.path.join(out, "summary.json"), "w") as f:
        json.dump(summary, f, indent=1)
    print(json.dumps(summary, indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ref", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--group", type=int, default=None)
    ap.add_argument("--summarize", action="store_true")
    ap.add_argument("--method", default="", help="e: run method (e) for --group")
    ap.add_argument("--offsets", action="store_true", help="the depth offset check")
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    out = args.out or os.path.join(repo, "results", "phase1_cvae", "depth_test")
    os.makedirs(out, exist_ok=True)
    if args.summarize:
        summarize(out)
        return
    counts, clr, ct, pools = load(args.ref, args.work)
    if args.offsets:
        offsets(counts, clr, ct, pools, args.work, out)
        return
    if args.method == "e":
        t, rounds = run_group_e(args.group, counts, clr, ct, pools)
        t.to_csv(os.path.join(out, f"group{args.group}_e.csv"), index=False)
        rounds.to_csv(os.path.join(out, f"group{args.group}_e_rounds.csv"), index=False)
        print(f"wrote group {args.group} (e): {len(t)} rows, {len(rounds)} rounds", flush=True)
        return
    print(f"group {args.group}: held out {groups(list(counts.columns))[args.group]}", flush=True)
    t = run_group(args.group, counts, clr, ct, pools)
    t.to_csv(os.path.join(out, f"group{args.group}.csv"), index=False)
    print(f"wrote group {args.group}: {len(t)} rows", flush=True)


if __name__ == "__main__":
    main()
