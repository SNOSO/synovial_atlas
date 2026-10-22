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

    python phase1/depth_heldout_test.py --ref /path/amp_ra_synovium_citeseq_2023-03-12.h5ad --work work/phase1 --group 0
    python phase1/depth_heldout_test.py --ref /path/amp_ra_synovium_citeseq_2023-03-12.h5ad --work work/phase1 --summarize

--group k (0 to 4) runs one group (they can run side by side); --summarize combines the five. Writes
results/phase1_cvae/depth_test/: group<k>.csv (per held out antibody and pool: its floor types and cells, the four
Spearmans) and, with --summarize, heldout_scores.csv and summary.json.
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


def summarize(out):
    t = pd.concat([pd.read_csv(os.path.join(out, f"group{g}.csv"), keep_default_na=False, na_values=[""])
                   for g in range(N_GROUPS)], ignore_index=True)
    t.to_csv(os.path.join(out, "heldout_scores.csv"), index=False)
    cols = [f"spearman_{k}" for k in METHODS]
    s = t.dropna(subset=cols)
    summary = {"pairs": int(len(s)), "antibodies_scored": int(s.antibody.nunique()),
               "antibodies_skipped": sorted(t.loc[t.skipped.fillna("") != "", "antibody"]),
               "pairs_with_a_missing_spearman": int(t[cols].isna().any(axis=1).sum() - t.skipped.fillna("").ne("").sum()),
               "median": {k: round(float(s[f"spearman_{k}"].median()), 4) for k in METHODS},
               "quartiles": {k: [round(float(s[f"spearman_{k}"].quantile(q)), 4) for q in (0.25, 0.75)] for k in METHODS},
               "share_b_beats_a": round(float((s.spearman_b_floor_median > s.spearman_a_mixture).mean()), 4),
               "share_c_beats_a": round(float((s.spearman_c_floor_60 > s.spearman_a_mixture).mean()), 4),
               "share_c_beats_b": round(float((s.spearman_c_floor_60 > s.spearman_b_floor_median).mean()), 4),
               "share_a_beats_d": round(float((s.spearman_a_mixture > s.spearman_d_total).mean()), 4),
               "held_out_groups": {str(g): sorted(t.loc[t.group == g, "antibody"].unique()) for g in range(N_GROUPS)}}
    with open(os.path.join(out, "summary.json"), "w") as f:
        json.dump(summary, f, indent=1)
    print(json.dumps(summary, indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ref", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--group", type=int, default=None)
    ap.add_argument("--summarize", action="store_true")
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    out = args.out or os.path.join(repo, "results", "phase1_cvae", "depth_test")
    os.makedirs(out, exist_ok=True)
    if args.summarize:
        summarize(out)
        return
    counts, clr, ct, pools = load(args.ref, args.work)
    print(f"group {args.group}: held out {groups(list(counts.columns))[args.group]}", flush=True)
    t = run_group(args.group, counts, clr, ct, pools)
    t.to_csv(os.path.join(out, f"group{args.group}.csv"), index=False)
    print(f"wrote group {args.group}: {len(t)} rows", flush=True)


if __name__ == "__main__":
    main()
