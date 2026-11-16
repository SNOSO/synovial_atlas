"""Mac debugging: the donor effect's accuracy cost, check 1 of notes/per_sample_protein_term.md's "Two donor effect
checks" (written 2026-11-16, before it ran). --part 1a (the default) reads Alpine's committed tables; --part 1b, run
after the user decided it, reads Alpine's held out predictions of the model copied into the work folder.

For each comparison folder (results/phase1_cvae/compare_inner_<run>/, totalVI stopped on the same validation donors,
and compare_<run>/, phase 1's totalVI), per method and cell type:
    P        the pooled score: the median over the type's expressed proteins of the Spearman with the type's cells
             pooled over the 70 held out donors (spearman_by_type.csv)
    D        the per donor score: the median over the expressed proteins of the median over the donors with at least
             50 cells of the type (spearman_by_type_donor_long.csv)
    P - D    for the model and for totalVI, and the model's minus totalVI's
and the model's D against totalVI's D. The expressed flags are spearman_by_type.csv's.

1b: within each cell type and expressed protein, the prediction and the measured protein as ranks over all held out
cells of the type (0 to 1); each donor's cells split at random into two halves (seed 0); from one half the donor's
offset, its median measured rank minus its median predicted rank, added to the other half's predicted ranks; the
pooled Spearman on those halves with and without it, the halves then swapped and the two rises averaged. Per type the
median over its expressed proteins of the rise, overall the median over the six types. An estimate of what the donor
effect costs, roughly the most a single offset per donor could recover; the half split makes it run slightly low.

    python phase1/donor_accuracy_cost.py --out work/phase1/debug_donor_cost_cvae_fixbg_combc_d24_w256_own0.1
"""
import argparse
import glob
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

RUN = "cvae_fixbg_combc_d24_w256_own0.1"
TYPES = ["B cell", "Endothelial", "Fibroblast", "Myeloid", "NK", "T cell"]


def scores(folder):
    """P and D per method and cell type, with the donors counted in D, from one comparison folder."""
    s = pd.read_csv(os.path.join(folder, "spearman_by_type.csv"))
    s = s[s.method.isin(["cvae", "totalvi"])]
    expressed = (s[s.method == "cvae"].set_index(["cell_type", "protein"]).expressed_in_type.astype(bool))
    pooled = s[s.expressed_in_type.astype(bool)]
    P = pooled.groupby(["method", "cell_type"]).spearman.median()
    long = pd.read_csv(os.path.join(folder, "spearman_by_type_donor_long.csv"))
    long = long[long.method.isin(["cvae", "totalvi"])]
    long = long[expressed.reindex(pd.MultiIndex.from_frame(long[["cell_type", "protein"]])).fillna(False).astype(bool).to_numpy()]
    per_protein = long.groupby(["method", "cell_type", "protein"]).spearman.median()
    D = per_protein.groupby(["method", "cell_type"]).median()
    # the committed per donor summary holds the same per protein medians
    summ = pd.read_csv(os.path.join(folder, "spearman_by_type_donor.csv"))
    summ = summ[summ.method.isin(["cvae", "totalvi"]) & summ.expressed_in_type.astype(bool)]
    D2 = summ.groupby(["method", "cell_type"]).spearman.median()
    assert np.allclose(D.sort_index(), D2.reindex(D.sort_index().index), rtol=0, atol=1e-12), "D disagrees"
    donors = long[long.method == "cvae"].groupby("cell_type").donor.nunique()
    return P, D, donors, s, long


def load_heldout(work, folder):
    import anndata as ad
    files = sorted(glob.glob(os.path.join(work, folder, "fold*", "predictions.h5ad")))
    assert len(files) == 5, f"{folder}: {len(files)} folds"
    return ad.concat([ad.read_h5ad(f) for f in files], merge="first")


def halves_by_cell(a, seed):
    """Each donor's cells split at random into two halves, from the model's predictions in their stored order, keyed by
    cell so that every method gets the same halves."""
    donor = a.obs["donor"].astype(str).to_numpy()
    rng = np.random.default_rng(seed)
    half = np.zeros(a.n_obs, dtype=int)
    for d in np.unique(donor):
        idx = rng.permutation(np.flatnonzero(donor == d))
        half[idx[len(idx) // 2:]] = 1
    return pd.Series(half, index=a.obs_names)


def check_1b(work, run, seed=0, method="cvae", source=None):
    """1b on a method's held out predictions (the model's, or totalVI's from another run's folder), with the model's
    halves for that seed; returns the per pair table, the per type table and the log lines."""
    import inner_checks as I
    model = load_heldout(work, f"donor_k5_{run}")
    halves = halves_by_cell(model, seed)
    a = model if source is None else load_heldout(work, source)
    assert set(a.obs_names) == set(model.obs_names), "the held out cells differ from the model's"
    truth = np.asarray(a.X, dtype=np.float64)
    if source is not None:                                         # the same measured protein as the model's files
        mt = pd.DataFrame(np.asarray(model.X, dtype=np.float64), index=model.obs_names).loc[a.obs_names].to_numpy()
        assert np.allclose(truth, mt, rtol=0, atol=1e-6), "the measured protein differs from the model's files"
    prots = list(a.var_names)
    pred = np.asarray(a.obsm[method], dtype=np.float64)
    ct = a.obs["cell_type"].astype(str).to_numpy()
    donor = a.obs["donor"].astype(str).to_numpy()
    half = halves.loc[a.obs_names].to_numpy()
    expr = I.expressed_in_type(truth, ct, prots)
    rows = []
    for t in TYPES:
        m = np.flatnonzero(ct == t)
        dn, hf = donor[m], half[m]
        for j, p in enumerate(prots):
            if not bool(expr.loc[t, p]):
                continue
            tr = (rankdata(truth[m, j]) - 0.5) / len(m)
            pr = (rankdata(pred[m, j]) - 0.5) / len(m)
            r0s, r1s = [], []
            for h in (0, 1):
                est, sc = hf != h, hf == h
                off = {d: (np.median(tr[est & (dn == d)]) - np.median(pr[est & (dn == d)])
                           if (est & (dn == d)).any() else 0.0) for d in np.unique(dn)}
                adj = pr[sc] + np.array([off[d] for d in dn[sc]])
                r0s.append(spearmanr(pr[sc], tr[sc])[0])
                r1s.append(spearmanr(adj, tr[sc])[0])
            rows.append({"cell_type": t, "protein": p, "cells": len(m), "donors": len(np.unique(dn)),
                         "spearman_without": float(np.mean(r0s)), "spearman_with": float(np.mean(r1s)),
                         "rise": float(np.mean(np.subtract(r1s, r0s)))})
    t1b = pd.DataFrame(rows)
    by = t1b.groupby("cell_type").agg(proteins=("rise", "size"), without=("spearman_without", "median"),
                                      with_offset=("spearman_with", "median"), rise=("rise", "median"))
    lines = [f"1b, {method} from {source or f'donor_k5_{run}'}, halves seed {seed}: {a.n_obs:,} held out cells of "
             f"{len(np.unique(donor))} donors, {len(t1b)} expressed pairs"]
    for r in by.reindex(TYPES).itertuples():
        lines.append(f"  {r.Index:12s} {r.proteins:2d} proteins | pooled Spearman on the halves, median over proteins: "
                     f"without {r.without:.4f}, with each donor's offset {r.with_offset:.4f} | median rise {r.rise:+.4f}")
    lines.append(f"overall, the median over the six types of each type's median rise: {by.rise.median():+.4f}")
    return t1b, by, lines


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default="results/phase1_cvae")
    ap.add_argument("--run", default=RUN)
    ap.add_argument("--out", required=True)
    ap.add_argument("--part", choices=["1a", "1b"], default="1a")
    ap.add_argument("--work", default="work/phase1")
    ap.add_argument("--method", default="cvae", help="1b: the obsm key of the predictions (cvae or totalvi)")
    ap.add_argument("--source", default=None, help="1b: the run folder in --work holding them (default: the model's)")
    ap.add_argument("--label", default="model", help="1b: a name for the output files")
    ap.add_argument("--seed", type=int, default=0, help="1b: the halves' seed")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    if args.part == "1b":
        t1b, by, lines = check_1b(args.work, args.run, args.seed, args.method, args.source)
        lines.insert(0, "Mac debugging: computed on the Mac from Alpine's held out predictions, copied into the work folder; "
                        "nothing trained or predicted here. Check 1b of notes/per_sample_protein_term.md, \"Two donor "
                        "effect checks\" (2026-11-16).")
        tag = "" if (args.label == "model" and args.seed == 0) else f"_{args.label}_seed{args.seed}"
        t1b.to_csv(os.path.join(args.out, f"check1b{tag}.csv"), index=False)
        by.to_csv(os.path.join(args.out, f"check1b{tag}_by_type.csv"))
        open(os.path.join(args.out, f"log_1b{tag}.txt"), "w").write("\n".join(lines) + "\n")
        print("\n".join(lines))
        return
    lines = ["Mac debugging: computed on the Mac from Alpine's committed tables (results/phase1_cvae/compare_*/); "
             "nothing trained or predicted here. Check 1a of notes/per_sample_protein_term.md, \"Two donor effect "
             "checks\" (2026-11-16)."]
    rows, model_rows = [], {}
    for label, sub in [("inner_e1000", f"compare_inner_{args.run}"), ("phase 1", f"compare_{args.run}")]:
        P, D, donors, s, long = scores(os.path.join(args.results, sub))
        model_rows[label] = (s[s.method == "cvae"].sort_values(["cell_type", "protein"]).spearman.to_numpy(),
                             long[long.method == "cvae"].sort_values(["cell_type", "protein", "donor"]).spearman.to_numpy())
        for t in TYPES:
            r = {"totalvi": label, "cell_type": t, "donors_in_D": int(donors.get(t, 0))}
            for m, name in (("cvae", "model"), ("totalvi", "totalvi")):
                r[f"P_{name}"], r[f"D_{name}"] = float(P[(m, t)]), float(D[(m, t)])
                r[f"P_minus_D_{name}"] = r[f"P_{name}"] - r[f"D_{name}"]
            r["P_minus_D_model_minus_totalvi"] = r["P_minus_D_model"] - r["P_minus_D_totalvi"]
            r["D_model_minus_totalvi"] = r["D_model"] - r["D_totalvi"]
            rows.append(r)
    a, b = model_rows["inner_e1000"], model_rows["phase 1"]
    same = all(len(x) == len(y) and np.allclose(x, y, rtol=0, atol=1e-12) for x, y in zip(a, b))
    lines.append(f"the model's pooled and per donor Spearman are the same in both folders: {same}")
    t = pd.DataFrame(rows)
    t.to_csv(os.path.join(args.out, "check1a.csv"), index=False)
    for label, g in t.groupby("totalvi", sort=False):
        below = int((g.P_minus_D_model < g.P_minus_D_totalvi).sum())
        lines.append(f"\nagainst totalVI {label}: the model's P minus D below totalVI's in {below} of 6 types; "
                     f"median over the types of the model's D minus totalVI's {g.D_model_minus_totalvi.median():+.4f}")
        for r in g.itertuples():
            lines.append(f"  {r.cell_type:12s} donors {r.donors_in_D:2d} | model P {r.P_model:.4f} D {r.D_model:.4f} "
                         f"P-D {r.P_minus_D_model:+.4f} | totalVI P {r.P_totalvi:.4f} D {r.D_totalvi:.4f} "
                         f"P-D {r.P_minus_D_totalvi:+.4f} | P-D model minus totalVI {r.P_minus_D_model_minus_totalvi:+.4f}"
                         f" | D model minus totalVI {r.D_model_minus_totalvi:+.4f}")
    open(os.path.join(args.out, "log.txt"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
