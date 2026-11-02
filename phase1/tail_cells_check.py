"""Mac debugging (2026-10-31), not a reported number: the inner cells whose expressed proteins sit out beyond all
predictive draws at once, sized from a run's inner predictions (Alpine's inner checks), measured beside the model's
own counts. Leaving cells out of the pass line is not on the table: this only sizes the effect.

    python phase1/tail_cells_check.py --work work/phase1 --run cvae_fixbg_combc_d24_w256_own0.1 --out <folder>

From each fold's inner_predictions.h5ad (a cell inner in two folds counts once per fold, as in the inner checks), over
the expressed pairs (cell type and protein, the inner checks' definition): the share of cell and protein values with a
randomized PIT above 0.999 (with 100 predictive draws, above all of them or tied with the highest) and below 0.001,
overall and per type, measured and on the model's own counts (cvae_pit_null). A cell is a tail cell when 3 or more of
its type's expressed proteins have a PIT above 0.999 (the share with 5 or more is reported too). For the measured tail
cells: how many per type and per donor; which proteins sit above all draws in them, expressed in the type or not
(another lineage's markers in a cell are what a doublet would leave), and which pairs of proteins come out together;
their total counts of the 46 proteins and of the panel's RNA, and their depth factor, against the median of their
type's inner cells; and, for reading only, the pass line's item 1 count (expressed pairs below 85% by interval) and
item 2's (above 95%) without them. Writes <out>/tail_cells.csv (the tail cells: fold, cell, sample, donor, type and
counts), per_type.csv, per_donor.csv (from 2026-11-02 with each donor's tail cells on the model's own counts too,
tail_cells_null and share_null), proteins.csv, protein_pairs.csv and summary.json, and prints the summary.
phase1/inner_log_gamma_check.py --exclude <out>/tail_cells.csv gives the inner samples' log gamma without them.
"""
import argparse
import itertools
import json
import os
import sys
from collections import Counter

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
from synatlas import io  # noqa: E402
import inner_checks as I  # noqa: E402
import train_cvae as T  # noqa: E402

TOP, BOTTOM, MIN_OUT = 0.999, 0.001, 3


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", required=True)
    ap.add_argument("--scheme", default="donor_k5")
    ap.add_argument("--run", required=True)
    ap.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    import anndata as ad
    from synatlas import cvae
    run_dir = os.path.join(args.work, f"{args.scheme}_{args.run}")
    os.makedirs(args.out, exist_ok=True)
    _, ck0 = cvae.load(os.path.join(run_dir, f"fold{args.folds[0]}", "model.pt"))
    split = ck0["args"].get("inner_split") or ""
    if split and not os.path.exists(split):
        split = io.in_work(os.path.basename(split), args.work)
    a, proteins, genes, inner, ell, _, pools, pool = T.load_inputs(args.work, args.scheme, split, args.folds[0], "fixed")
    row = pd.Series(np.arange(a.n_obs), index=a.obs_names.astype(str))
    prot_total = a.obsm["protein_counts"][proteins].to_numpy(dtype=np.float64).sum(1)
    rna_total = np.asarray(a.X.sum(1)).ravel().astype(np.float64)
    parts = []
    for k in args.folds:
        q = ad.read_h5ad(os.path.join(run_dir, f"fold{k}", "inner_predictions.h5ad"))
        q.obs["fold"], q.obs["cell"] = k, q.obs_names.astype(str)
        parts.append(q)
    allc = ad.concat(parts, merge="first", index_unique="-")
    ct = allc.obs["cell_type"].astype(str).to_numpy()
    donor = allc.obs["donor"].astype(str).to_numpy()
    rows = row[allc.obs["cell"].to_numpy()].to_numpy()
    expr = I.expressed_in_type(np.asarray(allc.X, dtype=np.float64), ct, proteins)
    E = expr.loc[ct, proteins].to_numpy(dtype=bool)                   # cells by proteins: expressed in the cell's type
    pit, pit0 = (np.asarray(allc.obsm[key], dtype=np.float64) for key in ("cvae_pit", "cvae_pit_null"))
    in90 = np.asarray(allc.obsm["cvae_in90"], dtype=np.float64)
    types = sorted(set(ct))
    out = {"run": args.run, "folds": args.folds, "entries": int(len(ct)), "top": TOP, "bottom": BOTTOM, "min_out": MIN_OUT}
    for name, P in (("measured", pit), ("null", pit0)):
        hi, lo = (P > TOP) & E, (P < BOTTOM) & E
        n_hi = hi.sum(1)
        out[name] = {"share_values_above": float(hi.sum() / E.sum()), "share_values_below": float(lo.sum() / E.sum()),
                     "share_values_above_by_type": {t: float(hi[ct == t].sum() / E[ct == t].sum()) for t in types},
                     "share_cells_3_or_more": float((n_hi >= 3).mean()), "share_cells_5_or_more": float((n_hi >= 5).mean())}
        if name == "measured":
            n_hi_measured, hi_all = n_hi, (P > TOP)
        else:
            n_hi_null = n_hi
    tail = n_hi_measured >= MIN_OUT
    obs = allc.obs
    tc = pd.DataFrame({"fold": obs["fold"].to_numpy()[tail], "cell": obs["cell"].to_numpy()[tail],
                       "sample": obs["sample"].astype(str).to_numpy()[tail], "donor": donor[tail], "cell_type": ct[tail],
                       "expressed_above_all_draws": n_hi_measured[tail],
                       "proteins_above_all_draws": [" ".join(np.asarray(proteins)[hi_all[i]]) for i in np.flatnonzero(tail)],
                       "protein_total": prot_total[rows][tail], "rna_total": rna_total[rows][tail],
                       "ell": obs["cvae_ell"].to_numpy(dtype=np.float64)[tail]})
    tc.to_csv(os.path.join(args.out, "tail_cells.csv"), index=False)
    # per type: counts and how the tail cells' totals sit against their type's medians
    med = {t: (np.median(prot_total[rows][ct == t]), np.median(rna_total[rows][ct == t]),
               np.median(obs["cvae_ell"].to_numpy(dtype=np.float64)[ct == t])) for t in types}
    pt = []
    for t in types:
        m, f = ct == t, tc[tc.cell_type == t]
        pt.append({"cell_type": t, "inner_entries": int(m.sum()), "tail_cells": len(f), "share": len(f) / int(m.sum()),
                   "protein_total_ratio_median": float((f.protein_total / med[t][0]).median()) if len(f) else np.nan,
                   "rna_total_ratio_median": float((f.rna_total / med[t][1]).median()) if len(f) else np.nan,
                   "ell_ratio_median": float((f.ell / med[t][2]).median()) if len(f) else np.nan,
                   "share_rna_over_2x": float((f.rna_total > 2 * med[t][1]).mean()) if len(f) else np.nan,
                   "share_protein_over_2x": float((f.protein_total > 2 * med[t][0]).mean()) if len(f) else np.nan})
    per_type = pd.DataFrame(pt)
    per_type.to_csv(os.path.join(args.out, "per_type.csv"), index=False)
    per_donor = (pd.DataFrame({"donor": donor, "tail": tail, "tail_null": n_hi_null >= MIN_OUT}).groupby("donor")
                 .agg(inner_entries=("tail", "size"), tail_cells=("tail", "sum"), tail_cells_null=("tail_null", "sum"))
                 .assign(share=lambda d: d.tail_cells / d.inner_entries, share_null=lambda d: d.tail_cells_null / d.inner_entries)
                 [["inner_entries", "tail_cells", "share", "tail_cells_null", "share_null"]]
                 .sort_values("share", ascending=False))
    per_donor.to_csv(os.path.join(args.out, "per_donor.csv"))
    # which proteins sit above all draws in the tail cells, against the type's other cells
    pr, pairs = [], []
    for t in types:
        m = ct == t
        mt, rest = m & tail, m & ~tail
        if not mt.any():
            continue
        for j, p in enumerate(proteins):
            pr.append({"cell_type": t, "protein": p, "expressed_in_type": bool(expr.loc[t, p]),
                       "share_of_tail_cells": float(hi_all[mt, j].mean()), "share_of_other_cells": float(hi_all[rest, j].mean())})
        c = Counter()
        for i in np.flatnonzero(mt):
            c.update(itertools.combinations(np.asarray(proteins)[hi_all[i]], 2))
        pairs += [{"cell_type": t, "pair": f"{x} + {y}", "tail_cells": n, "share_of_tail_cells": n / int(mt.sum())}
                  for (x, y), n in c.most_common(10)]
    prot = pd.DataFrame(pr).sort_values(["cell_type", "share_of_tail_cells"], ascending=[True, False])
    prot.to_csv(os.path.join(args.out, "proteins.csv"), index=False)
    pd.DataFrame(pairs).to_csv(os.path.join(args.out, "protein_pairs.csv"), index=False)
    # for reading only: items 1 and 2 without the tail cells
    def items(keep):
        cov = pd.DataFrame(in90[keep], columns=proteins).groupby(ct[keep]).mean()
        e = expr.loc[cov.index, proteins].to_numpy(dtype=bool)
        v = cov.to_numpy()
        return int((e & (v < 0.85)).sum()), int((e & (v > 0.95)).sum())
    out["tail_cells"] = int(tail.sum())
    out["items_1_2_all_cells"] = items(np.ones(len(ct), dtype=bool))
    out["items_1_2_without_tail_cells"] = items(~tail)
    with open(os.path.join(args.out, "summary.json"), "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps({k: v for k, v in out.items() if k not in ("measured", "null")}, indent=1))
    for name in ("measured", "null"):
        o = out[name]
        print(f"{name}: expressed values above {TOP} {o['share_values_above']:.2%}, below {BOTTOM} {o['share_values_below']:.2%}; "
              f"by type {', '.join(f'{t} {v:.1%}' for t, v in o['share_values_above_by_type'].items())}; cells with 3 or more "
              f"{o['share_cells_3_or_more']:.2%}, 5 or more {o['share_cells_5_or_more']:.2%}")
    print(per_type.round(3).to_string(index=False))
    print(per_donor.head(12).round(3).to_string())
    for t in types:
        f = prot[(prot.cell_type == t)].head(8)
        print(f"{t}: " + "; ".join(f"{r.protein}{'' if r.expressed_in_type else ' (not expressed)'} {r.share_of_tail_cells:.0%} "
                                   f"(others {r.share_of_other_cells:.1%})" for r in f.itertuples()))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
