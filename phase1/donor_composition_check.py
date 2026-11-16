"""Mac debugging: the composition follow up to check 2 of notes/per_sample_protein_term.md's "Two donor effect checks"
(written 2026-11-16, after check 2's results, before it ran). Nothing is trained or predicted here.

Each held out donor's shift is recomputed over a fixed set of types, the four common ones (endothelial, fibroblast,
myeloid and T cell), each weighted equally: the mean over the four of each type's mean shift over its expressed pairs,
on the held out donors with at least 20 cells of each (the shift as phase1/inner_checks.py defines it, from Alpine's
held out predictions copied into the work folder). Composition (the shares of the six types) is tested on it as in
check 2: leave one donor out, least squares, 1,000 shuffles (seed 0). Beside it, composition against the original
shift on the same donors.

    python phase1/donor_composition_check.py --out work/phase1/debug_donor_rna_cvae_fixbg_combc_d24_w256_own0.1
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
import donor_rna_shift as R  # noqa: E402
import inner_checks as I  # noqa: E402

FOUR = ["Endothelial", "Fibroblast", "Myeloid", "T cell"]


def loo(y, F):
    """Leave one donor out least squares predictions of y from F."""
    n = len(y)
    return np.array([R.ols_predict(F[np.arange(n) != i], y[np.arange(n) != i], F[i])[0] for i in range(n)])


def test(y, F, rng):
    obs = spearmanr(loo(y, F), y)[0]
    null = np.array([spearmanr(loo(p, F), p)[0] for p in (rng.permutation(y) for _ in range(R.N_SHUFFLE))])
    return obs, float(np.quantile(null, 0.95)), float(np.mean(null >= obs))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", default="work/phase1")
    ap.add_argument("--run", default=R.RUN)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    import anndata as ad
    held = ad.concat(R.read_folds(os.path.join(args.work, f"donor_k5_{args.run}"), "predictions.h5ad"), merge="first")
    prots = list(held.var_names)
    ct = held.obs["cell_type"].astype(str).to_numpy()
    donor = held.obs["donor"].astype(str).to_numpy()
    expr = I.expressed_in_type(np.asarray(held.X, dtype=np.float64), ct, prots)
    dp = I.donor_pairs(np.asarray(held.obsm["cvae_pit"], dtype=np.float64), ct, donor, prots, expr, R.MIN_SHIFT_CELLS)
    e = dp[dp.expressed]
    orig = e.groupby("donor")["shift"].mean()
    by_type = e.groupby(["donor", "cell_type"])["shift"].mean().unstack()
    keep = by_type[FOUR].notna().all(1)
    fixed = by_type.loc[keep, FOUR].mean(1)
    donors = list(fixed.index)
    counts = pd.crosstab(donor, ct).reindex(index=donors, columns=R.TYPES, fill_value=0)
    F = (counts.div(counts.sum(1), axis=0)).to_numpy()[:, :-1]             # the shares of the six types, 5 free
    lines = ["Mac debugging: computed on the Mac from Alpine's held out predictions, copied into the work folder; "
             "nothing trained or predicted here. The composition follow up to check 2 of notes/per_sample_protein_term.md "
             "(2026-11-16)."]
    check = pd.read_csv(os.path.join(args.out, "shifts_heldout.csv"), index_col=0)["shift"]
    lines.append(f"the original shift against check 2's shifts_heldout.csv: largest difference "
                 f"{float((orig - check.reindex(orig.index)).abs().max()):.1e}")
    lines.append(f"held out donors with at least {R.MIN_SHIFT_CELLS} cells of each of {', '.join(FOUR)}: {len(donors)} "
                 f"of {len(orig)}")
    rows = []
    for name, y in [("fixed set shift (four types, equal weight)", fixed.to_numpy()),
                    ("original shift, same donors", orig.reindex(donors).to_numpy())]:
        obs, q95, p = test(y, F, np.random.default_rng(R.SEED))
        rows.append({"shift": name, "n_donors": len(donors), "spearman": obs, "null_q95": q95, "p": p})
        lines.append(f"composition against the {name}: Spearman {obs:+.3f}, shuffles' 95th percentile {q95:+.3f}, "
                     f"p {p:.3f}")
    lines.append(f"the fixed set shift against the original on the same donors: Spearman "
                 f"{spearmanr(fixed.to_numpy(), orig.reindex(donors).to_numpy())[0]:+.3f}")
    pd.DataFrame(rows).to_csv(os.path.join(args.out, "composition_check.csv"), index=False)
    pd.DataFrame({"fixed_set_shift": fixed, "original_shift": orig.reindex(donors)}).join(
        by_type[FOUR].add_prefix("shift_")).to_csv(os.path.join(args.out, "composition_shifts.csv"))
    open(os.path.join(args.out, "log_composition.txt"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
