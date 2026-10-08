"""Compare two evaluated runs side by side: median within cell type Spearman of totalVI
and the neighbor mean per cell type, on proteins expressed in the type.

    python phase1/compare_runs.py results/phase1_fold0 results/phase1_donor_k5_e300_fold0

Typical use: the convergence check (100 versus 300 epochs on the same fold) or a thinned
run against the unthinned one. Writes nothing; prints the table.
"""
import sys

import pandas as pd


def medians(d):
    w = pd.read_csv(f"{d}/spearman_by_type_wide.csv")
    w = w[w.expressed_in_type]
    return w.groupby("cell_type")[["totalvi", "knn_mean", "state_mean"]].median()


def main():
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    a, b = medians(sys.argv[1]), medians(sys.argv[2])
    t = pd.concat({"A": a, "B": b}, axis=1)
    t[("B-A", "totalvi")] = t[("B", "totalvi")] - t[("A", "totalvi")]
    t[("B-A", "knn_mean")] = t[("B", "knn_mean")] - t[("A", "knn_mean")]
    t[("A", "totalvi-knn")] = t[("A", "totalvi")] - t[("A", "knn_mean")]
    t[("B", "totalvi-knn")] = t[("B", "totalvi")] - t[("B", "knn_mean")]
    print(f"A = {sys.argv[1]}\nB = {sys.argv[2]}\n")
    print(t.round(3).to_string())


if __name__ == "__main__":
    main()
