"""Fingerprints of a phase 1 work folder, to check that two copies (for example one rebuilt on a
laptop and the one on Alpine) hold the same reference cells, genes and folds.

    python phase1/fingerprint.py --work work/phase1

Prints one line per item: the number of entries and a SHA-256 of their order (cell names, gene
names, protein names) or content (each sample's fold and role, sorted by sample). Two folders
match when every line matches.
"""
import argparse
import hashlib
import os

import h5py
import numpy as np
import pandas as pd


def digest(values):
    h = hashlib.sha256()
    for v in values:
        h.update(str(v).encode())
        h.update(b"\n")
    return h.hexdigest()[:16]


def h5_names(f, group):
    """Index of an AnnData obs or var group, read without loading X."""
    g = f[group]
    key = g.attrs.get("_index", "_index")
    return [x.decode() if isinstance(x, bytes) else str(x) for x in g[key][:]]


def fingerprints(work, scheme="donor_k5"):
    rows = []
    with h5py.File(os.path.join(work, "ref_panel.h5ad"), "r") as f:
        cells, genes = h5_names(f, "obs"), h5_names(f, "var")
        prots = list(np.asarray(f["obsm/protein_counts"].attrs.get("column-order", [])).astype(str))
    rows += [("cells", len(cells), digest(cells)), ("genes", len(genes), digest(genes)),
             ("proteins", len(prots), digest(prots))]
    sp = pd.read_csv(os.path.join(work, f"splits_{scheme}.csv")).sort_values("sample")
    rows.append((f"splits_{scheme}", len(sp), digest(f"{s} {d} {k} {r}" for s, d, k, r in
                                                      sp[["sample", "donor", "fold", "role"]].itertuples(index=False))))
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", required=True)
    ap.add_argument("--scheme", default="donor_k5")
    args = ap.parse_args()
    for name, n, h in fingerprints(args.work, args.scheme):
        print(f"{name:20s} {n:>8,}  {h}")


if __name__ == "__main__":
    main()
