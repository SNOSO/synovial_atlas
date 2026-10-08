"""Build a thinning profile for one Xenium slide: its transcripts per cell and its
per gene detection efficiency relative to the CITE-seq reference.

    python phase1/xenium_profile.py --xenium <xenium output dir> --ref work/ref_panel.h5ad \
        --name 100153F1S --out work/profile_100153F1S.npz \
        [--cells <qc filtered .h5ad>] [--label-key celltype --label-map "T cell=T cell,..."]

Efficiency: for each gene, the slide's share of all transcripts divided by the
reference's share of all UMIs (with a small pseudocount), scaled to median 1. By
default this compares whole slide to whole reference, which mixes detection with
tissue composition (an inflamed slide makes myeloid genes look efficient). With
--label-key and --label-map the ratio is taken within matching cell types and then
averaged (geometric mean weighted by cell counts), which removes most of that.

--cells restricts the slide to the cells in a QC filtered h5ad (matched on barcode), so
the depth distribution matches the QC you report. Prints the slide's median transcripts
and genes per cell for comparison with metrics_summary.csv.
"""
import argparse
import json
import os
import sys

import h5py
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from synatlas import io  # noqa: E402


def read_xenium_h5(path):
    """Xenium cell_feature_matrix.h5 (10x layout: features x barcodes, CSC). Gene features only."""
    with h5py.File(path, "r") as f:
        m = f["matrix"]
        data, indices, indptr = m["data"][:], m["indices"][:], m["indptr"][:]
        n_feat, n_cell = m["shape"][:]
        names = [x.decode() for x in m["features/name"][:]]
        ftype = [x.decode() for x in m["features/feature_type"][:]]
        barcodes = [x.decode() for x in m["barcodes"][:]]
    import scipy.sparse as sp
    M = sp.csc_matrix((data, indices, indptr), shape=(n_feat, n_cell)).T.tocsr()  # cells x features
    keep = np.array([t == "Gene Expression" for t in ftype])
    return M[:, keep], [n for n, k in zip(names, keep) if k], barcodes


def shares(M, groups):
    """Per group pseudobulk share of each gene, with a half count pseudocount."""
    out, sizes = {}, {}
    for g in pd.unique(groups):
        rows = np.flatnonzero(groups == g)
        s = np.asarray(M[rows].sum(0)).ravel().astype(float)
        out[g] = (s + 0.5) / (s.sum() + 0.5 * len(s))
        sizes[g] = len(rows)
    return out, sizes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--xenium", required=True, help="Xenium output directory (with cell_feature_matrix.h5)")
    ap.add_argument("--ref", required=True, help="ref_panel.h5ad from phase1/prepare.py")
    ap.add_argument("--name", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--cells", help="h5ad whose obs_names are the slide cells to keep (e.g. QC filtered)")
    ap.add_argument("--min-counts", type=int, default=10, help="drop cells below this many transcripts")
    ap.add_argument("--label-key", help="obs column of --cells (or --labels) with cell types")
    ap.add_argument("--labels", help="h5ad holding --label-key, if different from --cells")
    ap.add_argument("--label-map", default="",
                    help="comma list 'xenium label=reference cell_type'; unmapped labels are ignored")
    args = ap.parse_args()

    import anndata as ad
    M, xgenes, barcodes = read_xenium_h5(os.path.join(args.xenium, "cell_feature_matrix.h5"))
    ref = ad.read_h5ad(args.ref)
    rgenes, src, missing = io.match_panel(xgenes, ref.var_names)
    xi = [xgenes.index(g) for g in src]
    M = M[:, xi]                                  # slide, reference gene order of rgenes
    R = ref[:, rgenes].X
    print(f"{args.name}: {M.shape[0]:,} cells in matrix, {len(rgenes)} genes matched to the reference "
          f"({len(missing)} unmatched)")

    bc = pd.Index(barcodes)
    keep = np.ones(M.shape[0], dtype=bool)
    if args.cells:
        cells = ad.read_h5ad(args.cells, backed="r")
        keep &= bc.isin(cells.obs_names)
        print(f"  {keep.sum():,} cells kept from {args.cells}")
    totals = np.asarray(M.sum(1)).ravel()
    keep &= totals >= args.min_counts
    M, totals, bc = M[keep], totals[keep], bc[keep]
    ngenes = np.diff(M.indptr)
    print(f"  {M.shape[0]:,} cells with >= {args.min_counts} transcripts: median {np.median(totals):.0f} "
          f"transcripts and {np.median(ngenes):.0f} genes per cell")

    method = "whole slide vs whole reference"
    if args.label_key:
        lab_src = ad.read_h5ad(args.labels or args.cells, backed="r")
        labels = lab_src.obs[args.label_key].astype(str)
        print("  slide labels:", labels.value_counts().to_dict())
        lmap = dict(kv.split("=", 1) for kv in args.label_map.split(",") if "=" in kv)
        if not lmap:
            raise SystemExit("--label-map is required with --label-key; see the label counts above")
        xl = pd.Series(bc.map(labels.to_dict()), index=bc).map(lmap).to_numpy()
        ok = pd.notna(xl)
        xs, xn = shares(M[ok], xl[ok])
        rs, rn = shares(R, ref.obs["cell_type"].astype(str).to_numpy())
        common = [t for t in xs if t in rs]
        w = np.array([min(xn[t], rn[t]) for t in common], dtype=float)
        loge = sum(wt * (np.log(xs[t]) - np.log(rs[t])) for t, wt in zip(common, w)) / w.sum()
        method = f"within cell type ({', '.join(common)})"
    else:
        xs, _ = shares(M, np.zeros(M.shape[0]))
        rs, _ = shares(R, np.zeros(R.shape[0]))
        loge = np.log(xs[0]) - np.log(rs[0])
    eff = np.exp(loge - np.median(loge))
    print(f"  efficiency ({method}): 5th to 95th percentile {np.percentile(eff, 5):.2f} to "
          f"{np.percentile(eff, 95):.2f} relative to the median gene")

    np.savez(args.out, name=args.name, genes=np.array(rgenes), efficiency=eff, totals=totals.astype(np.float32),
             median_genes=float(np.median(ngenes)))
    with open(os.path.splitext(args.out)[0] + ".json", "w") as fh:
        json.dump({"name": args.name, "xenium": os.path.abspath(args.xenium), "cells": args.cells,
                   "n_cells": int(M.shape[0]), "median_transcripts": float(np.median(totals)),
                   "median_genes": float(np.median(ngenes)), "n_genes": len(rgenes),
                   "unmatched_genes": missing, "efficiency_method": method}, fh, indent=1)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
