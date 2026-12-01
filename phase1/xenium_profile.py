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

Stage B (notes/stage_b_simulator.md, from 2026-11-24), a profile per slide for round 1's training draw
(synatlas/thin.py StageBDraw), from the slide's final label table (a cell_id and a label column; parquet or csv):

    python phase1/xenium_profile.py --stage-b --xenium <xenium output dir> --ref work/ref_panel.h5ad \
        --name 100153F1S --labels-table labels/final/100153F1S/imputed_totalvi.parquet \
        --out work/profile_stageb_100153F1S.npz

It keeps cells with at least --min-counts transcripts and maps their labels to AMP's cell types (thin.STAGE_B_MAP);
Unassigned cells stay apart, and the rest (labels with no AMP type, Proliferating, cells without a label row) are left
out. It holds each matched type's shares and cells (the slide's side of the efficiency within types, whose AMP side
training takes from each fold's training cells), the same for split halves of the matched cells (seed 0), each gene's
transcripts over the matched cells, each type's and the Unassigned cells' transcripts per cell, and u, the Unassigned
cells' share among matched and Unassigned cells. With the two slides' profiles, --sigma-check A.npz B.npz --ref ...
--out <json> recomputes the jitter size's rule on all reference cells, as phase1/stage_b_jitter.py did on the Mac: the
difference between the slides in log efficiency within matched types, its robust SD less the split halves' noise,
sigma = sqrt((SD^2 - noise) / 2), over all genes and over those with at least 1,000 and 10,000 transcripts on each
slide; the rule's value is the one at 1,000, which the note settled as 0.22.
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


def read_label_table(path, id_column, label_column):
    """A slide's label table (parquet or csv): its label per cell_id."""
    cols = [id_column, label_column]
    t = pd.read_parquet(path, columns=cols) if path.endswith(".parquet") else pd.read_csv(path, usecols=cols)
    return t.set_index(id_column)[label_column]


def robust_sd(x):
    x = np.asarray(x, float)
    return 1.4826 * np.median(np.abs(x - np.median(x)))


def stage_b_profile(args):
    """--stage-b: the slide's stage B profile (see the module's docstring), with a .json beside it."""
    import anndata as ad
    from synatlas.thin import STAGE_B_MAP, UNASSIGNED
    M, xgenes, barcodes = read_xenium_h5(os.path.join(args.xenium, "cell_feature_matrix.h5"))
    ref = ad.read_h5ad(args.ref, backed="r")
    rgenes, src, missing = io.match_panel(xgenes, ref.var_names)
    if set(rgenes) != set(ref.var_names):
        raise SystemExit(f"{args.name}: the slide's panel covers {len(set(rgenes) & set(ref.var_names))} of the "
                         f"reference's {ref.n_vars} genes; stage B's draw needs every reference gene")
    came_from = dict(zip(rgenes, src))                  # the slide's columns in the reference's gene order
    rgenes = list(ref.var_names)
    M = M[:, [xgenes.index(came_from[g]) for g in rgenes]]
    tot = np.asarray(M.sum(1)).ravel()
    keep = tot >= args.min_counts
    lab = read_label_table(args.labels_table, args.id_column, args.label_column)
    xlab = pd.Index(barcodes).map(lab.to_dict()).to_numpy().astype(object)
    xamp = np.array([STAGE_B_MAP.get(v) if isinstance(v, str) else None for v in xlab], dtype=object)
    ok = keep & pd.notna(xamp)
    un = keep & np.array([v == UNASSIGNED for v in xlab])
    left = keep & ~ok & ~un
    Mo, xo = M[ok], xamp[ok].astype(str)
    half = np.random.default_rng(0).random(ok.sum()) < 0.5
    xs, xn = shares(Mo, xo)
    types = sorted(xs)
    halves = [shares(Mo[h], xo[h]) for h in (half, ~half)]
    groups = types + [UNASSIGNED]
    totals = [np.sort(tot[ok][xo == t]) for t in types] + [np.sort(tot[un])]
    u = float(un.sum() / (un.sum() + ok.sum()))
    left_labels = pd.Series(np.where(pd.isna(xlab[left]), "no label row", xlab[left].astype(str))).value_counts()
    np.savez(args.out, name=args.name, genes=np.array(rgenes), types=np.array(types), groups=np.array(groups),
             shares=np.vstack([xs[t] for t in types]), type_cells=np.array([xn[t] for t in types]),
             shares_half=np.stack([np.vstack([s[t] for t in types]) for s, _ in halves]),
             cells_half=np.array([[n[t] for t in types] for _, n in halves]),
             gene_counts=np.asarray(Mo.sum(0)).ravel().astype(np.float64),
             totals=np.concatenate(totals).astype(np.float32), totals_ptr=np.r_[0, np.cumsum([len(t) for t in totals])],
             u=u, median_genes=float(np.median(np.diff(M[keep].indptr))), min_counts=args.min_counts)
    info = {"name": args.name, "xenium": os.path.abspath(args.xenium),
            "labels_table": os.path.abspath(args.labels_table), "label_column": args.label_column,
            "min_counts": args.min_counts, "n_genes": len(rgenes),
            "cells_in_matrix": int(M.shape[0]), "cells_kept": int(keep.sum()),
            "groups": {g: {"cells": int(len(t)), "median_transcripts": float(np.median(t)) if len(t) else None}
                       for g, t in zip(groups, totals)},
            "u": u, "left_out": {"cells": int(left.sum()), "share_of_kept": float(left.sum() / keep.sum()),
                                 "labels": {str(k): int(v) for k, v in left_labels.items()}},
            "cells_without_label_row": int(pd.isna(xlab).sum()), "label_map": STAGE_B_MAP}
    with open(os.path.splitext(args.out)[0] + ".json", "w") as fh:
        json.dump(info, fh, indent=1)
    print(f"{args.name}: {M.shape[0]:,} cells, {keep.sum():,} with at least {args.min_counts} transcripts; "
          + "; ".join(f"{g} {len(t):,} (median {np.median(t):.0f})" for g, t in zip(groups, totals))
          + f"; u {u:.4f}; left out {left.sum():,} ({left.sum() / keep.sum():.1%})")
    print(f"wrote {args.out}")


def sigma_check(args):
    """--sigma-check: the jitter size's rule from two slides' stage B profiles and all reference cells."""
    import anndata as ad
    from synatlas.thin import STAGE_B_SIGMA, load_stage_b_profile, log_efficiency
    a, b = (load_stage_b_profile(p) for p in args.sigma_check)
    assert a["genes"] == b["genes"], "the two profiles hold different genes"
    ref = ad.read_h5ad(args.ref)
    assert list(ref.var_names) == a["genes"], "the profiles' genes are not the reference's"
    rs, rn = shares(ref.X, ref.obs["cell_type"].astype(str).to_numpy())
    le = {}
    for p in (a, b):
        whole, _ = log_efficiency(p["shares"], p["cells"], rs, rn)
        h0, _ = log_efficiency(*p["halves"][0], rs, rn)
        h1, _ = log_efficiency(*p["halves"][1], rs, rn)
        le[p["name"]] = (whole, h0 - h1)
    (la, ha), (lb, hb) = le[a["name"]], le[b["name"]]
    delta, both = la - lb, np.minimum(a["gene_counts"], b["gene_counts"])
    rows = []
    for name, sel in [("all genes", np.ones(len(delta), bool)),
                      ("at least 1,000 transcripts on each slide", both >= 1000),
                      ("at least 10,000 transcripts on each slide", both >= 10000)]:
        sd_b, sd_a, sd_h = robust_sd(delta[sel]), robust_sd(ha[sel]), robust_sd(hb[sel])
        v = sd_a ** 2 / 4 + sd_h ** 2 / 4
        rows.append({"genes": name, "n_genes": int(sel.sum()), "robust_sd_between_slides": sd_b,
                     f"robust_sd_halves_{a['name']}": sd_a, f"robust_sd_halves_{b['name']}": sd_h,
                     "noise_variance_both_slides": v, "sigma_per_slide": float(np.sqrt(max(sd_b ** 2 - v, 0) / 2))})
        print(f"{name} ({sel.sum():,}): robust SD between slides {sd_b:.3f}, split halves {sd_a:.3f} and {sd_h:.3f}, "
              f"sigma {rows[-1]['sigma_per_slide']:.3f}")
    rule = rows[1]["sigma_per_slide"]
    out = {"profiles": [os.path.abspath(p) for p in args.sigma_check], "ref": os.path.abspath(args.ref), "rows": rows,
           "rule_sigma": rule, "settled_sigma": STAGE_B_SIGMA,
           "rounds_to_settled": bool(round(rule, 2) == STAGE_B_SIGMA)}
    with open(args.out, "w") as fh:
        json.dump(out, fh, indent=1)
    print(f"the rule's sigma {rule:.3f} ({'rounds to' if out['rounds_to_settled'] else 'DOES NOT round to'} the "
          f"settled {STAGE_B_SIGMA}); wrote {args.out}")


def main():
    if "--stage-b" in sys.argv or "--sigma-check" in sys.argv:
        ap = argparse.ArgumentParser(description="stage B's profile (--stage-b) or the jitter size's check "
                                                 "(--sigma-check); see the module's docstring")
        ap.add_argument("--stage-b", action="store_true")
        ap.add_argument("--sigma-check", nargs=2, metavar="PROFILE")
        ap.add_argument("--xenium", help="Xenium output directory (with cell_feature_matrix.h5)")
        ap.add_argument("--ref", required=True, help="ref_panel.h5ad from phase1/prepare.py")
        ap.add_argument("--name")
        ap.add_argument("--out", required=True)
        ap.add_argument("--labels-table", help="the slide's final label table (parquet or csv)")
        ap.add_argument("--id-column", default="cell_id")
        ap.add_argument("--label-column", default="xenium_cell_type")
        ap.add_argument("--min-counts", type=int, default=10, help="drop cells below this many transcripts")
        args = ap.parse_args()
        if args.sigma_check:
            return sigma_check(args)
        if not (args.xenium and args.name and args.labels_table):
            raise SystemExit("--stage-b needs --xenium, --name and --labels-table")
        return stage_b_profile(args)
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
