"""Phase 2 gate: within cell type Spearman of imputed protein against COMET, per protein.

    python phase2/comet_gate.py --comet <slide>/comet/<name>_comet_registered.parquet \
        --imputed totalvi=<slide>/imputed_totalvi.parquet --imputed knn_mean=<slide>/imputed_knn_mean.parquet \
        --phase1 results/phase1/spearman_by_type_wide.csv --out <slide>/gate

Atlas cells only (at least --min-transcripts transcripts and agree_cell_type at least
--min-agreement). Cell types are the transferred ones (pred_cell_type), each with at least
--min-cells cells. COMET is each marker's whole cell value from comet_table.py (autofluorescence
subtracted); Spearman is unaffected by the log and by a constant background.

Summaries over "expressed" cell types use Phase 1's definition (the type's mean reference
protein is at or above the protein's overall mean), from --phase1, because ranking cells on a
protein their type does not express mostly measures noise. The same rule applied to COMET
(comet_expressed_in_type) is kept for reference but not used: COMET's background differs between
cell types (endothelial cells read high on CD3, CD8 and CD20), which makes it call such pairs
expressed. Without --phase1 the COMET rule is used. Intervals are 90% spatial block bootstraps (--block-um blocks
resampled with replacement, the same draws for every protein, type and method, so differences
between methods are paired; Spearman ranks are fixed and the correlation reweighted per draw).

Writes to --out:
    spearman_by_type.csv       cell type, method, protein, cells, Spearman and its interval
    spearman_by_type_wide.csv  Phase 1 layout, plus the Phase 1 benchmark values (phase1_*)
    summary_comet_overlap.csv  Phase 1 layout: expressed pairs only, with phase1_* beside them
    summary_by_protein.csv     per protein and method: median over cell types (all, and expressed
                               only) with intervals
    method_difference.csv      totalvi minus knn_mean per pair, paired interval and verdict
    gate.md                    the headline table
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import rankdata

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from synatlas.proteins import ENCODING_GENE, short_name  # noqa: E402


def block_stats(rx, ry, blk, nb):
    """Per block (count, sum x, sum y, sum xx, sum yy, sum xy) of the ranks: (6, nb)."""
    return np.stack([np.bincount(blk, minlength=nb).astype(float), np.bincount(blk, rx, nb),
                     np.bincount(blk, ry, nb), np.bincount(blk, rx * rx, nb),
                     np.bincount(blk, ry * ry, nb), np.bincount(blk, rx * ry, nb)])


def corr(s):
    """Pearson correlation from summed statistics, (6, ...) -> (...)."""
    n, sx, sy, sxx, syy, sxy = s
    with np.errstate(invalid="ignore", divide="ignore"):
        cov = sxy / n - sx * sy / n ** 2
        return cov / np.sqrt((sxx / n - (sx / n) ** 2) * (syy / n - (sy / n) ** 2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--comet", required=True)
    ap.add_argument("--imputed", action="append", required=True, help="method=path, repeatable")
    ap.add_argument("--markers", default=os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                      "comet_markers.json"))
    ap.add_argument("--phase1", default=None, help="Phase 1 spearman_by_type_wide.csv, for comparison")
    ap.add_argument("--min-transcripts", type=int, default=100)
    ap.add_argument("--min-agreement", type=float, default=0.8)
    ap.add_argument("--min-cells", type=int, default=200)
    ap.add_argument("--block-um", type=float, default=1000.0)
    ap.add_argument("--n-boot", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    markers = {k: v["column"] for k, v in json.load(open(args.markers)).items() if not k.startswith("_")}
    prots = list(markers)
    comet = pd.read_parquet(args.comet, columns=["cell_id"] + list(markers.values()))
    methods = dict(s.split("=", 1) for s in args.imputed)
    meta = ["cell_id", "x", "y", "pred_cell_type", "agree_cell_type", "xenium_transcript_counts"]
    first = next(iter(methods))
    base = pd.read_parquet(methods[first], columns=meta)
    d = base.merge(comet, on="cell_id", how="inner")
    atlas = (d["xenium_transcript_counts"] >= args.min_transcripts) & (d["agree_cell_type"] >= args.min_agreement)
    d = d[atlas].reset_index(drop=True)
    for m, path in methods.items():
        imp = pd.read_parquet(path, columns=["cell_id"] + prots).set_index("cell_id")
        for p in prots:
            d[f"{m}::{p}"] = imp[p].reindex(d["cell_id"]).to_numpy()
    print(f"{len(d):,} atlas cells with COMET ({int(atlas.size):,} joined before the atlas filter)")

    # spatial blocks and the shared bootstrap draws (block multiplicities)
    bxy = np.floor(d[["x", "y"]].to_numpy() / args.block_um).astype(int)
    _, blk = np.unique(bxy[:, 0] * 100003 + bxy[:, 1], return_inverse=True)
    nb = int(blk.max() + 1)
    rng = np.random.default_rng(args.seed)
    W = np.stack([np.bincount(rng.integers(0, nb, nb), minlength=nb) for _ in range(args.n_boot)]).astype(float)

    ctype = d["pred_cell_type"].astype(str).to_numpy()
    types = [t for t, n in pd.Series(ctype).value_counts().items() if n >= args.min_cells]
    logc = {p: np.log1p(np.clip(d[markers[p]].to_numpy(float), 0, None)) for p in prots}
    comet_expr = {(t, p): bool(logc[p][ctype == t].mean() >= logc[p].mean()) for t in types for p in prots}
    expressed, rule = dict(comet_expr), "COMET"
    if args.phase1:
        p1 = pd.read_csv(args.phase1)
        flags = p1.set_index(["cell_type", "protein"])["expressed_in_type"].to_dict()
        expressed = {k: bool(flags.get(k, v)) for k, v in comet_expr.items()}
        rule = "Phase 1 reference protein"

    rows, draws = [], {}
    for t in types:
        mt = ctype == t
        for p in prots:
            ry = rankdata(logc[p][mt])
            for m in methods:
                rx = rankdata(d[f"{m}::{p}"].to_numpy(float)[mt])
                s = block_stats(rx, ry, blk[mt], nb)
                est, boot = float(corr(s.sum(axis=1))), corr(s @ W.T)
                draws[(t, p, m)] = boot
                lo, hi = np.nanquantile(boot, [0.05, 0.95])
                rows.append({"cell_type": t, "method": m, "protein": p, "n_cells": int(mt.sum()),
                             "spearman": est, "ci_lo": lo, "ci_hi": hi, "expressed_in_type": expressed[(t, p)],
                             "comet_expressed_in_type": comet_expr[(t, p)]})
    long = pd.DataFrame(rows)
    long.to_csv(os.path.join(args.out, "spearman_by_type.csv"), index=False)

    wide = long.pivot_table(index=["cell_type", "protein", "expressed_in_type", "comet_expressed_in_type", "n_cells"],
                            columns="method",
                            values="spearman").reset_index()
    wide.columns.name = None
    if args.phase1:
        p1 = pd.read_csv(args.phase1)
        p1 = p1[p1["protein"].isin(prots)][["cell_type", "protein"] + [m for m in methods if m in p1.columns]]
        p1 = p1.rename(columns={c: f"phase1_{c}" for c in p1.columns if c not in ("cell_type", "protein")})
        wide = wide.merge(p1, on=["cell_type", "protein"], how="left")
    wide.to_csv(os.path.join(args.out, "spearman_by_type_wide.csv"), index=False)

    gene = {short_name(p): g for p, g in ENCODING_GENE.items()}
    ov = wide[wide["expressed_in_type"]].copy()
    ov.insert(2, "encoding_gene", ov["protein"].map(gene))
    ov.sort_values(["protein", "cell_type"]).to_csv(os.path.join(args.out, "summary_comet_overlap.csv"), index=False)

    # per protein: median over cell types, all and expressed only, with the same draws
    srows = []
    for p in prots:
        for m in methods:
            for scope, ts in (("all", types), ("expressed", [t for t in types if expressed[(t, p)]])):
                if not ts:
                    continue
                est = float(np.median([long.set_index(["cell_type", "method", "protein"]).loc[(t, m, p), "spearman"]
                                       for t in ts]))
                boot = np.nanmedian(np.stack([draws[(t, p, m)] for t in ts]), axis=0)
                lo, hi = np.nanquantile(boot, [0.05, 0.95])
                srows.append({"protein": p, "method": m, "types": scope, "n_types": len(ts),
                              "cell_types": ";".join(ts), "median_spearman": est, "ci_lo": lo, "ci_hi": hi})
    summ = pd.DataFrame(srows)
    summ.to_csv(os.path.join(args.out, "summary_by_protein.csv"), index=False)

    # paired difference between the first two methods
    ms = list(methods)
    if len(ms) >= 2:
        a, b = ms[0], ms[1]
        drows = []
        for t in types:
            for p in prots:
                diff = draws[(t, p, a)] - draws[(t, p, b)]
                est = (long.set_index(["cell_type", "method", "protein"]).loc[(t, a, p), "spearman"]
                       - long.set_index(["cell_type", "method", "protein"]).loc[(t, b, p), "spearman"])
                lo, hi = np.nanquantile(diff, [0.05, 0.95])
                drows.append({"cell_type": t, "protein": p, "expressed_in_type": expressed[(t, p)],
                              f"{a}_minus_{b}": float(est), "ci_lo": lo, "ci_hi": hi,
                              "verdict": f"{a} higher" if lo > 0 else f"{b} higher" if hi < 0 else "unclear"})
        pd.DataFrame(drows).to_csv(os.path.join(args.out, "method_difference.csv"), index=False)

    # headline
    e = summ[summ["types"] == "expressed"].pivot(index="protein", columns="method", values="median_spearman")
    a_ = summ[summ["types"] == "all"].pivot(index="protein", columns="method", values="median_spearman")
    lines = [f"# Phase 2 gate: {os.path.basename(args.comet)}", "",
             f"{len(d):,} atlas cells (at least {args.min_transcripts} transcripts, label agreement at least "
             f"{args.min_agreement}); cell types with at least {args.min_cells} cells: {', '.join(types)}.", "",
             "Median within cell type Spearman of imputed protein against COMET; expressed types by the "
             f"{rule} rule.", "",
             "| protein | " + " | ".join(f"{m}, expressed types" for m in ms) + " | "
             + " | ".join(f"{m}, all types" for m in ms) + " |",
             "|---|" + "---|" * (2 * len(ms))]
    for p in prots:
        lines.append(f"| {p} | " + " | ".join(f"{e.loc[p, m]:.2f}" if p in e.index else "" for m in ms) + " | "
                     + " | ".join(f"{a_.loc[p, m]:.2f}" for m in ms) + " |")
    with open(os.path.join(args.out, "gate.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
