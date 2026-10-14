"""Phase 2: check a regenerated COMET table before the calibration uses it.

    python phase2/comet_checks.py --comet <slide>/comet/<name>_comet_registered.parquet \
        --imputed <slide>/imputed_totalvi.parquet --counts <xenium>/cell_feature_matrix.h5 \
        --out <slide>/comet/checks

The three checks from the plan, plus cell types:
  1. registration: DAPI is brighter inside each Xenium nucleus than in the rest of its cell
     (nucleus over outer DAPI per cell, and its median per 500 µm tile, mapped)
  2. tile level: per 100 µm tile, Spearman of mean protein against mean counts of its encoding
     gene, over tiles with at least 10 cells
  3. RNA positive against RNA negative cells: AUC of the protein for cells with at least 2
     counts of the encoding gene against cells with none, in cells with at least 100 transcripts
  4. median protein by the slide's own cell types, where each marker should peak in its
     expected lineage (CD3 in T cells, CD20 in B cells, CD31 in endothelial cells, ...)
Proteins whose encoding gene is not on the panel (CD45 and HLA-DR on Xenium Prime 5K) get only
checks 1 and 4; checks.json lists them.

Writes checks.json, rna_auc.csv, tile_spearman.csv, by_cell_type.csv, fig_comet_checks.png.
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, spearmanr

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from synatlas.proteins import ENCODING_GENE, short_name  # noqa: E402


def read_counts(path, genes, cell_ids):
    """Counts of the given genes for the given cells from a Xenium cell_feature_matrix.h5."""
    import h5py
    import scipy.sparse as sp
    with h5py.File(path, "r") as f:
        g = f["matrix"]
        names = [x.decode() for x in g["features/name"][:]]
        barcodes = np.array([x.decode() for x in g["barcodes"][:]])
        X = sp.csc_matrix((g["data"][:], g["indices"][:], g["indptr"][:]), shape=tuple(g["shape"][:]))
    rows = {n: i for i, n in enumerate(names)}
    have = [x for x in genes if x in rows]
    sub = X.tocsr()[[rows[x] for x in have]].toarray().T          # cells x genes
    df = pd.DataFrame(sub, index=barcodes, columns=have)
    return df.reindex(cell_ids)


def auc(pos, neg):
    if len(pos) < 20 or len(neg) < 20:
        return np.nan
    return float(mannwhitneyu(pos, neg).statistic / (len(pos) * len(neg)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--comet", required=True)
    ap.add_argument("--imputed", required=True, help="mapping parquet: labels and transcript counts")
    ap.add_argument("--counts", required=True, help="Xenium cell_feature_matrix.h5")
    ap.add_argument("--min-transcripts", type=int, default=100)
    ap.add_argument("--tile-um", type=float, default=100.0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--dpi", type=int, default=600, help="figure resolution")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    cm = pd.read_parquet(args.comet)
    lab = pd.read_parquet(args.imputed, columns=["cell_id", "xenium_cell_type", "xenium_lineage",
                                                 "xenium_transcript_counts", "pred_cell_type"])
    d = cm.merge(lab, on="cell_id", how="inner")
    # every measured marker has a comet_<name>_raw column (names may contain underscores)
    prots = [c[len("comet_"):-len("_raw")] for c in cm.columns if c.startswith("comet_") and c.endswith("_raw")]
    gene = {short_name(p): g for p, g in ENCODING_GENE.items()}
    genes = sorted({gene[p] for p in prots if p in gene})
    counts = read_counts(args.counts, genes, d["cell_id"].to_numpy())
    report = {"tile_um": args.tile_um, "min_transcripts": args.min_transcripts,
              "n_comet_cells": int(len(cm)), "n_joined_with_mapping": int(len(d)),
              # checks 2 and 3 need the encoding gene on the Xenium panel (PTPRC and the HLA-DR
              # genes are not on Xenium Prime 5K), so these proteins rely on check 4 alone
              "no_encoding_gene_on_panel": [p for p in prots if gene.get(p) not in counts]}

    # 1. registration
    ratio = d["comet_DAPI_nucleus"] / d["comet_DAPI_outer"]
    report["dapi_nucleus_over_outer"] = {"median": float(np.nanmedian(ratio)),
                                         "share_above_1": float(np.nanmean(ratio > 1))}

    # 2. tile level protein against RNA
    tx, ty = np.floor(d["x"] / args.tile_um).astype(int), np.floor(d["y"] / args.tile_um).astype(int)
    tile = tx * 100003 + ty
    rows = []
    for p in prots:
        if gene.get(p) not in counts:
            continue
        t = pd.DataFrame({"tile": tile, "protein": d[f"comet_{p}"].to_numpy(),
                          "rna": counts[gene[p]].to_numpy()}).groupby("tile")
        agg = t.mean()[t.size() >= 10]
        rho = spearmanr(agg["protein"], agg["rna"]).statistic
        rows.append({"protein": p, "gene": gene[p], "tiles": len(agg), "spearman": float(rho)})
    tiles = pd.DataFrame(rows)
    tiles.to_csv(os.path.join(args.out, "tile_spearman.csv"), index=False)

    # 3. RNA positive against negative cells, in cells deep enough for a zero to mean something
    deep = d["xenium_transcript_counts"].to_numpy() >= args.min_transcripts
    rows = []
    for p in prots:
        if gene.get(p) not in counts:
            continue
        c = counts[gene[p]].to_numpy()
        v = d[f"comet_{p}"].to_numpy()
        pos, neg = deep & (c >= 2), deep & (c == 0)
        rows.append({"protein": p, "gene": gene[p], "n_rna_pos": int(pos.sum()), "n_rna_neg": int(neg.sum()),
                     "median_pos": float(np.median(v[pos])) if pos.any() else np.nan,
                     "median_neg": float(np.median(v[neg])) if neg.any() else np.nan,
                     "auc": auc(v[pos], v[neg])})
    aucs = pd.DataFrame(rows)
    aucs.to_csv(os.path.join(args.out, "rna_auc.csv"), index=False)

    # 4. by the slide's own cell types
    by_type = d.groupby("xenium_cell_type")[[f"comet_{p}" for p in prots]].median()
    by_type.insert(0, "n_cells", d.groupby("xenium_cell_type").size())
    by_type = by_type.sort_values("n_cells", ascending=False)
    by_type.to_csv(os.path.join(args.out, "by_cell_type.csv"))
    report["top_cell_type_per_protein"] = {
        p: by_type[by_type["n_cells"] >= 200][f"comet_{p}"].idxmax() for p in prots}
    report["tile_spearman"] = dict(zip(tiles["protein"], tiles["spearman"].round(3)))
    report["rna_auc"] = dict(zip(aucs["protein"], aucs["auc"].round(3)))
    with open(os.path.join(args.out, "checks.json"), "w") as f:
        json.dump(report, f, indent=1)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(17, 5))
    g = pd.DataFrame({"tx": np.floor(d["x"] / 500).astype(int), "ty": np.floor(d["y"] / 500).astype(int),
                      "r": np.log2(ratio)}).groupby(["tx", "ty"])["r"].agg(["median", "size"]).reset_index()
    g = g[g["size"] >= 20].rename(columns={"median": "r"})     # edge tiles with a few faint cells
    sc = ax[0].scatter(g["tx"] * 500 + 250, g["ty"] * 500 + 250, c=g["r"], s=60, marker="s", cmap="viridis")
    ax[0].invert_yaxis()
    ax[0].set_aspect("equal")
    ax[0].set_title("DAPI, nucleus over rest of cell (log2)\nmedian per 500 µm tile, tiles with ≥20 cells")
    plt.colorbar(sc, ax=ax[0])
    ax[1].barh(tiles["protein"], tiles["spearman"], color="tab:blue")
    ax[1].set_title(f"tile level Spearman, protein vs encoding gene ({args.tile_um:.0f} µm tiles)")
    ax[1].axvline(0, color="k", lw=0.5)
    ax[2].barh(aucs["protein"], aucs["auc"], color="tab:orange")
    ax[2].axvline(0.5, color="k", lw=0.5)
    ax[2].set_xlim(0.3, 1)
    ax[2].set_title(f"AUC, RNA ≥2 vs 0 counts (cells ≥{args.min_transcripts} transcripts)")
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, "fig_comet_checks.png"), dpi=args.dpi)
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
