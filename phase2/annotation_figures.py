"""The PsA clustering step's annotation figures for any label table: the same functions
(04_clustering_annotation_synovium.py, imported as is) drawn with a slide's labels swapped in, so the
current labels and the cluster first labels can be compared figure for figure.

    python phase2/annotation_figures.py --slide 100153F1S \
        --labels labels/final/100153F1S/imputed_totalvi.parquet \
        --out labels/final/figures/lab_figures/100153F1S --nhood-vmax 3.3

The data are rebuilt the clustering step's way: counts from <slide>/xenium/cell_feature_matrix.h5
for the cells in the label table, normalized to 10,000 per cell and log transformed (02_qc_xenium.py),
centroids from xenium/cells.parquet, Leiden clusters from xenium_leiden in <slide>/imputed.h5ad, and
cell_type and lineage from the table's xenium_cell_type and xenium_lineage. Drawn (file names as the
clustering step writes them): spatial_celltypes, spatial_lineages, the per lymphocyte type maps,
dotplot_leiden, dotplot_myeloid_by_leiden and _by_celltype, detection_rate_heatmap (and its csv),
neighborhood_enrichment (and its csv), composition_by_cluster and immune_subregion. Left out: the
UMAP (it needs the clustering step's embedding), and the Moran's I and marker maps, which do not
depend on the labels.

Three changes to the clustering step's drawing, none to its data: the types its palette leaves gray
(#999999, so Treg, Th1, Th17, TRM, gamma delta T cells, neutrophils, osteoclasts, proliferating cells,
adipocytes and Schwann cells all share one color) take label_maps.ADDED_COLORS; its dot plots, which
scale each gene 0 to 1 across the plot's rows (standard_scale="var"), say so on the color bar, since a
color then stands for different absolute levels in different plots; and with --nhood-vmax the
neighborhood heatmap is redrawn from its csv on a fixed scale (-vmax to vmax), so plots of different
slides or label sets compare (the step's own scale is each plot's 95th percentile of |log2|, printed).
"""
import argparse
import importlib.util
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from label_maps import ADDED_COLORS

DOTPLOT_SCALE = "Mean expression\nin group, scaled\n0 to 1 per gene\nacross this plot's rows"
LAB_SCRIPT = os.path.expanduser("~/Library/CloudStorage/OneDrive-TheUniversityofColoradoDenver/zhang_jonsson/"
                                "preprocessing/04_clustering_annotation_synovium.py")


def load_lab_module(path):
    """Import the clustering step's script as a module (its config first, as the script does)."""
    sys.path.insert(0, os.path.dirname(path))
    importlib.import_module("psa_config")    # first, as the script does: it blocks a TensorFlow import that
                                             # deadlocks umap on macOS
    spec = importlib.util.spec_from_file_location("clustering_step", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def scaled_dotplots(sc):
    """Wrap sc.pl.dotplot so per gene scaled dot plots say so on the color bar."""
    dotplot = sc.pl.dotplot

    def wrapped(*args, **kw):
        if kw.get("standard_scale") == "var":
            kw.setdefault("colorbar_title", DOTPLOT_SCALE)
        return dotplot(*args, **kw)
    sc.pl.dotplot = wrapped


def draw_neighborhood(csv, sample, out_dir, vmax):
    """The clustering step's neighborhood heatmap (plot_neighborhood_enrichment), redrawn from its csv
    with the color scale fixed at -vmax to vmax."""
    import matplotlib.pyplot as plt
    e = pd.read_csv(csv, index_col=0)
    cell_types = list(e.index)
    fig_size = max(8, 0.45 * len(cell_types))
    fig, ax = plt.subplots(figsize=(fig_size, fig_size))
    im = ax.imshow(e.to_numpy(), cmap="coolwarm", vmin=-vmax, vmax=vmax)
    ax.set_xticks(range(len(cell_types)))
    ax.set_yticks(range(len(cell_types)))
    ax.set_xticklabels(cell_types, rotation=90, fontsize=8)
    ax.set_yticklabels(cell_types, fontsize=8)
    ax.set_title(f"{sample} — Neighborhood enrichment", fontsize=14)
    ax.set_xlabel("Neighbor cell type")
    ax.set_ylabel("Cell type")
    cbar = plt.colorbar(im, ax=ax, pad=0.01)
    cbar.set_label(f"log2 observed/expected (scale fixed at ±{vmax:g})")
    plt.tight_layout()
    plt.savefig(out_dir / f"{sample}_neighborhood_enrichment.png", dpi=300, bbox_inches="tight")
    plt.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--slide", required=True, help="slide folder (xenium/, imputed.h5ad)")
    ap.add_argument("--labels", required=True, help="label table with cell_id, xenium_cell_type, xenium_lineage")
    ap.add_argument("--out", required=True)
    ap.add_argument("--sample", default=None, help="name in the file names (default: the slide folder's)")
    ap.add_argument("--script", default=LAB_SCRIPT, help="the clustering step's script")
    ap.add_argument("--nhood-vmax", type=float, default=None,
                    help="redraw the neighborhood heatmap with its color scale fixed at -vmax to vmax")
    args = ap.parse_args()
    import anndata as ad
    import scanpy as sc

    slide = os.path.normpath(args.slide)
    sample = args.sample or os.path.basename(slide)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    lab = load_lab_module(args.script)
    for t, color in ADDED_COLORS.items():
        lab.CELLTYPE_COLORS.setdefault(t, color)
    scaled_dotplots(sc)

    labels = pd.read_parquet(args.labels, columns=["cell_id", "xenium_cell_type", "xenium_lineage"])
    labels["cell_id"] = labels["cell_id"].astype(str)
    meta = ad.read_h5ad(os.path.join(slide, "imputed.h5ad"), backed="r")
    ids = meta.obs["cell_id"].astype(str).to_numpy() if "cell_id" in meta.obs else meta.obs.index.astype(str).to_numpy()
    leiden = pd.Series(meta.obs["xenium_leiden"].astype(str).to_numpy(), index=ids)
    meta.file.close()

    a = sc.read_10x_h5(os.path.join(slide, "xenium", "cell_feature_matrix.h5"))
    a.var_names_make_unique()
    a = a[a.obs_names.isin(labels["cell_id"])].copy()
    sc.pp.normalize_total(a, target_sum=1e4)
    sc.pp.log1p(a)
    cells = pd.read_parquet(os.path.join(slide, "xenium", "cells.parquet"), columns=["cell_id", "x_centroid", "y_centroid"])
    cells = cells.assign(cell_id=cells["cell_id"].astype(str)).set_index("cell_id").reindex(a.obs_names)
    a.obsm["spatial"] = cells[["x_centroid", "y_centroid"]].to_numpy(float)
    lab_by_id = labels.set_index("cell_id").reindex(a.obs_names)
    clusters = leiden.reindex(a.obs_names).fillna("none")
    a.obs["leiden"] = pd.Categorical(clusters, categories=sorted(clusters.unique(), key=lambda c: (not c.isdigit(), int(c) if c.isdigit() else 0, c)))
    a.obs["cell_type"] = pd.Categorical(lab_by_id["xenium_cell_type"].astype(str))
    a.obs["lineage"] = pd.Categorical(lab_by_id["xenium_lineage"].astype(str))
    print(f"{sample}: {a.n_obs:,} cells x {a.n_vars:,} genes; labels from {args.labels}")

    a.obsp["spatial_connectivities"] = lab.build_spatial_connectivities(a, n_neighbors=lab.SPATIAL_NEIGHBORS)
    for fn in (lab.plot_spatial_celltypes, lab.plot_spatial_lineages, lab.plot_lymphocyte_spatial_maps,
               lab.plot_cluster_dotplot, lab.plot_macrophage_diagnostics, lab.plot_detection_rate_heatmap,
               lab.plot_neighborhood_enrichment, lab.plot_composition_bar):
        fn(a, sample, out)
        print(f"  {fn.__name__}")
    csv = out / f"{sample}_neighborhood_enrichment_log2fc.csv"
    own = float(np.nanpercentile(np.abs(pd.read_csv(csv, index_col=0).to_numpy()), 95))
    print(f"  neighborhood scale: the step's own vmax (95th percentile of |log2|) is {own:.3f}")
    if args.nhood_vmax:
        draw_neighborhood(csv, sample, out, args.nhood_vmax)
        print(f"  neighborhood heatmap redrawn at ±{args.nhood_vmax:g}")
    target_mask, target_label = lab.select_cd45_target_mask(a, sample)
    density = lab.compute_immune_density(a, target_mask)
    if density is not None:
        density["target_label"] = target_label
        a.obs["immune_subregion"] = density["subregion_mask"]
        a.obs["immune_density"] = density["cell_density"]
        lab.plot_subregion(a, density, sample, out)
        print("  plot_subregion")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
