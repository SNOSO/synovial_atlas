"""The PsA clustering step's annotation figures for any label table: the same functions
(04_clustering_annotation_synovium.py, imported as is) drawn with a slide's labels swapped in, so the
current labels and the cluster first labels can be compared figure for figure.

    python phase2/annotation_figures.py --slide 100153F1S \
        --labels labels_tnk_v2_bplasma_v1/100153F1S/imputed_totalvi.parquet \
        --out results/labels_tnk_v2_bplasma_v1/lab_figures/100153F1S

The data are rebuilt the clustering step's way: counts from <slide>/xenium/cell_feature_matrix.h5
for the cells in the label table, normalized to 10,000 per cell and log transformed (02_qc_xenium.py),
centroids from xenium/cells.parquet, Leiden clusters from xenium_leiden in <slide>/imputed.h5ad, and
cell_type and lineage from the table's xenium_cell_type and xenium_lineage. Drawn (file names as the
clustering step writes them): spatial_celltypes, spatial_lineages, the per lymphocyte type maps,
dotplot_leiden, dotplot_myeloid_by_leiden and _by_celltype, detection_rate_heatmap (and its csv),
neighborhood_enrichment (and its csv), composition_by_cluster and immune_subregion. Left out: the
UMAP (it needs the clustering step's embedding), and the Moran's I and marker maps, which do not
depend on the labels.
"""
import argparse
import importlib.util
import os
import sys
from pathlib import Path

import pandas as pd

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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--slide", required=True, help="slide folder (xenium/, imputed.h5ad)")
    ap.add_argument("--labels", required=True, help="label table with cell_id, xenium_cell_type, xenium_lineage")
    ap.add_argument("--out", required=True)
    ap.add_argument("--sample", default=None, help="name in the file names (default: the slide folder's)")
    ap.add_argument("--script", default=LAB_SCRIPT, help="the clustering step's script")
    args = ap.parse_args()
    import anndata as ad
    import scanpy as sc

    slide = os.path.normpath(args.slide)
    sample = args.sample or os.path.basename(slide)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    lab = load_lab_module(args.script)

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
