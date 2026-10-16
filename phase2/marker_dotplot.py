"""The marker genes that name each cell type, by a slide's labels: a dot plot with the label table's
cell types as rows and, as columns, the gene sets reannotate.py names subclusters by (MARKERS), grouped
by the type they name, in two panels stacked (immune cell genes; stromal, vascular and cycling genes),
each with every cell type as a row. Dot size: share of the type's cells with at least one count of the
gene, on one scale (0 to 100%) in both panels; color: mean expression (normalized per cell and log
transformed), scaled 0 to 1 per gene across the plot's rows. The neutrophil and cartilage sets are left out, since no subcluster met them; macrophages are
the myeloid subclusters that meet no more specific set, so they have no set of their own.

    python phase2/marker_dotplot.py --slide 100153F1S --labels labels/final/100153F1S/imputed_totalvi.parquet \
        --out labels/final/figures/fig_marker_genes_100153F1S.png

Also writes <out>.csv: each cell type's cells and, per gene, the share detecting it.
"""
import argparse
import io
import os

import pandas as pd

from reannotate import DOTPLOT_SCALE, MARKERS

# columns: (bracket label, marker set) in lineage order, one list per panel; the sets the rounds name subclusters by
PANELS = {"Immune cell genes": [
              ("T cells", "T"), ("CD4", "CD4"), ("CD8", "CD8"), ("Treg", "Treg"), ("γδ", "gd"), ("NK", "NK"),
              ("B lineage", "B_lineage"), ("B", "B_genes"), ("plasma", "plasma_genes"),
              ("myeloid", "myeloid_lineage"), ("monocyte", "mono_genes"), ("cDC1", "cDC1"), ("cDC2", "cDC2"),
              ("pDC", "pDC"), ("mature DC", "mregDC"), ("mast", "mast_genes"), ("osteoclast", "osteo_genes")],
          "Stromal, vascular and cycling genes": [
              ("stromal", "stromal_lineage"), ("mural", "mural_genes"), ("fat", "adipo_genes"),
              ("nerve", "schwann_genes"), ("endothelial", "vascular_lineage"), ("lymphatic", "lymph_genes"),
              ("cycling", "prolif")]}
EXTRA = {"plasma_genes": ["XBP1"]}      # in the T / NK round's plasma set (MARKERS["Plasma_cell"])
ROWS = ["CD4_T_cell", "CD8_T_cell", "Treg", "gamma_delta_T_cell", "T_cell", "NK_cell", "B_cell", "Plasma_cell",
        "Macrophage", "Monocyte", "Dendritic_cell", "Mast_cell", "Osteoclast", "Stromal", "Pericyte_SMC",
        "Adipocyte", "Schwann_cell", "Endothelial", "Lymphatic_endothelial", "Proliferating", "Unassigned"]


def marker_columns(genes):
    """{panel: {bracket label: genes}}, each gene once (in its first set), genes off the panel dropped."""
    seen, panels = set(), {}
    for panel, columns in PANELS.items():
        var = {}
        for label, key in columns:
            g = [x for x in MARKERS[key] + EXTRA.get(key, []) if x in genes and x not in seen]
            seen.update(g)
            if g:
                var[label] = g
        panels[panel] = var
    return panels


def stack(images, gap=40):
    """The images one above the other, left aligned, on white."""
    from PIL import Image
    canvas = Image.new("RGB", (max(i.width for i in images), sum(i.height for i in images) + gap * (len(images) - 1)),
                       "white")
    y = 0
    for i in images:
        canvas.paste(i, (0, y))
        y += i.height + gap
    return canvas


def row_names(types, counts):
    """Row labels: the label with spaces, and its cells."""
    return {t: f"{t.replace('_', ' ')} ({counts[t]:,})" for t in types}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--slide", required=True, help="slide folder holding xenium/cell_feature_matrix.h5")
    ap.add_argument("--labels", required=True, help="label table (cell_id, xenium_cell_type)")
    ap.add_argument("--out", required=True, help="figure path (.png); the csv goes beside it")
    ap.add_argument("--title", default=None)
    args = ap.parse_args(argv)

    import matplotlib.pyplot as plt
    import scanpy as sc
    from PIL import Image
    lab = pd.read_parquet(args.labels, columns=["cell_id", "xenium_cell_type"]).set_index("cell_id")["xenium_cell_type"]
    a = sc.read_10x_h5(os.path.join(args.slide, "xenium", "cell_feature_matrix.h5"))
    a.var_names_make_unique()
    a = a[a.obs_names.isin(lab.index)].copy()
    panels = marker_columns(set(a.var_names))
    genes = [g for var in panels.values() for v in var.values() for g in v]
    det = pd.DataFrame((a[:, genes].X > 0).toarray(), index=a.obs_names, columns=genes)
    sc.pp.normalize_total(a)
    sc.pp.log1p(a)
    a = a[:, genes].copy()

    cell_type = lab.reindex(a.obs_names).astype(str)
    counts = cell_type.value_counts()
    types = [t for t in ROWS if t in counts.index] + sorted(set(counts.index) - set(ROWS))
    names = row_names(types, counts)
    a.obs["cell type"] = pd.Categorical(cell_type.map(names), categories=[names[t] for t in types])

    share = det.groupby(cell_type.to_numpy()).mean().reindex(types)
    share.insert(0, "cells", counts.reindex(types))
    share.index.name = "cell_type"
    share.round(4).to_csv(os.path.splitext(args.out)[0] + ".csv")

    name = os.path.basename(os.path.normpath(args.slide))
    title = args.title or f"{name}: marker genes that name each cell type ({len(a):,} cells)"
    images = []
    for i, (panel, var) in enumerate(panels.items()):
        dp = sc.pl.dotplot(a, var, groupby="cell type", standard_scale="var", return_fig=True, show=False,
                           colorbar_title=DOTPLOT_SCALE, size_title="Share of cells\ndetecting (%)", dot_min=0, dot_max=1,
                           title=f"{title}\n{panel}" if i == 0 else panel)
        buf = io.BytesIO()
        dp.savefig(buf, dpi=200, bbox_inches="tight", format="png")
        plt.close("all")
        buf.seek(0)
        images.append(Image.open(buf).convert("RGB"))
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    stack(images).save(args.out, dpi=(200, 200))
    print(f"{len(genes)} genes, {len(types)} cell types; wrote {args.out}")


if __name__ == "__main__":
    main()
