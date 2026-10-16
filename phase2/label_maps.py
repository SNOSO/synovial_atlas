"""Maps of one slide's cell type labels: every Xenium cell at its centroid, colored by cell type, one
panel per label set, and a last panel with only the cells whose label differs between the first
two sets (colored by the second set's label).

    python phase2/label_maps.py --slide 100153F1S \
        --labels 100153F1S/imputed_totalvi.parquet --name "previous labels, per-cell scoring" \
        --labels labels/final/100153F1S/imputed_totalvi.parquet --name "new labels, cluster-based" \
        --out labels/final/figures/fig_map_100153F1S.png

Colors follow the PsA clustering step (04_clustering_annotation_synovium.py, CELLTYPE_COLORS), with
colors added for the types it leaves gray (ADDED_COLORS, also used by annotation_figures.py). Unassigned cells are drawn first, small and faint; the
other types follow from the most to the least common, so rare types stay visible. The y axis is
flipped, as in the clustering step's maps.
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

# types the clustering step's palette leaves gray (#999999, so they collide with each other), each at least
# 15 CIELAB units from every other color in use (most 25 or more)
ADDED_COLORS = {"Treg": "#7A0A2E", "Th1": "#FF8C1A", "Th17": "#B5179E", "TRM": "#FFC0CB", "gamma_delta_T_cell": "#2F4F4F",
                "Neutrophil": "#5E8C31", "Osteoclast": "#0B1F65", "Proliferating": "#BCBD22", "Adipocyte": "#FFE119",
                "Schwann_cell": "#00E0A0", "Chondrocyte": "#6A3D9A"}
COLORS = {"T_cell": "#E64B35", "CD4_T_cell": "#DC0000", "CD8_T_cell": "#F39B7F", "NK_cell": "#B09C85",
          "B_cell": "#4DBBD5", "Plasma_cell": "#00A087", "Macrophage": "#3C5488", "Monocyte": "#7E6148",
          "Dendritic_cell": "#8491B4", "Mast_cell": "#91D1C2", "Fibroblast": "#F9A03F", "Endothelial": "#E377C2",
          "Pericyte_SMC": "#8C564B", "Lymphatic_endothelial": "#9467BD", "Stromal": "#F3C46B",
          "Unassigned": "#D3D3D3", **ADDED_COLORS,
          # lineages (--column xenium_lineage), the clustering step's LINEAGE_COLORS
          "T / NK lymphoid": "#D62728", "B / plasma": "#3DA9C9", "Myeloid": "#3C5488",
          "Vascular": "#B576A8", "Other": "#9467BD"}
LINEAGE_STROMAL = "#D9C68A"            # "Stromal" is a cell type and a lineage; the lineage map uses this


def draw(ax, xy, types, title, background=None, lineage=False):
    if background is not None:
        ax.scatter(background[:, 0], background[:, 1], c="#E4E3DF", s=0.05, alpha=0.4, lw=0, rasterized=True)
    counts = pd.Series(types).value_counts()
    order = (["Unassigned"] if "Unassigned" in counts else []) + [t for t in counts.index if t != "Unassigned"]
    for t in order:
        m = types == t
        small = t == "Unassigned"
        color = LINEAGE_STROMAL if lineage and t == "Stromal" else COLORS.get(t, "#999999")
        ax.scatter(xy[m, 0], xy[m, 1], c=color, s=0.08 if small else 0.25,
                   alpha=0.25 if small else 0.8, lw=0, rasterized=True)
    ax.invert_yaxis()
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for side in ax.spines.values():
        side.set_visible(False)
    ax.set_title(title, fontsize=13, loc="left")
    handles = [mpatches.Patch(color=LINEAGE_STROMAL if lineage and t == "Stromal" else COLORS.get(t, "#999999"),
                              label=f"{t.replace('_', ' ')} ({counts[t]:,})") for t in counts.index]
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(1.0, 1.0), fontsize=8, frameon=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--slide", required=True, help="slide folder with xenium/cells.parquet")
    ap.add_argument("--labels", action="append", required=True, help="label table (repeatable)")
    ap.add_argument("--name", action="append", required=True, help="a name per --labels")
    ap.add_argument("--column", default="xenium_cell_type", help="xenium_cell_type, or xenium_lineage for lineages")
    ap.add_argument("--out", required=True)
    ap.add_argument("--dpi", type=int, default=200)
    args = ap.parse_args()
    slide = os.path.basename(os.path.normpath(args.slide))
    cells = pd.read_parquet(os.path.join(args.slide, "xenium", "cells.parquet"), columns=["cell_id", "x_centroid", "y_centroid"])
    cells["cell_id"] = cells["cell_id"].astype(str)
    sets = []
    for path in args.labels:
        lab = pd.read_parquet(path, columns=["cell_id", args.column])
        lab["cell_id"] = lab["cell_id"].astype(str)
        sets.append(cells.merge(lab, on="cell_id", how="inner"))
    xy = sets[0][["x_centroid", "y_centroid"]].to_numpy(float)
    panels = [(s[args.column].astype(str).to_numpy(), f"{slide}, {n} ({len(s):,} cells)") for s, n in zip(sets, args.name)]
    changed = None
    if len(sets) >= 2:
        assert (sets[0]["cell_id"].to_numpy() == sets[1]["cell_id"].to_numpy()).all()
        changed = panels[0][0] != panels[1][0]
    n = len(panels) + (changed is not None)
    lineage = args.column == "xenium_lineage"
    fig, axes = plt.subplots(1, n, figsize=(9.5 * n, 11))
    for ax, (types, title) in zip(axes, panels):
        draw(ax, xy, types, title, lineage=lineage)
    if changed is not None:
        draw(axes[-1], xy[changed], panels[1][0][changed],
             f"Cells whose label changed ({int(changed.sum()):,}), by {args.name[1]}", background=xy, lineage=lineage)
    fig.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    fig.savefig(args.out, dpi=args.dpi)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
