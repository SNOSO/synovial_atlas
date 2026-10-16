"""How well one protein separates the cells that should express it from the rest, drawn: for CITE-seq
(AMP) and each COMET slide, the protein's distribution in the expressing cells and in the other cells
(synatlas.scoring's rule, e.g. CD3: T cells against all other cells), with the AUC in each panel and,
for COMET, its 90% spatial block bootstrap interval (the same as cite_vs_comet.py's).

    python phase2/marker_separation.py --protein CD3 --amp ~/AMP_RA/amp_ra_synovium_citeseq_2023-03-12.h5ad \
        --slide 100153F1S --slide PSRGEN_051_023PA4 --highlight-amp NK --highlight-slide NK_cell \
        --out results/comet_diagnostics/fig_cd3_t_cells_vs_others.png

With the final labels: --slide labels/final/100153F1S --slide labels/final/PSRGEN_051_023PA4 \
        --out labels/final/figures/fig_cd3_t_cells_vs_others.png

Each --slide is a slide folder with comet/<slide>_comet_registered.parquet and imputed_totalvi.parquet.
--highlight-amp and --highlight-slide draw one group of the other cells apart (AMP cell type, slide
cell types), e.g. NK cells for CD3; the AUC still counts them among the other cells. Values are as
in cite_vs_comet.py: CITE-seq is AMP's QC'd CLR (floored at 0), COMET ln(1 + background subtracted
intensity) after the standard (interpolated) background correction; the CITE-seq panel notes that
AMP defined its cell types with RNA and protein together. Cells at exactly 0 are drawn as a bar at 0 when over 5% of a group, cut off at the
tallest curve when taller, and the curves show the other cells' density as a share of the group;
without such a pile at 0 the axis starts at the 0.5th percentile (every cell still counts in the AUC).
"""
import argparse
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from synatlas.scoring import (AMP_LINEAGE, PROTEINS, SLIDE_LINEAGE, amp_groups,  # noqa: E402
                              block_bootstrap_auc, describe, mask_auc, slide_groups, spatial_blocks)

INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
COLORS = {"expressing": "#2a78d6", "highlight": "#eb6834", "other": "#52514e"}


def panel(ax, groups, xlabel, title, note, caveat=""):
    """Density of each group's values (dict name -> (values, color, style)) on one axis."""
    allv = np.concatenate([v for v, _, _ in groups.values()])
    floor = any(np.mean(v == 0) > 0.05 for v, _, _ in groups.values())    # a pile at 0: start the axis there
    lo, hi = (0.0 if floor else float(np.quantile(allv, 0.005))), float(np.quantile(allv, 0.999))
    bins = np.linspace(lo, hi, 90)
    w = bins[1] - bins[0]
    top, bars = 0.0, []
    for name, (v, color, ls) in groups.items():
        at0 = float(np.mean(v == 0))
        counts, edges = np.histogram(v, bins=bins)
        if at0 > 0.05:                                     # the zeros go in a bar, not the first bin
            counts[0] -= int(np.sum(v == 0))
        h = counts / (len(v) * w)
        ax.plot((edges[:-1] + edges[1:]) / 2, h, color=color, lw=1.8, ls=ls, label=name)
        top = max(top, float(h.max()))
        if at0 > 0.05:
            bars.append((name, at0, color))
    for k, (name, at0, color) in enumerate(bars):          # side by side at 0
        x = (k - (len(bars) - 1) / 2) * w
        ax.bar(x, min(at0 / w, top), width=w, color=color, alpha=0.35, lw=0)
    ax.set_ylim(0, top * 1.75)
    zeros = "; ".join(f"{name} {at0:.0%} at 0{' (bar cut off)' if at0 / w > top else ''}" for name, at0, _ in bars)
    ax.text(0.98, 0.97, note + (f"\n{zeros}" if zeros else "") + (f"\n{caveat}" if caveat else ""),
            transform=ax.transAxes, ha="right", va="top",
            fontsize=8.5, color=INK, linespacing=1.4)
    ax.set_title(title, fontsize=11, color=INK, loc="left")
    ax.set_xlabel(xlabel, fontsize=9, color=INK2)
    ax.set_ylabel("density", fontsize=9, color=INK2)
    ax.tick_params(labelsize=8, colors=INK2)
    ax.grid(color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--protein", required=True, help="a shared protein, as synatlas.scoring names it (e.g. CD3)")
    ap.add_argument("--amp", required=True)
    ap.add_argument("--slide", action="append", required=True, help="slide folder (repeatable)")
    ap.add_argument("--highlight-amp", default=None, help="AMP cell type drawn apart from the other cells")
    ap.add_argument("--highlight-slide", default="", help="comma separated slide cell types drawn apart")
    ap.add_argument("--block-um", type=float, default=1000.0)
    ap.add_argument("--n-boot", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--dpi", type=int, default=600)
    args = ap.parse_args()
    prot = args.protein
    amp_name, col, _ = PROTEINS[prot]
    rule = describe(prot)
    expressing = rule.split(" vs ")[0]

    import anndata as ad
    amp = ad.read_h5ad(args.amp, backed="r")
    obs = amp.obs[["cell_type", "cluster_name"]].astype(str)
    cv = np.asarray(amp.obsm["protein_clr"][amp_name], float)
    pos, ok = amp_groups(prot, obs, obs["cell_type"].map(AMP_LINEAGE).to_numpy())
    hl = (obs["cell_type"] == args.highlight_amp).to_numpy() if args.highlight_amp else np.zeros(len(cv), bool)
    panels = [("CITE-seq (AMP synovial reference)", f"{prot} level, CLR (natural log)", cv, pos & ok, ~pos & ok, hl,
               mask_auc(cv, pos & ok, ~pos & ok)[0], None,
               "AMP's cell types were defined with RNA and protein\ntogether, so this AUC is partly circular")]
    hl_slide = [t for t in args.highlight_slide.split(",") if t]
    for folder in args.slide:
        name = os.path.basename(os.path.normpath(folder))
        comet = pd.read_parquet(os.path.join(folder, "comet", f"{name}_comet_registered.parquet"),
                                columns=["cell_id", "x", "y", col])
        lab = pd.read_parquet(os.path.join(folder, "imputed_totalvi.parquet"),
                              columns=["cell_id", "xenium_lineage", "xenium_cell_type"])
        d = comet.merge(lab, on="cell_id", how="inner")
        sv = np.log1p(np.clip(d[col].to_numpy(float), 0, None))
        ps, oks = slide_groups(prot, d["xenium_lineage"].astype(str).map(SLIDE_LINEAGE).to_numpy(),
                               d["xenium_cell_type"].astype(str).to_numpy())
        p_, n_ = ps & oks, ~ps & oks
        blocks = spatial_blocks(d[["x", "y"]].to_numpy(float), args.block_um)
        nb = int(blocks.max() + 1)
        rng = np.random.default_rng(args.seed)                   # the draws cite_vs_comet.py uses
        W = np.stack([np.bincount(rng.integers(0, nb, nb), minlength=nb) for _ in range(args.n_boot)])
        lo, hi = np.nanquantile(block_bootstrap_auc(sv, p_, n_, blocks, W), [0.05, 0.95])
        hs = d["xenium_cell_type"].astype(str).isin(hl_slide).to_numpy()
        panels.append((f"COMET, {name}", f"{prot} level, ln(1 + intensity)\nafter the standard (interpolated) background correction",
                       sv, p_, n_, hs, mask_auc(sv, p_, n_)[0], (lo, hi), ""))

    fig, axes = plt.subplots(1, len(panels), figsize=(5.2 * len(panels), 4.6), squeeze=False)
    for ax, (title, xlabel, v, p_, n_, h, auc, ci, caveat) in zip(axes[0], panels):
        groups = {expressing: (v[p_], COLORS["expressing"], "-")}
        if h[n_].sum() >= 20:
            groups[f"{args.highlight_amp} cells" if args.highlight_amp else "highlighted"] = (v[n_ & h], COLORS["highlight"], "--")
        groups["all other cells" if not h[n_].any() else "other cells"] = (v[n_ & ~h], COLORS["other"], "-")
        note = f"AUC {auc:.2f}" + (f" (90% {ci[0]:.2f} to {ci[1]:.2f})" if ci else "") + \
            f"\n{int(p_.sum()):,} {expressing}, {int(n_.sum()):,} others"
        panel(ax, groups, xlabel, title, note, caveat)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", ncol=len(labels), frameon=False, fontsize=10,
               bbox_to_anchor=(0.995, 0.995))
    suffix = f" ({args.highlight_amp} cells drawn apart, counted among the others)" if args.highlight_amp else ""
    fig.suptitle(f"{prot}: {rule}{suffix}", x=0.01, ha="left", fontsize=12, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    fig.savefig(args.out, dpi=args.dpi)
    for title, _, _, p_, n_, _, auc, ci, _ in panels:
        print(f"{title}: AUC {auc:.3f}" + (f" (90% {ci[0]:.3f} to {ci[1]:.3f})" if ci else "") +
              f"; {int(p_.sum()):,} expressing, {int(n_.sum()):,} others")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
