"""Measured protein on the two platforms: AMP CITE-seq against COMET, for the 10 shared proteins.
No imputed values: each curve is a platform's own measurement.

    python phase2/cite_vs_comet.py --amp ~/AMP_RA/amp_ra_synovium_citeseq_2023-03-12.h5ad \
        --comet <slide>/comet/<name>_comet_registered.parquet --labels <slide>/imputed_totalvi.parquet \
        --out <slide>/comet/cite_vs_comet

For each protein, two panels: all cells, and the lineage that expresses it (the platforms' cell
mixes differ, e.g. 30% T cells in the AMP reference against 11% T / NK on 100153F1S, so all cell
means differ partly by composition). Each panel shows the density of CITE-seq (AMP's CLR, floored
at 0 by AMP) and of COMET (natural log of 1 + each cell's mean intensity after autofluorescence
subtraction), each with its mean (mu) and standard deviation. Both are natural log scales, so the
standard deviations compare directly while the means also differ by each antibody's arbitrary
gain. (AMP's released CLR does not state its base; a per cell CLR recomputed from AMP's counts with
the natural log matches it with slope 1.09, against 0.76 with log2 and 2.5 with log10.)
Cells at exactly 0 on either platform (AMP's floor, or COMET below its autofluorescence) count
toward mu and sd; when they are over 5% of a curve they are left off the drawn curve, which then
shows the density of the nonzero cells as a share of all cells, and the panel states the share. CITE-seq lineages come from AMP's cell types, COMET lineages from the slide's own annotation
(--label-column), mapped onto: T / NK, B / plasma, Myeloid, Stromal, Vascular.

Writes <out>.png and <out>_summary.csv (per protein and population: mu, sd, cells and share at 0
on each platform, mu_comet - mu_cite, and sd_comet / sd_cite).
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
CITE_COLOR, COMET_COLOR = "#2a78d6", "#9b59b6"
# protein: (AMP CITE-seq antibody, COMET table column, lineages that express it)
PROTEINS = {
    "CD3": ("CD3", "comet_CD3", ["T / NK"]),
    "CD4": ("CD4", "comet_CD4", ["T / NK"]),
    "CD8a": ("CD8a", "comet_CD8a", ["T / NK"]),
    "CD14": ("CD14", "comet_CD14", ["Myeloid"]),
    "CD20": ("CD20", "comet_CD20", ["B / plasma"]),
    "CD45": ("CD45(2D1)", "comet_CD45(2D1)", ["T / NK", "B / plasma", "Myeloid"]),
    "CD56": ("CD56/NCAM", "comet_CD56", ["T / NK"]),
    "CD68": ("CD68", "comet_CD68", ["Myeloid"]),
    "HLA-DR": ("HLA-DR", "comet_HLA-DR", ["Myeloid"]),
    "CD31": ("CD31", "comet_CD31", ["Vascular"]),
}
AMP_LINEAGE = {"T cell": "T / NK", "NK": "T / NK", "B cell": "B / plasma", "Myeloid": "Myeloid",
               "Fibroblast": "Stromal", "Endothelial": "Vascular"}
SLIDE_LINEAGE = {"T / NK lymphoid": "T / NK", "B / plasma": "B / plasma", "Myeloid": "Myeloid",
                 "Stromal": "Stromal", "Vascular": "Vascular"}


def stats(v):
    return {"mu": float(np.mean(v)), "sd": float(np.std(v)), "n": int(len(v)), "at_0": float(np.mean(v == 0))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--amp", required=True)
    ap.add_argument("--comet", required=True)
    ap.add_argument("--labels", required=True, help="table with cell_id and the slide's own labels")
    ap.add_argument("--label-column", default="xenium_lineage")
    ap.add_argument("--slide", default=None, help="slide name for the title and legend (default: from --comet)")
    ap.add_argument("--title", default=None)
    ap.add_argument("--out", required=True, help="output path without extension")
    ap.add_argument("--dpi", type=int, default=600, help="figure resolution")
    args = ap.parse_args()

    slide = args.slide or os.path.basename(args.comet).split("_comet_registered")[0]
    title = args.title or f"Measured protein: AMP CITE-seq against COMET on {slide}"
    import anndata as ad
    amp = ad.read_h5ad(args.amp, backed="r")
    cite = pd.DataFrame({p: np.asarray(amp.obsm["protein_clr"][a], float) for p, (a, _, _) in PROTEINS.items()})
    cite_lin = amp.obs["cell_type"].astype(str).map(AMP_LINEAGE).to_numpy()
    comet = pd.read_parquet(args.comet, columns=["cell_id"] + [c for _, c, _ in PROTEINS.values()])
    lab = pd.read_parquet(args.labels, columns=["cell_id", args.label_column])
    comet = comet.merge(lab, on="cell_id", how="inner")
    comet_lin = comet[args.label_column].astype(str).map(SLIDE_LINEAGE).to_numpy()

    rows = []
    fig, axes = plt.subplots(5, 4, figsize=(17, 16))
    for k, (prot, (_, col, lineages)) in enumerate(PROTEINS.items()):
        c_all = cite[prot].to_numpy()
        s_all = np.log1p(np.clip(comet[col].to_numpy(float), 0, None))
        pops = (("all cells", c_all, s_all),
                (" + ".join(lineages) + " only", c_all[np.isin(cite_lin, lineages)],
                 s_all[np.isin(comet_lin, lineages)]))
        for j, (pop, cv, sv) in enumerate(pops):
            ax = axes[k // 2, 2 * (k % 2) + j]
            sc, ss = stats(cv), stats(sv)
            rows.append({"protein": prot, "population": pop, "mu_cite": sc["mu"], "sd_cite": sc["sd"],
                         "n_cite": sc["n"], "cite_at_0": sc["at_0"], "mu_comet": ss["mu"], "sd_comet": ss["sd"],
                         "n_comet": ss["n"], "comet_at_0": ss["at_0"], "mu_comet_minus_cite": ss["mu"] - sc["mu"],
                         "sd_comet_over_cite": ss["sd"] / sc["sd"] if sc["sd"] else np.nan})
            hi = max(np.quantile(cv, 0.999), np.quantile(sv, 0.999))
            bins = np.linspace(0, hi, 90)
            top = 0.0
            for v, st, color, name in ((cv, sc, CITE_COLOR, "CITE-seq"), (sv, ss, COMET_COLOR, "COMET")):
                counts, edges = np.histogram(v, bins=bins)
                centers = (edges[:-1] + edges[1:]) / 2
                if st["at_0"] > 0.05:          # a floor at 0: keep the zeros, not the first bin, off the curve
                    counts[0] = np.sum((v > 0) & (v < edges[1]))
                h_plot = counts / (len(v) * (edges[1] - edges[0]))     # density relative to all cells
                ax.plot(centers, h_plot, color=color, lw=1.6, label=name)
                top = max(top, float(np.nanmax(h_plot)))
            for st, color in ((sc, CITE_COLOR), (ss, COMET_COLOR)):
                ax.axvline(st["mu"], color=color, lw=1, ls="--")
            # headroom above the curves: the mu +/- sd arrows, then the numbers
            for st, color, frac in ((sc, CITE_COLOR, 1.07), (ss, COMET_COLOR, 1.15)):
                ax.annotate("", xy=(st["mu"] + st["sd"], top * frac), xytext=(st["mu"] - st["sd"], top * frac),
                            arrowprops=dict(arrowstyle="<->", color=color, lw=1))
            ax.set_ylim(0, top * 1.62)
            def zero(st):
                return f", {st['at_0']:.0%} at 0 (not drawn)" if st["at_0"] > 0.05 else ""
            ax.text(0.01, 0.985, f"CITE-seq μ {sc['mu']:.2f}, sd {sc['sd']:.2f}{zero(sc)}", transform=ax.transAxes,
                    ha="left", va="top", fontsize=7, color=CITE_COLOR)
            ax.text(0.01, 0.915, f"COMET μ {ss['mu']:.2f}, sd {ss['sd']:.2f}{zero(ss)}", transform=ax.transAxes,
                    ha="left", va="top", fontsize=7, color=COMET_COLOR)
            ax.text(0.01, 0.845, f"Δμ {ss['mu'] - sc['mu']:+.2f}, sd ratio {ss['sd'] / sc['sd']:.2f}",
                    transform=ax.transAxes, ha="left", va="top", fontsize=7, color=INK)
            ax.set_xlim(min(0.0, sc["mu"] - sc["sd"], ss["mu"] - ss["sd"]) - 0.15, hi * 1.02)
            ax.set_title(f"{prot}, {pop}", fontsize=9.5, color=INK, loc="left")
            ax.set_xlabel("protein level, natural log scale", fontsize=7.5, color=INK2)
            ax.set_ylabel("density", fontsize=7.5, color=INK2)
            ax.tick_params(labelsize=7, colors=INK2)
            ax.grid(color=GRID, lw=0.6)
            ax.set_axisbelow(True)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            for side in ("left", "bottom"):
                ax.spines[side].set_color(GRID)
    fig.suptitle(title, x=0.01, ha="left", fontsize=13, color=INK)
    handles = [plt.Line2D([], [], color=CITE_COLOR, lw=2), plt.Line2D([], [], color=COMET_COLOR, lw=2)]
    fig.legend(handles, ["CITE-seq (AMP synovial reference)", f"COMET ({slide})"], loc="upper right",
               ncol=2, frameon=False, fontsize=10, bbox_to_anchor=(0.99, 0.995))
    fig.text(0.01, 0.004, f"CITE-seq: AMP synovial reference, {len(cite):,} cells, AMP's released CLR (per cell, floored "
             "at 0 by AMP; natural log, inferred from AMP's counts).\nCOMET: "
             f"{len(comet):,} cells, ln(1 + mean intensity per cell) after autofluorescence subtraction. "
             "Cells at 0 count toward μ and sd but are not drawn. Dashed lines: μ; arrows: μ ± sd.",
             fontsize=8, color=INK2, va="bottom")
    fig.tight_layout(rect=(0, 0.025, 1, 0.97))
    fig.savefig(args.out + ".png", dpi=args.dpi)
    pd.DataFrame(rows).to_csv(args.out + "_summary.csv", index=False)
    print(f"wrote {args.out}.png and {args.out}_summary.csv")


if __name__ == "__main__":
    main()
