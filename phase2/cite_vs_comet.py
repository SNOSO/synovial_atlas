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

Cells at exactly 0 are drawn as a bar at 0 on the same density scale (share at 0 / bin width), cut
off at the height of the tallest curve when taller, which the panel then says.

Scale free comparison (<out>_auc.png, <out>_auc.csv): for each protein and platform, the AUC of
the expressing lineage against the other four lineages (the probability that a cell from the
expressing lineage reads higher; 0.5 is no separation). Ranks ignore units, log transforms and
a background shared by all cells, and comparing lineage against lineage removes the dependence on
how many cells each lineage has. It does not remove differences in the mix of cell types inside a
lineage, so CD3, CD4, CD8a, CD20 and CD56 are scored on their own cell type against all other cells.
CD3 is scored on T cells, with NK cells (which lack CD3) among the others; plasma cells (CD20 negative) are 30% of AMP's B cells but 89% of 100153F1S's B / plasma, and CD8 T
and NK cells (CD4 negative) are 25% and 8% of AMP's T / NK against 14% and 2% on that slide. For
CD4 and CD8a, T cells without a CD4 or CD8 label are left out of both groups (the slide's T_cell
and TRM, over a third of its T / NK; AMP's proliferating, low quality, CD38+ and innate-like T
clusters). COMET cells labeled Proliferating or Unassigned are left out throughout.
CITE-seq's groups are partly circular: AMP defined its lineages and T and B cell states with RNA
and surface protein together, including these proteins, while the slide's labels come from Xenium
RNA alone. That favors CITE-seq in this comparison.

COMET AUCs carry 90% spatial block bootstrap intervals: --block-um blocks of the slide are
resampled with replacement and each cell is weighted by its block's multiplicity (exact, ties
counted half), so the correlation between neighboring cells widens the interval as it should.

Unclipped COMET (--comet-unclipped, for the fitted autofluorescence table, whose line runs through
the middle of the negative cells): COMET is read as <column>_raw minus <column>_af, the value before
comet_table.py floors it at 0. The AUC ranks those values, and the densities show asinh(value /
cofactor), the cofactor being the marker's robust SD (MAD x 1.4826) in its anchor cells on that slide
(the calibration's confident negatives by the AMP transfer, so --labels must carry pred_cell_type,
agree_cell_type and xenium_transcript_counts): linear within the negatives' noise, logarithmic
above it. CITE-seq is unchanged.

--rules v2 scores the AUC on the marks table instead (phase2/scoring_table.py: every cell type +, -
or x per protein, the same table on both platforms; AMP cells take the slide type their cluster
stands for, synatlas.scoring.amp_slide_type), with an extra row for V2_VARIANTS (CD68 with stromal and
plasma cells among the negatives). v1 stays the reported version. Under v2 the CITE-seq AUCs are
circular, since the marks come from AMP's own protein, and the figure hatches their bars.

--lineage-layer gives cells a lineage beside their labels (a table of cell_id and lineage, e.g.
labels/final/<slide>/proliferating_lineage_v1.parquet: each Proliferating cell's round lineage), so
they count in the lineage rules; their cell type is unchanged, and Proliferating cells stay out of the
cell type rules (synatlas.scoring.slide_groups).

Every AUC row carries the COMET cells' label shares: comet_cells (COMET cells with a label),
comet_unassigned_share (Unassigned) and comet_unscored_share (in no scored lineage: Unassigned,
Proliferating, Other), and the AUC figure states the Unassigned share, since those cells are left out
of every AUC.

Writes <out>.png, <out>_summary.csv (per protein and population: mu, sd, cells and share at 0 on
each platform, mu_comet - mu_cite, sd_comet / sd_cite; unclipped also the asinh cofactor),
<out>_auc.png and <out>_auc.csv.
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
from synatlas.scoring import (AMP_LINEAGE, ANCHOR_COLUMNS, PROTEINS, SLIDE_LINEAGE, V2_VARIANTS, amp_groups,  # noqa: E402
                              amp_slide_type, anchor_negatives, asinh_cofactor, block_bootstrap_auc, describe,
                              load_marks, marks_groups, mask_auc, slide_groups, spatial_blocks)

INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
CITE_COLOR, COMET_COLOR = "#2a78d6", "#9b59b6"


def stats(v):
    return {"mu": float(np.mean(v)), "sd": float(np.std(v)), "n": int(len(v)), "at_0": float(np.mean(v == 0))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--amp", required=True)
    ap.add_argument("--comet", required=True)
    ap.add_argument("--labels", required=True, help="table with cell_id and the slide's own labels")
    ap.add_argument("--label-column", default="xenium_lineage")
    ap.add_argument("--type-column", default="xenium_cell_type", help="the slide's own cell types (for the cell type rules)")
    ap.add_argument("--slide", default=None, help="slide name for the title and legend (default: from --comet)")
    ap.add_argument("--title", default=None)
    ap.add_argument("--block-um", type=float, default=1000.0, help="spatial blocks for the COMET AUC intervals")
    ap.add_argument("--n-boot", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True, help="output path without extension")
    ap.add_argument("--dpi", type=int, default=600, help="figure resolution")
    ap.add_argument("--rules", choices=["v1", "v2"], default="v1",
                    help="scoring rules for the AUC: v1 (synatlas.scoring's, reported) or v2 (the marks table, a sensitivity analysis)")
    ap.add_argument("--rules-table", default=None, help="v2: the marks table (default phase2/scoring_rules_v2.csv)")
    ap.add_argument("--comet-unclipped", action="store_true",
                    help="COMET as <column>_raw minus <column>_af, not floored at 0: the AUC on those values, the "
                         "densities on asinh(value / the marker's anchor cell robust SD)")
    ap.add_argument("--lineage-layer", default=None,
                    help="table of cell_id and lineage giving cells a lineage beside their labels (e.g. each "
                         "Proliferating cell's round lineage); the listed cells' lineage replaces the label's")
    args = ap.parse_args()

    slide = args.slide or os.path.basename(args.comet).split("_comet_registered")[0]
    title = args.title or f"Measured protein: AMP CITE-seq against COMET on {slide}"
    import anndata as ad
    amp = ad.read_h5ad(args.amp, backed="r")
    cite = pd.DataFrame({p: np.asarray(amp.obsm["protein_clr"][a], float) for p, (a, _, _) in PROTEINS.items()})
    cite_lin = amp.obs["cell_type"].astype(str).map(AMP_LINEAGE).to_numpy()
    cols = [c for _, c, _ in PROTEINS.values()]
    extra = [f"{c}{x}" for c in cols for x in ("_raw", "_af")] if args.comet_unclipped else []
    comet = pd.read_parquet(args.comet, columns=["cell_id", "x", "y"] + cols + extra)
    lab = pd.read_parquet(args.labels, columns=["cell_id", args.label_column, args.type_column]
                          + (ANCHOR_COLUMNS if args.comet_unclipped else []))
    comet = comet.merge(lab, on="cell_id", how="inner")
    if args.lineage_layer:
        layer = pd.read_parquet(args.lineage_layer, columns=["cell_id", "lineage"]).dropna()
        given = comet["cell_id"].map(layer.set_index("cell_id")["lineage"])
        print(f"lineage layer: {int(given.notna().sum()):,} COMET cells take its lineage: "
              + "; ".join(f"{k} {v:,}" for k, v in given.value_counts().items()))
        comet[args.label_column] = given.fillna(comet[args.label_column].astype(str))
    comet_lin = comet[args.label_column].astype(str).map(SLIDE_LINEAGE).to_numpy()
    shares = {"comet_cells": len(comet),
              "comet_unassigned_share": float((comet[args.type_column].astype(str) == "Unassigned").mean()),
              "comet_unscored_share": float(pd.isna(comet_lin).mean())}
    cofactor = {}
    if args.comet_unclipped:
        for prot, (_, col, _) in PROTEINS.items():
            anchors, _ = anchor_negatives(comet, col[len("comet_"):])
            cofactor[prot] = asinh_cofactor(comet[f"{col}_raw"] - comet[f"{col}_af"], anchors)
        print("asinh cofactors (anchor cell MAD x 1.4826): " + ", ".join(f"{p} {c:.1f}" for p, c in cofactor.items()))

    def comet_values(prot, col):
        """COMET for one protein: the values the AUC ranks, and the values the densities show."""
        if args.comet_unclipped:
            u = (comet[f"{col}_raw"] - comet[f"{col}_af"]).to_numpy(float)
            return u, np.arcsinh(u / cofactor[prot])
        v = np.log1p(np.clip(comet[col].to_numpy(float), 0, None))
        return v, v

    rows = []
    fig, axes = plt.subplots(5, 4, figsize=(17, 16))
    for k, (prot, (_, col, lineages)) in enumerate(PROTEINS.items()):
        c_all = cite[prot].to_numpy()
        s_all = comet_values(prot, col)[1]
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
            if args.comet_unclipped:
                rows[-1]["comet_asinh_cofactor"] = cofactor[prot]
            hi = max(np.quantile(cv, 0.999), np.quantile(sv, 0.999))
            lo = min(0.0, float(np.quantile(sv, 0.001))) if args.comet_unclipped else 0.0
            bins = np.linspace(lo, hi, 90)
            top = 0.0
            for v, st, color, name in ((cv, sc, CITE_COLOR, "CITE-seq"), (sv, ss, COMET_COLOR, "COMET")):
                counts, edges = np.histogram(v, bins=bins)
                centers = (edges[:-1] + edges[1:]) / 2
                if st["at_0"] > 0.05:          # a floor at 0: keep the zeros (the bar) off the curve
                    counts[np.searchsorted(edges, 0.0, side="right") - 1] -= int(np.sum(v == 0))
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
            w = bins[1] - bins[0]                 # cells at 0: a bar on the density scale, cut at the curves' top
            for st, color, side in ((sc, CITE_COLOR, -0.5), (ss, COMET_COLOR, 0.5)):
                st["bar_cut"] = st["at_0"] / w > top
                if st["at_0"] > 0.05:
                    ax.bar(side * w, min(st["at_0"] / w, top), width=w, color=color, alpha=0.35, lw=0)

            def zero(st):
                if st["at_0"] <= 0.05:
                    return ""
                return f", {st['at_0']:.0%} at 0 (bar{', cut off' if st['bar_cut'] else ''})"
            ax.text(0.01, 0.985, f"CITE-seq μ {sc['mu']:.2f}, sd {sc['sd']:.2f}{zero(sc)}", transform=ax.transAxes,
                    ha="left", va="top", fontsize=7, color=CITE_COLOR)
            asinh = f", asinh cofactor {cofactor[prot]:.0f}" if args.comet_unclipped else ""
            ax.text(0.01, 0.915, f"COMET μ {ss['mu']:.2f}, sd {ss['sd']:.2f}{zero(ss)}{asinh}", transform=ax.transAxes,
                    ha="left", va="top", fontsize=7, color=COMET_COLOR)
            ax.text(0.01, 0.845, f"Δμ {ss['mu'] - sc['mu']:+.2f}, sd ratio {ss['sd'] / sc['sd']:.2f}",
                    transform=ax.transAxes, ha="left", va="top", fontsize=7, color=INK)
            ax.set_xlim(min(lo, sc["mu"] - sc["sd"], ss["mu"] - ss["sd"]) - 0.15, hi * 1.02)
            ax.set_title(f"{prot}, {pop}", fontsize=9.5, color=INK, loc="left")
            ax.set_xlabel("protein level: CITE-seq natural log, COMET asinh" if args.comet_unclipped
                          else "protein level, natural log scale", fontsize=7.5, color=INK2)
            ax.set_ylabel("density", fontsize=7.5, color=INK2)
            ax.tick_params(labelsize=7, colors=INK2)
            ax.grid(color=GRID, lw=0.6)
            ax.set_axisbelow(True)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            for side in ("left", "bottom"):
                ax.spines[side].set_color(GRID)
    sup = fig.suptitle(title, x=0.01, ha="left", fontsize=13, color=INK)
    handles = [plt.Line2D([], [], color=CITE_COLOR, lw=2), plt.Line2D([], [], color=COMET_COLOR, lw=2)]
    leg = fig.legend(handles, ["CITE-seq (AMP synovial reference)", f"COMET ({slide})"], loc="upper right",
                     ncol=2, frameon=False, fontsize=10, bbox_to_anchor=(0.99, 0.995))
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    renderer = fig.canvas.get_renderer()
    if leg.get_window_extent(renderer).overlaps(sup.get_window_extent(renderer)):   # long title: legend below it
        leg.set_bbox_to_anchor((0.99, 0.972))
        fig.tight_layout(rect=(0, 0, 1, 0.952))
    fig.savefig(args.out + ".png", dpi=args.dpi)
    pd.DataFrame(rows).to_csv(args.out + "_summary.csv", index=False)

    # scale free: AUC of the expressing lineage against the other lineages, per platform
    arows = []
    amp_obs = amp.obs[["cell_type", "cluster_name"]].astype(str)
    blocks = spatial_blocks(comet[["x", "y"]].to_numpy(float), args.block_um)
    rng_b = np.random.default_rng(args.seed)
    nb = int(blocks.max() + 1)
    W = np.stack([np.bincount(rng_b.integers(0, nb, nb), minlength=nb) for _ in range(args.n_boot)])
    comet_type = comet[args.type_column].astype(str).to_numpy()
    rule_rows = [(prot, prot, None) for prot in PROTEINS]
    if args.rules == "v2":
        marks = load_marks(args.rules_table)
        amp_type = amp_slide_type(amp_obs)
        rule_rows += [(name, prot, change) for name, (prot, change) in V2_VARIANTS.items()]
    for name, prot, change in rule_rows:
        col = PROTEINS[prot][1]
        cv, sv = cite[prot].to_numpy(), comet_values(prot, col)[0]
        if args.rules == "v2":
            pc, ok_c = marks_groups(prot, amp_type, marks, change)
            ps, ok_s = marks_groups(prot, comet_type, marks, change)
            scored = "v2: + types against - types"
        else:
            pc, ok_c = amp_groups(prot, amp_obs, cite_lin)
            ps, ok_s = slide_groups(prot, comet_lin, comet_type)
            scored = describe(prot)
        s_pos, s_neg = ps & ok_s, ~ps & ok_s
        (a_c, n_cp, n_cn), (a_s, n_sp, n_sn) = mask_auc(cv, pc & ok_c, ~pc & ok_c), mask_auc(sv, s_pos, s_neg)
        boot = block_bootstrap_auc(sv, s_pos, s_neg, blocks, W) if np.isfinite(a_s) else np.full(2, np.nan)
        lo, hi = np.nanquantile(boot, [0.05, 0.95])
        arows.append({"protein": name, "expressing": scored, "auc_cite": a_c, "auc_comet": a_s,
                      "auc_comet_lo90": lo, "auc_comet_hi90": hi, "comet_blocks": nb,
                      "n_cite_expressing": n_cp, "n_cite_other": n_cn, "n_comet_expressing": n_sp, "n_comet_other": n_sn,
                      **shares})
    auc = pd.DataFrame(arows)
    auc.to_csv(args.out + "_auc.csv", index=False)
    fig, ax = plt.subplots(figsize=(9.5, 6.3))
    y = np.arange(len(auc))[::-1]
    circular = args.rules == "v2"                 # v2's marks come from AMP's own protein
    cite_name = ("CITE-seq (AMP; circular here: the v2 marks come from AMP)" if circular
                 else "CITE-seq (AMP synovial reference)")
    comet_name = f"COMET ({slide}; Unassigned {shares['comet_unassigned_share']:.1%} of cells, left out)"
    for dy, colname, color, name in ((0.19, "auc_cite", CITE_COLOR, cite_name), (-0.19, "auc_comet", COMET_COLOR, comet_name)):
        hatch = colname == "auc_cite" and circular
        ax.barh(y + dy, auc[colname] - 0.5, left=0.5, height=0.36, color="white" if hatch else color,
                edgecolor=color if hatch else None, hatch="////" if hatch else None, lw=0.8 if hatch else 0, label=name)
        if colname == "auc_comet":                          # 90% spatial block bootstrap interval
            ax.errorbar(auc[colname], y + dy, xerr=[auc[colname] - auc["auc_comet_lo90"],
                                                    auc["auc_comet_hi90"] - auc[colname]],
                        fmt="none", ecolor=INK, elinewidth=0.9, capsize=2)
        for yy, v, top in zip(y + dy, auc[colname], auc["auc_comet_hi90"] if colname == "auc_comet" else auc[colname]):
            if np.isfinite(v):
                ax.text(max(top, 0.5) + 0.006, yy, f"{v:.2f}", va="center", fontsize=8, color=INK2)
    ax.set_yticks(y, [f"{p}  ({e})" for p, e in zip(auc["protein"], auc["expressing"])], fontsize=8.5, color=INK)
    lo = min(0.45, float(np.nanmin(auc[["auc_cite", "auc_comet"]].to_numpy())) - 0.03)
    ax.set_xlim(lo, 1.03)
    ax.axvline(0.5, color=INK, lw=0.8)
    ax.set_xlabel("AUC, expressing cells against the rest (0.5 = no separation)", fontsize=8.5, color=INK2)
    ax.set_ylabel("protein (expressing cells vs the rest)", fontsize=8.5, color=INK2)
    ax.tick_params(axis="x", labelsize=8, colors=INK2)
    ax.grid(axis="x", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(fontsize=8.5, frameon=False, loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=2)  # long names grow left
    fig.suptitle(f"How well each platform separates the cells that express each protein, {slide}", fontsize=10.5,
                 color=INK, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(args.out + "_auc.png", dpi=args.dpi)
    print(f"wrote {args.out}.png, {args.out}_summary.csv, {args.out}_auc.png and {args.out}_auc.csv")


if __name__ == "__main__":
    main()
