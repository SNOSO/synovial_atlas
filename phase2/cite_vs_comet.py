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
lineage, so CD4, CD8a, CD20 and CD56 are scored on their own cell type against all other cells:
plasma cells (CD20 negative) are 30% of AMP's B cells but 89% of 100153F1S's B / plasma, and CD8 T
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

Writes <out>.png, <out>_summary.csv (per protein and population: mu, sd, cells and share at 0 on
each platform, mu_comet - mu_cite, sd_comet / sd_cite), <out>_auc.png and <out>_auc.csv.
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
LINEAGES = ["T / NK", "B / plasma", "Myeloid", "Stromal", "Vascular"]
# AUC on the cell type itself: (label, AMP cells of that type, the slide's own types, AMP cells and
# slide types left out of both groups because their CD4 or CD8 status is unknown)
T_SUBSET = ["CD4+", "CD8+", "Vdelta"]                      # AMP T clusters with a known subset


def amp_t_unknown(o):
    known = np.zeros(len(o), bool)
    for tag in T_SUBSET:                                   # literal match: "CD4+" must not hit "CD45"
        known |= o["cluster_name"].str.contains(tag, regex=False).to_numpy()
    return (o["cell_type"] == "T cell").to_numpy() & ~known


FINE = {
    "CD4": ("CD4 T cells, Tregs included", lambda o: (o["cell_type"] == "T cell") & o["cluster_name"].str.contains("CD4+", regex=False),
            ["CD4_T_cell", "Treg", "Th1", "Th17"], amp_t_unknown, ["T_cell", "TRM"]),
    "CD8a": ("CD8 T cells", lambda o: (o["cell_type"] == "T cell") & o["cluster_name"].str.contains("CD8+", regex=False),
             ["CD8_T_cell"], amp_t_unknown, ["T_cell", "TRM"]),
    "CD20": ("B cells, not plasma", lambda o: (o["cell_type"] == "B cell")
             & ~o["cluster_name"].str.contains("plasma", case=False), ["B_cell"], None, []),
    "CD56": ("NK cells", lambda o: o["cell_type"] == "NK", ["NK_cell"], None, []),
}


def mask_auc(v, pos, neg):
    """AUC of cells in pos against cells in neg (ties count half)."""
    from scipy.stats import mannwhitneyu
    if pos.sum() < 20 or neg.sum() < 20:
        return np.nan, int(pos.sum()), int(neg.sum())
    return float(mannwhitneyu(v[pos], v[neg]).statistic / (pos.sum() * neg.sum())), int(pos.sum()), int(neg.sum())


def block_bootstrap_auc(v, pos, neg, blocks, W, chunk=100):
    """AUC of pos against neg under each block resampling draw. W: (draws, blocks) multiplicities;
    each cell counts as many times as its block was drawn. Exact, with ties counted half."""
    vp, vn, bp, bn = v[pos], v[neg], blocks[pos], blocks[neg]
    nb = W.shape[1]
    M = np.zeros((len(vp), nb), np.float32)             # negatives below each positive, per block
    for b in np.unique(bn):
        sv = np.sort(vn[bn == b])
        M[:, b] = (np.searchsorted(sv, vp, "left") + np.searchsorted(sv, vp, "right")) / 2.0
    n_pos_b = np.bincount(bp, minlength=nb).astype(float)
    n_neg_b = np.bincount(bn, minlength=nb).astype(float)
    out = []
    for k in range(0, len(W), chunk):
        w = W[k:k + chunk].astype(np.float32)
        C = M @ w.T                                     # (positives, draws)
        num = (w[:, bp].T * C).sum(0)
        out.append(num / ((w @ n_pos_b) * (w @ n_neg_b)))
    return np.concatenate(out)


def lineage_auc(v, lin, expressing):
    """AUC of the expressing lineages against the other lineages (ties count half)."""
    from scipy.stats import mannwhitneyu
    ok = np.isin(lin, LINEAGES)
    pos, neg = ok & np.isin(lin, expressing), ok & ~np.isin(lin, expressing)
    if pos.sum() < 20 or neg.sum() < 20:
        return np.nan, int(pos.sum()), int(neg.sum())
    return float(mannwhitneyu(v[pos], v[neg]).statistic / (pos.sum() * neg.sum())), int(pos.sum()), int(neg.sum())


def stats(v):
    return {"mu": float(np.mean(v)), "sd": float(np.std(v)), "n": int(len(v)), "at_0": float(np.mean(v == 0))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--amp", required=True)
    ap.add_argument("--comet", required=True)
    ap.add_argument("--labels", required=True, help="table with cell_id and the slide's own labels")
    ap.add_argument("--label-column", default="xenium_lineage")
    ap.add_argument("--type-column", default="xenium_cell_type", help="the slide's own cell types (for FINE)")
    ap.add_argument("--slide", default=None, help="slide name for the title and legend (default: from --comet)")
    ap.add_argument("--title", default=None)
    ap.add_argument("--block-um", type=float, default=1000.0, help="spatial blocks for the COMET AUC intervals")
    ap.add_argument("--n-boot", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True, help="output path without extension")
    ap.add_argument("--dpi", type=int, default=600, help="figure resolution")
    args = ap.parse_args()

    slide = args.slide or os.path.basename(args.comet).split("_comet_registered")[0]
    title = args.title or f"Measured protein: AMP CITE-seq against COMET on {slide}"
    import anndata as ad
    amp = ad.read_h5ad(args.amp, backed="r")
    cite = pd.DataFrame({p: np.asarray(amp.obsm["protein_clr"][a], float) for p, (a, _, _) in PROTEINS.items()})
    cite_lin = amp.obs["cell_type"].astype(str).map(AMP_LINEAGE).to_numpy()
    comet = pd.read_parquet(args.comet, columns=["cell_id", "x", "y"] + [c for _, c, _ in PROTEINS.values()])
    lab = pd.read_parquet(args.labels, columns=["cell_id", args.label_column, args.type_column])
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
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(args.out + ".png", dpi=args.dpi)
    pd.DataFrame(rows).to_csv(args.out + "_summary.csv", index=False)

    # scale free: AUC of the expressing lineage against the other lineages, per platform
    arows = []
    amp_obs = amp.obs[["cell_type", "cluster_name"]].astype(str)
    bxy = np.floor(comet[["x", "y"]].to_numpy(float) / args.block_um).astype(np.int64)
    _, blocks = np.unique(bxy[:, 0] * 1_000_003 + bxy[:, 1], return_inverse=True)
    rng_b = np.random.default_rng(args.seed)
    nb = int(blocks.max() + 1)
    W = np.stack([np.bincount(rng_b.integers(0, nb, nb), minlength=nb) for _ in range(args.n_boot)])
    comet_type = comet[args.type_column].astype(str).to_numpy()
    for prot, (_, col, lineages) in PROTEINS.items():
        cv, sv = cite[prot].to_numpy(), np.log1p(np.clip(comet[col].to_numpy(float), 0, None))
        if prot in FINE:
            label, amp_mask, slide_types, amp_unknown, slide_unknown = FINE[prot]
            pc = amp_mask(amp_obs).to_numpy()
            ok_c = ~amp_unknown(amp_obs) if amp_unknown else np.ones(len(pc), bool)
            ps = np.isin(comet_type, slide_types)
            ok_s = np.isin(comet_lin, LINEAGES) & ~np.isin(comet_type, slide_unknown)
            (a_c, n_cp, n_cn), (a_s, n_sp, n_sn) = mask_auc(cv, pc & ok_c, ~pc & ok_c), mask_auc(sv, ps & ok_s, ~ps & ok_s)
            s_pos, s_neg = ps & ok_s, ~ps & ok_s
            scored = f"{label} vs all other cells"
        else:
            (a_c, n_cp, n_cn), (a_s, n_sp, n_sn) = lineage_auc(cv, cite_lin, lineages), lineage_auc(sv, comet_lin, lineages)
            ok_l = np.isin(comet_lin, LINEAGES)
            s_pos, s_neg = ok_l & np.isin(comet_lin, lineages), ok_l & ~np.isin(comet_lin, lineages)
            scored = " + ".join(lineages) + " vs other lineages"
        boot = block_bootstrap_auc(sv, s_pos, s_neg, blocks, W) if np.isfinite(a_s) else np.full(2, np.nan)
        lo, hi = np.nanquantile(boot, [0.05, 0.95])
        arows.append({"protein": prot, "expressing": scored, "auc_cite": a_c, "auc_comet": a_s,
                      "auc_comet_lo90": lo, "auc_comet_hi90": hi, "comet_blocks": nb,
                      "n_cite_expressing": n_cp, "n_cite_other": n_cn, "n_comet_expressing": n_sp, "n_comet_other": n_sn})
    auc = pd.DataFrame(arows)
    auc.to_csv(args.out + "_auc.csv", index=False)
    fig, ax = plt.subplots(figsize=(9.5, 6.3))
    y = np.arange(len(auc))[::-1]
    for dy, colname, color, name in ((0.19, "auc_cite", CITE_COLOR, "CITE-seq (AMP synovial reference)"),
                                     (-0.19, "auc_comet", COMET_COLOR, f"COMET ({slide})")):
        ax.barh(y + dy, auc[colname] - 0.5, left=0.5, height=0.36, color=color, label=name)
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
    ax.tick_params(axis="x", labelsize=8, colors=INK2)
    ax.grid(axis="x", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(fontsize=8.5, frameon=False, loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=2)
    fig.suptitle(f"How well each platform separates the cells that express each protein, {slide}", fontsize=10.5,
                 color=INK, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(args.out + "_auc.png", dpi=args.dpi)
    print(f"wrote {args.out}.png, {args.out}_summary.csv, {args.out}_auc.png and {args.out}_auc.csv")


if __name__ == "__main__":
    main()
