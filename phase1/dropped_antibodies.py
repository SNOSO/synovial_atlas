"""The 12 of AMP's 58 antibodies left out of the model's targets (eta^2 under 0.2 across AMP's 77 clusters,
synatlas/proteins.py), checked for signal the cut may have missed. No model is involved.

    python phase1/dropped_antibodies.py --work work/phase1 --amp /path/to/amp_ra_synovium_citeseq_2023-03-12.h5ad

1. Own gene check: inside the cell type where an antibody should matter, does its protein (AMP's CLR) track the
   RNA of its own gene (log normalized panel counts)? Spearman over the type's cells, and the AUC of protein in
   cells that detect the gene against cells that don't. The kept 46 antibodies, each in the type where it is
   highest, give the yardstick. Only proteins whose gene is on the Xenium panel can be checked this way. A low
   score can mean little real variation within the type, RNA too sparse to tell, or a weak antibody: CD3, a good
   antibody, scores low inside T cells because it differs little between T cell states. So the kept antibodies'
   distribution is a guide, not a pass line, and a low score is no evidence that the model, which reads all
   5,009 genes, cannot learn the protein.
2. Between state share: inside each type, the share of the protein's variance that lies between AMP's states.
3. CCR6 on the protein side: is CCR6 protein higher in the AMP states expected to carry it than in the other
   states of the same type? Expected, set before computing: type 17 T cells (T-1: CD4+ CD161+ memory) and memory
   B cells (B-0 switched, B-1 unswitched). Per state means and the share of cells above 0, the AUC of expected
   states against the others, and per donor with at least 20 cells in each group the difference of means (medians
   sit at the CLR's floor of 0 in most states). A second B cell comparison, set after seeing the first and labeled
   after_looking: CCR6 is known on naive and memory B cells, absent from germinal center B cells and low in plasma
   cells, so the states outside GC-like and plasma (B-0, B-1, B-2, B-3 and B-5) against B-4, B-6, B-7 and B-8.

Writes results/dropped_antibodies/: antibodies.csv (all 58), own_gene_check.csv, ccr6_by_state.csv,
ccr6_expected_states.csv, and fig_dropped_antibodies.png and .pdf (--plot-only redraws it from the tables).
"""
import argparse
import os
import sys
import textwrap

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, spearmanr

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from synatlas import io  # noqa: E402
from synatlas.io import OLD_SYMBOL  # noqa: E402
from synatlas.proteins import ENCODING_GENE  # noqa: E402

# the cell types where each left out antibody should matter
EXPECTED_TYPES = {"CD161": ["T cell", "NK"], "CD196/CCR6": ["T cell", "B cell"], "IgM": ["B cell"],
                  "CD140a/PDGFR-alpha": ["Fibroblast"], "CD273/B7-DC/PD-L2": ["Myeloid"],
                  "CD274/B7-H1/PD-L1": ["Myeloid"], "CD309/VEGFR2": ["Endothelial"],
                  "CD119/IFN-gamma-R-alpha-chain": ["Myeloid"], "CX3CR1": ["Myeloid", "NK"],
                  "CD209/DC-SIGN": ["Myeloid"], "CD226/DNAM-1(11A8)": ["T cell", "NK"], "IgG-Fc": ["B cell"]}
CCR6_EXPECTED = {"T cell": ["T-1: CD4+ CD161+ memory"],
                 "B cell": ["B-0: CD24+CD27+CD11b+ switched memory", "B-1: CD24++CD27+IgM+ unswitched memory"]}
# set after seeing the preset test (labeled so everywhere): CCR6 is known on naive and memory B cells, absent from
# germinal center B cells and low in plasma cells; the states outside GC-like and plasma
CCR6_AFTER_LOOKING = ["B-0: CD24+CD27+CD11b+ switched memory", "B-1: CD24++CD27+IgM+ unswitched memory",
                      "B-2: IgM+IgD+TCL1A+ naive", "B-3: IgM+IgD+CD1c+ MZ-like", "B-5: CD11c+LAMP1+ ABC"]


def auc(a, b):
    return mannwhitneyu(a, b).statistic / (len(a) * len(b)) if len(a) and len(b) else np.nan


def between_share(y, groups):
    """Share of y's variance that lies between groups."""
    g = pd.Series(y).groupby(np.asarray(groups))
    return float((g.size() * (g.mean() - y.mean()) ** 2).sum() / ((y - y.mean()) ** 2).sum())


SHORT = {"CD140a/PDGFR-alpha": "CD140a", "CD196/CCR6": "CCR6", "CD273/B7-DC/PD-L2": "PD-L2",
         "CD274/B7-H1/PD-L1": "PD-L1", "CD309/VEGFR2": "VEGFR2", "CD119/IFN-gamma-R-alpha-chain": "CD119",
         "CD209/DC-SIGN": "DC-SIGN", "CD226/DNAM-1(11A8)": "CD226"}
INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#8a8984", "#e4e3df"
KEPT, LEFT, EXPECT, OTHER = "#2a78d6", "#eb6834", "#1baf7a", "#c3c2b7"   # validated: categorical slots 1 to 3
TYPE_WORD = {"T cell": "T cells", "B cell": "B cells", "NK": "NK cells", "Myeloid": "myeloid", "Fibroblast": "fibroblasts",
             "Endothelial": "endothelial"}


def short(p):
    return SHORT.get(p, p.split("/")[0])


def axes_style(ax):
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=8, length=0)
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def heading(ax, letter, title, sub, dx=0):
    """A panel's title over its subtitle, both above the axes, dx points from its left edge."""
    n = sub.count("\n") + 1
    ax.annotate(sub, (0, 1), xycoords="axes fraction", xytext=(dx, 10), textcoords="offset points", fontsize=9,
                color=INK2, va="bottom", linespacing=1.35)
    ax.annotate(f"{letter}  {title}".strip(), (0, 1), xycoords="axes fraction", xytext=(dx, 10 + 12.6 * n + 7),
                textcoords="offset points", fontsize=12, fontweight="bold", color=INK, va="bottom")


def plot(out):
    """One figure for readers outside the project: the cut, the own gene check and CCR6 by state."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    ab = pd.read_csv(os.path.join(out, "antibodies.csv"))
    own = pd.read_csv(os.path.join(out, "own_gene_check.csv"))
    st = pd.read_csv(os.path.join(out, "ccr6_by_state.csv"))
    ex = pd.read_csv(os.path.join(out, "ccr6_expected_states.csv")).set_index("cell_type")

    fig = plt.figure(figsize=(15.5, 12.4), facecolor="white")
    gs = fig.add_gridspec(2, 3, width_ratios=[0.95, 1.15, 1.15], height_ratios=[1, 1.15], left=0.09, right=0.985,
                          top=0.85, bottom=0.045, wspace=0.62, hspace=0.66)
    fig.text(0.012, 0.975, "The 12 antibodies the model does not predict, checked for missed signal", fontsize=15,
             fontweight="bold", color=INK, va="top")
    fig.text(0.012, 0.947, "AMP's CITE-seq reference, 314,011 cells. No model is involved: these are properties of "
             "the reference data.", fontsize=10, color=INK2, va="top")

    # A: the cut
    ax = fig.add_subplot(gs[:, 0])
    a = ab.sort_values("eta2_77clusters").reset_index(drop=True)
    y = np.arange(len(a))
    col = np.where(a.kept, KEPT, LEFT)
    ax.hlines(y, 0, a.eta2_77clusters, color=GRID, lw=1.2, zorder=1)
    ax.scatter(a.eta2_77clusters, y, s=34, c=col, edgecolors="white", linewidths=1.2, zorder=3)
    ax.axvline(0.2, color=INK2, lw=1, zorder=2)
    ax.text(0.205, len(a) - 0.2, "kept at 0.2\nor more", fontsize=8, color=INK2, va="top")
    ax.set_yticks(y, [short(p) for p in a.antibody], fontsize=7.6)
    for t, k in zip(ax.get_yticklabels(), a.kept):
        t.set_color(INK if not k else INK2)
        t.set_fontweight("bold" if not k else "normal")
    i = int(np.flatnonzero(a.antibody.str.startswith("CD56"))[0])
    ax.annotate("kept by hand:\na COMET protein,\nNK cells are 3%", (a.eta2_77clusters[i], i), (0.42, i - 7),
                fontsize=8, color=INK2, arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.8))
    ax.set_xlim(0, 1)
    ax.set_ylim(-0.8, len(a) - 0.2)
    ax.set_xlabel("η²: share of the antibody's variation explained by AMP's 77 states", fontsize=8.5, color=INK2)
    axes_style(ax)
    ax.legend(handles=[Line2D([], [], ls="", marker="o", ms=7, mfc=KEPT, mec="white", label=f"kept ({int(a.kept.sum())})"),
                       Line2D([], [], ls="", marker="o", ms=7, mfc=LEFT, mec="white",
                              label=f"left out ({int((~a.kept).sum())})")],
              loc="lower right", fontsize=8.5, frameon=False, labelcolor=INK2)
    heading(ax, "A", "Which antibodies are predicted", "Antibodies whose levels follow AMP's cell states\n"
            "are kept; the other 12 are left out", dx=-66)

    # B: the own gene check
    ax = fig.add_subplot(gs[0, 1:])
    lo = own[own.role == "left out"].copy()
    lo["label"] = [f"{short(p)}  ·  {TYPE_WORD[t]}" for p, t in zip(lo.antibody, lo.cell_type)]
    has = lo[lo.gene_on_panel].sort_values("auc_detecting_vs_not")
    none = lo[~lo.gene_on_panel]
    yard = own[(own.role == "yardstick") & own.gene_on_panel]
    q25, q50, q75 = yard.auc_detecting_vs_not.quantile([.25, .5, .75])
    cd3 = own[(own.antibody == "CD3") & (own.cell_type == "T cell")].iloc[0]
    rows = [(r.label, r.auc_detecting_vs_not, r.gene_detected_in_type, LEFT) for r in has.itertuples()]
    rows = [("CD3 (kept)  ·  T cells", cd3.auc_detecting_vs_not, cd3.gene_detected_in_type, KEPT)] + rows
    yy = np.arange(len(rows))
    ax.axvspan(q25, q75, color="#eef3fb", zorder=0)
    ax.axvline(q50, color=KEPT, lw=1, alpha=0.6, zorder=1)
    ax.text(q50, len(rows) - 0.35, f"kept antibodies: median {q50:.2f},\nshaded middle half", fontsize=8, color=INK2,
            ha="center", va="bottom")
    ax.axvline(0.5, color=MUTED, lw=0.8, ls=(0, (2, 2)), zorder=1)
    ax.text(0.5, -0.9, "0.5 = no link", fontsize=8, color=MUTED, ha="center", va="top")
    for i, (lab, v, d, c) in enumerate(rows):
        ax.scatter(v, i, s=18 + 230 * d, c=c, edgecolors="white", linewidths=1.2, zorder=3)
    ax.set_yticks(yy, [r[0] for r in rows], fontsize=8.5)
    for t, r in zip(ax.get_yticklabels(), rows):
        t.set_color(INK)
        t.set_fontweight("bold" if r[0].split()[0] in ("CD161", "PD-L2") else "normal")
    note = {"CD161  ·  T cells": "candidate", "CD161  ·  NK cells": "candidate", "PD-L2  ·  myeloid": "candidate",
            "PD-L1  ·  myeloid": "borderline", "CCR6  ·  T cells": "RNA in only 8% of T cells: too sparse",
            "CD3 (kept)  ·  T cells": "a good antibody, scored low: barely varies between T states"}
    for i, r in enumerate(rows):
        if r[0] in note:
            ax.text(max(r[1], q75) + 0.012, i, note[r[0]], fontsize=8, color=INK2, va="center",
                    fontweight="bold" if note[r[0]] == "candidate" else "normal")
    ax.set_xlim(0.44, 1.12)
    ax.set_xticks([0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    ax.set_ylim(-1.4, len(rows) + 0.6)
    ax.set_xlabel("AUC: protein in cells whose RNA shows the gene vs cells whose RNA doesn't", fontsize=8.5,
                  color=INK2)
    axes_style(ax)
    sizes = [Line2D([], [], ls="", marker="o", ms=np.sqrt(18 + 230 * s), mfc=MUTED, mec="white",
                    label=f"{s:.0%}") for s in (0.1, 0.5, 0.9)]
    ax.legend(handles=sizes, title="cells whose RNA\nshows the gene", loc="center right", fontsize=8, title_fontsize=8,
              frameon=False, labelcolor=INK2, labelspacing=1.1, borderpad=0.2)
    heading(ax, "B", "Does each left out protein follow its own gene's RNA?",
            "Inside the cell type where it should matter. A low score can also mean RNA too sparse to tell, or a protein\n"
            "that barely varies inside the type; the model reads all 5,009 genes, not just its own. Not checkable\n"
            "this way: IgM (IGHM isn't on the panel) and IgG-Fc (no single gene; IgG heavy chains come from IGHG1 to "
            "IGHG4).", dx=-128)

    # C: CCR6 protein by AMP state; the preset test in each type, and for B cells one set after looking
    ex = ex.reset_index().set_index(["cell_type", "test"])
    rule = "donors with at least 20 cells in each group"
    for k, t in enumerate(["T cell", "B cell"]):
        ax = fig.add_subplot(gs[1, 1 + k])
        s = st[st.cell_type == t].sort_values("mean_clr").reset_index(drop=True)
        yy = np.arange(len(s))
        ax.barh(yy, s.mean_clr, height=0.62, color=np.where(s.expected, EXPECT, OTHER), zorder=2)
        ax.set_yticks(yy, [x.replace(":", "") for x in s.state], fontsize=7.6 if t == "T cell" else 8.2)
        for lab, e in zip(ax.get_yticklabels(), s.expected):
            lab.set_color(INK if e else INK2)
            lab.set_fontweight("bold" if e else "normal")
        ax.set_xlim(0, max(0.85, s.mean_clr.max() * 1.15) if t == "T cell" else 1.12)
        ax.set_xticks(np.arange(0, 0.81, 0.1))
        ax.set_ylim(-0.7, len(s) - 0.3)
        ax.set_xlabel("CCR6 protein, mean CLR", fontsize=8.5, color=INK2)
        axes_style(ax)
        r = ex.loc[(t, "preset")]
        if k == 0:
            share = s.set_index(s.state.str.split(":").str[0]).share_above_0
            top, bottom = s.state.iloc[-1].split(":")[0], s.state.iloc[0].split(":")[0]
            sub = textwrap.fill(
                f"Set before looking: type 17 T cells (T-1). Higher than the other T states in "
                f"{int(r.donors_expected_higher)} of {int(r.donors)} {rule}; AUC {r.auc_expected_vs_other:.2f}. The "
                f"median CLR is 0 in every T state, so the means mostly track the share of cells above 0 "
                f"({share[top]:.0%} in {top}, {share['T-1']:.0%} in T-1, {share[bottom]:.0%} in {bottom})", 64)
            heading(ax, "C", "CCR6 protein by AMP state: T cells", sub, dx=-170)
        else:
            a = ex.loc[(t, "after_looking")]
            sub = textwrap.fill(
                f"Set before looking: memory B cells (B-0, B-1). Higher than the other B states in "
                f"{int(r.donors_expected_higher)} of {int(r.donors)} donors; AUC {r.auc_expected_vs_other:.2f}. "
                f"After looking: the states outside GC-like and plasma (CCR6 is known on naive and memory B cells, "
                f"not germinal center B cells) against GC-like and plasma: higher in "
                f"{int(a.donors_expected_higher)} of {int(a.donors)} donors; AUC "
                f"{a.auc_expected_vs_other:.2f}. Both use {rule}", 70)
            heading(ax, "", "B cells", sub, dx=-205)
            carriers = s.state.isin(CCR6_AFTER_LOOKING).to_numpy()
            if carriers[carriers.argmax():].all():                    # the carriers sit above a single divider
                cut = carriers.argmax() - 0.5
                ax.axhline(cut, color=INK2, lw=0.9, ls=(0, (3, 2)), zorder=3)
                xr = ax.get_xlim()[1]
                ax.text(xr, cut + 0.12, "other B states\n(after looking)", fontsize=8, color=INK2, ha="right",
                        va="bottom")
                ax.text(xr, cut - 0.12, "GC-like and plasma", fontsize=8, color=INK2, ha="right", va="top")
            ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=EXPECT, label="expected, set before looking"),
                               plt.Rectangle((0, 0), 1, 1, color=OTHER, label="other states")],
                      loc="lower right", bbox_to_anchor=(1.0, 0.12), fontsize=8, frameon=False, labelcolor=INK2)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(out, f"fig_dropped_antibodies.{ext}"), dpi=170 if ext == "png" else None,
                    facecolor="white")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", help="the folder holding ref_panel.h5ad")
    ap.add_argument("--amp", help="AMP's h5ad, with all 58 antibodies and their QC table")
    ap.add_argument("--out", default="")
    ap.add_argument("--plot-only", action="store_true", help="redraw the figure from the tables in --out")
    args = ap.parse_args()
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    out = args.out or os.path.join(repo, "results", "dropped_antibodies")
    if args.plot_only:
        plot(out)
        print(f"wrote {out}/fig_dropped_antibodies.png and .pdf")
        return
    if not (args.work and args.amp):
        ap.error("--work and --amp are needed unless --plot-only")
    import anndata as ad
    import h5py
    os.makedirs(out, exist_ok=True)

    with h5py.File(args.amp, "r") as f:
        qc = ad.io.read_elem(f["uns/protein_qc"]).set_index("protein")
        names = f["obs"][f["obs"].attrs.get("_index", "_index")][:]
    clr = io.read_obsm_frame(args.amp, "protein_clr")
    clr.index = [n.decode() if isinstance(n, bytes) else str(n) for n in names]
    ref = ad.read_h5ad(os.path.join(args.work, "ref_panel.h5ad"))
    assert list(clr.index) == list(ref.obs_names.astype(str)), "the AMP file and ref_panel.h5ad hold different cells"
    full = dict(ref.uns["protein_full_name"])
    kept = {full.get(p, p) for p in ref.obsm["protein_counts"].columns}
    ct = ref.obs["cell_type"].astype(str).to_numpy()
    state = ref.obs["cluster_name"].astype(str).to_numpy()
    donor = ref.obs["donor"].astype(str).to_numpy()
    genes = list(ref.var_names)
    X = ref.X.tocsr().astype(np.float64)
    tot = np.maximum(np.asarray(X.sum(1)).ravel(), 1)

    def rna(gene):
        g = gene if gene in genes else OLD_SYMBOL.get(gene or "", "")
        return None if g not in genes else np.log1p(X[:, genes.index(g)].toarray().ravel() / tot * 1e4)

    def check(p, t):
        y, m = clr[p].to_numpy(dtype=np.float64), ct == t
        r = rna(ENCODING_GENE.get(p))
        row = {"antibody": p, "kept": p in kept, "cell_type": t, "eta2_77clusters": float(qc.loc[p, "eta2_77clusters"]),
               "between_state_share_in_type": between_share(y[m], state[m]),
               "type_mean_minus_others": float(y[m].mean() - y[~m].mean()), "gene": ENCODING_GENE.get(p),
               "gene_on_panel": r is not None}
        if r is not None:
            det = r[m] > 0
            row.update(gene_detected_in_type=float(det.mean()), spearman_in_type=float(spearmanr(r[m], y[m]).statistic),
                       auc_detecting_vs_not=float(auc(y[m][det], y[m][~det])))
        return row

    allp = list(qc.index)
    top = {p: pd.Series(clr[p].to_numpy(dtype=np.float64)).groupby(ct).mean().idxmax() for p in allp}
    pd.DataFrame([{"antibody": p, "kept": p in kept, "eta2_77clusters": float(qc.loc[p, "eta2_77clusters"]),
                   "highest_type": top[p], "gene": ENCODING_GENE.get(p),
                   "gene_on_panel": rna(ENCODING_GENE.get(p)) is not None} for p in allp]
                 ).sort_values(["kept", "eta2_77clusters"], ascending=[True, False]).to_csv(
        os.path.join(out, "antibodies.csv"), index=False)
    rows = [check(p, t) for p, types in EXPECTED_TYPES.items() for t in types]
    rows += [check(p, top[p]) | {"role": "yardstick"} for p in sorted(kept)]
    own = pd.DataFrame(rows)
    own["role"] = own["role"].fillna("left out") if "role" in own else "left out"
    own.to_csv(os.path.join(out, "own_gene_check.csv"), index=False)

    # CCR6 on the protein side
    y = clr["CD196/CCR6"].to_numpy(dtype=np.float64)

    def compare(t, exp, test):
        """Expected states against the type's other states: cells, AUC, and per donor (at least 20 cells in each
        group) the difference of means."""
        m = ct == t
        e, o = m & np.isin(state, exp), m & ~np.isin(state, exp)
        d = []
        for dn in np.unique(donor[m]):
            de, do = e & (donor == dn), o & (donor == dn)
            if de.sum() >= 20 and do.sum() >= 20:
                d.append(y[de].mean() - y[do].mean())
        d = np.array(d)
        return {"cell_type": t, "test": test, "expected_states": "; ".join(exp), "cells_expected": int(e.sum()),
                "cells_other": int(o.sum()), "auc_expected_vs_other": float(auc(y[e], y[o])),
                "mean_expected": float(y[e].mean()), "mean_other": float(y[o].mean()), "donors": len(d),
                "donors_expected_higher": int((d > 0).sum()), "median_donor_mean_difference": float(np.median(d))}

    by_state, summ = [], []
    for t, exp in CCR6_EXPECTED.items():
        m = ct == t
        for s in sorted(set(state[m])):
            k = m & (state == s)
            by_state.append({"cell_type": t, "state": s, "expected": s in exp, "cells": int(k.sum()),
                             "mean_clr": float(y[k].mean()), "median_clr": float(np.median(y[k])),
                             "share_above_0": float((y[k] > 0).mean())})
        summ.append(compare(t, exp, "preset"))
    summ.append(compare("B cell", CCR6_AFTER_LOOKING, "after_looking"))
    pd.DataFrame(by_state).sort_values(["cell_type", "mean_clr"], ascending=[True, False]).to_csv(
        os.path.join(out, "ccr6_by_state.csv"), index=False)
    s = pd.DataFrame(summ)
    s.to_csv(os.path.join(out, "ccr6_expected_states.csv"), index=False)

    pd.set_option("display.width", 220, "display.max_columns", 20)
    cols = ["antibody", "cell_type", "eta2_77clusters", "between_state_share_in_type", "gene_detected_in_type",
            "spearman_in_type", "auc_detecting_vs_not"]
    print(own[own.role == "left out"][cols].round(3).to_string(index=False))
    yard = own[(own.role == "yardstick") & own.gene_on_panel]
    print(f"\nyardstick, the kept antibodies with their gene on the panel ({len(yard)}), each in its highest type: "
          f"Spearman median {yard.spearman_in_type.median():.3f} (IQR {yard.spearman_in_type.quantile(.25):.3f} to "
          f"{yard.spearman_in_type.quantile(.75):.3f}); AUC median {yard.auc_detecting_vs_not.median():.3f} (IQR "
          f"{yard.auc_detecting_vs_not.quantile(.25):.3f} to {yard.auc_detecting_vs_not.quantile(.75):.3f})")
    print(own[(own.antibody == "CD3") & (own.cell_type == "T cell")][cols].round(3).to_string(index=False))
    print()
    print(s.round(3).to_string(index=False))
    plot(out)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
