"""Figures for a 10 minute group meeting talk on the imputation model (2026-11-05), for a lab audience new to deep
learning: one design across the set, sized for 16:9 slides (12 inches wide, text at 12.5 to 17 points), every axis in
plain words. The colors keep one meaning each through the deck, as in figures/imputation_model.py and
figures/donor_effect.py: purple the reference and training donors, green the model, its predictions and held out
donors, amber the validation donors and work in progress, wine what falls short, warm gray
the baseline and context, slate COMET. Named by the talk outline's slides; slide 2 uses figures/imputation_model.png
and slide 6 figures/donor_effect.png as they are.

    python figures/talk_figures.py --work work/phase1

slide1_goal              optional: the reference, the model, the Xenium slides and the COMET check (the README, the plan)
slide3_status            optional, slide 3's table as a figure: built, in progress and to build (the architecture
                         document, 2026-11-02, and the conformal note)
slide4_accuracy          held out donors, by cell type: left, the model's median over each type's expressed proteins
                         (the 0.51 headline, all 83 expressed combinations); right, the model against each protein's own
                         gene's RNA on the 67 combinations whose gene is on the panel, the same pairs for both
slide4_accuracy_detail   the same, protein by protein
    Both preliminary: the model's Spearman from Alpine's held out predictions (<work>/donor_k5_<run>/fold*/
    predictions.h5ad), computed on the Mac as phase1/evaluate.py computes them (synatlas.metrics.grouped_spearman, at
    least 50 cells), with phase 1's expressed flags and own gene RNA from results/phase1/spearman_by_type.csv, on the same
    held out cells; the official table is evaluate.py --add-run's, not yet run on this setting.
slide4_near_zero         validation donors: the inner x check, per sequencing pool and antibody the median prediction in
                         the floor cells (the types that lack the protein) over c_i, against 5% (Alpine, x_check_inner.csv)
slide5_calibration       validation donors: the 90% count coverage per fold and per expressed combination (Alpine's inner
                         checks, results/phase1_cvae/inner_<run>/inner_summary.json and calibration_inner.csv)
slide7_plan              conformal calibration as designed (notes/conformal_calibration.md): the donors' roles, and an
                         illustration on invented cells; no contest numbers

Writes figures/talk/<name>.png (300 dpi) and .svg.
"""
import argparse
import json
import os
import sys

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
matplotlib.rcParams.update({"font.family": ["Arial", "DejaVu Sans"],                    # DejaVu for the symbols
                            "svg.fonttype": "none", "axes.edgecolor": "#c9ced6", "axes.linewidth": 0.9})
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Patch  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
RUN = "cvae_fixbg_combc_d24_w256_own0.1"
INK, GREY, MUTED, GRID = "#1f2328", "#57606a", "#8c959f", "#eaeef2"
REF = ("#6a3db8", "#efe9f8")                        # the reference and training donors
MODEL = ("#2e7a4f", "#e3f1e8")                      # the model's predictions, held out donors
BASE = "#b7b0a5"                                    # the baseline and context
SHORT = ("#b3245a", "#f9e6ee")                      # what falls short
WIDE = "#5f7fa3"                                    # ranges wider than they need to be
VALID = ("#a66a00", "#f8efdc")                      # validation donors, work in progress
COMET = ("#3d4f63", "#e9edf2")                      # COMET
BAND = "#e4e8ed"                                    # the target band
TYPES = ["B cell", "Endothelial", "Fibroblast", "Myeloid", "NK", "T cell"]
RHO = "Spearman ρ with measured protein"


def style(ax, grid="y"):
    if grid:
        ax.grid(axis=grid, color=GRID, lw=1)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(colors=GREY, labelsize=13, length=0, pad=6)


def heading(ax, title, sub=None):
    """A bold title and a plain gray subtitle above a panel, left aligned."""
    ax.set_title(title, loc="left", fontsize=17, fontweight="bold", color=INK, pad=34 if sub else 12)
    if sub:
        ax.annotate(sub, xy=(0, 1), xycoords="axes fraction", xytext=(0, 10), textcoords="offset points", fontsize=13,
                    color=GREY, ha="left", va="bottom")


def note(fig, text, x=0.995, ha="right", y=-0.02):
    """Where the numbers come from, small and muted, under the figure."""
    fig.text(x, y, text, fontsize=11.5, color=MUTED, ha=ha, va="top", style="italic", linespacing=1.45)


def save(fig, out, name):
    for ext in ("png", "svg"):
        fig.savefig(os.path.join(out, f"{name}.{ext}"), dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"wrote {os.path.join(out, name)}.png and .svg")


def box(ax, x, y, w, h, color, lines, title_size=16, size=14, filled=False):
    """A rounded box with a bold title line and body lines, the block centered vertically; filled, in the color with
    white text."""
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.18", fc=color[0 if filled else 1],
                                ec=color[0], lw=1.8, zorder=2))
    block = 0.52 + 0.4 * (len(lines) - 2) if len(lines) > 1 else 0
    start = y + h / 2 + block / 2
    for i, ln in enumerate(lines):
        ax.text(x + 0.26, start - (0.52 + 0.4 * (i - 1) if i else 0), ln, fontsize=title_size if i == 0 else size,
                fontweight="bold" if i == 0 else "normal", color="white" if filled else color[0] if i == 0 else INK,
                va="center", zorder=3)


def arrow(ax, a, b, color=GREY, dashed=False):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>,head_length=9,head_width=6", color=color, lw=2,
                                 linestyle=(0, (4, 3)) if dashed else "-", shrinkA=0, shrinkB=0, zorder=1))


def dot(color, label, ms=9, mfc=None):
    return Line2D([], [], marker="o", ls="", ms=ms, color=color, mfc=mfc or color, mec="white" if mfc is None else color,
                  mew=1.4, label=label)


def fig_goal(out):
    fig, ax = plt.subplots(figsize=(12, 4.3))
    ax.set_xlim(0, 12), ax.set_ylim(0, 4.3), ax.axis("off")
    box(ax, 0.05, 2.05, 3.8, 2.2, REF, ["AMP synovial CITE-seq", "314,011 cells, 79 donors", "RNA and 46 surface",
                                        "proteins in every cell"])
    box(ax, 4.6, 2.35, 2.8, 1.6, MODEL, ["The model", "learns protein", "from RNA"], filled=True)
    box(ax, 8.15, 2.05, 3.8, 2.2, MODEL, ["PsA Xenium, 2 slides", "845,573 cells, RNA only", "46 proteins per cell,",
                                          "each with a 90% range"])
    box(ax, 8.15, 0.05, 3.8, 1.25, COMET, ["COMET, same sections", "measures 10 of the 46"])
    arrow(ax, (3.9, 3.15), (4.55, 3.15), color=REF[0])
    arrow(ax, (7.45, 3.15), (8.1, 3.15), color=MODEL[0])
    arrow(ax, (10.05, 1.35), (10.05, 2.0), color=COMET[0], dashed=True)
    ax.text(10.22, 1.67, "checks", fontsize=13.5, color=COMET[0], va="center", style="italic")
    save(fig, out, "slide1_goal")


def fig_status(out):
    cols = [("Stage A", "on clean CITE-seq", 0.05, 3.4,
             [("done on Alpine", "built"), ("range calibration\ndesign committed;\ncluster run next", "progress")]),
            ("Stage B", "AMP RNA made to look like Xenium", 3.6, 4.75,
             [("depth thinning", "built"), ("per gene efficiency", "built"), ("ranking depth within cell type", "to"),
              ("depth from both slides", "to"), ("jitter", "to"), ("neighbor mixing", "to"), ("false detections", "to")]),
            ("COMET scoring", "the check on the slides", 8.5, 3.5,
             [("registration", "built"), ("measurement per cell", "built"), ("linear calibration", "built"),
              ("forward readout", "to")])]
    looks = {"built": (MODEL[1], MODEL[0], "-", "✓", MODEL[0], INK),
             "progress": (VALID[1], VALID[0], "-", "◐", VALID[0], INK),
             "to": ("white", MUTED, (0, (4, 3)), "○", MUTED, GREY)}
    H = 5.45
    fig, ax = plt.subplots(figsize=(12, H))
    ax.set_xlim(0, 12.05), ax.set_ylim(0, H), ax.axis("off")
    for title, sub, x0, w, items in cols:
        ax.text(x0, H - 0.2, title, fontsize=17, fontweight="bold", color=INK, va="center")
        ax.text(x0, H - 0.6, sub, fontsize=13.5, color=GREY, va="center")
        top = H - 1.0
        for name, kind in items:
            fc, ec, ls, mark, mcol, tcol = looks[kind]
            n = name.count("\n") + 1
            h = 0.5 if n == 1 else 0.34 * n + 0.2
            ax.add_patch(FancyBboxPatch((x0, top - h), w, h, boxstyle="round,pad=0,rounding_size=0.22", fc=fc, ec=ec,
                                        lw=1.5, ls=ls))
            ax.text(x0 + 0.25, top - h / 2, mark, fontsize=15, color=mcol, va="center", ha="center")
            ax.text(x0 + 0.55, top - h / 2, name, fontsize=14, color=tcol, va="center", linespacing=1.35)
            top -= h + 0.12
    ax.legend(handles=[Patch(fc=MODEL[1], ec=MODEL[0], label="built"), Patch(fc=VALID[1], ec=VALID[0], label="in progress"),
                       Patch(fc="white", ec=MUTED, ls=(0, (4, 3)), label="to build")],
              loc="upper left", bbox_to_anchor=(0.0, 0.02), ncol=3, frameon=False, fontsize=13.5, labelcolor=GREY)
    note(fig, "As of 2026-11-04: the architecture document (2026-11-02) and notes/conformal_calibration.md")
    save(fig, out, "slide3_status")


def accuracy_table(work):
    import anndata as ad
    from synatlas import metrics as M
    run_dir = os.path.join(work, f"donor_k5_{RUN}")
    a = ad.concat([ad.read_h5ad(os.path.join(run_dir, f"fold{k}", "predictions.h5ad")) for k in range(5)], merge="first")
    assert a.obs_names.is_unique, "a cell held out in two folds"
    obs = a.obs.assign(cell_type=a.obs.cell_type.astype(str))
    cv = M.grouped_spearman(np.asarray(a.X, dtype=np.float64), {"cvae": a.obsm["cvae"].to_numpy(dtype=np.float64)},
                            obs[["cell_type"]], list(a.var_names), 50).drop(columns="method")
    p1 = pd.read_csv(os.path.join(os.path.dirname(HERE), "results", "phase1", "spearman_by_type.csv"))
    rna = p1[p1.method == "rna"]
    assert (rna.groupby("cell_type").n_cells.first() == cv.groupby("cell_type").n_cells.first()).all(), \
        "phase 1's held out cells differ from the model's"
    t = (cv.merge(p1[["cell_type", "protein", "expressed_in_type"]].drop_duplicates(), on=["cell_type", "protein"])
           .merge(rna[["cell_type", "protein", "spearman"]].rename(columns={"spearman": "rna"}), on=["cell_type", "protein"],
                  how="left"))
    return t[t.expressed_in_type], int(a.obs.donor.nunique()), int(a.n_obs)


def fig_accuracy(out, e, n_donors, n_cells):
    allm = e.groupby("cell_type").spearman.median()
    own = e.dropna(subset=["rna"])
    om, orna = own.groupby("cell_type").spearman.median(), own.groupby("cell_type").rna.median()
    ahead = int((own.spearman > own.rna).sum())
    order = allm.sort_values().index.tolist()                   # best at the top
    yt = np.arange(len(order)) + 1.3                            # the cell types, above the summary row at 0
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 5.8), sharey=True, gridspec_kw={"wspace": 0.16})
    a1.barh(yt, [allm[t] for t in order], height=0.58, color=MODEL[0], zorder=3)
    a1.barh([0], [allm.median()], height=0.58, color=MODEL[0], alpha=0.55, zorder=3)
    for yi, v, bold in list(zip(yt, [allm[t] for t in order], [False] * len(order))) + [(0, allm.median(), True)]:
        a1.text(v + 0.012, yi, f"{v:.2f}", va="center", fontsize=14, color=INK, fontweight="bold" if bold else "normal")
    heading(a1, "How well the model ranks cells", f"each cell type's median over its expressed proteins ({len(e)} in all)")
    rows = [(yi, orna[t], om[t], False) for yi, t in zip(yt, order)] + [(0, orna.median(), om.median(), True)]
    for yi, r, m, bold in rows:
        a2.plot([r, m], [yi, yi], color="#d5dae0", lw=4, solid_capstyle="round", zorder=2)
        a2.scatter([r], [yi], s=170, color=BASE, edgecolor="white", lw=1.6, zorder=3)
        a2.scatter([m], [yi], s=170, color=MODEL[0], edgecolor="white", lw=1.6, zorder=3, alpha=0.55 if bold else 1)
        a2.text(r - 0.022, yi, f"{r:.2f}", va="center", ha="right", fontsize=13, color=GREY,
                fontweight="bold" if bold else "normal")
        a2.text(m + 0.022, yi, f"{m:.2f}", va="center", ha="left", fontsize=14, color=INK,
                fontweight="bold" if bold else "normal")
    top = yt[-1]
    a2.text(orna[order[-1]] + 0.015, top + 0.42, "the gene's RNA alone", ha="right", va="bottom", fontsize=12.5,
            color=GREY)
    a2.text(om[order[-1]] - 0.015, top + 0.42, "the model", ha="left", va="bottom", fontsize=12.5, color=MODEL[0],
            fontweight="bold")
    heading(a2, "Against each protein's own gene", f"the {len(own)} whose gene is on the panel; the model is ahead in {ahead}")
    for ax in (a1, a2):
        ax.axhline(0.65, color="#c9ced6", lw=1, zorder=1)
        ax.set_xlim(0, 0.75), ax.set_ylim(-0.6, top + 1.0)
        ax.set_xticks([0, 0.2, 0.4, 0.6])
        ax.set_xlabel(RHO, fontsize=13, color=GREY, labelpad=8)
        style(ax, grid="x")
        ax.spines["left"].set_visible(False)
    a1.set_yticks([0] + list(yt), ["median of the six"] + order, fontsize=14, color=INK)
    a1.get_yticklabels()[0].set_fontweight("bold")
    note(fig, f"Spearman \u03c1: 0 means the prediction is unrelated to the measured protein; 1 means cells come out in "
              f"the measured order.\n{n_donors} held out donors, {n_cells:,} cells. Preliminary: the official table is "
              "not yet run.", x=0.0, ha="left")
    save(fig, out, "slide4_accuracy")
    return {"all_expressed_by_type": allm.round(3).to_dict(), "median_over_types": round(float(allm.median()), 3),
            "own_model_by_type": om.round(3).to_dict(), "own_rna_by_type": orna.round(3).to_dict(), "own_pairs": len(own),
            "own_model_median": round(float(om.median()), 3), "own_rna_median": round(float(orna.median()), 3),
            "model_ahead": ahead, "expressed": len(e)}


def fig_accuracy_detail(out, e, n_donors, n_cells):
    med = e.groupby("cell_type").spearman.median()
    own = e.dropna(subset=["rna"])
    ahead = own.spearman > own.rna
    order = med.sort_values().index.tolist()
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 5.4), gridspec_kw={"width_ratios": [1.3, 1], "wspace": 0.34})
    rng = np.random.default_rng(0)
    for i, t in enumerate(order):
        v = e[e.cell_type == t].spearman.to_numpy()
        a1.scatter(v, i + rng.uniform(-0.17, 0.17, len(v)), s=28, color=MODEL[0], alpha=0.3, lw=0, zorder=2)
        a1.scatter([med[t]], [i], s=160, color=MODEL[0], edgecolor="white", lw=1.8, zorder=3)
        a1.text(1.03, i, f"{med[t]:.2f}", transform=a1.get_yaxis_transform(), fontsize=14, color=INK, va="center")
    a1.set_yticks(range(len(order)), order, fontsize=14, color=INK)
    a1.set_xlim(-0.05, 1.0), a1.set_ylim(-0.6, len(order) - 0.4)
    a1.set_xlabel(RHO, fontsize=13, color=GREY, labelpad=8)
    style(a1, grid="x")
    a1.spines["left"].set_visible(False)
    heading(a1, "Each protein, by cell type", "small dots: one protein each; large dot and number: the median")
    a2.plot([-0.1, 1], [-0.1, 1], color="#c9ced6", lw=1.3, zorder=1)
    a2.text(0.62, 0.5, "equal", fontsize=12.5, color=MUTED, rotation=45, rotation_mode="anchor", ha="left")
    a2.scatter(own.rna[ahead], own.spearman[ahead], s=50, color=MODEL[0], edgecolor="white", lw=1, zorder=3)
    a2.scatter(own.rna[~ahead], own.spearman[~ahead], s=50, color=BASE, edgecolor="white", lw=1, zorder=3)
    a2.set_xlim(-0.1, 1.0), a2.set_ylim(-0.1, 1.0), a2.set_aspect("equal")
    style(a2, grid="both")
    a2.set_xlabel("the gene's RNA alone, Spearman ρ", fontsize=13, color=GREY, labelpad=8)
    a2.set_ylabel("the model, Spearman ρ", fontsize=13, color=GREY)
    heading(a2, "One dot per protein and cell type", f"{len(own)} with the gene on the panel")
    a2.legend(handles=[dot(MODEL[0], f"model ahead: {int(ahead.sum())}", ms=8),
                       dot(BASE, f"the gene's RNA ahead: {int((~ahead).sum())}", ms=8)],
              loc="upper left", frameon=False, fontsize=12.5, labelcolor=GREY, handletextpad=0.2, borderaxespad=0.1)
    note(fig, f"{n_donors} held out donors, {n_cells:,} cells. Preliminary: the official table is not yet run.")
    save(fig, out, "slide4_accuracy_detail")


def fig_near_zero(out, inner):
    x = pd.read_csv(os.path.join(inner, "x_check_inner.csv"))
    v = 100 * x.median_x_over_unit
    ok = x.at_most_5pct.to_numpy()
    fig, ax = plt.subplots(figsize=(12, 3.9))
    rng = np.random.default_rng(2)
    y = rng.uniform(-0.32, 0.32, len(x))
    y[~ok] = np.linspace(0.12, -0.12, int((~ok).sum()))           # the checks over 5% apart, so both show
    ax.axvspan(5, 30, color=SHORT[1], lw=0, zorder=0)
    ax.scatter(v[ok], y[ok], s=36, color=MODEL[0], alpha=0.5, edgecolor="white", lw=0.6, zorder=3)
    ax.scatter(v[~ok], y[~ok], s=80, color=SHORT[0], edgecolor="white", lw=1.2, zorder=4)
    over = x[~ok]
    ax.text(100 * over.median_x_over_unit.max() * 1.18, 0,
            "\n".join(f"{r.antibody} {100 * r.median_x_over_unit:.1f}%" for r in over.itertuples())
            + f"\nboth in pool {int(over.pool.iloc[0])} ({int(over.donors.max())} donors)", fontsize=13, color=SHORT[0],
            va="center", linespacing=1.4)
    ax.axvline(5, color=GREY, lw=1.4, ls=(0, (4, 3)), zorder=2)
    ax.text(5 * 0.9, 0.5, "5% limit", fontsize=13, color=GREY, ha="right", va="center")
    ax.set_xscale("log")
    ax.set_xlim(0.002, 30), ax.set_ylim(-0.55, 0.62)
    ax.set_xticks([0.01, 0.1, 1, 10], ["0.01%", "0.1%", "1%", "10%"])
    ax.minorticks_off()
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    style(ax, grid="x")
    ax.set_xlabel("predicted protein in cell types that don't make it, as % of the protein's high level",
                  fontsize=13, color=GREY, labelpad=8)
    heading(ax, "The model doesn't invent protein",
            f"{int(ok.sum())} of {len(x)} checks stay under 5% ({ok.mean():.1%}); a check is one protein in one "
            "sequencing pool")
    note(fig, "Validation donors (31), from Alpine's inner checks. High level: the protein's 95th percentile per unit "
              "depth in the fold's training cells.", y=-0.1)
    save(fig, out, "slide4_near_zero")
    return {"at_most_5pct": int(ok.sum()), "checks": len(x)}


def fig_calibration(out, inner):
    s = json.load(open(os.path.join(inner, "inner_summary.json")))
    cov = [100 * f["coverage90"] for f in s["per_fold"]]
    c = pd.read_csv(os.path.join(inner, "calibration_inner.csv"))
    e = c[c.expressed_in_type].copy()
    e["pct"] = 100 * e.coverage90
    n_donors = len(pd.read_csv(os.path.join(inner, "donors_inner.csv")))
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 5.2), gridspec_kw={"width_ratios": [1, 3.0], "wspace": 0.12},
                                 sharey=True)
    for ax in (a1, a2):
        ax.axhspan(85, 95, color=BAND, lw=0, zorder=0)
        ax.axhline(90, color="#c9ced6", lw=1.2, zorder=1)
    a1.scatter(range(1, 6), cov, s=120, color=MODEL[0], edgecolor="white", lw=1.6, zorder=3)
    for k, v in enumerate(cov, 1):
        a1.text(k, v + 1.1, f"{v:.0f}", fontsize=13, color=INK, ha="center")
    a1.text(0.55, 85.6, "target\n85 to 95%", fontsize=12.5, color=GREY, va="bottom", linespacing=1.3)
    a1.set_xticks(range(1, 6), [str(k) for k in range(1, 6)])
    a1.set_xlim(0.4, 5.6), a1.set_ylim(70, 100)
    a1.set_xlabel("model (one per fold)", fontsize=13, color=GREY, labelpad=8)
    a1.set_ylabel("cells inside their predicted 90% range (%)", fontsize=13, color=GREY)
    style(a1)
    heading(a1, "Overall", "all cells and proteins")
    rng = np.random.default_rng(1)
    low, high = e.pct < 85, e.pct > 95
    mid = ~low & ~high
    for i, t in enumerate(TYPES):
        m = (e.cell_type == t).to_numpy()
        x, yv = i + rng.uniform(-0.22, 0.22, int(m.sum())), e.pct.to_numpy()[m]
        for sel, color, size, z in ((mid, BASE, 50, 3), (low, SHORT[0], 66, 4), (high, WIDE, 66, 4)):
            k = sel.to_numpy()[m]
            a2.scatter(x[k], yv[k], s=size, color=color, edgecolor="white", lw=1, zorder=z)
    worst = e.sort_values("pct").iloc[0]
    a2.annotate(f"{worst.cell_type.lower()} {worst.protein}, {worst.pct:.0f}%",
                xy=(TYPES.index(worst.cell_type), worst.pct), xytext=(TYPES.index(worst.cell_type) + 0.32, worst.pct),
                fontsize=13, color=SHORT[0], va="center")
    a2.set_xticks(range(len(TYPES)), TYPES, color=INK)
    a2.set_xlim(-0.5, len(TYPES) - 0.45)
    style(a2)
    a2.tick_params(axis="y", left=False)
    heading(a2, "Each cell type and protein it makes",
            f"{len(e)} combinations; each dot is one protein in one cell type")
    a2.legend(handles=[dot(SHORT[0], f"under 85%: {int(low.sum())}"), dot(WIDE, f"over 95%: {int(high.sum())}"),
                       dot(BASE, f"inside the target: {int(mid.sum())}")],
              loc="upper left", ncol=3, frameon=False, fontsize=13, labelcolor=GREY, handletextpad=0.3,
              columnspacing=1.4, borderaxespad=0.3)
    note(fig, f"Validation donors ({n_donors}), from Alpine's inner checks. A fold is one of five models, each trained "
              "without a different set of donors.")
    save(fig, out, "slide5_calibration")
    return {"fold_coverage": [round(v, 1) for v in cov], "below_85": int(low.sum()), "above_95": int(high.sum()),
            "combinations": len(e), "donors": n_donors}


def fig_plan(out):
    fig = plt.figure(figsize=(12, 6.0))
    top = fig.add_axes([0, 0.6, 1, 0.4])
    top.set_xlim(0, 12), top.set_ylim(0, 2.4), top.axis("off")
    roles = [(REF, ["Training donors", "58 per fold", "fit the model"]),
             (VALID, ["Validation donors", "7 per fold; 27 RA in all", "tune each cell type and", "protein's range"]),
             (MODEL, ["Held out donors", "14 per fold; 70 in all", "checked once, under a", "pass line recorded first"])]
    for i, (color, lines) in enumerate(roles):
        box(top, 0.1 + 4.0 * i, 0.05, 3.6, 2.25, color, lines, title_size=16.5, size=14)
        if i:
            arrow(top, (4.0 * i - 0.25, 1.2), (4.0 * i + 0.05, 1.2), color=GREY)
    ax = fig.add_axes([0.055, 0.07, 0.93, 0.42])
    rng = np.random.default_rng(757)                   # invented cells: 6 donors, each offset, 30 cells each
    nz = lambda: np.sqrt(-2 * np.log(rng.random() or 1e-9)) * np.cos(2 * np.pi * rng.random())
    cells = []
    for j in range(6):
        d = 0.37 * nz()
        cells += [(j, d + nz() / 1.645) for _ in range(30)]
    u = np.array([c[1] for c in cells])
    k = np.sort(np.abs(u))[int(np.ceil(0.9 * len(u))) - 1]
    for j in range(6):
        ax.axhspan(j - 0.42, j + 0.42, color="#f6f7f9", lw=0, zorder=0)
    ax.axvspan(-1, 1, color="#dde1e6", lw=0, zorder=1)
    ax.axvspan(-k, -1, color=VALID[1], lw=0, zorder=1)
    ax.axvspan(1, k, color=VALID[1], lw=0, zorder=1)
    for s in (-k, k):
        ax.axvline(s, color=VALID[0], lw=1.6, zorder=2)
    for s in (-1, 1):
        ax.axvline(s, color=MUTED, lw=1.2, ls=(0, (4, 3)), zorder=2)
    ry = np.array([c[0] for c in cells]) + rng.uniform(-0.28, 0.28, len(cells))
    inside_plain, inside_cal = np.abs(u) <= 1, np.abs(u) <= k
    ax.scatter(u[inside_plain], ry[inside_plain], s=26, color=GREY, lw=0, zorder=3)
    ax.scatter(u[~inside_plain & inside_cal], ry[~inside_plain & inside_cal], s=28, color=VALID[0], lw=0, zorder=3)
    ax.scatter(u[~inside_cal], ry[~inside_cal], s=30, facecolor="white", edgecolor=SHORT[0], lw=1.4, zorder=3)
    ax.set_xlim(-2.6, 2.6), ax.set_ylim(-0.6, 5.6)
    ax.set_yticks(range(6), [f"donor {j + 1}" for j in range(6)], fontsize=13, color=GREY)
    ax.set_xticks([-2, 0, 2], ["lower than predicted", "predicted", "higher than predicted"], fontsize=13)
    ax.set_xlabel("where each cell's measured value falls in its own predicted range", fontsize=13, color=GREY, labelpad=8)
    style(ax, grid=None)
    ax.spines["left"].set_visible(False)
    ax.set_title("Illustration, invented cells: one cell type and protein, each row a validation donor", loc="left",
                 fontsize=15, color=INK, fontweight="bold", pad=10)
    ax.legend(handles=[Patch(fc="#dde1e6", ec="#dde1e6", label="the model's 90% range"),
                       Patch(fc=VALID[1], ec=VALID[0], label="widened by calibration"),
                       dot(SHORT[0], "still missed", ms=7, mfc="white")],
              loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=3, frameon=False, fontsize=13, labelcolor=GREY)
    save(fig, out, "slide7_plan")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", default="work/phase1")
    ap.add_argument("--out", default=os.path.join(HERE, "talk"))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    inner = os.path.join(os.path.dirname(HERE), "results", "phase1_cvae", f"inner_{RUN}")
    fig_goal(args.out)
    fig_status(args.out)
    e, n_donors, n_cells = accuracy_table(args.work)
    facts = {"accuracy": fig_accuracy(args.out, e, n_donors, n_cells)}
    fig_accuracy_detail(args.out, e, n_donors, n_cells)
    facts.update({"near_zero": fig_near_zero(args.out, inner), "calibration": fig_calibration(args.out, inner)})
    fig_plan(args.out)
    print(json.dumps(facts, indent=1))


if __name__ == "__main__":
    main()
