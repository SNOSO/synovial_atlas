"""Figures for a 10 minute group meeting talk on the imputation model (2026-11-05), sized for 16:9 slides (12 inches
wide, about 5 high, text at 13 to 18 points), in the colors of figures/imputation_model.py and figures/donor_effect.py.
Named by the talk outline's slides; slide 2 uses figures/imputation_model.png and slide 6 figures/donor_effect.png as
they are, and slide 3's status is a table on the slide.

    python figures/talk_figures.py --work work/phase1

slide1_goal              optional: the reference, the model, the Xenium slides and the COMET check (the README, the plan)
slide3_status            optional, slide 3's table as a figure: built, in progress and to build (the architecture
                         document, 2026-11-02, and the conformal note)
slide4_accuracy          held out donors: the model against each protein's own gene RNA, per cell type, the median over
                         the type's expressed proteins that have their gene on the panel, the same pairs for both
slide4_accuracy_detail   held out donors: each type's proteins and median over all its expressed proteins, and the model
                         against own gene RNA pair by pair
    Both preliminary: the model's Spearman from Alpine's held out predictions (<work>/donor_k5_<run>/fold*/
    predictions.h5ad), computed on the Mac as phase1/evaluate.py computes them (synatlas.metrics.grouped_spearman, at
    least 50 cells), with phase 1's expressed flags and own gene RNA from results/phase1/spearman_by_type.csv, on the same
    held out cells; the official table is evaluate.py --add-run's, not yet run on this setting.
slide4_near_zero         validation donors: the inner x check, per pool and antibody the median prediction in the floor
                         cells (the types that lack the protein) over c_i, against 5% (Alpine, x_check_inner.csv)
slide5_calibration       validation donors: the 90% count coverage per fold and per expressed pair (Alpine's inner checks,
                         results/phase1_cvae/inner_<run>/inner_summary.json and calibration_inner.csv)
slide7_plan              conformal calibration as designed (notes/conformal_calibration.md): the donors' roles, and an
                         illustration on made-up cells; no contest numbers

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
matplotlib.rcParams["font.family"] = "DejaVu Sans"
matplotlib.rcParams["svg.fonttype"] = "none"        # text stays text in the SVGs
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
RUN = "cvae_fixbg_combc_d24_w256_own0.1"
INK, GREY, MUTED, FAINT, GRID = "#111111", "#555555", "#8a8f99", "#9aa1ab", "#e5e7eb"
TRAIN = ("#6a3db8", "#efe9f8")                      # the reference and training donors, as the model figure
MODEL = ("#2b6cb0", "#e6eef9")                      # the model's networks
PRED = ("#2e7a4f", "#e5f2ea")                       # prediction and held out donors
VALID = ("#a66a00", "#f8efdc")                      # inner validation donors
CHECK = ("#1f6a86", "#e3eef1")                      # checks
DONOR = ("#b3245a", "#f9e6ee")                      # the donor effect and what falls short
BAND = dict(color="#c3c9d1", alpha=0.35, lw=0)
TYPES = ["B cell", "Endothelial", "Fibroblast", "Myeloid", "NK", "T cell"]


def style(ax, grid="y"):
    if grid:
        ax.grid(axis=grid, color=GRID, lw=0.9)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#b8bcc4")
    ax.tick_params(colors=GREY, labelsize=13, length=0)


def panel(ax, title, pad=12):
    ax.set_title(title, loc="left", fontsize=16, fontweight="bold", color=INK, pad=pad)


def save(fig, out, name):
    for ext in ("png", "svg"):
        fig.savefig(os.path.join(out, f"{name}.{ext}"), dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"wrote {os.path.join(out, name)}.png and .svg")


def tag(fig, text):
    """Which donors and where the numbers come from, small and muted, under the figure's right edge."""
    fig.text(0.995, -0.02, text, fontsize=11.5, color=MUTED, ha="right", va="top", style="italic")


def box(ax, x, y, w, h, color, lines, title_size=15, size=13.5):
    """A rounded box with a bold title line and body lines, the block centered vertically."""
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.18", fc=color[1], ec=color[0],
                                lw=2, zorder=2))
    block = 0.52 + 0.4 * (len(lines) - 2) if len(lines) > 1 else 0
    start = y + h / 2 + block / 2
    for i, ln in enumerate(lines):
        ax.text(x + 0.25, start - (0.52 + 0.4 * (i - 1) if i else 0), ln, fontsize=title_size if i == 0 else size,
                fontweight="bold" if i == 0 else "normal", color=color[0] if i == 0 else INK, va="center", zorder=3)


def arrow(ax, a, b, color=GREY, dashed=False, label=None, label_xy=None, size=13):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>,head_length=9,head_width=6", color=color, lw=2,
                                 linestyle=(0, (4, 3)) if dashed else "-", shrinkA=0, shrinkB=0, zorder=1))
    if label:
        ax.text(*label_xy, label, fontsize=size, color=GREY, ha="center", va="center", style="italic")


def fig_goal(out):
    fig, ax = plt.subplots(figsize=(12, 4.3))
    ax.set_xlim(0, 12), ax.set_ylim(0, 4.3), ax.axis("off")
    box(ax, 0.05, 2.05, 3.8, 2.2, TRAIN, ["AMP synovial CITE-seq", "314,011 cells, 79 donors", "RNA and 46 surface",
                                          "proteins in every cell"])
    box(ax, 4.6, 2.35, 2.8, 1.6, MODEL, ["The model", "learns protein", "from RNA"])
    box(ax, 8.15, 2.05, 3.8, 2.2, PRED, ["PsA Xenium, 2 slides", "845,573 cells, RNA only", "46 proteins per cell,",
                                         "each with a 90% range"])
    box(ax, 8.15, 0.05, 3.8, 1.25, CHECK, ["COMET, same sections", "measures 10 of the 46"])
    arrow(ax, (3.9, 3.15), (4.55, 3.15), color=TRAIN[0])
    arrow(ax, (7.45, 3.15), (8.1, 3.15), color=PRED[0])
    arrow(ax, (10.05, 1.35), (10.05, 2.0), color=CHECK[0], dashed=True)
    ax.text(10.22, 1.67, "checks", fontsize=13, color=CHECK[0], va="center", style="italic")
    save(fig, out, "slide1_goal")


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


def fig_accuracy_bars(out, e, n_donors, n_cells):
    own = e.dropna(subset=["rna"])
    g = own.groupby("cell_type")
    model, rna, n = g.spearman.median(), g.rna.median(), g.size()
    ahead = int((own.spearman > own.rna).sum())
    fig, ax = plt.subplots(figsize=(12, 5.0))
    x, w = np.arange(len(TYPES)), 0.36
    for dx, vals, color, label in ((-0.2, model, PRED[0], "model"), (0.2, rna, FAINT, "own gene RNA")):
        v = [vals[t] for t in TYPES]
        ax.bar(x + dx, v, w, color=color, zorder=3, label=label)
        for xi, vi in zip(x + dx, v):
            ax.text(xi, vi + 0.012, f"{vi:.2f}", fontsize=13, color=INK, ha="center", va="bottom")
    ax.set_xticks(x, [f"{t}\n{n[t]} pairs" for t in TYPES], fontsize=13.5, color=INK)
    ax.set_ylim(0, 0.8), ax.set_xlim(-0.6, len(TYPES) - 0.4)
    ax.set_yticks(np.arange(0, 0.81, 0.2))
    style(ax)
    ax.set_ylabel("median within cell type Spearman", fontsize=13, color=GREY)
    panel(ax, "Held out donors: the model against each protein's own gene RNA, by cell type")
    ax.legend(loc="upper left", ncol=2, frameon=False, fontsize=13, labelcolor=GREY, handlelength=1.2,
              columnspacing=1.6, borderaxespad=0.2)
    ax.text(0.995, 0.97, f"over the six types: model {model.median():.2f}, own gene RNA {rna.median():.2f}\n"
            f"model ahead in {ahead} of {len(own)} pairs", transform=ax.transAxes, fontsize=13, color=INK, ha="right",
            va="top", linespacing=1.4)
    tag(fig, f"Preliminary: {n_donors} held out donors, {n_cells:,} cells, each type's expressed proteins with their gene "
             "on the panel; the official table is not yet run")
    save(fig, out, "slide4_accuracy")
    return {"model_by_type": model.round(3).to_dict(), "rna_by_type": rna.round(3).to_dict(), "pairs": len(own),
            "model_median_over_types": round(float(model.median()), 3), "rna_median_over_types": round(float(rna.median()), 3),
            "model_ahead": ahead}


def fig_accuracy(out, e, n_donors, n_cells):
    med = e.groupby("cell_type").spearman.median()
    own = e.dropna(subset=["rna"])
    m_model, m_rna = own.groupby("cell_type").spearman.median().median(), own.groupby("cell_type").rna.median().median()
    ahead = int((own.spearman > own.rna).sum())
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 5.2), gridspec_kw={"width_ratios": [1.3, 1], "wspace": 0.42})
    order = med.sort_values().index.tolist()
    rng = np.random.default_rng(0)
    for i, t in enumerate(order):
        v = e[e.cell_type == t].spearman.to_numpy()
        a1.scatter(v, i + rng.uniform(-0.17, 0.17, len(v)), s=26, color=PRED[0], alpha=0.28, lw=0, zorder=2)
        a1.scatter([med[t]], [i], s=150, color=PRED[0], edgecolor="white", lw=1.8, zorder=3)
        a1.text(1.03, i, f"{med[t]:.2f}", transform=a1.get_yaxis_transform(), fontsize=14, color=INK, ha="left",
                va="center", fontweight="bold")
    a1.text(1.03, len(order) - 0.35, "median", transform=a1.get_yaxis_transform(), fontsize=12.5, color=GREY,
            ha="left", va="center")
    mt = med.median()
    a1.axvline(mt, color=GREY, lw=1.4, ls=(0, (4, 3)), zorder=1)
    a1.text(mt - 0.012, len(order) - 0.35, f"median over cell types {mt:.2f}", fontsize=12.5, color=GREY, va="center",
            ha="right")
    a1.set_yticks(range(len(order)), order, fontsize=14, color=INK)
    a1.set_xlim(-0.05, 1.0), a1.set_ylim(-0.6, len(order) - 0.05)
    style(a1, grid="x")
    a1.set_xlabel("within cell type Spearman, predicted against measured", fontsize=13, color=GREY)
    panel(a1, "By cell type, over its expressed proteins", pad=34)
    a1.legend(handles=[Line2D([], [], marker="o", ls="", ms=6, color=PRED[0], alpha=0.4, label="one protein"),
                       Line2D([], [], marker="o", ls="", ms=11, color=PRED[0], mec="white", label="the type's median")],
              loc="lower left", bbox_to_anchor=(-0.01, 0.995), ncol=2, frameon=False, fontsize=12.5, labelcolor=GREY,
              handletextpad=0.3, columnspacing=1.4, borderaxespad=0)

    up = own.spearman > own.rna
    a2.plot([-0.1, 1], [-0.1, 1], color="#b8bcc4", lw=1.3, zorder=1)
    a2.text(0.66, 0.58, "same as\nown gene RNA", fontsize=12, color=MUTED, rotation=0, ha="left", va="top")
    a2.scatter(own.rna[up], own.spearman[up], s=46, color=PRED[0], edgecolor="white", lw=1, zorder=3,
               label=f"model ahead ({ahead})")
    a2.scatter(own.rna[~up], own.spearman[~up], s=46, color=FAINT, edgecolor="white", lw=1, zorder=3,
               label=f"own gene RNA ahead ({len(own) - ahead})")
    a2.set_xlim(-0.1, 1.0), a2.set_ylim(-0.1, 1.0), a2.set_aspect("equal")
    style(a2, grid="both")
    a2.set_xlabel("own gene RNA's Spearman", fontsize=13, color=GREY)
    a2.set_ylabel("model's Spearman", fontsize=13, color=GREY)
    panel(a2, f"Against own gene RNA, {len(own)} pairs", pad=34)
    a2.legend(loc="upper left", frameon=False, fontsize=12.5, labelcolor=GREY, handletextpad=0.2, borderaxespad=0.1)
    a2.text(0.98, 0.04, f"medians over cell types\nmodel {m_model:.2f}\nown gene RNA {m_rna:.2f}", transform=a2.transAxes,
            fontsize=12.5, color=INK, ha="right", va="bottom", linespacing=1.4)
    fig.text(0.995, -0.02, f"Preliminary: {n_donors} held out donors, {n_cells:,} cells; the official table is not yet run",
             fontsize=11.5, color=MUTED, ha="right", va="top", style="italic")
    save(fig, out, "slide4_accuracy_detail")
    return {"by_type": med.round(3).to_dict(), "median_over_types": round(float(mt), 3), "own_pairs": len(own),
            "own_model_median_over_types": round(float(m_model), 3), "own_rna_median_over_types": round(float(m_rna), 3),
            "model_ahead": ahead, "expressed_pairs": len(e)}


def fig_calibration(out, inner):
    s = json.load(open(os.path.join(inner, "inner_summary.json")))
    cov = [100 * f["coverage90"] for f in s["per_fold"]]
    c = pd.read_csv(os.path.join(inner, "calibration_inner.csv"))
    e = c[c.expressed_in_type].copy()
    e["pct"] = 100 * e.coverage90
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 5.0), gridspec_kw={"width_ratios": [1, 3.1], "wspace": 0.18},
                                 sharey=True)
    for ax in (a1, a2):
        ax.axhspan(85, 95, **BAND, zorder=0)
        ax.axhline(90, color="#b8bcc4", lw=1.2, zorder=1)
    a1.scatter(range(1, 6), cov, s=110, color=PRED[0], edgecolor="white", lw=1.5, zorder=3)
    for k, v in enumerate(cov, 1):
        a1.text(k, v + 1.1, f"{v:.1f}", fontsize=12, color=INK, ha="center")
    a1.set_xticks(range(1, 6), [str(k) for k in range(1, 6)], fontsize=13)
    a1.set_xlim(0.4, 5.6), a1.set_ylim(70, 100)
    a1.set_xlabel("fold", fontsize=13, color=GREY)
    a1.set_ylabel("cells inside the 90% range (%)", fontsize=13, color=GREY)
    style(a1)
    panel(a1, "All cells, per fold")
    rng = np.random.default_rng(1)
    low, high = e.pct < 85, e.pct > 95
    mid = ~low & ~high
    for i, t in enumerate(TYPES):
        m = (e.cell_type == t).to_numpy()
        x, y = i + rng.uniform(-0.22, 0.22, int(m.sum())), e.pct.to_numpy()[m]
        for sel, color, size, z in ((mid, FAINT, 46, 3), (low, DONOR[0], 60, 4), (high, MODEL[0], 60, 4)):
            k = sel.to_numpy()[m]
            a2.scatter(x[k], y[k], s=size, color=color, edgecolor="white", lw=1, zorder=z)
    worst = e.sort_values("pct").iloc[0]
    a2.annotate(f"{worst.cell_type.lower()} {worst.protein}, {worst.pct:.0f}%", xy=(TYPES.index(worst.cell_type), worst.pct),
                xytext=(TYPES.index(worst.cell_type) + 0.35, worst.pct - 0.6), fontsize=12.5, color=DONOR[0], va="center")
    a2.set_xticks(range(len(TYPES)), TYPES, fontsize=13, color=INK)
    a2.set_xlim(-0.5, len(TYPES) - 0.45)
    style(a2)
    n_donors = len(pd.read_csv(os.path.join(inner, "donors_inner.csv")))
    panel(a2, f"{n_donors} validation donors, {len(e)} expressed cell type and protein pairs")
    a2.legend(handles=[Line2D([], [], marker="o", ls="", ms=8, color=DONOR[0], mec="white",
                              label=f"under 85%: {int(low.sum())} of {len(e)}"),
                       Line2D([], [], marker="o", ls="", ms=8, color=MODEL[0], mec="white",
                              label=f"over 95%: {int(high.sum())} of {len(e)}"),
                       Line2D([], [], marker="o", ls="", ms=7, color=FAINT, mec="white",
                              label=f"inside 85% to 95%: {int(mid.sum())}")],
               loc="upper left", ncol=3, frameon=False, fontsize=12.5, labelcolor=GREY, handletextpad=0.3,
               columnspacing=1.3, borderaxespad=0.3)
    tag(fig, "From Alpine's inner checks")
    save(fig, out, "slide5_calibration")
    return {"fold_coverage": [round(v, 1) for v in cov], "below_85": int(low.sum()), "above_95": int(high.sum()),
            "pairs": len(e), "donors": n_donors}


def fig_near_zero(out, inner):
    x = pd.read_csv(os.path.join(inner, "x_check_inner.csv"))
    v = 100 * x.median_x_over_unit
    ok = x.at_most_5pct.to_numpy()
    fig, ax = plt.subplots(figsize=(12, 3.9))
    rng = np.random.default_rng(2)
    y = rng.uniform(-0.32, 0.32, len(x))
    y[~ok] = np.linspace(0.12, -0.12, int((~ok).sum()))           # the pairs over 5% apart, so both show
    ax.scatter(v[ok], y[ok], s=34, color=CHECK[0], alpha=0.55, edgecolor="white", lw=0.6, zorder=3)
    ax.scatter(v[~ok], y[~ok], s=70, color=DONOR[0], edgecolor="white", lw=1.2, zorder=4)
    over = x[~ok]
    ax.text(100 * over.median_x_over_unit.max() * 1.15, 0,
            "\n".join(f"{r.antibody} {100 * r.median_x_over_unit:.1f}%, pool {r.pool}" for r in over.itertuples())
            + f"\n(pool 6's floor cells: {int(over.donors.max())} donors)", fontsize=12.5, color=DONOR[0], va="center",
            linespacing=1.35)
    ax.axvline(5, color=GREY, lw=1.5, ls=(0, (4, 3)), zorder=2)
    ax.text(5 * 0.92, 0.47, "5%", fontsize=13, color=GREY, ha="right", va="center")
    ax.set_xscale("log")
    ax.set_xlim(0.002, 30), ax.set_ylim(-0.55, 0.62)
    ax.set_xticks([0.01, 0.1, 1, 10], ["0.01%", "0.1%", "1%", "10%"], fontsize=13)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    style(ax, grid="x")
    ax.set_xlabel("median prediction in cells of types that lack the protein, as a share of its high level ($c_i$)",
                  fontsize=13, color=GREY)
    panel(ax, f"{int(ok.sum())} of {len(x)} pool and antibody pairs at or under 5% ({ok.mean():.1%})")
    tag(fig, "Validation donors (31): their floor cells, from Alpine's inner checks")
    save(fig, out, "slide4_near_zero")
    return {"at_most_5pct": int(ok.sum()), "pairs": len(x)}


def fig_status(out):
    cols = [("Stage A", "on clean CITE-seq", 0.05, 3.4,
             [("done on Alpine", "built"), ("range calibration\ndesign committed;\ncluster run next", "progress")]),
            ("Stage B", "AMP RNA made to look like Xenium", 3.6, 4.75,
             [("depth thinning", "built"), ("per gene efficiency", "built"), ("ranking depth within cell type", "to"),
              ("depth from both slides", "to"), ("jitter", "to"), ("neighbor mixing", "to"), ("false detections", "to")]),
            ("COMET scoring", "the check on the slides", 8.5, 3.5,
             [("registration", "built"), ("measurement per cell", "built"), ("linear calibration", "built"),
              ("forward readout", "to")])]
    looks = {"built": (PRED[1], PRED[0], "-", "\u2713", PRED[0], INK), "progress": (VALID[1], VALID[0], "-", "\u25d0", VALID[0], INK),
             "to": ("white", MUTED, (0, (4, 3)), "\u25cb", MUTED, GREY)}
    H = 5.45
    fig, ax = plt.subplots(figsize=(12, H))
    ax.set_xlim(0, 12.05), ax.set_ylim(0, H), ax.axis("off")
    for title, sub, x0, w, items in cols:
        ax.text(x0, H - 0.2, title, fontsize=16, fontweight="bold", color=INK, va="center")
        ax.text(x0, H - 0.6, sub, fontsize=13, color=GREY, va="center")
        top = H - 1.0
        for name, kind in items:
            fc, ec, ls, mark, mcol, tcol = looks[kind]
            n = name.count("\n") + 1
            h = 0.5 if n == 1 else 0.34 * n + 0.2
            ax.add_patch(FancyBboxPatch((x0, top - h), w, h, boxstyle="round,pad=0,rounding_size=0.22", fc=fc, ec=ec,
                                        lw=1.6, ls=ls))
            ax.text(x0 + 0.25, top - h / 2, mark, fontsize=15, color=mcol, va="center", ha="center")
            ax.text(x0 + 0.55, top - h / 2, name, fontsize=13.5, color=tcol, va="center", linespacing=1.35)
            top -= h + 0.12
    ax.legend(handles=[FancyBboxPatch((0, 0), 1, 1, fc=PRED[1], ec=PRED[0], label="built"),
                       FancyBboxPatch((0, 0), 1, 1, fc=VALID[1], ec=VALID[0], label="in progress"),
                       FancyBboxPatch((0, 0), 1, 1, fc="white", ec=MUTED, ls=(0, (4, 3)), label="to build")],
              loc="upper left", bbox_to_anchor=(0.0, 0.02), ncol=3, frameon=False, fontsize=13, labelcolor=GREY)
    tag(fig, "As of 2026-11-04: the architecture document (2026-11-02) and notes/conformal_calibration.md")
    save(fig, out, "slide3_status")


def fig_plan(out):
    fig = plt.figure(figsize=(12, 6.0))
    top = fig.add_axes([0, 0.6, 1, 0.4])
    top.set_xlim(0, 12), top.set_ylim(0, 2.4), top.axis("off")
    roles = [(TRAIN, ["Training donors", "58 per fold", "fit the model"]),
             (VALID, ["Validation donors", "7 per fold; 27 RA in all", "tune each cell type and", "protein's range"]),
             (PRED, ["Held out donors", "14 per fold; 70 in all", "checked once, under a", "pass line recorded first"])]
    for i, (color, lines) in enumerate(roles):
        box(top, 0.1 + 4.0 * i, 0.05, 3.6, 2.25, color, lines, title_size=16, size=13.5)
        if i:
            arrow(top, (4.0 * i - 0.25, 1.2), (4.0 * i + 0.05, 1.2), color=GREY)
    ax = fig.add_axes([0.055, 0.07, 0.93, 0.42])
    rng = np.random.default_rng(757)                   # invented cells: 6 donors, each offset, 30 cells each
    nz = lambda: np.sqrt(-2 * np.log(rng.random() or 1e-9)) * np.cos(2 * np.pi * rng.random())
    cells, offs = [], []
    for j in range(6):
        d = 0.37 * nz()
        offs.append(d)
        cells += [(j, d + nz() / 1.645) for _ in range(30)]
    u = np.array([c[1] for c in cells])
    k = np.sort(np.abs(u))[int(np.ceil(0.9 * len(u))) - 1]
    for j in range(6):
        ax.axhspan(j - 0.42, j + 0.42, color="#f6f7f9", lw=0, zorder=0)
    ax.axvspan(-1, 1, color="#d9dde3", alpha=0.55, lw=0, zorder=1)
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
    ax.scatter(u[~inside_cal], ry[~inside_cal], s=30, facecolor="white", edgecolor=DONOR[0], lw=1.4, zorder=3)
    ax.set_xlim(-2.6, 2.6), ax.set_ylim(-0.6, 5.6)
    ax.set_yticks(range(6), [f"donor {j + 1}" for j in range(6)], fontsize=12.5, color=GREY)
    ax.set_xticks([-2, 0, 2], ["lower than predicted", "predicted", "higher than predicted"], fontsize=12.5)
    ax.set_xlabel("where each cell's measured value falls in its own predicted range", fontsize=13, color=GREY, labelpad=8)
    style(ax, grid=None)
    ax.spines["left"].set_visible(False)
    ax.set_title("Illustration, invented cells: one cell type and protein, each row a validation donor", loc="left",
                 fontsize=14, color=INK, fontweight="bold", pad=10)
    ax.legend(handles=[Patch_(("#d9dde3", "#d9dde3"), "the model's 90% range"),
                       Patch_(VALID, "widened by calibration"),
                       Line2D([], [], marker="o", ls="", ms=6, mfc="white", mec=DONOR[0], mew=1.4, label="still missed")],
              loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=3, frameon=False, fontsize=12.5, labelcolor=GREY)
    save(fig, out, "slide7_plan")


def Patch_(color, label):
    from matplotlib.patches import Patch
    return Patch(facecolor=color[1], edgecolor=color[0], label=label)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", default="work/phase1")
    ap.add_argument("--out", default=os.path.join(HERE, "talk"))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    inner = os.path.join(os.path.dirname(HERE), "results", "phase1_cvae", f"inner_{RUN}")
    fig_goal(args.out)
    e, n_donors, n_cells = accuracy_table(args.work)
    facts = {"accuracy_bars": fig_accuracy_bars(args.out, e, n_donors, n_cells),
             "accuracy": fig_accuracy(args.out, e, n_donors, n_cells), "calibration": fig_calibration(args.out, inner),
             "near_zero": fig_near_zero(args.out, inner)}
    fig_status(args.out)
    fig_plan(args.out)
    print(json.dumps(facts, indent=1))


if __name__ == "__main__":
    main()
