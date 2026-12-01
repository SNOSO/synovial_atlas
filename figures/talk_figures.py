"""Figures for a 10 minute group meeting talk on the imputation model (2026-11-05), for a lab audience new to deep
learning: one design across the set, sized for 16:9 slides (12 inches wide, text at 12.5 to 17 points), every axis in
plain words. The colors keep one meaning each through the deck, as in figures/imputation_model.py and
figures/donor_effect.py: purple the reference and training donors, green the model, its predictions and held out
donors, amber the validation donors and work in progress, wine what falls short, warm gray
the baseline and context, slate COMET. Named by the talk outline's slides; slide 2's backups are
figures/imputation_model.png and the walkthrough's forward pass figure.

    python figures/talk_figures.py --work work/phase1 [--slides .] [--only slide2_model ...]

slide1_goal              the goal on the real tissue: AMP's CITE-seq teaches the model, which gives every cell of a PsA
                         Xenium section its protein (the section, slide SLIDE's annotated cells, those COMET measured
                         apart), and COMET measures protein on the same section (its image of the lymphoid aggregate
                         richest in T / NK and B cells among windows COMET fully measured: DAPI, CD3, CD20). Numbers
                         from the README and plan v2; the image from <slides>/SLIDE (goal_data)
slide2_model_a, _b       the model in two rows built from the same parts, training on CITE-seq above and prediction from
                         RNA alone (as on Xenium) below; frame a has the top row only, on the same canvas, so nothing
                         moves between the two.
                         One real held out CD4 T cell (model_example): its RNA counts on 5 of the panel's genes, and
                         Alpine's stored median and 5th and 95th percentiles of 5 proteins' x over its fold's c_i; the
                         clouds are a sketch. Purple marks what only CITE-seq has (measured protein, the encoder, q)
slide3_status            optional, slide 3's table as a figure: built, in progress and to build (the architecture
                         document, 2026-11-02, the conformal note, and the README's conformal record with its result)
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
slide4_stage_a           slide 4 in one figure: slide4_accuracy above and slide4_near_zero below, each row tagged with
                         its donors (held out, validation)
slide5_calibration       validation donors: the 90% count coverage per fold and per expressed combination (Alpine's inner
                         checks, results/phase1_cvae/inner_<run>/inner_summary.json and calibration_inner.csv)
slide6_donor_effect      the donor effect for the talk: panels A, B, C and F of figures/donor_effect.py (the PI's
                         figure, unchanged), F lettered D, in this set's style, with the same inputs: validation donors'
                         shifts (Alpine's inner checks, donors_inner.csv) and phase1/donor_effect_check.py's depth factors,
                         depth line and repeat biopsies (<work>/debug_donor_effect_<run>/, Mac debugging from Alpine's files)
slide7_plan              the fix, conformal calibration (notes/conformal_calibration.md): the donors' roles, with the 43
                         held out donors that score the pass line; cutoffs moving both ways, on invented cells; and
                         Alpine's contest: each validation donor's coverage under the chosen version, a dot at each
                         donor's value (results/phase1_cvae/conformal_<run>/donors.csv and summary.json)

Stage A's results (2026-11-13), four figures for the note to the project lead, every number from the committed
tables in results/phase1_cvae/ (Alpine's, except the depth bins), each checked against noninferiority.csv:
results1_heldout         held out donors: per cell type, the model's and inner_e1000's median Spearman over the type's
                         expressed proteins, the median of the six highlighted; an inset with the test's pooled
                         difference and its 90% donor interval against the -0.03 pass line (compare_inner_<run>/)
results2_thinned         full depth against thinned RNA: each model's median over the six cell types at full depth and
                         thinned as on each slide, the two thinned conditions highlighted (compare_inner_<run>/,
                         compare_inner_thin_<slide>/; the depth medians from the model's thinned runs' logs)
results3_depth_bins      the depth bins, one panel per slide: each model's median over the cell types by RNA counts
                         per cell after thinning, each bin's share of cells and the test's difference under the axis,
                         and the bins under 500 highlighted
results3b_depth_test     the same bins, both slides on one axis (redrawn on 2026-11-24 after the user's mock): the test's
                         difference against inner_e1000 with its 90% donor interval, against 0 and the proposed guard of
                         -0.04 (a dashed line, a band below it, its label), the share of cells under 500 per slide, and the
                         medians after thinning from the thinned runs' logs; for the approval note
results3b_depth_gap      the same figure without the guard, for the update to the project lead
    The depth bins are computed on the Mac from Alpine's predictions (depth_bins_<run>/depth_bins.csv).

results1_heldout and results2_thinned are written twice: <name>_notes with the notes under the figure, and
<name> without them, for sharing.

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
from matplotlib import patheffects  # noqa: E402
from matplotlib.collections import LineCollection  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import (Circle, ConnectionPatch, Ellipse, FancyArrowPatch, FancyBboxPatch,  # noqa: E402
                                Patch, Polygon, Rectangle)
from matplotlib.transforms import offset_copy  # noqa: E402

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
SLIDE = "100153F1S"                                 # slide 1's PsA section: 566,475 annotated cells
GLOW = [("CD3", "#ffc533", "T cells"), ("CD20", "#3cc8ff", "B cells")]   # slide 1's COMET markers and their light
NUCLEI = "#8f9bb3"                                  # slide 1's DAPI
EXAMPLE = [("CD3E", "CD3"), ("CD4", "CD4"), ("CD8A", "CD8a"), ("MS4A1", "CD20"), ("CD14", "CD14")]   # gene, protein
# slide 2's columns, in inches on its 12 x 6.75 canvas: networks, the cell state plane, decoder, outputs
NET_X, NET_W, PLANE, DEC_X, DEC_W, OUT_X = 2.9, 1.75, (4.95, 7.5), 7.72, 0.9, 8.88
CLOUD = dict(dx=1.3, dy=0.0, a=1.02, b=0.64, angle=18)   # p, from the plane's left edge and middle; edge at the dots' 2.45 SD
TRAIN_Y, PREDICT_Y = 3.62, 0.6                           # the rows' bottoms


def style(ax, grid="y"):
    if grid:
        ax.grid(axis=grid, color=GRID, lw=1)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(colors=GREY, labelsize=13, length=0, pad=6)


def heading(ax, title, sub=None):
    """A bold title and a plain gray subtitle above a panel, left aligned."""
    ax.set_title(title, loc="left", fontsize=17, fontweight="bold", color=INK,
                 pad=34 + 16 * sub.count("\n") if sub else 12)
    if sub:
        ax.annotate(sub, xy=(0, 1), xycoords="axes fraction", xytext=(0, 10), textcoords="offset points", fontsize=13,
                    color=GREY, ha="left", va="bottom")


def note(fig, text, x=0.995, ha="right", y=-0.02):
    """Where the numbers come from, small and muted, under the figure."""
    return fig.text(x, y, text, fontsize=11.5, color=MUTED, ha=ha, va="top", style="italic", linespacing=1.45)


def save_with_notes(fig, out, name, notes):
    """The full version, with its notes under the figure, as <name>_notes; then the version for sharing, without them,
    as <name>."""
    for ext in ("png", "svg"):
        fig.savefig(os.path.join(out, f"{name}_notes.{ext}"), dpi=300, bbox_inches="tight", facecolor="white")
    print(f"wrote {os.path.join(out, name)}_notes.png and .svg")
    for t in notes:
        t.remove()
    save(fig, out, name)


def save(fig, out, name, tight=True):
    for ext in ("png", "svg"):
        fig.savefig(os.path.join(out, f"{name}.{ext}"), dpi=300, bbox_inches="tight" if tight else None,
                    facecolor="white")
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


def goal_data(slides, window_um=300.0, step_um=0.5, bin_um=20.0):
    """Slide 1's pictures, from the PsA slide SLIDE under `slides`: its annotated cells' density in bin_um bins, the
    cells COMET kept apart, and COMET at the window_um square holding the most T / NK and B cells (the smaller of T / NK
    and twice B, by the slide's own labels; squares of 2 x 2 half size bins, as comet_diagnostics.py crops) among squares
    whose cells COMET all kept: DAPI, and CD3 and CD20 with their autofluorescence subtracted (interpolated by cycle, as
    comet_table.py does), resampled onto Xenium's µm every step_um, with the square's Xenium cell outlines."""
    sys.path.insert(0, os.path.join(os.path.dirname(HERE), "phase2"))
    from comet_diagnostics import Slide, load_registration, read_crop
    from scipy.ndimage import map_coordinates
    from synatlas import comet
    s = Slide(os.path.join(slides, SLIDE))
    d = (pd.read_parquet(os.path.join(s.xenium_dir, "cells.parquet"), columns=["cell_id", "x_centroid", "y_centroid"])
         .merge(pd.read_parquet(s.labels_path, columns=["cell_id", "xenium_lineage", "xenium_cell_type"]), on="cell_id")
         .merge(pd.read_parquet(os.path.join(s.dir, "comet", f"{s.name}_comet_cell_status.parquet"),
                                columns=["cell_id", "status"]), on="cell_id", how="left"))
    x, y, kept = d.x_centroid.to_numpy(), d.y_centroid.to_numpy(), d.status.eq("kept").to_numpy()
    t_nk, b_cell = d.xenium_lineage.eq("T / NK lymphoid").to_numpy(), d.xenium_cell_type.eq("B_cell").to_numpy()
    half = window_um / 2
    gx, gy = ((x - x.min()) // half).astype(int), ((y - y.min()) // half).astype(int)

    def squares(m):
        h = np.zeros((gx.max() + 1, gy.max() + 1))
        np.add.at(h, (gx[m], gy[m]), 1)
        return h[:-1, :-1] + h[1:, :-1] + h[:-1, 1:] + h[1:, 1:]
    score = np.where(squares(~kept) > 0, -1, np.minimum(squares(t_nk), 2 * squares(b_cell)))
    i, j = np.unravel_index(np.argmax(score), score.shape)
    x0, y0 = x.min() + i * half, y.min() + j * half
    win = (x >= x0) & (x < x0 + window_um) & (y >= y0) & (y < y0 + window_um)
    reg, level, _ = load_registration(s.registration_path)
    X, Y = np.meshgrid(x0 + step_um * (np.arange(int(window_um / step_um)) + 0.5),
                       y0 + step_um * (np.arange(int(window_um / step_um)) + 0.5))
    P = reg(np.c_[X.ravel(), Y.ravel()])                    # the COMET pixel under each µm grid point
    (px0, py0), (px1, py1) = np.floor(P.min(0)).astype(int) - 2, np.ceil(P.max(0)).astype(int) + 3
    man = json.load(open(os.path.join(s.raw_dir, "manifest.json")))
    chans = comet.jobfile_channels(os.path.join(s.raw_dir, "jobfile.xml"))
    af, by_name = chans[chans["name"].str.contains("_AF")], dict(zip(chans["name"], chans["channel"]))

    def image(channel):
        e = man["channels"][str(channel)][str(level)]
        mm = comet.open_level(os.path.join(s.raw_dir, e["file"]), 0, tuple(e["shape"]), tuple(e["tile"]))
        return map_coordinates(read_crop(mm, px0, px1, py0, py1, tuple(e["tile"])), [P[:, 1] - py0, P[:, 0] - px0],
                               order=1).reshape(X.shape)

    def marker(prot):
        c0, c1, wt = comet.af_for(chans, af, by_name[comet.SHARED[prot]])
        return np.clip(image(by_name[comet.SHARED[prot]]) - (1 - wt) * image(c0) - wt * image(c1), 0, None)
    uid, xy, starts, ends = comet.read_boundaries(os.path.join(s.xenium_dir, "cell_boundaries.parquet"))
    inside = np.isin(uid, d.cell_id[win].to_numpy())
    edges = np.arange(0, x.max() + bin_um, bin_um), np.arange(0, y.max() + bin_um, bin_um)
    return {"xenium_only": np.histogram2d(x[~kept], y[~kept], edges)[0],
            "comet": np.histogram2d(x[kept], y[kept], edges)[0], "edges": edges,
            "window": (float(x0), float(y0), window_um), "dapi": image(by_name["DAPI"]),
            "markers": {p: marker(p) for p, _, _ in GLOW},
            "outlines": [xy[a:b] for a, b in zip(starts[inside], ends[inside])], "cells": len(d),
            "comet_cells": int(kept.sum()), "window_cells": int(win.sum()), "window_t_nk": int((win & t_nk).sum()),
            "window_b": int((win & b_cell).sum())}


def glow(dapi, layers):
    """A fluorescence composite on black: DAPI dim, each marker in its own light, the lights adding as light does."""
    lo, hi = np.percentile(dapi, [1, 99.7])
    dark = 1 - 0.35 * np.clip((dapi - lo) / (hi - lo), 0, 1)[..., None] * np.array(matplotlib.colors.to_rgb(NUCLEI))
    for a, color in layers:
        lo, hi = np.percentile(a, [25, 99.5])
        v = np.clip((a - lo) / (hi - lo), 0, 1) ** 0.85
        dark = dark * (1 - v[..., None] * np.array(matplotlib.colors.to_rgb(color)))
    return 1 - dark


def fig_goal(out, g):
    H = 5.2
    fig = plt.figure(figsize=(12, H))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 12), ax.set_ylim(0, H), ax.axis("off")
    # learn: the reference, loose cells each with RNA and antibodies on its surface (a sketch), teaches the model
    ax.text(0.05, 4.98, "AMP synovial CITE-seq", fontsize=15, fontweight="bold", color=REF[0], va="center")
    ax.text(0.05, 4.7, "RNA and 46 surface proteins in each", fontsize=13, color=GREY, va="center")
    ax.text(0.05, 4.45, "of 314,011 cells, from 79 donors", fontsize=13, color=GREY, va="center")
    rng = np.random.default_rng(5)
    cells = [(0.45 + 0.7 * k + 0.35 * (r % 2), 1.15 + 0.68 * r) for r in range(5) for k in range(4 - r % 2)]
    cells = np.array(cells)[np.sort(rng.choice(len(cells), 16, replace=False))] + rng.uniform(-0.07, 0.07, (16, 2))
    for cx, cy in cells:
        ax.add_patch(Circle((cx, cy), 0.16, fc=REF[1], ec=REF[0], lw=1.3, zorder=2))
        for t in rng.uniform(0, 120) + 120 * np.arange(3):
            antibody(ax, cx + 0.16 * np.cos(np.radians(t)), cy + 0.16 * np.sin(np.radians(t)), t, s=0.07,
                     color=REF[0], lw=1.6, solid_capstyle="round", zorder=3)
    ax.text(0.05, 0.5, "cells taken out of the tissue", fontsize=13.5, color=REF[0], style="italic", va="center")
    ax.add_patch(FancyBboxPatch((3.27, 2.2), 1.25, 0.7, boxstyle="round,pad=0,rounding_size=0.16", fc=MODEL[0],
                                ec=MODEL[0], lw=1.8))
    ax.text(3.895, 2.55, "the model", fontsize=15, fontweight="bold", color="white", ha="center", va="center")
    ax.text(3.895, 2.05, "learns protein\nfrom RNA", fontsize=13, color=MODEL[0], ha="center", va="top", linespacing=1.3)
    arrow(ax, (3.04, 2.55), (3.24, 2.55), color=REF[0])
    arrow(ax, (4.55, 2.55), (4.8, 2.55), color=MODEL[0])
    # apply: the Xenium section, every annotated cell, those COMET also measured in slate
    ex, ey = g["edges"]
    oh, top = 3.45, 4.2
    ov = fig.add_axes([4.85 / 12, (top - oh) / H, oh * ex[-1] / ey[-1] / 12, oh / H])
    both = g["xenium_only"] + g["comet"]
    for n, color in ((g["xenium_only"], "#8a8174"), (g["comet"], COMET[0])):
        rgba = np.zeros(n.T.shape + (4,))
        rgba[..., :3] = matplotlib.colors.to_rgb(color)
        rgba[..., 3] = np.clip(n.T / np.percentile(both[both > 0], 95), 0, 1) ** 0.8
        ov.imshow(rgba, extent=(0, ex[-1], ey[-1], 0), interpolation="bilinear", aspect="auto", rasterized=True)
    x0, y0, size = g["window"]
    for ec, lw in (("white", 3.4), (INK, 1.4)):                 # the square, with a halo
        ov.add_patch(Rectangle((x0, y0), size, size, fill=False, ec=ec, lw=lw, zorder=3))
    ov.plot([ex[-1] - 2300, ex[-1] - 300], [ey[-1] - 250] * 2, color=INK, lw=3, solid_capstyle="butt")
    ov.text(ex[-1] - 1300, ey[-1] - 450, "2 mm", fontsize=12, color=INK, ha="center", va="bottom")
    ov.set_xlim(0, ex[-1]), ov.set_ylim(ey[-1], 0), ov.axis("off")
    ax.text(4.85, 4.98, "PsA Xenium section, 1 of 2", fontsize=15, fontweight="bold", color=INK, va="center")
    ax.text(4.85, 4.7, f"RNA in all {g['cells']:,} cells, in place;", fontsize=13, color=GREY, va="center")
    ax.text(4.85, 4.45, f"in slate, {g['comet_cells']:,} cells COMET also imaged", fontsize=13, color=COMET[0],
            va="center")
    for k, ln in enumerate(["goal: all 46 proteins in every cell,", "each with a 90% range"]):
        ax.text(4.85, 0.5 - 0.26 * k, ln, fontsize=14, fontweight="bold", color=MODEL[0], va="center")
    # check: COMET's image of the square, the same cells outlined
    cr = fig.add_axes([8.5 / 12, (top - oh) / H, oh / 12, oh / H])
    cr.imshow(glow(g["dapi"], [(g["markers"][p], c) for p, c, _ in GLOW]), extent=(x0, x0 + size, y0 + size, y0),
              interpolation="lanczos")
    cr.add_collection(LineCollection(g["outlines"], colors="white", linewidths=0.3, alpha=0.12))
    cr.add_patch(FancyBboxPatch((0.02, 0.775), 0.37, 0.205, boxstyle="round,pad=0,rounding_size=0.02",
                                transform=cr.transAxes, fc="black", ec="none", alpha=0.6, zorder=3))
    for k, (p, c, who) in enumerate(GLOW + [("DAPI", NUCLEI, "nuclei")]):
        cr.text(0.045, 0.94 - 0.065 * k, f"{p}  {who}", transform=cr.transAxes, fontsize=12.5, fontweight="bold",
                color=c, va="center", zorder=4)
    cr.plot([x0 + size - 70, x0 + size - 20], [y0 + size - 18] * 2, color="white", lw=3, solid_capstyle="butt")
    cr.text(x0 + size - 45, y0 + size - 26, "50 µm", fontsize=12, color="white", ha="center", va="bottom")
    cr.set_xlim(x0, x0 + size), cr.set_ylim(y0 + size, y0), cr.set_xticks([]), cr.set_yticks([])
    for sp in cr.spines.values():
        sp.set_color(INK)
    for (xa, ya), (xb, yb) in (((x0 + size, y0), (x0, y0)), ((x0 + size, y0 + size), (x0, y0 + size))):
        fig.add_artist(ConnectionPatch((xa, ya), (xb, yb), coordsA=ov.transData, coordsB=cr.transData, color=INK,
                                       lw=0.9, alpha=0.6))
    ax.text(8.5, 4.98, "COMET, same section", fontsize=15, fontweight="bold", color=COMET[0], va="center")
    ax.text(8.5, 4.7, "protein measured in the same cells", fontsize=13, color=GREY, va="center")
    ax.text(8.5, 0.5, "checks 10 of the 46 proteins, cell by cell", fontsize=13.5, color=COMET[0], style="italic",
            va="center")
    note(fig, f"The CITE-seq cells are a sketch. Slide {SLIDE}: COMET at 0.56 µm per pixel, registered to the Xenium "
              "cells;\nCD3 and CD20 with autofluorescence subtracted, each scaled to its own range in the square.",
         x=0.0, ha="left", y=-0.01)
    save(fig, out, "slide1_goal")
    return {"window_um": [round(x0), round(y0), size], "window_cells": g["window_cells"],
            "window_t_nk": g["window_t_nk"], "window_b": g["window_b"], "cells": g["cells"], "comet_cells": g["comet_cells"]}


def model_example(work):
    """Slide 2's example: of the held out CD4 T cells (T cells whose state is named CD4+), the one whose median CD3 and
    CD4 are both nearest the CD4 T cells' medians (the smallest larger relative difference; ties by name), each median
    over its fold's c_i (the model's x_scale). Reads the five folds' obs and stored median and 5th and 95th percentiles
    of x, the fold models' c_i and the cell's RNA counts; not the measured protein or the count checks."""
    import h5py
    import torch
    run_dir = os.path.join(work, f"donor_k5_{RUN}")
    index = lambda g: g[g.attrs["_index"]].asstr()[:]
    folds = []
    for k in range(5):
        unit = torch.load(os.path.join(run_dir, f"fold{k}", "model.pt"), map_location="cpu",
                          weights_only=False)["state"]["x_scale"].numpy()
        with h5py.File(os.path.join(run_dir, f"fold{k}", "predictions.h5ad"), "r") as f:
            o = pd.DataFrame({c: f[f"obs/{c}/categories"].asstr()[:][f[f"obs/{c}/codes"][:]]
                              for c in ("cell_type", "cluster_name", "donor")}, index=index(f["obs"]))
            proteins = list(index(f["var"]))
            assert len(unit) == len(proteins), "the model's proteins differ from the predictions'"
            for key, q in (("cvae_q05", "q05"), ("cvae", "median"), ("cvae_q95", "q95")):
                for _, p in EXAMPLE:
                    o[f"{q} {p}"] = 100 * f[f"obsm/{key}/{p}"][:] / unit[proteins.index(p)]
            args = json.loads(f["uns/args"][()])
        folds.append(o.assign(fold=k))
    a = pd.concat(folds)
    assert a.index.is_unique, "a cell held out in two folds"
    cd4 = a[(a.cell_type == "T cell") & a.cluster_name.str.contains("CD4+", regex=False)]
    med = cd4[["median CD3", "median CD4"]]
    name = (med / med.median() - 1).abs().max(axis=1).sort_index().idxmin()
    cell = cd4.loc[name]
    with h5py.File(os.path.join(work, "ref_panel.h5ad"), "r") as f:
        row = int(np.flatnonzero(index(f["obs"]) == name)[0])
        genes = list(index(f["var"]))
        start, stop = f["X/indptr"][row:row + 2]
        cols, vals = f["X/indices"][start:stop], f["X/data"][start:stop]
    return {"cell": name, "donor": cell.donor, "fold": int(cell.fold), "state": cell.cluster_name,
            "rna": {g: float(vals[cols == genes.index(g)].sum()) for g, _ in EXAMPLE},
            "x_over_c": {p: [float(cell[f"{q} {p}"]) for q in ("q05", "median", "q95")] for _, p in EXAMPLE},
            "cd4_t_medians": med.median().to_dict(), "cd4_t_cells": len(cd4), "genes": len(genes),
            "antibodies": len(proteins), "d": int(args["d"]), "draws": int(args["s_pred"])}


def network(ax, x, y, w, left, right, color, name, formula=None, ghost=False):
    """A network as a trapezoid centered on y, its left edge `left` tall and its right edge `right` tall, with its name
    and formula; a ghost is faint and dotted."""
    ax.add_patch(Polygon([(x, y - left / 2), (x + w, y - right / 2), (x + w, y + right / 2), (x, y + left / 2)],
                         fc="white" if ghost else color[1], ec=MUTED if ghost else color[0], lw=1.5 if ghost else 1.8,
                         ls=(0, (1, 2)) if ghost else "-", alpha=0.7 if ghost else 1, joinstyle="round", zorder=2))
    look = dict(color=MUTED, alpha=0.7) if ghost else dict(color=color[0])
    ax.text(x + w / 2, y + (0.13 if formula else 0), name, fontsize=14, fontweight="bold", ha="center", va="center",
            zorder=3, **look)
    if formula:
        ax.text(x + w / 2, y - 0.15, formula, fontsize=13, ha="center", va="center", zorder=3,
                **(look if ghost else dict(color=INK)))


def antibody(ax, x, y, angle=90.0, s=0.12, **kw):
    """An antibody: a Y from the foot of its stem at (x, y), pointing along angle (degrees)."""
    u = np.array([np.cos(np.radians(angle)), np.sin(np.radians(angle))])
    v = np.array([-u[1], u[0]])
    fork = np.array([x, y]) + s * u
    left, right = fork + 0.75 * s * u + 0.7 * s * v, fork + 0.75 * s * u - 0.7 * s * v
    ax.plot([x, fork[0], left[0]], [y, fork[1], left[1]], **kw)
    ax.plot([fork[0], right[0]], [fork[1], right[1]], **kw)


def antibodies(ax, x, y, ghost=False, n=5, step=0.3, s=0.12):
    """Antibodies, as Ys in a row."""
    kw = dict(color=MUTED if ghost else REF[0], lw=1.6 if ghost else 2.2, alpha=0.7 if ghost else 1, zorder=3,
              ls=(0, (1, 1.8)) if ghost else "-", solid_capstyle="round", dash_capstyle="round")
    for xi in x + step * np.arange(n):
        antibody(ax, xi, y - s, s=s, **kw)


def cloud(ax, c, a, b, color, angle, peak=0.5, n=400):
    """A soft cloud: a translucent glow, darkest in the middle and fading toward its edge, the ellipse of semi-axes a
    and b, drawn thin."""
    r, t = max(a, b), np.deg2rad(angle)
    X, Y = np.meshgrid(np.linspace(-r, r, n), np.linspace(-r, r, n))
    d2 = ((X * np.cos(t) + Y * np.sin(t)) / a) ** 2 + ((Y * np.cos(t) - X * np.sin(t)) / b) ** 2
    rgba = np.zeros((n, n, 4))
    rgba[..., :3] = matplotlib.colors.to_rgb(color)
    rgba[..., 3] = peak * np.exp(-1.4 * d2) * (d2 <= 1)
    ax.imshow(rgba, extent=(c[0] - r, c[0] + r, c[1] - r, c[1] + r), origin="lower", interpolation="bilinear",
              aspect="auto", zorder=2)
    ax.add_patch(Ellipse(c, 2 * a, 2 * b, angle=angle, fc="none", ec=color, lw=1, alpha=0.45, zorder=2))


def edge(c, a, b, angle, toward):
    """Where the ray from the ellipse's center c toward the point `toward` leaves the ellipse."""
    t, d = np.deg2rad(angle), np.subtract(toward, c, dtype=float)
    u = (d[0] * np.cos(t) + d[1] * np.sin(t)) / a, (-d[0] * np.sin(t) + d[1] * np.cos(t)) / b
    return tuple(np.asarray(c) + d / np.hypot(*u))


def model_row(ax, cell, y0, training):
    """One row of slide 2, left to right: the cell's RNA and measured protein, the networks, the cell state plane, the
    decoder and what comes out."""
    up, low, mid = y0 + 1.72, y0 + 0.6, y0 + 1.21          # the RNA line, the protein line, the plane's middle
    title = ax.text(0.15, y0 + 2.88, "Training, on CITE-seq" if training else "Prediction, from RNA alone",
                    fontsize=17, fontweight="bold", color=INK, va="center")
    if not training:                                        # the example is a CITE-seq cell, predicted as on Xenium
        w = title.get_window_extent(ax.figure.canvas.get_renderer()).width * 72 / ax.figure.dpi
        ax.text(0.15, y0 + 2.88, " (as on Xenium)", fontsize=17, color=GREY, va="center",
                transform=offset_copy(ax.transData, fig=ax.figure, x=w, units="points"))
    # the RNA, its bars log(1 + count) as the model reads it, the unit on the top bar's label
    ax.text(0.15, y0 + 2.5, "RNA", fontsize=14, fontweight="bold", color=INK, va="center")
    ax.text(0.15, y0 + 2.28, f"{cell['genes']:,} genes", fontsize=13, color=GREY, va="center")
    ys = up + 0.36 - 0.18 * np.arange(len(EXAMPLE))
    ax.plot([0.9, 0.9], [ys[-1] - 0.09, ys[0] + 0.09], color="#c9ced6", lw=1, zorder=2)
    for i, (yi, (g, _)) in enumerate(zip(ys, EXAMPLE)):
        n = cell["rna"][g]
        ax.text(0.82, yi, g, fontsize=12.5, color=INK, ha="right", va="center")
        ax.barh(yi, 0.55 * np.log1p(n), height=0.12, left=0.9, color=BASE, zorder=3)
        ax.text(0.97 + 0.55 * np.log1p(n), yi, f"{n:.0f}" + ("" if i else " count" + "s" * (n != 1)), fontsize=12.5,
                color=GREY, va="center")
    # the measured protein: on Xenium a ghost, as is the encoder that reads it
    ghost = not training
    faint = dict(color=MUTED, alpha=0.7)
    ax.text(0.15, low + 0.42, "measured protein", fontsize=14, fontweight="bold", va="center",
            **(faint if ghost else dict(color=REF[0])))
    ax.text(0.15, low + 0.2, f"{cell['antibodies']} antibodies", fontsize=13, va="center",
            **(faint if ghost else dict(color=GREY)))
    antibodies(ax, 0.3, low - 0.1, ghost=ghost)
    arrow(ax, (max(1.9, 1.35 + 0.55 * np.log1p(max(cell["rna"].values()))), up), (NET_X - 0.04, up))
    network(ax, NET_X, up, NET_W, 0.9, 0.55, MODEL, "prior network", "p(z | RNA)")
    network(ax, NET_X, low, NET_W, 0.9, 0.55, REF, "encoder", "q(z | RNA, protein)", ghost=ghost)
    if training:                                            # the encoder reads the RNA too
        arrow(ax, (1.75, low - 0.1), (NET_X - 0.04, low - 0.1))
        ax.plot([2.62, 2.62], [up, low + 0.2], color=GREY, lw=2, zorder=1)
        arrow(ax, (2.62, low + 0.2), (NET_X - 0.04, low + 0.2))
    else:
        for i, ln in enumerate(["not available", "on Xenium"]):
            ax.text(2.25, low + 0.1 - 0.22 * i, ln, fontsize=13, color=GREY, style="italic", ha="center", va="center")
    # the cell state plane, with p: wide where RNA can't tell cells apart
    x0, x1 = PLANE
    ax.add_patch(FancyBboxPatch((x0, y0 + 0.12), x1 - x0, 2.18, boxstyle="round,pad=0,rounding_size=0.14",
                                fc="#f7f8fa", ec="#d5dae0", lw=1.2, zorder=1))
    c, a, b, ang = (x0 + CLOUD["dx"], mid + CLOUD["dy"]), CLOUD["a"], CLOUD["b"], CLOUD["angle"]
    cloud(ax, c, a, b, MODEL[0], ang)
    arrow(ax, (NET_X + NET_W + 0.04, up), edge(c, a, b, ang, (NET_X + NET_W, up)))
    px, py = edge(c, a, b, ang, (c[0] - 1, c[1] + 1))
    ax.text(px - 0.04, py + 0.04, "p", fontsize=18, fontweight="bold", style="italic", color=MODEL[0], ha="right",
            va="bottom", zorder=5, path_effects=[patheffects.withStroke(linewidth=4, foreground="#f7f8fa")])
    if training:
        ax.text(x0, y0 + 2.5, f"cell state (2 of {cell['d']} dimensions)", fontsize=13, color=INK, va="center")
        qc, qa, qb = (c[0] + 0.32, c[1] - 0.14), 0.24, 0.15
        cloud(ax, qc, qa, qb, REF[0], ang, peak=0.8, n=200)
        ax.text(qc[0] + 0.3, qc[1] - 0.12, "q", fontsize=16, fontweight="bold", style="italic", color=REF[0],
                va="center")
        arrow(ax, (NET_X + NET_W + 0.04, low), edge(qc, qa, qb, ang, (NET_X + NET_W, low)))
        start = edge(c, a, b, ang, (c[0] - 0.2, c[1] + 1))
        ax.add_patch(FancyArrowPatch(start, edge(qc, qa, qb, ang, (qc[0] - 0.2, qc[1] + 1)),
                                     connectionstyle="arc3,rad=0.35", arrowstyle="-|>,head_length=6,head_width=4",
                                     color=GREY, lw=1.4, shrinkA=0, shrinkB=2, zorder=4))
        ax.text((x0 + x1) / 2, y0 + 0.3, "training pulls p toward q", fontsize=12.5, color=GREY, style="italic",
                ha="center", va="center")
        arrow(ax, edge(qc, qa, qb, ang, (DEC_X, mid)), (DEC_X - 0.04, mid))
    else:
        t = np.deg2rad(ang)
        z = np.random.default_rng(2).standard_normal((cell["draws"], 2)) * (a / 2.45, b / 2.45)   # clears the p label
        ax.scatter(c[0] + z[:, 0] * np.cos(t) - z[:, 1] * np.sin(t), c[1] + z[:, 0] * np.sin(t) + z[:, 1] * np.cos(t),
                   s=13, color=MODEL[0], edgecolor="white", lw=0.5, zorder=3)
        ax.text(x0, y0 + 2.62, "wide where RNA can't tell cells apart:", fontsize=13.5, color=INK, va="center")
        ax.text(x0, y0 + 2.4, "this is the uncertainty", fontsize=13.5, color=INK, fontweight="bold", va="center")
        tip = edge(c, a, b, ang, (c[0] + 0.5, c[1] + 1))
        ax.plot([x0 + 2.05, tip[0]], [y0 + 2.38, tip[1]], color=GREY, lw=1.2, zorder=4)
        ax.scatter([tip[0]], [tip[1]], s=14, color=GREY, zorder=4)
        arrow(ax, edge(c, a, b, ang, (DEC_X, mid)), (DEC_X - 0.04, mid))
    network(ax, DEC_X, mid, DEC_W, 0.5, 0.95, MODEL, "decoder")
    arrow(ax, (DEC_X + DEC_W + 0.04, mid), (OUT_X - 0.04, mid))
    if training:
        ax.add_patch(FancyBboxPatch((OUT_X, mid - 0.27), 1.25, 0.54, boxstyle="round,pad=0,rounding_size=0.12",
                                    fc=MODEL[1], ec=MODEL[0], lw=1.8, zorder=2))
        ax.text(OUT_X + 0.625, mid, f"{cell['antibodies']} proteins", fontsize=14, fontweight="bold", color=MODEL[0],
                ha="center", va="center", zorder=3)
        arrow(ax, (OUT_X + 1.29, mid), (OUT_X + 1.47, mid))
        ax.text(OUT_X + 1.52, mid + 0.12, "compared with the", fontsize=12.5, color=INK, va="center")
        ax.text(OUT_X + 1.52, mid - 0.12, "measured counts", fontsize=12.5, color=REF[0], fontweight="bold",
                va="center")
        return
    # five of the proteins: the median and 90% range over the draws, as % of each protein's high level
    lo_x, hi_x = OUT_X + 0.55, 11.7
    at = lambda v: lo_x + (hi_x - lo_x) * v / 100
    ys = mid + 0.78 - 0.3 * np.arange(len(EXAMPLE))
    base = ys[-1] - 0.24
    for v in (0, 50, 100):
        ax.plot([at(v)] * 2, [base, ys[0] + 0.16], color=GRID, lw=1, zorder=1)
        ax.text(at(v), base - 0.14, f"{v}", fontsize=12.5, color=GREY, ha="center", va="center")
    ax.plot([at(0), at(100)], [base, base], color="#c9ced6", lw=1, zorder=1)
    ax.text((lo_x + hi_x) / 2, base - 0.38, "% of the protein's high level ($c_i$)", fontsize=13, color=GREY,
            ha="center", va="center")
    for yi, (_, p) in zip(ys, EXAMPLE):
        q05, m, q95 = cell["x_over_c"][p]
        ax.text(lo_x - 0.12, yi, p, fontsize=13, color=INK, ha="right", va="center")
        ax.plot([at(q05), at(q95)], [yi, yi], color=MODEL[0], lw=5, alpha=0.35, solid_capstyle="butt", zorder=2)
        ax.scatter([at(m)], [yi], s=90, color=MODEL[0], edgecolor="white", lw=1.4, zorder=3)
    ly = ys[0] + 0.33
    ax.scatter([lo_x + 0.06], [ly], s=60, color=MODEL[0], edgecolor="white", lw=1.2, zorder=3)
    ax.text(lo_x + 0.17, ly, "median", fontsize=12.5, color=GREY, va="center")
    ax.plot([lo_x + 0.95, lo_x + 1.25], [ly, ly], color=MODEL[0], lw=5, alpha=0.35, solid_capstyle="butt")
    ax.text(lo_x + 1.33, ly, "90% range", fontsize=12.5, color=GREY, va="center")


def fig_model(out, cell):
    """Slide 2 in two frames on one 16:9 canvas: a, the training row alone (the prediction row's space kept); b, both."""
    with matplotlib.rc_context({"mathtext.fontset": "custom", "mathtext.rm": "Arial", "mathtext.it": "Arial:italic"}):
        for frame, both in (("a", False), ("b", True)):
            fig = plt.figure(figsize=(12, 6.75))
            ax = fig.add_axes([0, 0, 1, 1])
            ax.set_xlim(0, 12), ax.set_ylim(0, 6.75), ax.axis("off")
            model_row(ax, cell, TRAIN_Y, training=True)
            if both:
                model_row(ax, cell, PREDICT_Y, training=False)
            ax.set_xlim(0, 12), ax.set_ylim(0, 6.75)
            note(fig, "Expected counts include background, the cell's depth and its sample's scale.\n"
                      f"Example: a held out CD4 T cell (donor {cell['donor']}, fold {cell['fold']}). Its RNA counts and "
                      "predicted ranges are real, from Alpine's held out predictions; the clouds are a sketch.",
                 x=0.0125, ha="left", y=0.07)
            save(fig, out, f"slide2_model_{frame}", tight=False)


def fig_status(out):
    cols = [("Stage A", "on clean CITE-seq", 0.05, 3.4,
             [("done on Alpine", "built"), ("range calibration:\npassed on held out\ndonors", "built"),
              ("ranges for the\nXenium slides", "to")]),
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
    used = {kind for *_, items in cols for _, kind in items}          # the key lists only the states a box uses
    keys = [patch for kind, patch in (("built", Patch(fc=MODEL[1], ec=MODEL[0], label="built")),
                                      ("progress", Patch(fc=VALID[1], ec=VALID[0], label="in progress")),
                                      ("to", Patch(fc="white", ec=MUTED, ls=(0, (4, 3)), label="to build")))
            if kind in used]
    ax.legend(handles=keys, loc="upper left", bbox_to_anchor=(0.0, 0.02), ncol=len(keys), frameon=False, fontsize=13.5,
              labelcolor=GREY)
    note(fig, "As of 2026-11-05: the architecture document (2026-11-02), notes/conformal_calibration.md and the README's "
              "conformal record with its result")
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


def accuracy_panels(a1, a2, e, head=1.0, label_gap=0.42, wrap=False):
    """Slide 4's accuracy on two axes sharing y: each cell type's median over its expressed proteins (a1), and on the
    pairs whose protein has its own gene on the panel, the model against that gene's RNA (a2). head is the room above
    the top row and label_gap the a2 labels' height above it, both in rows; wrap puts each subtitle on two lines.
    Returns the numbers."""
    sep = "\n" if wrap else " "
    allm = e.groupby("cell_type").spearman.median()
    own = e.dropna(subset=["rna"])
    om, orna = own.groupby("cell_type").spearman.median(), own.groupby("cell_type").rna.median()
    ahead = int((own.spearman > own.rna).sum())
    order = allm.sort_values().index.tolist()                   # best at the top
    yt = np.arange(len(order)) + 1.3                            # the cell types, above the summary row at 0
    a1.barh(yt, [allm[t] for t in order], height=0.58, color=MODEL[0], zorder=3)
    a1.barh([0], [allm.median()], height=0.58, color=MODEL[0], alpha=0.55, zorder=3)
    for yi, v, bold in list(zip(yt, [allm[t] for t in order], [False] * len(order))) + [(0, allm.median(), True)]:
        a1.text(v + 0.012, yi, f"{v:.2f}", va="center", fontsize=14, color=INK, fontweight="bold" if bold else "normal")
    heading(a1, "How well the model ranks cells", f"each cell type's median over its{sep}expressed proteins ({len(e)} in all)")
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
    a2.text(orna[order[-1]] + 0.015, top + label_gap, "the gene's RNA alone", ha="right", va="bottom", fontsize=12.5,
            color=GREY)
    a2.text(om[order[-1]] - 0.015, top + label_gap, "the model", ha="left", va="bottom", fontsize=12.5, color=MODEL[0],
            fontweight="bold")
    heading(a2, "Against each protein's own gene",
            f"the {len(own)} whose gene is on the panel;{sep}the model is ahead in {ahead}")
    for ax in (a1, a2):
        ax.axhline(0.65, color="#c9ced6", lw=1, zorder=1)
        ax.set_xlim(0, 0.75), ax.set_ylim(-0.6, top + head)
        ax.set_xticks([0, 0.2, 0.4, 0.6])
        ax.set_xlabel(RHO, fontsize=13, color=GREY, labelpad=8)
        style(ax, grid="x")
        ax.spines["left"].set_visible(False)
    a1.set_yticks([0] + list(yt), ["median of the six"] + order, fontsize=14, color=INK)
    a1.get_yticklabels()[0].set_fontweight("bold")
    return {"all_expressed_by_type": allm.round(3).to_dict(), "median_over_types": round(float(allm.median()), 3),
            "own_model_by_type": om.round(3).to_dict(), "own_rna_by_type": orna.round(3).to_dict(), "own_pairs": len(own),
            "own_model_median": round(float(om.median()), 3), "own_rna_median": round(float(orna.median()), 3),
            "model_ahead": ahead, "expressed": len(e)}


def fig_accuracy(out, e, n_donors, n_cells):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 5.8), sharey=True, gridspec_kw={"wspace": 0.16})
    facts = accuracy_panels(a1, a2, e)
    note(fig, f"Spearman \u03c1: 0 means the prediction is unrelated to the measured protein; 1 means cells come out in "
              f"the measured order.\n{n_donors} held out donors, {n_cells:,} cells. Preliminary: the official table is "
              "not yet run.", x=0.0, ha="left")
    save(fig, out, "slide4_accuracy")
    return facts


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


def near_zero_panel(ax, x):
    """Slide 4's inner x check on one axis: per sequencing pool and antibody, the median prediction in the floor cells
    over c_i (x_check_inner.csv's rows, x), against 5%. Returns which checks stay at or under it."""
    v = 100 * x.median_x_over_unit
    ok = x.at_most_5pct.to_numpy()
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
    return ok


def fig_near_zero(out, inner):
    x = pd.read_csv(os.path.join(inner, "x_check_inner.csv"))
    fig, ax = plt.subplots(figsize=(12, 3.9))
    ok = near_zero_panel(ax, x)
    note(fig, "Validation donors (31), from Alpine's inner checks. High level: the protein's 95th percentile per unit "
              "depth in the fold's training cells.", y=-0.1)
    save(fig, out, "slide4_near_zero")
    return {"at_most_5pct": int(ok.sum()), "checks": len(x)}


def fig_stage_a(out, e, n_donors, n_cells, inner):
    """Slide 4 in one figure: the accuracy panels above (held out donors) and the inner x check below (validation
    donors), on slide4_accuracy's and slide4_near_zero's columns, each row tagged with its donors."""
    W, H = 12, 6.6
    fig = plt.figure(figsize=(W, H))
    a1 = fig.add_axes([1.5 / W, 3.4 / H, 3.8 / W, 2.6 / H])
    a2 = fig.add_axes([6.55 / W, 3.4 / H, 3.8 / W, 2.6 / H], sharey=a1)
    accuracy_panels(a1, a2, e, head=1.25, label_gap=0.62, wrap=True)
    a2.tick_params(labelleft=False)
    x = pd.read_csv(os.path.join(inner, "x_check_inner.csv"))
    n_valid = len(pd.read_csv(os.path.join(inner, "donors_inner.csv")))
    b = fig.add_axes([1.5 / W, 0.85 / H, 8.85 / W, 1.05 / H])
    near_zero_panel(b, x)
    for ax, tag, color in ((a2, f"{n_donors} held out donors", MODEL[0]), (b, f"{n_valid} validation donors", VALID[0])):
        ax.annotate(tag, xy=(12.2 / W, 1), xycoords=(fig.transFigure, "axes fraction"),         # on the title line
                    xytext=(0, 34 + 16 * (ax is a2)), textcoords="offset points", fontsize=13, fontweight="bold",
                    color=color, ha="right", va="baseline")
    note(fig, f"Above: {n_cells:,} cells; preliminary, the official table is not yet run. Spearman \u03c1: 0 means "
              "unrelated to the measured protein; 1, cells in the measured order.\nBelow: Alpine's inner checks. High "
              "level: the protein's 95th percentile per unit depth in the fold's training cells.", x=0.0, ha="left",
         y=-0.01)
    save(fig, out, "slide4_stage_a")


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


SIM = "#e9e4dc"                                     # slide 6: the range simulated from the model
DOT = "#8a8174"                                     # slide 6: the other validation donors
PCT = "donor's typical percentile\n(50 = on target),\n{}"


def donor_dots(ax, x, y, donors, up, down):
    """Slide 6's validation donors: the three largest shifts each way as wine triangles, the rest as warm gray dots."""
    x, y, donors = np.asarray(x, dtype=float), np.asarray(y, dtype=float), np.asarray(donors)
    rest = ~np.isin(donors, list(up) + list(down))
    ax.scatter(x[rest], y[rest], s=60, color=DOT, edgecolor="white", lw=1.2, zorder=3)
    for group, marker in ((up, "^"), (down, "v")):
        m = np.isin(donors, list(group))
        ax.scatter(x[m], y[m], s=125, marker=marker, color=SHORT[0], edgecolor="white", lw=1.2, zorder=4)


def fig_donor_effect(out, inner, work):
    """Slide 6: the donor effect, panels A, B, C and F of figures/donor_effect.py (F lettered D) in this set's style.
    A shift is where a donor's median cell falls in its prediction, as a percentile: 50 + 100 x its mean PIT shift."""
    from scipy.stats import spearmanr
    dn = pd.read_csv(os.path.join(inner, "donors_inner.csv")).set_index("donor")
    check = os.path.join(work, f"debug_donor_effect_{RUN}")
    t = pd.read_csv(os.path.join(check, "donors.csv")).set_index("donor")
    summ = json.load(open(os.path.join(check, "summary.json")))
    rep = pd.read_csv(os.path.join(check, "repeat_samples.csv"))
    assert np.allclose(t.mean_shift.reindex(dn.index), dn.mean_shift), "the check's table is not this run's"
    pct = lambda v: 50 + 100 * np.asarray(v, dtype=float)
    up, down = dn.mean_shift.nlargest(3).index, dn.mean_shift.nsmallest(3).index
    W, H = 12, 8.5
    fig = plt.figure(figsize=(W, H))
    cols, w = (1.35, 7.4), 4.3
    a, b, c, d = (fig.add_axes([x / W, y / H, w / W, h / H]) for y, h in ((5.1, 2.3), (1.0, 2.55)) for x in cols)

    def band(ax, col):
        ax.axhspan(*pct([dn[f"{col}_null"].min(), dn[f"{col}_null"].max()]), color=SIM, lw=0, zorder=0.6)
        ax.axhline(50, color="#a9a196", lw=1.2, zorder=1)

    # A: measured against simulated from the model, the same jitter as the PI's figure
    band(a, "mean_shift")
    rng = np.random.default_rng(3)
    both = pct(dn[["mean_shift", "mean_shift_null"]].to_numpy())
    y_lo, y_hi = both.min() - 9, both.max() + 4
    for k, col in enumerate(("mean_shift", "mean_shift_null")):
        y = pct(dn[col])
        x = k + rng.uniform(-0.16, 0.16, len(y))
        if k == 0:
            donor_dots(a, x, y, dn.index, up, down)
        else:
            a.scatter(x, y, s=60, facecolor="white", edgecolor=DOT, lw=1.6, zorder=3)
        a.text(k, y_lo + 2.5, f"SD {np.std(y, ddof=1):.1f}", ha="center", fontsize=13, color=INK)
    a.set_xticks([0, 1], ["measured", "simulated from the model"])
    a.set_xlim(-0.6, 1.6), a.set_ylim(y_lo, y_hi)
    style(a)
    a.set_ylabel(PCT.format("proteins it makes"), fontsize=12.5, color=GREY)
    heading(a, "A  Donors spread more than chance")
    # B and C: the shifts against the donor's antibody depth factor
    dep = t.depth_factor.reindex(dn.index).to_numpy()
    x_lo, x_hi = dep.min() / 1.12, dep.max() * 1.07
    ticks = [v for v in (0.5, 0.6, 0.7, 0.8, 1.0, 1.2, 1.5, 2.0) if x_lo < v < x_hi]
    for ax, col, title, made in ((b, "unexpressed_mean_shift", "B  Background shift tracks depth",
                                  "proteins the cell\ntype doesn't make"),
                                 (c, "mean_shift", "C  Expressed shift doesn't track depth", "proteins it makes")):
        y = pct(dn[col])
        band(ax, col)
        donor_dots(ax, dep, y, dn.index, up, down)
        ax.set_xscale("log")
        ax.set_xticks(ticks, [f"{v:g}" for v in ticks])
        ax.minorticks_off()
        ax.set_xlim(x_lo, x_hi), ax.set_ylim(y.min() - 4, y.max() + 6)
        if col == "mean_shift":
            line = summ["line_log_depth_factor"]
            xs = np.linspace(x_lo, x_hi, 50)
            ax.plot(xs, pct(line["intercept"] + line["slope"] * np.log(xs)), color=GREY, lw=2.4,
                    solid_capstyle="round", zorder=2)
        rho = spearmanr(y, dep)[0]
        right = col == "mean_shift"
        ax.text(0.98 if right else 0.02, 0.95, f"Spearman {rho:+.2f}".replace("-", "\u2212"), transform=ax.transAxes,
                ha="right" if right else "left", va="top", fontsize=13.5, fontweight="bold", color=INK)
        style(ax, grid="both")
        ax.set_ylabel(PCT.format(made) if made.count("\n") == 0 else
                      "donor's typical percentile\n(50 = on target), proteins the\ncell type doesn't make",
                      fontsize=12.5, color=GREY)
        ax.set_xlabel("donor's antibody depth factor\n(low = less background binding)", fontsize=12.5, color=GREY,
                      labelpad=6)
        heading(ax, title)
    # D: the repeat biopsies as dumbbells, each donor's original and repeat sample (medians over the folds that train
    # both), and below them a gray one for two random training samples of a fold, the median gap
    order = ["300-0251", "300-0462", "300-0464"]
    assert set(order) == set(rep.donor), "the repeat biopsies' donors changed"
    gamma = np.exp(rep.log_gamma.to_numpy())
    g_lo, g_hi = gamma.min() / 1.06, gamma.max() * 1.06
    d.set_xscale("log")
    d.axvline(1, color="#a9a196", lw=1.3, ls=(0, (4, 3)), zorder=1)
    for yi, donor in zip((3, 2, 1), order):
        g = rep[rep.donor == donor]
        mid = np.exp(g.groupby("sample").log_gamma.median())
        pool = g.groupby("sample")["pool"].first().astype(str)
        o, r = mid[pool == "1"].iloc[0], mid[pool == "2"].iloc[0]
        d.plot([o, r], [yi, yi], color="#cdbfe9", lw=5, solid_capstyle="round", zorder=2)
        d.scatter([o], [yi], s=130, color=REF[0], edgecolor="white", lw=1.5, zorder=3)
        d.scatter([r], [yi], s=130, facecolor="white", edgecolor=REF[0], lw=2.4, zorder=3)
    fold = float(np.exp(np.median(list(summ["median_gap_two_training_samples_by_fold"].values()))))
    lo, hi = fold ** -0.5, fold ** 0.5
    d.axhline(0.5, color=GRID, lw=1.2, zorder=0)
    d.plot([lo, hi], [0, 0], color="#d5d0c8", lw=5, solid_capstyle="round", zorder=2)
    d.scatter([lo, hi], [0, 0], s=90, color=BASE, edgecolor="white", lw=1.5, zorder=3)
    d.text(hi * 1.06, 0, f"about {fold:.1f} times apart\nat the median", fontsize=12, color=GREY, va="center",
           linespacing=1.25)
    fticks = [v for v in (0.75, 1.0, 1.25, 1.5, 1.75) if g_lo < v < g_hi]
    d.set_xticks(fticks, [f"\u00d7{v:g}" for v in fticks])
    d.minorticks_off()
    d.set_xlim(g_lo, g_hi), d.set_ylim(-0.6, 3.6)
    d.set_yticks([3, 2, 1, 0], order + ["two random\ntraining samples"], fontsize=13, color=INK)
    d.get_yticklabels()[-1].set_color(GREY)
    style(d, grid="x")
    d.tick_params(axis="y", labelsize=13)
    d.spines["left"].set_visible(False)
    d.set_xlabel("sample's overall protein level (\u00d71 = average)", fontsize=12.5, color=GREY, labelpad=6)
    heading(d, "D  Repeat biopsies")
    fig.legend(handles=[Line2D([], [], marker="^", ls="", ms=11, color=SHORT[0], mec="white",
                               label="the three largest upward shifts"),
                        Line2D([], [], marker="v", ls="", ms=11, color=SHORT[0], mec="white",
                               label="the three largest downward shifts"),
                        dot(DOT, f"the other {len(dn) - 6} validation donors", ms=9),
                        Patch(fc=SIM, ec="none", label="simulated from the model"),
                        dot(REF[0], "original biopsy, pool 1", ms=10), dot(REF[0], "repeat biopsy, pool 2", ms=10,
                                                                           mfc="white")],
               loc="upper left", bbox_to_anchor=(0.1 / W, 1.0), ncol=3, frameon=False, fontsize=13, labelcolor=GREY,
               handletextpad=0.4, columnspacing=2.0)
    note(fig, f"{len(dn)} validation donors. Shifts from Alpine's inner checks; the depth comparison and the repeat "
              "biopsies computed on a laptop from Alpine's files.", x=0.0, ha="left", y=-0.005)
    save(fig, out, "slide6_donor_effect")


def fig_plan(out, contest):
    """Slide 7, the fix: the donors' roles; cutoffs moving both ways, on invented cells; and Alpine's contest: each
    validation donor's coverage under the chosen version, a dot per donor."""
    W, H = 12, 6.5
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W), ax.set_ylim(0, H), ax.axis("off")
    # the donors' roles; validation donors are scored one at a time against cutoffs fit on the other 26
    d = pd.read_csv(os.path.join(contest, "donors.csv"))
    summary = json.load(open(os.path.join(contest, "summary.json")))
    assert summary["stage"] == "contest" and summary["device"] == "cuda", "not Alpine's contest"
    pick, n = summary["pick"], d.donor.nunique()
    box(ax, 0.1, 4.25, 2.85, 2.05, REF, ["Training donors", "58 per fold", "fit the model only"], size=14)
    ax.add_patch(FancyBboxPatch((3.45, 4.25), 4.75, 2.05, boxstyle="round,pad=0,rounding_size=0.18", fc=VALID[1],
                                ec=VALID[0], lw=1.8, zorder=2))
    ax.text(3.71, 5.88, f"Validation donors, {n} RA", fontsize=16, fontweight="bold", color=VALID[0], va="center")
    ax.text(3.71, 5.42, f"each scored by cutoffs fit on the other {n - 1}", fontsize=14, color=INK, va="center")
    for k in range(n):
        ax.add_patch(Rectangle((3.71 + 0.155 * k, 4.9), 0.115, 0.17, fc="white" if k == 4 else VALID[0], ec=VALID[0],
                               lw=1.4, zorder=3))
    ax.text(3.71 + 0.155 * 4 + 0.0575, 4.82, "scored", fontsize=11.5, color=VALID[0], ha="center", va="top")
    ax.text(3.71, 4.47, "4 versions compete; the rule was fixed first", fontsize=14, color=INK, va="center")
    box(ax, 8.7, 4.25, 3.2, 2.05, MODEL, ["Held out donors, 43", "never used to set", "the ranges"], size=14)
    arrow(ax, (3.0, 5.275), (3.4, 5.275), color=GREY)
    arrow(ax, (8.25, 5.275), (8.65, 5.275), color=GREY)
    # the idea, on invented cells: one pair's range falls short and is widened, another's is too wide and narrowed
    il = fig.add_axes([1.75 / W, 0.95 / H, 3.3 / W, 2.1 / H])
    z = np.random.default_rng(7).standard_normal((2, 60))
    for row, (zr, inside, words) in enumerate(zip(z, (59, 47), ("too many inside", "too few inside"))):
        u = zr / np.sort(np.abs(zr))[inside - 1] * 0.999          # the model's 90% range holds `inside` of 60
        k = np.sort(np.abs(u))[53] * 1.001                        # the calibrated cutoffs hold 54 of 60, 90%
        y = row + np.random.default_rng(row).uniform(-0.22, 0.22, len(u))
        il.add_patch(Rectangle((-1, row - 0.36), 2, 0.72, fc="#ebe7e1", ec="none", zorder=0))
        for sgn in (-1, 1):
            il.plot([sgn * k] * 2, [row - 0.4, row + 0.4], color=VALID[0], lw=2.2, zorder=2)
            il.add_patch(FancyArrowPatch((sgn * 1, row + 0.47), (sgn * k, row + 0.47), arrowstyle="-|>,head_length=5,"
                                         "head_width=3.5", color=VALID[0], lw=1.4, shrinkA=0, shrinkB=0, zorder=3))
        held = np.abs(u) <= k
        il.scatter(u[held], y[held], s=16, color=GREY, lw=0, zorder=3)
        il.scatter(u[~held], y[~held], s=18, facecolor="white", edgecolor=GREY, lw=1, zorder=3)
        il.text(2.3, row, f"{words}\n\u2192 90%", fontsize=13, color=VALID[0], fontweight="bold", va="center",
                ha="left", linespacing=1.25)
    il.set_xlim(-2.2, 2.2), il.set_ylim(-0.55, 1.62)
    il.set_yticks([0, 1], ["too wide:\nnarrowed", "falls short:\nwidened"], fontsize=13, color=INK)
    il.set_xticks([-1.6, 0, 1.6], ["lower than\npredicted", "predicted", "higher than\npredicted"], fontsize=12.5)
    il.set_xlabel("where each cell's measured value falls in its range", fontsize=13, color=GREY, labelpad=6)
    style(il, grid=None)
    il.spines["left"].set_visible(False)
    heading(il, "Move the cutoffs until 90% land inside",
            "invented cells; shaded: the model's 90% range;\nlines: the calibrated cutoffs")
    # the check: after calibration, each validation donor's share of cells inside, a dot at its own value,
    # stacked only where dots would touch (gap: a dot's width in points of %); the promise is 90% on average over donors
    lw_in = 4.05
    lc = fig.add_axes([7.8 / W, 0.95 / H, lw_in / W, 2.1 / H])
    cov = d[d.entry == pick].set_index("donor").coverage_expressed * 100
    xs, ys, gap = cov.to_numpy(), np.zeros(len(cov)), (np.sqrt(100) + 1) / 72 / (lw_in / 40)
    for i in np.argsort(xs):
        level = 0.5
        while any(abs(xs[i] - xs[j]) < gap and ys[j] == level for j in np.flatnonzero(ys)):
            level += 1
        ys[i] = level
    worst = int(np.argmin(xs))
    lc.plot([90, 90], [0, 9.4], color=GREY, lw=1.4, ls=(0, (4, 3)), zorder=1)
    lc.scatter(xs, ys, s=100, c=[SHORT[0] if i == worst else VALID[0] for i in range(len(cov))], edgecolor="white",
               lw=1, zorder=3)
    lc.annotate(f"worst donor {cov.iloc[worst]:.0f}%", xy=(xs[worst], ys[worst]), xytext=(0, 11),
                textcoords="offset points", fontsize=12.5, color=SHORT[0], ha="center", va="bottom")
    lc.text(90, 11.8, "the promise,\non average over donors", fontsize=12, color=GREY, ha="center", va="top",
            linespacing=1.2)
    lc.text(60.5, 11.8, "each dot:\none validation donor", fontsize=12.5, color=GREY, va="top", linespacing=1.2)
    lc.set_xlim(60, 100), lc.set_ylim(0, 12)
    lc.set_xticks([60, 70, 80, 90, 100]), lc.set_yticks([])
    lc.set_xlabel("% of the donor's cells inside the calibrated range", fontsize=13, color=GREY, labelpad=6)
    style(lc, grid=None)
    lc.spines["left"].set_visible(False)
    w = summary["width_ratio_median_expressed"][pick]
    heading(lc, "Check",
            f"pooling donors with equal weight meets all four\ncriteria; ranges {w - 1:.0%} wider at the median")
    note(fig, "Left: invented cells. Right: the contest on the cluster (Alpine, 2026-11-05; "
              "notes/conformal_calibration.md).\nEach donor over its cell types' expressed proteins. The promise holds "
              "on average over donors, not for every donor.", x=0.0, ha="left", y=-0.005)
    save(fig, out, "slide7_plan")
    return {"pick": pick, "width_ratio": round(w, 3), "worst_donor": round(float(cov.iloc[worst]), 1), "donors": n,
            "median_donor": round(float(cov.median()), 1), "donors_in_target": int(cov.between(85, 95).sum())}


STAGE_A = os.path.join(os.path.dirname(HERE), "results", "phase1_cvae")
DEPTH_BINS = ["under 100", "100 to 249", "250 to 499", "500 and over"]      # depth_bins.csv's bins
SLIDES = ["100153F1S", "PSRGEN_051_023PA4"]
LABEL_BOX = dict(boxstyle="round,pad=0.12", fc="white", ec="none")   # keeps a value label clear of the lines


def fmt(v, n=3, sign=False):
    """v rounded once, half away from zero, from its stored value, with a true minus sign."""
    from decimal import ROUND_HALF_UP, Decimal
    s = str(Decimal(repr(float(v))).quantize(Decimal(10) ** -n, rounding=ROUND_HALF_UP))
    return "−" + s[1:] if s.startswith("-") else ("+" if sign else "") + s


def stage_a_levels(folder):
    """One comparison from Alpine's committed tables (results/phase1_cvae/<folder>/): each method's median within cell
    type Spearman over the type's expressed proteins (spearman_by_type.csv), checked against noninferiority.csv's
    differences, and noninferiority.csv's pooled row."""
    d = os.path.join(STAGE_A, folder)
    s = pd.read_csv(os.path.join(d, "spearman_by_type.csv"))
    t = (s[s.expressed_in_type & s.method.isin(["cvae", "totalvi"])].groupby(["cell_type", "method"]).spearman.median()
         .unstack())
    ni = pd.read_csv(os.path.join(d, "noninferiority.csv"))
    diff = ni[ni.test == "cell type"].set_index("cell_type").difference
    assert np.allclose((t.cvae - t.totalvi).reindex(diff.index), diff, rtol=0, atol=1e-12), f"{folder}: levels differ"
    return t, ni[ni.test == "pooled"].iloc[0]


def thinned_medians():
    """Each slide's median panel counts per cell before and after thinning, per fold, from the model's thinned runs'
    committed logs (results/phase1_cvae/logs/)."""
    import glob
    import re
    out = {}
    for f in sorted(glob.glob(os.path.join(STAGE_A, "logs", "synatlas_p1_cvae_3561676[01]_[0-4].out"))):
        for m in re.finditer(r"thinned held out RNA to (\S+): median counts (\d+) -> (\d+)", open(f).read()):
            out.setdefault(m.group(1), []).append((int(m.group(2)), int(m.group(3))))
    assert sorted(out) == SLIDES and all(len(v) == 5 for v in out.values()), "a thinned fold's log is missing"
    return out


def fig_results_heldout(out):
    t, pooled = stage_a_levels(f"compare_inner_{RUN}")
    _, p1 = stage_a_levels(f"compare_{RUN}")
    order = t.cvae.sort_values().index.tolist()                   # best at the top
    fig = plt.figure(figsize=(12, 6.1))
    ax = fig.add_axes([0.16, 0.13, 0.5, 0.64])
    ins = fig.add_axes([0.76, 0.3, 0.22, 0.26])
    yt = np.arange(len(order)) + 1.3                             # the cell types, above the summary row at 0
    ax.axhspan(-0.55, 0.55, color=MODEL[1], lw=0, zorder=0)      # the highlight: the median of the six
    rows = [(yi, t.totalvi[c], t.cvae[c], False) for yi, c in zip(yt, order)]
    rows.append((0, t.totalvi.median(), t.cvae.median(), True))
    for yi, b, m, bold in rows:
        ax.plot([b, m], [yi, yi], color="#d5dae0", lw=4, solid_capstyle="round", zorder=2)
        ax.scatter([b], [yi], s=170, color=BASE, edgecolor="white", lw=1.6, zorder=3)
        ax.scatter([m], [yi], s=170, color=MODEL[0], edgecolor="white", lw=1.6, zorder=4)
        if abs(m - b) < 0.008:                                    # the dots overlap: totalVI as a ring around the model
            ax.scatter([b], [yi], s=330, facecolor="none", edgecolor=BASE, lw=2.4, zorder=5)
        (lv, lc), (rv, rc) = sorted([(b, GREY), (m, INK)], key=lambda p: p[0])
        off = 0.013 if abs(m - b) < 0.008 else 0.008             # clear of the ring
        ax.text(lv - off, yi, fmt(lv), va="center", ha="right", fontsize=13, color=lc,
                fontweight="bold" if bold else "normal")
        ax.text(rv + off, yi, fmt(rv), va="center", ha="left", fontsize=13, color=rc,
                fontweight="bold" if bold else "normal")
    top = order[-1]
    ax.text(t.totalvi[top] - 0.008, yt[-1] + 0.5, "totalVI", ha="right", va="bottom", fontsize=12.5, color=GREY)
    ax.text(t.cvae[top] + 0.008, yt[-1] + 0.5, "the model", ha="left", va="bottom", fontsize=12.5, color=MODEL[0],
            fontweight="bold")
    ax.axhline(0.65, color="#c9ced6", lw=1, zorder=1)
    ax.set_xlim(0.3, 0.67), ax.set_ylim(-0.6, yt[-1] + 1.0)
    ax.set_xticks([0.3, 0.4, 0.5, 0.6])
    ax.set_xlabel(RHO, fontsize=13, color=GREY, labelpad=8)
    style(ax, grid="x")
    ax.spines["left"].set_visible(False)
    ax.set_yticks([0] + list(yt), ["median of the six"] + order, fontsize=14, color=INK)
    ax.get_yticklabels()[0].set_fontweight("bold")
    heading(ax, "On donors it never saw, the model beats totalVI",
            "each cell type's median over its expressed proteins; totalVI rerun to stop on the same\n"
            "validation donors as the model")
    # the formal test: the median of the six differences and its 90% donor interval, against the pass line
    ins.plot([0, 0], [-0.7, 0.55], color="#c9ced6", lw=1, zorder=1)
    ins.plot([-0.03, -0.03], [-0.7, 0.55], color=GREY, lw=1.4, ls=(0, (4, 3)), zorder=2)
    ins.text(-0.03, 0.62, "pass line", fontsize=12, color=GREY, ha="center", va="bottom")
    ins.plot([pooled.ci_lo, pooled.ci_hi], [0, 0], color=MODEL[0], lw=4, solid_capstyle="round", zorder=3)
    ins.scatter([pooled.difference], [0], s=150, color=MODEL[0], edgecolor="white", lw=1.6, zorder=4)
    ins.text(pooled.difference, 0.22, fmt(pooled.difference, sign=True), fontsize=14, fontweight="bold", color=INK,
             ha="center", va="bottom")
    ins.text(0.004, -0.2, f"90% interval\n{fmt(pooled.ci_lo, sign=True)} to {fmt(pooled.ci_hi, sign=True)}",
             fontsize=11.5, color=GREY, ha="left", va="top", linespacing=1.25)
    ins.set_xlim(-0.05, 0.065), ins.set_ylim(-0.7, 1.2)
    ins.set_xticks([-0.03, 0, 0.03, 0.06], ["−0.03", "0", "+0.03", "+0.06"])
    ins.set_yticks([])
    style(ins, grid=None)
    ins.spines["left"].set_visible(False)
    ins.set_title("The formal test", loc="left", fontsize=14, fontweight="bold", color=INK, pad=30)
    ins.annotate("the median of the six differences", xy=(0, 1), xycoords="axes fraction", xytext=(0, 8),
                 textcoords="offset points", fontsize=11.5, color=GREY, ha="left", va="bottom")
    n = note(fig, "Spearman ρ: 0 means the prediction is unrelated to the measured protein; 1 means cells come out "
                  "in the measured order. 70 held out donors, 270,422 cells.\nThe test's statistic is the median of the "
                  "six differences, not the difference of the two medians. Against phase 1's totalVI (stopped on a random "
                  f"10% of training cells)\nit is {fmt(p1.difference, sign=True)} (90% interval {fmt(p1.ci_lo, sign=True)} "
                  f"to {fmt(p1.ci_hi, sign=True)}). Alpine: results/phase1_cvae/compare_inner_<run>/ and compare_<run>/.",
             x=0.0, ha="left")
    save_with_notes(fig, out, "results1_heldout", [n])
    return {"by_type": {c: [round(float(t.cvae[c]), 4), round(float(t.totalvi[c]), 4)] for c in t.index},
            "median_of_six": [round(float(t.cvae.median()), 4), round(float(t.totalvi.median()), 4)],
            "pooled_difference": [round(float(pooled[k]), 4) for k in ("difference", "ci_lo", "ci_hi")],
            "phase1_pooled_difference": [round(float(p1[k]), 4) for k in ("difference", "ci_lo", "ci_hi")]}


def fig_results_thinned(out):
    inner = [f"compare_inner_{RUN}"] + [f"compare_inner_thin_{s}" for s in SLIDES]
    phase1 = [f"compare_{RUN}"] + [f"compare_thin_{s}" for s in SLIDES]
    got = [stage_a_levels(f) for f in inner]
    m, b = [float(t.cvae.median()) for t, _ in got], [float(t.totalvi.median()) for t, _ in got]
    test = [p for _, p in got[1:]]                                 # the test's pooled differences on thinned RNA
    b1 = [float(stage_a_levels(f)[0].totalvi.median()) for f in phase1]
    med = thinned_medians()
    before = sorted({v for s in SLIDES for v, _ in med[s]})
    after = {s: sorted({a for _, a in med[s]}) for s in SLIDES}
    rng = lambda v: f"{v[0]:,}" if len(v) == 1 else f"{v[0]:,} to {v[-1]:,}"
    fig, ax = plt.subplots(figsize=(12, 5.9))
    x = np.arange(3)
    ax.axvspan(0.55, 2.33, color=SHORT[1], lw=0, zorder=0)        # the highlight: both Xenium depths
    ax.text(1.44, 0.585, "behind at both Xenium depths", fontsize=13.5, color=SHORT[0], fontweight="bold",
            ha="center", va="top")
    ax.plot(x, b, color=BASE, lw=3, marker="o", ms=12, mec="white", mew=1.8, zorder=3)
    ax.plot(x, m, color=MODEL[0], lw=3.4, marker="o", ms=12, mec="white", mew=1.8, zorder=4)
    for xi, mv, bv in zip(x, m, b):
        up_m = mv >= bv
        ax.text(xi + 0.04, mv + (0.012 if up_m else -0.012), fmt(mv), color=INK, fontsize=13.5, fontweight="bold",
                ha="left", va="bottom" if up_m else "top", bbox=LABEL_BOX, zorder=6)
        ax.text(xi + 0.04, bv + (-0.012 if up_m else 0.012), fmt(bv), color=GREY, fontsize=13.5, ha="left",
                va="top" if up_m else "bottom", bbox=LABEL_BOX, zorder=6)
    ax.text(x[-1] + 0.42, m[-1], "the model", color=MODEL[0], fontsize=13.5, fontweight="bold", va="center")
    ax.text(x[-1] + 0.42, b[-1], "totalVI", color=GREY, fontsize=13.5, va="center")
    ax.set_xticks(x, [f"full depth\nmedian {rng(before)}\nRNA counts per cell",
                      f"thinned as on 100153F1S\nmedian {rng(after[SLIDES[0]])}\nRNA counts per cell",
                      f"thinned as on PSRGEN_051_023PA4\nmedian {rng(after[SLIDES[1]])}\nRNA counts per cell"],
                  fontsize=13.5, color=INK)
    ax.set_xlim(-0.35, 2.85), ax.set_ylim(0.25, 0.6)
    ax.set_yticks([0.3, 0.4, 0.5, 0.6])
    ax.set_ylabel(RHO, fontsize=13, color=GREY, labelpad=8)
    style(ax)
    heading(ax, "When the RNA is as sparse as on Xenium, the model falls below totalVI",
            "each model's median over the six cell types of its median over each type's expressed proteins;\n"
            "both models get the same thinned RNA, and totalVI stops on the same validation donors as the model")
    n = note(fig, "The test's statistic is the median of the six differences, not the difference of the two medians: "
                  f"{fmt(test[0].difference, sign=True)} thinned as on 100153F1S and {fmt(test[1].difference, sign=True)} "
                  "as on PSRGEN_051_023PA4.\nThe held out donors' RNA, thinned to each slide's RNA counts per cell and per "
                  "gene detection (synatlas/thin.py); medians by fold, from the thinned runs' logs.\n"
                  f"Phase 1's totalVI: {fmt(b1[0])}, {fmt(b1[1])} and {fmt(b1[2])}. Alpine: "
                  "results/phase1_cvae/compare_inner_<run>/ and compare_inner_thin_<slide>/.", x=0.0, ha="left", y=-0.07)
    save_with_notes(fig, out, "results2_thinned", [n])
    return {"model": [round(v, 4) for v in m], "totalvi_inner_e1000": [round(v, 4) for v in b],
            "test_thinned": [round(float(p.difference), 4) for p in test], "totalvi_phase1": [round(v, 4) for v in b1],
            "median_counts_before": before, "median_counts_after": after}


def depth_bin_rows(slide):
    """depth_bins.csv's rows for one slide against inner_e1000, in bin order, with each bin's share of cells."""
    db = pd.read_csv(os.path.join(STAGE_A, f"depth_bins_{RUN}", "depth_bins.csv"))
    d = db[(db.slide == slide) & (db.baseline == "inner_e1000")].set_index("bin").loc[DEPTH_BINS]
    return d.assign(share=d.n_cells / d.n_cells.sum())


def bin_ticks(ax, d, test=False):
    ax.set_xticks(np.arange(len(DEPTH_BINS)),
                  [f"{lab}\n{fmt(100 * s, 0)}% of cells" + (f"\n{fmt(v, sign=True)}" if test else "")
                   for lab, s, v in zip(DEPTH_BINS, d.share, d.difference)], fontsize=12.5, color=INK)
    ax.set_xlabel("RNA counts per cell after thinning", fontsize=13, color=GREY, labelpad=8)


MAC_NOTE = ("Computed on the Mac from Alpine's predictions (Mac debugging; results/phase1_cvae/depth_bins_<run>/, "
            "phase1/stress_depth_bins.py).")
DROPPED = ("A cell type with fewer than 50 cells in a bin is left out of it: endothelial under 100 RNA counts per cell "
           "on both slides,\nNK at 500 and over on PSRGEN_051_023PA4.")


def fig_results_depth(out):
    fig, axes = plt.subplots(1, 2, figsize=(12, 6.4), sharey=True, gridspec_kw={"wspace": 0.1})
    facts = {}
    x = np.arange(len(DEPTH_BINS))
    for ax, slide in zip(axes, SLIDES):
        d = depth_bin_rows(slide)
        low = float(d.share.iloc[:3].sum())
        ax.axvspan(-0.45, 2.5, color=SHORT[1], lw=0, zorder=0)              # the highlight: under 500
        ax.text(1.0, 0.585, f"under 500: {fmt(100 * low, 0)}% of cells", fontsize=13.5, color=SHORT[0],
                fontweight="bold", ha="center", va="top")
        ax.plot(x, d.totalvi, color=BASE, lw=3, marker="o", ms=11, mec="white", mew=1.6, zorder=3)
        ax.plot(x, d.model, color=MODEL[0], lw=3.4, marker="o", ms=11, mec="white", mew=1.6, zorder=4)
        for xi, mv, bv in zip(x, d.model, d.totalvi):
            up_m = mv >= bv
            ax.text(xi, mv + (0.016 if up_m else -0.016), fmt(mv), color=INK, fontsize=12.5, fontweight="bold",
                    ha="center", va="bottom" if up_m else "top", bbox=LABEL_BOX, zorder=6)
            ax.text(xi, bv + (-0.016 if up_m else 0.016), fmt(bv), color=GREY, fontsize=12.5, ha="center",
                    va="top" if up_m else "bottom", bbox=LABEL_BOX, zorder=6)
        bin_ticks(ax, d, test=True)
        ax.set_xlim(-0.45, 3.45), ax.set_ylim(0.05, 0.6)
        style(ax)
        ax.set_title(f"thinned as on {slide}", loc="left", fontsize=15, fontweight="bold", color=INK, pad=10)
        facts[slide] = {"model": d.model.round(4).tolist(), "totalvi": d.totalvi.round(4).tolist(),
                        "difference": d.difference.round(4).tolist(), "share": d.share.round(4).tolist(),
                        "under_500": round(low, 4)}
    axes[0].set_ylabel(RHO, fontsize=13, color=GREY, labelpad=8)
    axes[0].set_yticks([0.1, 0.2, 0.3, 0.4, 0.5])
    axes[0].annotate("difference", xy=(0, 0), xycoords="axes fraction", xytext=(-8, -43.5), textcoords="offset points",
                     ha="right", va="center", fontsize=12.5, color=GREY, fontweight="bold")   # the ticks' third line
    axes[1].text(3.12, facts[SLIDES[1]]["model"][-1], "the model", color=MODEL[0], fontsize=13, fontweight="bold",
                 va="center")
    axes[1].text(3.12, facts[SLIDES[1]]["totalvi"][-1], "totalVI", color=GREY, fontsize=13, va="center")
    fig.text(0.0, 1.065, "The gap isn't only in the shallowest cells", fontsize=17, fontweight="bold", color=INK,
             ha="left", va="bottom")
    fig.text(0.0, 0.985, "each model's median over the cell types of its median over each type's expressed proteins, "
             "within each depth;\nmost cells sit under 500 RNA counts per cell, where the gap is", fontsize=13,
             color=GREY, ha="left", va="bottom", linespacing=1.35)
    a, p = depth_bin_rows(SLIDES[0]).loc["500 and over"], depth_bin_rows(SLIDES[1]).loc["500 and over"]
    note(fig, "Difference: the test's statistic, the median of the per cell type differences, not the difference of the "
              "two medians, so the two can disagree.\nAt 500 and over: medians "
              f"{fmt(a.model)} and {fmt(a.totalvi)} on 100153F1S but a difference of {fmt(a.difference, sign=True)}; "
              f"{fmt(p.model)} and {fmt(p.totalvi)} on PSRGEN_051_023PA4 but {fmt(p.difference, sign=True)}.\n"
              f"{MAC_NOTE}\ntotalVI stops on the same validation donors as the model and gets the same thinned RNA.\n"
              f"{DROPPED}", x=0.0, ha="left", y=-0.06)
    save(fig, out, "results3_depth_bins")
    return facts


def fig_results_depth_test(out, limit=True, name="results3b_depth_test"):
    """Figure 3b, redrawn on 2026-11-24 after the user's mock (depth_gap_mock.png): one axis, the two slides side by side
    in each depth bin, the test's difference against inner_e1000 with its 90% donor interval, every number from
    depth_bins.csv; the medians after thinning from the thinned runs' logs, as figure 2's. With limit (the version for
    the approval note, notes/robustness_check_proposal.md), also the proposed guard of −0.04 on each bin's difference:
    a dashed line, a light band below it and its label. Without it (results3b_depth_gap, for the update to the project
    lead), only the line at 0."""
    blue, orange = ("#2b6fd1", "#b5cdf3"), ("#e0622f", "#f6c6b2")      # each slide: its point and its interval
    fig, ax = plt.subplots(figsize=(12, 6.6))
    x = np.arange(len(DEPTH_BINS))
    med = thinned_medians()
    after = {sl: sorted({a for _, a in med[sl]}) for sl in SLIDES}
    rng = lambda v: f"{v[0]:,}" if len(v) == 1 else f"{v[0]:,} to {v[-1]:,}"
    facts, shares = {}, {}
    ax.axhline(0, color="#4d545c", lw=1.6, zorder=2)
    ax.text(-0.42, 0.004, "level with totalVI", fontsize=13, color=GREY, ha="left", va="bottom")
    if limit:
        guard = -0.04                                       # the proposed robustness check's guard on each bin's point
        ax.axhspan(-0.137, guard, color="#eef0f3", lw=0, zorder=0)
        ax.axhline(guard, color=GREY, lw=1.4, ls=(0, (4, 3)), zorder=2)
        ax.text(0.95, guard + 0.002, "proposed guard, −0.04", fontsize=13, color=GREY, ha="center", va="bottom",
                zorder=4)                                   # where no bar crosses the line
    for slide, (pt, bar), marker, dx, side in [(SLIDES[0], blue, "o", -0.13, "left"),
                                               (SLIDES[1], orange, "s", 0.13, "right")]:
        d = depth_bin_rows(slide)
        shares[slide] = float(d.n_cells.iloc[:3].sum() / d.n_cells.sum())        # cells under 500
        for xi, (v, lo, hi) in enumerate(zip(d.difference, d.ci_lo, d.ci_hi)):
            ax.plot([xi + dx, xi + dx], [lo, hi], color=bar, lw=4.2, solid_capstyle="butt", zorder=3)
            ax.scatter([xi + dx], [v], s=150 if marker == "o" else 125, marker=marker, color=pt, edgecolor="white",
                       lw=1.6, zorder=5)
            box = dict(LABEL_BOX, fc="#eef0f3") if limit and v < -0.04 else LABEL_BOX     # the band's color on it
            ax.text(xi + dx + (-0.075 if side == "left" else 0.075), v, fmt(v, sign=False), fontsize=13, color=INK,
                    ha="right" if side == "left" else "left", va="center", bbox=box, zorder=4)
        facts[slide] = {"difference": d.difference.round(4).tolist(), "ci_lo": d.ci_lo.round(4).tolist(),
                        "ci_hi": d.ci_hi.round(4).tolist(), "n_cells": d.n_cells.tolist(),
                        "share_under_500": round(shares[slide], 4), "median_after_thinning": after[slide]}
    ax.text(-0.42, -0.1335, "more than 0.04 behind totalVI" if limit else                    # the band's meaning
            "below 0: our model ranks cells worse than totalVI", fontsize=13, color=MUTED, style="italic", ha="left",
            va="bottom")
    ax.set_xticks(x, DEPTH_BINS, fontsize=14, color=INK)
    ax.set_xlabel("RNA counts per cell after thinning", fontsize=14, color=GREY, labelpad=10)
    ax.set_xlim(-0.48, 3.52), ax.set_ylim(-0.137, 0.02)
    ax.set_yticks([-0.12, -0.08, -0.04, 0], ["−0.12", "−0.08", "−0.04", "0"])
    ax.set_ylabel("our model minus totalVI (Spearman)", fontsize=14, color=GREY, labelpad=8)
    style(ax)
    ax.tick_params(axis="y", labelsize=14)
    legend = [Line2D([], [], marker="o", ls="none", ms=12, color=blue[0], mec="white",
                     label=f"thinned as on {SLIDES[0]} (median {rng(after[SLIDES[0]])} RNA counts per cell)"),
              Line2D([], [], marker="s", ls="none", ms=11, color=orange[0], mec="white",
                     label=f"thinned as on PSRGEN (median {rng(after[SLIDES[1]])})")]
    ax.legend(handles=legend, loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, frameon=False, fontsize=13.5,
              labelcolor=GREY, handletextpad=0.4, columnspacing=2.2)
    fig.text(0.0, 1.075, "The gap to totalVI is largest below 500 RNA counts per cell", fontsize=19, fontweight="bold",
             color=INK, ha="left", va="bottom")
    fig.text(0.0, 0.985, "Each point is one depth group; bars are 90% donor intervals. Most cells are under 500:\n"
             f"{fmt(100 * shares[SLIDES[0]], 0)}% at {SLIDES[0]}'s depth and {fmt(100 * shares[SLIDES[1]], 0)}% at "
             "PSRGEN's. totalVI stopped on the same validation donors.", fontsize=14, color=GREY, ha="left",
             va="bottom", linespacing=1.4)
    save(fig, out, name)
    return facts


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", default="work/phase1")
    ap.add_argument("--out", default=os.path.join(HERE, "talk"))
    ap.add_argument("--slides", default=os.path.dirname(HERE), help="the folder holding the PsA slide folders (slide 1)")
    ap.add_argument("--only", nargs="+", metavar="NAME", help="make only these figures (names as above, slide2_model for "
                                                              "both frames); every figure by default")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    want = lambda name: not args.only or name in args.only
    inner = os.path.join(os.path.dirname(HERE), "results", "phase1_cvae", f"inner_{RUN}")
    facts = {}
    if want("slide1_goal"):
        facts["goal"] = fig_goal(args.out, goal_data(args.slides))
    if want("slide2_model"):
        cell = model_example(args.work)
        fig_model(args.out, cell)
        facts["model_example"] = cell
    if want("slide3_status"):
        fig_status(args.out)
    if want("slide4_accuracy") or want("slide4_accuracy_detail") or want("slide4_stage_a"):
        e, n_donors, n_cells = accuracy_table(args.work)
        if want("slide4_accuracy"):
            facts["accuracy"] = fig_accuracy(args.out, e, n_donors, n_cells)
        if want("slide4_accuracy_detail"):
            fig_accuracy_detail(args.out, e, n_donors, n_cells)
        if want("slide4_stage_a"):
            fig_stage_a(args.out, e, n_donors, n_cells, inner)
    if want("slide4_near_zero"):
        facts["near_zero"] = fig_near_zero(args.out, inner)
    if want("slide5_calibration"):
        facts["calibration"] = fig_calibration(args.out, inner)
    if want("slide6_donor_effect"):
        fig_donor_effect(args.out, inner, args.work)
    if want("slide7_plan"):
        facts["plan"] = fig_plan(args.out, os.path.join(os.path.dirname(inner), f"conformal_{RUN}"))   # Alpine's contest
    if want("results1_heldout"):
        facts["results1_heldout"] = fig_results_heldout(args.out)
    if want("results2_thinned"):
        facts["results2_thinned"] = fig_results_thinned(args.out)
    if want("results3_depth_bins"):
        facts["results3_depth_bins"] = fig_results_depth(args.out)
    if want("results3b_depth_test"):
        facts["results3b_depth_test"] = fig_results_depth_test(args.out)
    if want("results3b_depth_gap"):
        facts["results3b_depth_gap"] = fig_results_depth_test(args.out, limit=False, name="results3b_depth_gap")
    print(json.dumps(facts, indent=1))


if __name__ == "__main__":
    main()
