"""The imputation model in one figure, for readers outside the project: what it learns from CITE-seq,
what it reads in a Xenium cell, what comes out and how it is checked. Drawn in the plan figure's style
(protein_atlas_plan_v2: the same colors, boxes and solid against dashed borders).

    python figures/imputation_model.py

Writes figures/imputation_model.pdf, .png and .svg.
"""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import patheffects  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

INK, GREY = "#111111", "#555555"
CITE = ("#6a3db8", "#ece7f6")       # CITE-seq data
MODEL = ("#3d4f63", "#e9edf2")      # the learned model
XEN = ("#7a6648", "#efede8")        # Xenium
OUT = ("#2e7a4f", "#e4f0e8")        # what comes out
CHECK = ("#1f6a86", "#e3eef1")      # checks
W, H = 1460, 985                    # drawing units (points)


def box(ax, x, y, w, h, color, title, sub="", tag="", lines=(), dashed=False, head=52):
    edge, tint = color
    ls = (0, (4, 3)) if dashed else "solid"
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=9", lw=2, ec=edge, fc="white",
                                ls=ls, zorder=2))
    ax.add_patch(FancyBboxPatch((x + 4, y + 4), w - 8, head, boxstyle="round,pad=0,rounding_size=6", lw=0, fc=tint,
                                zorder=3))
    ax.text(x + 16, y + 24, title, color=edge, fontsize=12.5, fontweight="bold", va="center", zorder=4)
    if sub:
        ax.text(x + 16, y + 45, sub, color=GREY, fontsize=9, va="center", zorder=4)
    if tag:
        ax.text(x + w - 14, y + 45, tag, color=edge, fontsize=9, fontweight="bold", style="italic", ha="right",
                va="center", zorder=4)
    for i, t in enumerate(lines):
        ax.text(x + 16, y + head + 28 + 25 * i, t, color=INK, fontsize=10.5, va="center", zorder=4)


def arrow(ax, pts, color, label="", label_at=None, dashed=False, ha="left", lw=2.2, over=False):
    """A polyline with an arrowhead on its last segment; label in bold at label_at (x, y). over: drawn above
    other arrows with a white edge, so a crossing reads as one line passing over the other."""
    ls = (0, (4, 3)) if dashed else "solid"
    z = 1.5 if over else 1
    pe = [patheffects.withStroke(linewidth=lw + 6, foreground="white")] if over else None
    for (x0, y0), (x1, y1) in zip(pts[:-2], pts[1:-1]):
        ax.add_line(Line2D([x0, x1], [y0, y1], color=color, lw=lw, ls=ls, solid_capstyle="round", zorder=z,
                           path_effects=pe))
    ax.add_patch(FancyArrowPatch(pts[-2], pts[-1], arrowstyle="-|>", mutation_scale=15, color=color, lw=lw,
                                 linestyle=ls, shrinkA=0, shrinkB=0, zorder=z, path_effects=pe))
    if label:
        ax.text(*label_at, label, color=color, fontsize=9.5, fontweight="bold", ha=ha, va="center", linespacing=1.25,
                zorder=5)


def main():
    fig = plt.figure(figsize=(W / 72, H / 72))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(H, 0)
    ax.axis("off")

    # title, the idea in one line, legend
    ax.text(22, 38, "Imputation model: protein for each Xenium cell, from its RNA", fontsize=16, fontweight="bold",
            color=INK, va="center")
    ax.text(22, 72, "It learns from CITE-seq, where RNA and protein are measured in the same cells, how RNA patterns map "
                    "to protein. Then it reads each", fontsize=10.5, color=GREY, va="center")
    ax.text(22, 94, "Xenium cell from its RNA alone, and gives every protein a best estimate and a range.",
            fontsize=10.5, color=GREY, va="center")
    for x, dashed, t in [(22, False, "used to predict"), (190, True, "used only in training")]:
        ax.add_patch(FancyBboxPatch((x, 120), 34, 18, boxstyle="round,pad=0,rounding_size=3", lw=1.6, ec=GREY,
                                    fc="white", ls=(0, (4, 3)) if dashed else "solid"))
        ax.text(x + 44, 129, t, fontsize=9.5, color=GREY, va="center")

    # what is different from totalVI
    ax.add_patch(FancyBboxPatch((960, 18), 478, 128, boxstyle="round,pad=0,rounding_size=9", lw=1.4, ec="#c9ced6",
                                fc="#f7f8fa"))
    ax.text(978, 40, "What it adds to totalVI", fontsize=11, fontweight="bold", color=MODEL[0], va="center")
    for i, t in enumerate(["Trained on RNA thinned to look like Xenium (stage B)",
                           "Each 90% range is checked against measured counts",
                           "Flags cells it cannot vouch for",
                           "A measurement model for COMET too (stage B)"]):
        ax.text(978, 66 + 22 * i, "•  " + t, fontsize=10, color=INK, va="center")

    # training row
    ax.text(22, 186, "TRAINING  on AMP synovial CITE-seq: 314,011 cells, RNA and 46 proteins measured in each",
            fontsize=10.5, fontweight="bold", color=CITE[0], va="center")
    y1, h1 = 206, 158
    box(ax, 22, y1, 236, h1, CITE, "Cell's RNA", "CITE-seq", "input",
        ["5,009 genes on the Xenium panel", "Stage A: as measured", "Stage B: thinned to look like Xenium"])
    box(ax, 306, y1, 236, h1, MODEL, "RNA network", "learned", "",
        ["Reads the cell's RNA", "and summarizes it"])
    box(ax, 590, y1, 236, h1, MODEL, "Cell state", "learned", "",
        ["10 to 20 numbers per cell,", "given as a range, not a point:", "this is the uncertainty"])
    box(ax, 874, y1, 236, h1, MODEL, "Protein decoder", "learned", "",
        ["46 proteins per cell", "Free of assay background", "Never negative"])
    box(ax, 1158, y1, 280, h1, MODEL, "CITE-seq measurement", "what the assay adds", "", dashed=True,
        lines=["+ the pool's antibody background", "× the cell's sequencing depth", "+ counting noise"])
    for xa, xb in [(258, 306), (542, 590), (826, 874), (1110, 1158)]:
        arrow(ax, [(xa, y1 + 82), (xb, y1 + 82)], MODEL[0])

    y2, h2 = 418, 158
    box(ax, 1158, y2, 280, h2, CITE, "Measured antibody counts", "CITE-seq", "",
        ["46 antibodies per cell", "Training fits the model to them"])
    arrow(ax, [(1298, y1 + h1), (1298, y2)], CITE[0], "compare", (1308, (y1 + h1 + y2) / 2))
    box(ax, 590, y2, 236, h2, MODEL, "Training helper", "sees the protein", "", dashed=True,
        lines=["Places each training cell", "precisely, so the RNA network", "learns where such cells sit"])
    arrow(ax, [(1158, y2 + 79), (826, y2 + 79)], CITE[0], dashed=True)
    arrow(ax, [(708, y2), (708, y1 + h1)], MODEL[0], "teaches", (718, (y1 + h1 + y2) / 2), dashed=True)

    # prediction row
    ax.text(22, 628, "PREDICTION  on each Xenium cell, from its RNA alone",
            fontsize=10.5, fontweight="bold", color=XEN[0], va="center")
    y3, h3 = 648, 158
    box(ax, 22, y3, 236, h3, XEN, "Xenium cell's RNA", "PsA, 2 donors", "input",
        ["Same 5,009 genes", "About 300 to 500 transcripts"])
    arrow(ax, [(258, y3 + 79), (424, y3 + 79), (424, y1 + h1)], XEN[0], "the same trained\nnetwork, cell state\nand decoder",
          (434, y3 + 34))
    box(ax, 874, y3, 300, h3, OUT, "Protein for each cell", "46 proteins", "output",
        ["A best estimate and a 90% range", "Flags cells unlike the reference,", "with low depth or mixed outlines"])
    arrow(ax, [(992, y1 + h1), (992, y3)], OUT[0], "100 draws of\nthe cell state,\ndecoded", (1004, 600), over=True)

    # checks
    ax.text(22, 830, "CHECKS", fontsize=10.5, fontweight="bold", color=CHECK[0], va="center")
    y4, h4 = 846, 126
    box(ax, 306, y4, 500, h4, CHECK, "Held out donors", "CITE-seq, never seen in training", "stage A", head=48,
        lines=["Accuracy compared with totalVI on the same donors", "90% ranges must hold 85 to 95% of measured counts"])
    box(ax, 874, y4, 564, h4, CHECK, "COMET on the same sections", "10 shared proteins", "stage B", head=48,
        lines=["Its own measurement model: gain × (own protein + neighbors' light) + autofluorescence",
               "Agreement should be lower in the cells the model flags"])
    arrow(ax, [(1024, y3 + h3), (1024, y4)], CHECK[0])

    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "imputation_model")
    for ext in ("pdf", "png", "svg"):
        fig.savefig(f"{out}.{ext}", dpi=150 if ext == "png" else None, facecolor="white")
    print(f"wrote {out}.pdf, .png, .svg")


if __name__ == "__main__":
    main()
