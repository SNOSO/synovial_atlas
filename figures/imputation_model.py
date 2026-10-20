"""The imputation model in one figure, for readers outside the project: what it learns from CITE-seq,
what it reads in a Xenium cell, what comes out and how it is checked, with each part colored and named by
its role (encoder, latent, decoder, likelihood). Drawn in the plan figure's style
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
CITE = ("#6a3db8", "#ece7f6")       # CITE-seq data (the plan figure's colors for data, output and checks)
XEN = ("#7a6648", "#efede8")        # Xenium data
OUT = ("#2e7a4f", "#e4f0e8")        # what comes out
CHECK = ("#1f6a86", "#e3eef1")      # checks
ENC = ("#2b6cb0", "#e6eef9")        # encoders (multilayer perceptrons)
LAT = ("#a66a00", "#f8efdc")        # the latent cell state
DEC = ("#c05621", "#fbebe2")        # the decoder
LIK = ("#3d4f63", "#e9edf2")        # likelihoods (measurement models)
W, H = 1500, 1075                   # drawing units (points)
FITS = []                           # (text, right edge) of every box's text, checked against the box after drawing


def box(ax, x, y, w, h, color, title, sub="", tag="", lines=(), dashed=False, head=52):
    edge, tint = color
    ls = (0, (4, 3)) if dashed else "solid"
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=9", lw=2, ec=edge, fc="white",
                                ls=ls, zorder=2))
    ax.add_patch(FancyBboxPatch((x + 4, y + 4), w - 8, head, boxstyle="round,pad=0,rounding_size=6", lw=0, fc=tint,
                                zorder=3))
    FITS.append((ax.text(x + 16, y + 24, title, color=edge, fontsize=12.5, fontweight="bold", va="center", zorder=4),
                 x + w - 8))
    tag_left = x + w - 14
    if tag:
        t = ax.text(x + w - 14, y + 45, tag, color=edge, fontsize=9, fontweight="bold", style="italic", ha="right",
                    va="center", zorder=4)
        FITS.append((t, x + w - 8))
        tag_left = t
    if sub:
        FITS.append((ax.text(x + 16, y + 45, sub, color=GREY, fontsize=9, va="center", zorder=4), tag_left))
    for i, t in enumerate(lines):
        FITS.append((ax.text(x + 16, y + head + 28 + 25 * i, t, color=INK, fontsize=10.5, va="center", zorder=4),
                     x + w - 8))
        assert y + head + 28 + 25 * i <= y + h - 14, f"{title}: line {i + 1} falls below the box"


def check_fits(fig, ax):
    """Every box's text ends before its box's right edge (and a subtitle before its tag)."""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    inv = ax.transData.inverted()
    bad = []
    for t, right in FITS:
        x1 = inv.transform(t.get_window_extent(r).get_points())[1][0]
        limit = inv.transform(right.get_window_extent(r).get_points())[0][0] - 6 if hasattr(right, "get_window_extent") else right
        if x1 > limit:
            bad.append(f"{t.get_text()!r} ends at {x1:.0f}, limit {limit:.0f}")
    if bad:
        raise SystemExit("text overflows its box:\n  " + "\n  ".join(bad))


def arrow(ax, pts, color, label="", label_at=None, dashed=False, ha="left", lw=2.2, over=False, both=False):
    """A polyline with an arrowhead at its end (both: at its start too); label in bold at label_at (x, y), with
    ha its alignment. over: drawn above other arrows with a white edge, so a crossing reads as one line over."""
    ls = (0, (4, 3)) if dashed else "solid"
    z = 1.5 if over else 1
    pe = [patheffects.withStroke(linewidth=lw + 6, foreground="white")] if over else None
    segs = list(zip(pts[:-1], pts[1:]))
    for i, (a, b) in enumerate(segs):
        head_end, head_start = i == len(segs) - 1, both and i == 0
        if head_end or head_start:
            style = "<|-|>" if head_end and head_start else "-|>" if head_end else "<|-"
            ax.add_patch(FancyArrowPatch(a, b, arrowstyle=style, mutation_scale=15, color=color, lw=lw, linestyle=ls,
                                         shrinkA=0, shrinkB=0, zorder=z, path_effects=pe))
        else:
            ax.add_line(Line2D([a[0], b[0]], [a[1], b[1]], color=color, lw=lw, ls=ls, solid_capstyle="round",
                               zorder=z, path_effects=pe))
    if label:
        ax.text(*label_at, label, color=color, fontsize=9.5, fontweight="bold", ha=ha, va="center", linespacing=1.25,
                zorder=5)


def main():
    fig = plt.figure(figsize=(W / 72, H / 72))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(H, 0)
    ax.axis("off")

    # title, the idea in plain words, legends
    ax.text(22, 38, "Imputation model: a conditional variational autoencoder (cVAE)", fontsize=16, fontweight="bold",
            color=INK, va="center")
    ax.text(22, 72, "It learns from CITE-seq, where RNA and protein are measured in the same cells, how RNA patterns map "
                    "to protein. Then it reads each", fontsize=10.5, color=GREY, va="center")
    ax.text(22, 94, "Xenium cell from its RNA alone, and gives every protein a best estimate and a range.",
            fontsize=10.5, color=GREY, va="center")
    ax.text(22, 129, "Model parts (boxes):", fontsize=9.5, color=GREY, va="center")
    for x, dashed, t in [(150, False, "solid, used to predict"), (330, True, "dashed, used only in training")]:
        ax.add_patch(FancyBboxPatch((x, 120), 34, 18, boxstyle="round,pad=0,rounding_size=3", lw=1.6, ec=GREY,
                                    fc="white", ls=(0, (4, 3)) if dashed else "solid"))
        ax.text(x + 44, 129, t, fontsize=9.5, color=GREY, va="center")
    keys = [(ENC, "Encoder", "neural network that reads its input"), (LAT, "Latent", "the cell state, a distribution"),
            (DEC, "Decoder", "turns the cell state into protein"), (LIK, "Likelihood", "how an assay measures protein"),
            (CITE, "CITE-seq data", ""), (XEN, "Xenium data", ""), (OUT, "Output", ""), (CHECK, "Checks", "")]
    for i, (col, name, note) in enumerate(keys):
        x, y = 860 + 155 * (i % 4), (40 if i < 4 else 108)
        ax.add_patch(FancyBboxPatch((x, y - 8), 22, 16, boxstyle="round,pad=0,rounding_size=3", lw=1.6, ec=col[0],
                                    fc=col[1]))
        ax.text(x + 30, y, name, fontsize=10, fontweight="bold", color=col[0], va="center")
        if note:
            ax.text(x, y + 22, note, fontsize=8.3, color=GREY, va="center")

    # columns: cell's RNA, RNA encoder, cell state, decoder, likelihood (a wider gap after the encoder for its label)
    xr, xe, xz, xd, xl = 22, 306, 630, 914, 1198
    bw, lw_ = 236, 280

    # training row: z drawn from the helper and decoded; the RNA prior learns through the KL term
    ax.text(22, 186, "TRAINING  on AMP synovial CITE-seq: 314,011 cells, RNA and 46 proteins measured in each",
            fontsize=10.5, fontweight="bold", color=CITE[0], va="center")
    y1, h1 = 206, 183
    ym = y1 + 90                                                  # the row's arrows
    box(ax, xr, y1, bw, h1, CITE, "Cell's RNA", "CITE-seq, 5,009 panel genes", "input",
        ["Stage A: as measured; stage B:", "a simulator thins it, mixes in", "a neighbor's RNA and adds false",
         "detections, as on Xenium"])
    box(ax, xe, y1, bw, h1, ENC, "RNA encoder", "MLP, 5,009 → w → w", "encoder",
        ["Reads the cell's RNA and", "gives a Gaussian over the", "cell state (the prior)", "w is 256 or 512 (the grid)"])
    box(ax, xz, y1, bw, h1, LAT, "Cell state z", "Gaussian, 10 to 20 dimensions", "latent",
        ["A range, not a point:", "its spread is the uncertainty"])
    box(ax, xd, y1, bw, h1, DEC, "Protein decoder", "MLP, z → 128 → 46, softplus", "decoder",
        ["46 proteins per cell", "Free of assay background", "Never negative"])
    box(ax, xl, y1, lw_, h1, LIK, "CITE-seq likelihood", "negative binomial", "likelihood", dashed=True,
        lines=["+ the pool's antibody background", "× the cell's antibody depth (from", "its background antibodies)",
               "then negative binomial counting noise"])
    arrow(ax, [(xr + bw, ym), (xe, ym)], CITE[0])
    arrow(ax, [(xe + bw, ym), (xz, ym)], ENC[0], "prediction:\nz drawn\nfrom here", ((xe + bw + xz) / 2, ym - 40),
          ha="center")
    arrow(ax, [(xz + bw, ym), (xd, ym)], LAT[0])
    arrow(ax, [(xd + bw, ym), (xl, ym)], DEC[0])

    y2, h2 = 443, 158
    box(ax, xl, y2, lw_, h2, CITE, "Measured antibody counts", "CITE-seq, 46 antibodies", "target",
        ["Training maximizes how well", "the model explains them (ELBO)"])
    arrow(ax, [(xl + lw_ / 2, y1 + h1), (xl + lw_ / 2, y2)], LIK[0], "compare", (xl + lw_ / 2 + 10, (y1 + h1 + y2) / 2))
    box(ax, xz, y2, bw, h2, ENC, "Helper encoder", "MLP, sees RNA and protein", "encoder", dashed=True,
        lines=["Places each training cell", "precisely; the KL term then", "teaches the RNA encoder"])
    arrow(ax, [(xl, y2 + 79), (xz + bw, y2 + 79)], CITE[0], dashed=True)
    arrow(ax, [(xz + bw / 2, y2), (xz + bw / 2, y1 + h1)], ENC[0], "training: z drawn from here",
          (xz + bw / 2 + 10, (y1 + h1 + y2) / 2), dashed=True)
    xk = 500                                                     # the KL connector, right of the Xenium arrow
    arrow(ax, [(xk, y1 + h1), (xk, y2 + 79), (xz, y2 + 79)], ENC[0], "KL term: pulls\nthe helper and\nthe RNA prior\ntogether",
          (xk + 10, y1 + h1 + 52), dashed=True, both=True)

    # prediction row
    ax.text(22, 653, "PREDICTION  on each Xenium cell, from its RNA alone",
            fontsize=10.5, fontweight="bold", color=XEN[0], va="center")
    ax.text(22, 675, "Each cell is read on its own (not a graph network or transformer)", fontsize=9, color=GREY,
            va="center")
    y3, h3 = 695, 158
    box(ax, xr, y3, bw, h3, XEN, "Xenium cell's RNA", "PsA, 2 donors", "input",
        ["Same 5,009 genes", "Medians of 285 and 462", "transcripts per cell"])
    arrow(ax, [(xr + bw, y3 + 79), (424, y3 + 79), (424, y1 + h1)], XEN[0],
          "the same trained\nencoder, latent\nand decoder", (434, y3 + 34))
    box(ax, xd, y3, 300, h3, OUT, "Protein for each cell", "46 proteins", "output",
        ["Median and a 90% range", "Flags cells unlike the reference,", "with low depth or mixed outlines"])
    arrow(ax, [(xd + bw / 2, y1 + h1), (xd + bw / 2, y3)], OUT[0], "100 samples of\nthe cell state,\ndecoded",
          (xd + bw / 2 + 12, 640), over=True)

    # checks
    ax.text(22, 885, "CHECKS", fontsize=10.5, fontweight="bold", color=CHECK[0], va="center")
    y4, h4 = 901, 152
    box(ax, xe, y4, 560, h4, CHECK, "Held out donors", "CITE-seq, never seen in training", "stage A", head=48,
        lines=["Accuracy compared with totalVI on the same donors",
               "90% count ranges, with background and counting noise,", "must hold 85 to 95% of measured counts"])
    box(ax, xd, y4, xl + lw_ - xd, h4, CHECK, "COMET on the same sections", "10 shared proteins", "stage B", head=48,
        lines=["Its own likelihood: gain × (own protein + neighbors' light) + autofluorescence",
               "Agreement should be lower in the cells the model flags"])
    arrow(ax, [(xd + 150, y3 + h3), (xd + 150, y4)], CHECK[0])
    check_fits(fig, ax)

    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "imputation_model")
    for ext in ("pdf", "png", "svg"):
        fig.savefig(f"{out}.{ext}", dpi=150 if ext == "png" else None, facecolor="white")
    print(f"wrote {out}.pdf, .png, .svg")


if __name__ == "__main__":
    main()
