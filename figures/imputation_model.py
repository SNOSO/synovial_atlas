"""The imputation model in one figure, for readers outside the project: what it learns from CITE-seq,
what it reads in a Xenium cell, what comes out and how it is checked. Data are white parallelograms outside
the model's panel, outlined in their path's color; the model's parts are inside it, shaped and colored by
their role (encoder and decoder funnels, the latent circle, the likelihood box). One rule for parts and
arrows alike: solid ones are used to predict, dashed ones only in training; colors give the path (purple
training, green prediction, grey both). Below the diagram: the checks; how it works, in cards (the inputs,
the antibody depth, one training step, the teacher and the student, prediction and output); why the design
makes sense and where it can fall short; and the planned upgrades (the architecture doc's "Planned upgrades"
and what was added to them on 2026-10-16), each numbered like a badge on the part it would change, with what is
held back and what was ruled out. Numbers are those of the chosen setting (20 coordinates at width 256),
checked against the code, the runs and the reference on 2026-10-22. Drawn in the plan figure's style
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
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Polygon  # noqa: E402

INK, GREY = "#111111", "#555555"
TRAIN, PRED, BOTH = "#6a3db8", "#2e7a4f", "#555555"   # paths, for arrows and data outlines: training, prediction, both
                                                        # (the plan figure's colors for CITE-seq data and output)
CHECK = ("#1f6a86", "#e3eef1")      # checks
ENC = ("#2b6cb0", "#e6eef9")        # encoders (multilayer perceptrons)
LAT = ("#a66a00", "#f8efdc")        # the latent cell state
DEC = ("#c05621", "#fbebe2")        # the decoder
LIK = ("#3d4f63", "#e9edf2")        # likelihoods (measurement models)
HELD = ("#5b5b5b", "#efefef")       # held back for later
CARD = ("#4a5563", "#eef1f5")       # the explanation cards
W, H = 1500, 3200                   # drawing units (points); H is cut to the content at the end
BODY, STEP, GAP = 9.5, 15.5, 6      # card text: font size, line step, space between items
FITS = []                           # (text, left, right) of every shape's text, checked against its shape after drawing


def badge(ax, cx, cy, number, color, r=10):
    """A numbered circle tying a model part to its planned upgrade below."""
    ax.add_patch(Circle((cx, cy), r, fc="white", ec=color, lw=1.8, zorder=6))
    ax.text(cx, cy, str(number), fontsize=9.5, fontweight="bold", color=color, ha="center", va="center", zorder=7)


def box(ax, x, y, w, h, color, title, sub="", tag="", lines=(), dashed=False, head=52, number=None, size=10.5,
        step=25, top=28):
    """A box with a tinted header (title, subtitle, tag) and lines of text, the first top below the header and
    the rest step apart; number puts a badge before the title. A line starting "• " starts a bulleted item and
    one starting with two spaces continues it, both indented after the bullet."""
    edge, tint = color
    ls = (0, (4, 3)) if dashed else "solid"
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=9", lw=2, ec=edge, fc="white",
                                ls=ls, zorder=2))
    ax.add_patch(FancyBboxPatch((x + 4, y + 4), w - 8, head, boxstyle="round,pad=0,rounding_size=6", lw=0, fc=tint,
                                zorder=3))
    tx = x + 16
    if number is not None:
        badge(ax, x + 27, y + 24, number, edge)
        tx = x + 44
    FITS.append((ax.text(tx, y + 24, title, color=edge, fontsize=12.5, fontweight="bold", va="center", zorder=4),
                 x, x + w - 8))
    tag_left = x + w - 14
    if tag:
        t = ax.text(x + w - 14, y + 45, tag, color=edge, fontsize=9, fontweight="bold", style="italic", ha="right",
                    va="center", zorder=4)
        FITS.append((t, x, x + w - 8))
        tag_left = t
    if sub:
        FITS.append((ax.text(tx, y + 45, sub, color=GREY, fontsize=9, va="center", zorder=4), x, tag_left))
    for i, t in enumerate(lines):
        ty, lx = y + head + top + step * i, x + 16
        if t.startswith(("• ", "  ")):
            if t.startswith("•"):
                ax.text(lx, ty, "•", color=edge, fontsize=size, fontweight="bold", va="center", zorder=4)
            t, lx = t[2:], x + 30
        FITS.append((ax.text(lx, ty, t, color=INK, fontsize=size, va="center", zorder=4), x, x + w - 8))
        assert ty <= y + h - 14, f"{title}: line {i + 1} falls below the box"


def chips(fig, ax, x, y, steps, color, h=40, gap=28):
    """Steps (name, note) as small boxes left to right from x, with "→" between them (a sequence of steps, not a
    path, so no path colored arrow); returns the right edge."""
    edge, tint = color
    for i, (name, note) in enumerate(steps):
        t1 = ax.text(x + 10, y + 14, name, fontsize=9.5, fontweight="bold", color=edge, va="center", zorder=5)
        t2 = ax.text(x + 10, y + 29, note, fontsize=9, color=INK, va="center", zorder=5)
        w = max(right_edge(fig, ax, t1), right_edge(fig, ax, t2)) - x + 10
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=6", lw=1.5, ec=edge, fc=tint,
                                    zorder=4))
        x += w
        if i < len(steps) - 1:
            ax.text(x + gap / 2, y + h / 2, "→", fontsize=15, fontweight="bold", color=edge, ha="center", va="center",
                    zorder=5)
            x += gap
    return x


def check_fits(fig, ax):
    """Every shape's text lies within its shape (and a subtitle ends before its tag)."""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    inv = ax.transData.inverted()
    bad = []
    for t, left, right in FITS:
        (x0, _), (x1, _) = inv.transform(t.get_window_extent(r).get_points())
        limit = inv.transform(right.get_window_extent(r).get_points())[0][0] - 6 if hasattr(right, "get_window_extent") else right
        if x1 > limit or x0 < left:
            bad.append(f"{t.get_text()!r} spans {x0:.0f} to {x1:.0f}, room {left:.0f} to {limit:.0f}")
    if bad:
        raise SystemExit("text overflows its box:\n  " + "\n  ".join(bad))


def label_lines(ax, cx, y, items, left, right, ha="center"):
    """Lines of text stacked from y: items are (text, fontsize, color, bold); recorded for the fit check."""
    for text, size, color, bold in items:
        t = ax.text(cx, y, text, fontsize=size, color=color, fontweight="bold" if bold else "normal", ha=ha,
                    va="center", zorder=5)
        FITS.append((t, left, right))
        y += size * 1.75


def data_shape(ax, x, y, w, h, color, title, lines=(), slant=18):
    """Data: a parallelogram (the flowchart shape for data), white, outlined in the data set's color."""
    ax.add_patch(Polygon([(x + slant, y), (x + w, y), (x + w - slant, y + h), (x, y + h)], closed=True, fc="white",
                         ec=color, lw=2, zorder=2))
    items = [(title, 11.5, color, True)] + [(t, 9, GREY, False) for t in lines]
    total = sum(sz * 1.75 for _, sz, _, _ in items) - items[-1][1] * 1.75
    label_lines(ax, x + w / 2, y + h / 2 - total / 2, items, x + slant + 4, x + w - slant - 4)


def funnel(ax, x, y, w, h, color, title, lines=(), widen=False, dashed=False, inset=30):
    """A model part that maps between sizes: an encoder narrows (wide side left), a decoder widens."""
    edge, tint = color
    pts = ([(x, y + inset), (x + w, y), (x + w, y + h), (x, y + h - inset)] if widen else
           [(x, y), (x + w, y + inset), (x + w, y + h - inset), (x, y + h)])
    ax.add_patch(Polygon(pts, closed=True, fc=tint, ec=edge, lw=2, ls=(0, (4, 3)) if dashed else "solid", zorder=2))
    items = [(title, 11.5, edge, True)] + [(t, 9, INK, False) for t in lines]
    total = sum(sz * 1.75 for _, sz, _, _ in items) - items[-1][1] * 1.75
    label_lines(ax, x + w / 2, y + h / 2 - total / 2, items, x + 8, x + w - 8)


def latent(ax, cx, cy, r, color, lines=()):
    edge, tint = color
    ax.add_patch(Circle((cx, cy), r, fc=tint, ec=edge, lw=2, zorder=2))
    ax.text(cx, cy - 12, "z", fontsize=20, fontweight="bold", style="italic", color=edge, ha="center", va="center",
            zorder=5)
    label_lines(ax, cx, cy + 14, [(t, 9, INK, False) for t in lines], cx - r + 6, cx + r - 6)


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


def right_edge(fig, ax, t):
    """Where text t ends, in drawing units."""
    ext = t.get_window_extent(fig.canvas.get_renderer())
    return ax.transData.inverted().transform((ext.x1, ext.y0))[0]


def key(fig, ax, x, y, s, color=GREY, bold=False):
    """Legend text starting at x; returns its right edge, where the next legend item can start."""
    return right_edge(fig, ax, ax.text(x, y, s, fontsize=9.5, color=color, fontweight="bold" if bold else "normal",
                                       va="center"))


def text_width(fig, ax, s, size=BODY, bold=False):
    t = ax.text(0, 0, s, fontsize=size, fontweight="bold" if bold else "normal")
    w = right_edge(fig, ax, t)
    t.remove()
    return w


def wrap(fig, ax, s, width, size=BODY, bold=False):
    """s broken into lines no wider than width (drawing units), word by word, measured at this font size."""
    lines, cur = [], ""
    for word in s.split():
        trial = f"{cur} {word}".strip()
        if cur and text_width(fig, ax, trial, size, bold) > width:
            lines.append(cur)
            cur = word
        else:
            cur = trial
    return lines + [cur] if cur else lines


def card(fig, ax, x, y, w, title, items, h=None, color=CARD, head=34, pad=16):
    """A card: a title over items, each ("p", text) a paragraph, ("b", text) a bullet or (k, text) step k, wrapped
    to the card's width. Without h, returns the height the card needs; with h, draws it that tall."""
    lines, dy = [], 0
    for i, (kind, s) in enumerate(items):
        indent = 0 if kind == "p" else 17
        dy += GAP if i else 0
        for j, line in enumerate(wrap(fig, ax, s, w - 2 * pad - indent)):
            lines.append((indent, dy, line, "" if j or kind == "p" else "•" if kind == "b" else f"{kind}."))
            dy += STEP
    need = head + 14 + dy + 8
    if h is None:
        return need
    edge, tint = color
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=9", lw=1.6, ec=edge, fc="white",
                                zorder=2))
    ax.add_patch(FancyBboxPatch((x + 4, y + 4), w - 8, head - 4, boxstyle="round,pad=0,rounding_size=6", lw=0, fc=tint,
                                zorder=3))
    FITS.append((ax.text(x + pad, y + head / 2 + 2, title, color=edge, fontsize=12, fontweight="bold", va="center",
                         zorder=4), x, x + w - 8))
    top = y + head + 14 + STEP / 2
    for indent, dy, line, marker in lines:
        if marker:
            ax.text(x + pad, top + dy, marker, fontsize=BODY, color=edge, fontweight="bold", va="center", zorder=4)
        FITS.append((ax.text(x + pad + indent, top + dy, line, fontsize=BODY, color=INK, va="center", zorder=4),
                     x, x + w - 8))
    return h


def table_card(fig, ax, x, y, w, title, columns, rows, footer, widths, h=None, color=CARD, head=34, pad=16):
    """A card holding a table: columns (headers), rows (cells, wrapped to widths, the first column in bold) and a
    footer paragraph. Without h, returns the height it needs; with h, draws it that tall."""
    gap = 16
    cells = [[wrap(fig, ax, c, cw, bold=(k == 0)) for k, (c, cw) in enumerate(zip(r, widths))] for r in rows]
    heights = [max(len(c) for c in r) * STEP + 8 for r in cells]
    foot = wrap(fig, ax, footer, w - 2 * pad)
    need = head + 14 + STEP + 8 + sum(heights) + 10 + len(foot) * STEP + 8
    if h is None:
        return need
    edge, tint = color
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=9", lw=1.6, ec=edge, fc="white",
                                zorder=2))
    ax.add_patch(FancyBboxPatch((x + 4, y + 4), w - 8, head - 4, boxstyle="round,pad=0,rounding_size=6", lw=0, fc=tint,
                                zorder=3))
    FITS.append((ax.text(x + pad, y + head / 2 + 2, title, color=edge, fontsize=12, fontweight="bold", va="center",
                         zorder=4), x, x + w - 8))
    xs = [x + pad + sum(widths[:k]) + gap * k for k in range(len(widths))]
    ty = y + head + 14 + STEP / 2
    for cx, c, cw in zip(xs, columns, widths):
        FITS.append((ax.text(cx, ty, c, fontsize=BODY, color=edge, fontweight="bold", va="center", zorder=4), cx - 2, cx + cw))
    ty += STEP / 2 + 8
    for r, rh in zip(cells, heights):
        ax.add_line(Line2D([x + pad, x + w - pad], [ty - 4, ty - 4], color="#d5dae1", lw=0.8, zorder=3))
        for k, (cx, lines_, cw) in enumerate(zip(xs, r, widths)):
            for j, line in enumerate(lines_):
                FITS.append((ax.text(cx, ty + STEP / 2 + j * STEP, line, fontsize=BODY, color=INK if k else edge,
                                     fontweight="bold" if k == 0 else "normal", va="center", zorder=4), cx - 2, cx + cw))
        ty += rh
    ty += 10
    for j, line in enumerate(foot):
        FITS.append((ax.text(x + pad, ty + STEP / 2 + j * STEP, line, fontsize=BODY, color=GREY, va="center", zorder=4),
                     x, x + w - 8))
    return h


def card_row(fig, ax, y, specs):
    """Cards side by side from y, all as tall as the tallest; specs are (draw function, x, width, args). Returns the
    row's bottom."""
    h = max(f(fig, ax, x, y, w, *a) for f, x, w, a in specs)
    for f, x, w, a in specs:
        f(fig, ax, x, y, w, *a, h=h)
    return y + h


def main():
    fig = plt.figure(figsize=(W / 72, H / 72))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(H, 0)
    ax.axis("off")

    # title, the idea in plain words, how to read the shapes and arrows
    ax.text(22, 38, "Imputation model: a conditional variational autoencoder (cVAE)", fontsize=16, fontweight="bold",
            color=INK, va="center")
    idea = ["Every cell has a hidden state: what kind of cell it is and what it is doing. Its RNA and its surface "
            "protein are two noisy readouts of that state.",
            "CITE-seq measures both in the same cells, so the model learns from it what protein each state produces, "
            "and how to locate a cell's state from its RNA alone.",
            "On Xenium only the RNA exists, so the model locates each cell's state from its RNA and reads off the "
            "protein that state would produce. Each cell is read on its own."]
    for i, t in enumerate(idea):
        assert right_edge(fig, ax, ax.text(22, 66 + 20 * i, t, fontsize=10.5, color=GREY, va="center")) < W - 22
    ly, x = 136, 22
    ax.add_patch(Polygon([(x + 8, ly - 10), (x + 44, ly - 10), (x + 36, ly + 10), (x, ly + 10)], closed=True,
                         fc="white", ec=GREY, lw=1.6))
    x = key(fig, ax, x + 52, ly, "data") + 30
    x = key(fig, ax, x, ly, "model parts:") + 10
    ax.add_patch(Polygon([(x, ly - 11), (x + 36, ly - 5), (x + 36, ly + 5), (x, ly + 11)], closed=True, fc="#eef0f3",
                         ec=GREY, lw=1.6))
    x = key(fig, ax, x + 44, ly, "network,") + 12
    ax.add_patch(Circle((x + 11, ly), 11, fc="#eef0f3", ec=GREY, lw=1.6))
    x = key(fig, ax, x + 30, ly, "cell state,") + 12
    ax.add_patch(FancyBboxPatch((x, ly - 10), 34, 20, boxstyle="round,pad=0,rounding_size=4", fc="#eef0f3", ec=GREY,
                                lw=1.6))
    x = key(fig, ax, x + 42, ly, "likelihood") + 30
    ax.add_line(Line2D([x, x + 34], [ly, ly], color=GREY, lw=2, ls=(0, (4, 3))))
    x = key(fig, ax, x + 42, ly, "dashed: used only in training (parts and arrows)") + 30
    for col, t, dashed in [(TRAIN, "training path", True), (PRED, "prediction path", False), (BOTH, "both", False)]:
        arrow(ax, [(x, ly), (x + 34, ly)], col, dashed=dashed)
        x = key(fig, ax, x + 42, ly, t, col, bold=True) + 24
    badge(ax, x + 16, ly, 1, GREY)
    x = key(fig, ax, x + 34, ly, "planned upgrade, below")
    assert x < W - 22, "the legend runs past the canvas"

    # the main diagram: data in (left), the model (middle panel), data compared with and produced (right)
    ax.text(22, 180, "DATA IN", fontsize=10, fontweight="bold", color=GREY, va="center")
    ax.text(1168, 180, "COMPARED WITH AND PRODUCED", fontsize=10, fontweight="bold", color=GREY, va="center")
    px, py, pw, ph = 296, 166, 852, 500
    ax.add_patch(FancyBboxPatch((px, py), pw, ph, boxstyle="round,pad=0,rounding_size=14", lw=1.5, ec="#c9ced6",
                                fc="#f5f6f8", zorder=0))
    ax.text(px + 18, py + 22, "THE MODEL", fontsize=11, fontweight="bold", color=LIK[0], va="center")
    ax.text(px + 112, py + 22, "learned from CITE-seq; the same trained parts read Xenium", fontsize=9.5, color=GREY,
            va="center")

    # data in
    data_shape(ax, 22, 205, 252, 66, TRAIN, "CITE-seq RNA",
               ["training · 5,009 panel genes", "stage B: made Xenium-like"])
    data_shape(ax, 22, 281, 252, 66, PRED, "Xenium RNA",
               ["prediction · the same genes", "medians 285 and 462 transcripts per cell"])
    data_shape(ax, 22, 446, 252, 66, TRAIN, "CITE-seq antibody counts",
               ["training · the same cells", "46 antibodies"])
    for i, t in enumerate(["Stage B: a simulator thins the CITE-seq", "RNA, mixes in a neighbor's RNA and adds",
                           "false detections, as on Xenium, so the", "model learns to read Xenium-like RNA."]):
        ax.text(22, 548 + 17 * i, t, fontsize=9, color=GREY, va="center")

    # the model
    ex, ew = 336, 196                                            # the encoders' column
    funnel(ax, ex, 205, ew, 142, ENC, "RNA encoder", ["the student", "MLP 5,009 → 256 → 256"])
    funnel(ax, ex, 411, ew, 142, ENC, "Helper encoder", ["the teacher", "sees RNA and protein", "MLP, 2 layers of 256"],
           dashed=True)
    zx, zy, zr = 652, 276, 56
    latent(ax, zx, zy, zr, LAT, ["cell state,", "20 coordinates"])
    funnel(ax, 772, 205, 180, 142, DEC, "Protein decoder", ["MLP 20 → 128 → 46", "softplus: never negative"],
           widen=True)
    ax.add_patch(FancyBboxPatch((990, 222), 140, 108, boxstyle="round,pad=0,rounding_size=8", lw=2, ec=LIK[0],
                                fc=LIK[1], ls=(0, (4, 3)), zorder=2))
    label_lines(ax, 1060, 246, [("Likelihood", 11.5, LIK[0], True), ("depth × (pool", 9, INK, False),
                                ("background + value),", 9, INK, False), ("negative binomial", 9, INK, False)],
                996, 1124)
    badge(ax, zx + 0.71 * zr, zy - 0.71 * zr, 1, LAT[0])                  # on the edges of the parts they would change
    badge(ax, ex + 134, 205 + 30 * 134 / ew, 2, ENC[0])

    # arrows: data into the encoders
    arrow(ax, [(256, 238), (ex, 238)], TRAIN, dashed=True)
    arrow(ax, [(256, 314), (ex, 314)], PRED)
    arrow(ax, [(256, 479), (ex, 479)], TRAIN, dashed=True)
    # the KL term between the two encoders, the two ways z is drawn, and on through the decoder
    arrow(ax, [(ex + 62, 347 - 9), (ex + 62, 411 + 9)], TRAIN, "KL term pulls the\nteacher's and student's\nclouds together",
          (ex + 74, 379), dashed=True, both=True)
    arrow(ax, [(ex + ew, 276), (zx - zr, 276)], PRED, "prediction:\nz from here", ((ex + ew + zx - zr) / 2 + 2, 226),
          ha="center")
    arrow(ax, [(ex + ew, 482), (zx, 482), (zx, zy + zr)], TRAIN, "training: z from here", (zx + 10, 420), dashed=True)
    arrow(ax, [(zx + zr, 276), (772, 276)], BOTH)
    arrow(ax, [(952, 276), (990, 276)], TRAIN, dashed=True)

    # compared with (the measured counts, as in DATA IN) and produced
    data_shape(ax, 1168, 222, 312, 108, TRAIN, "Measured antibody counts",
               ["the same counts as in DATA IN;", "training maximizes a lower bound on", "their likelihood (the ELBO)"])
    arrow(ax, [(1130, 276), (1176, 276)], TRAIN, dashed=True)     # to the parallelogram's slanted edge
    data_shape(ax, 1168, 446, 312, 110, PRED, "Protein for each cell",
               ["46 proteins: median and a 90% range", "flags: far from the reference,", "low depth, mixed outline"])
    arrow(ax, [(870, 330), (870, 501), (1176, 501)], PRED, "100 samples of z, decoded", (884, 486))

    # what each model part does, in plain words
    notes = [(ex, ["Encoders read their inputs. The teacher,", "used only in training, sees the protein;",
                   "the KL term teaches the student", "where cells with that RNA sit."]),
             (604, ["z is a cloud, not a point:", "a Gaussian whose spread", "is the uncertainty."]),
             (800, ["The decoder gives 46 proteins, free", "of assay background, never negative.",
                    "The likelihood adds the pool's antibody", "background, scales by the cell's antibody",
                    "depth, then negative binomial noise."])]
    for x, lines in notes:
        for i, t in enumerate(lines):
            ax.text(x, 572 + 17 * i, t, fontsize=9, color=GREY, va="center")

    # checks: how the model is judged
    ax.text(22, 704, "CHECKS", fontsize=10.5, fontweight="bold", color=CHECK[0], va="center")
    y4, h4, bw = 720, 194, 377
    box(ax, 296, y4, bw, h4, CHECK, "Held out donors", "CITE-seq, never seen in training", "stage A", head=48,
        size=9.5, step=18, top=21,
        lines=["• Accuracy against totalVI: per cell type, the", "  difference in median within type Spearman,",
               "  pooled as the median over the six types; its", "  90% donor interval must stay above −0.03, and",
               "  no single type may fall below −0.04", "• 90% count ranges must hold 85 to 95% of",
               "  measured counts, and the PIT should be flat"])
    box(ax, 699, y4, bw, h4, CHECK, "Held out, degraded RNA", "thinned to each slide's profile", "stage B", head=48,
        size=9.5, step=18, top=21,
        lines=["• The same pooled statistic must come out", "  above 0 for both slides' profiles: the model",
               "  has to beat totalVI on Xenium-like RNA", "• Both models get the same thinned counts"])
    box(ax, 1102, y4, bw + 1, h4, CHECK, "COMET on the same sections", "10 shared proteins", "stage B", head=48,
        size=9.5, step=18, top=21,
        lines=["• Its own measurement model: gain × (own", "  protein + neighbors' light) + autofluorescence",
               "• 7 of its 10 markers are read inside the cell,", "  so comparisons are of ranks, not levels",
               "• Agreement should be lower in the cells the", "  model flags"])
    arrow(ax, [(1324, 556), (1324, y4)], CHECK[0])

    # how it works, in cards; then why the design makes sense and where it can fall short
    c3, g = 470, 24                                                    # three cards of 470 across 22 to 1480
    xs = [22, 22 + c3 + g, 22 + 2 * (c3 + g)]
    y6 = y4 + h4 + 34
    x = key(fig, ax, 22, y6, "HOW IT WORKS", CARD[0], bold=True)
    key(fig, ax, x + 14, y6, "the chosen setting: 20 coordinates at width 256 (24 and 32 are under test)")
    y = card_row(fig, ax, y6 + 16, [
        (table_card, xs[0], 2 * c3 + g, ("What goes in", ["", "CITE-seq cell (training)", "Xenium cell (prediction)"], [
            ["RNA", "Counts on the 5,009 genes Xenium also measures, a median of 1,261 per cell, read as log(1 + count) "
                    "with no library size normalization",
             "Counts on the same 5,009 genes: medians of 285 and 462 per cell on the two slides"],
            ["Protein", "46 antibody counts, the training targets", "None"],
            ["Pool", "Which of the 7 sequencing pools the cell came from", "Not needed"],
            ["Antibody depth", "One number per cell, computed before training (at right)", "Not needed"]],
            "Never read by the model: AMP's cell type and cluster labels, and cell positions. They are used only to "
            "split donors into folds, to score results, and in the stage B simulator.", [120, 386, 386])),
        (card, xs[2], c3, ("Antibody depth", [
            ("p", "How readily a cell picks up antibody, apart from its protein, taken from the antibodies it does not "
                  "express (all 58):"),
            (1, "In each pool, find each antibody's background: the center of the cells that don't express it."),
            (2, "Measure each of the cell's counts against that background, on a log scale."),
            (3, "Split the cell's values into a background group and an expressed group, and take the background "
                "group's average."),
            (4, "Raise e to that average, and scale so the median cell is 1.")]))])
    y = card_row(fig, ax, y + 20, [
        (card, xs[0], c3, ("One training step", [
            (1, "Draw a point from the teacher's cloud and decode it into 46 values."),
            (2, "Score the measured counts under the likelihood: depth × (pool background + value), with negative "
                "binomial noise. The pool backgrounds and one dispersion per protein are learned."),
            (3, "Subtract the KL term, how far apart the teacher's and the student's clouds are. Its weight ramps from "
                "0 to 1 over the first 20 epochs."),
            ("p", "Maximizing the total, the ELBO, trains every part at once. It is a lower bound on how probable the "
                  "measured protein is given the RNA."),
            ("p", "Stopping: after each epoch, the inner validation donors' protein is scored from RNA alone "
                  "(importance weighted, 32 teacher draws). The best epoch is kept, and training stops after 15 "
                  "epochs without improvement. The same score chose 20 coordinates at width 256: 0.40 per cell ahead "
                  "of 16 on the 5 fold mean, and ahead in every fold.")])),
        (card, xs[1], c3, ("The teacher and the student", [
            ("b", "The teacher (helper encoder) reads the RNA and the protein counts divided by depth, and gives a "
                  "cloud over the 20 coordinates: a center and a spread for each, 40 numbers. Seeing the protein, it "
                  "places the cell precisely."),
            ("b", "The student (RNA encoder) reads only the RNA and gives its own cloud."),
            ("b", "The KL term pulls the two clouds together, which teaches the student where the teacher places "
                  "cells. Where nearly identical RNA comes with different protein, the teacher puts the cells apart "
                  "and the student cannot, so its cloud widens: its width comes to mean how much RNA alone can tell."),
            ("b", "Why a teacher: with 46 counts, only a narrow region of the space explains a cell's protein, and "
                  "blind draws from the student's cloud would rarely land there. The teacher never predicts; it also "
                  "scores the model on donors whose protein is known.")])),
        (card, xs[2], c3, ("Prediction and what comes out", [
            (1, "A Xenium cell's RNA goes into the student, which gives its cloud."),
            (2, "100 points are drawn from the cloud and decoded into 46 values each."),
            (3, "Per protein, the median of the 100 is the best estimate, and the 5th to 95th percentiles are the "
                "90% range."),
            ("p", "A tight cloud gives narrow ranges: RNA pins the protein down. A wide cloud gives wide ranges: RNA "
                  "can't tell, and the range says so."),
            ("p", "The output is the background free CITE-seq signal per unit of depth: comparable across cells for "
                  "one protein, not across proteins, and not molecules of protein."),
            ("p", "On held out CITE-seq donors, depth and background are added back and counting noise is drawn, for "
                  "the calibration checks. Flags for cells far from the reference, with low depth or a mixed outline "
                  "are planned, not built.")]))])
    c2 = (W - 44 - g) / 2
    y7 = y + 34
    ax.text(22, y7, "WHY THIS DESIGN, AND ITS LIMITS", fontsize=10.5, fontweight="bold", color=CARD[0], va="center")
    y = card_row(fig, ax, y7 + 16, [
        (card, 22, c2, ("Why it makes sense", [
            ("b", "Protein from RNA, not RNA from RNA: protein is what Xenium lacks. A joint model like totalVI also "
                  "reconstructs RNA, whose likelihood would dominate: even a perfect fit of a cell's RNA scores about "
                  "−766 nats (median cell), against about −136 for its protein, so the latent space would organize "
                  "around RNA."),
            ("b", "One shared state for all 46 proteins: they move together with cell type and activation, so each "
                  "borrows strength from the others. In the reference, 20 directions hold 89% of protein variance "
                  "(AMP's CLR), and 53% of it lies between the six cell types."),
            ("b", "Ranges, not just numbers: with a few hundred transcripts per Xenium cell, RNA often can't pin "
                  "protein down, and the range shows how much it can."),
            ("b", "Measurement kept apart from biology: antibody depth and pool background are CITE-seq artifacts, "
                  "removed so the output is the quantity each assay's measurement model starts from. COMET's adds its "
                  "own gain, neighbors' light and autofluorescence."),
            ("b", "Each cell is read on its own: the dissociated reference has no neighbors to learn from."),
            ("b", "Stage B trains on degraded copies: the simulator thins CITE-seq RNA to Xenium depth, applies each "
                  "gene's detection rate, mixes in another cell's RNA and adds false detections.")])),
        (card, 22 + c2 + g, c2, ("Where it can fall short", [
            ("b", "The student's cloud is a single Gaussian: if RNA fits two distinct states, it stretches over both "
                  "and puts draws in the gap between them. The planned mixture and flow priors address this."),
            ("b", "Count ranges too narrow where proteins vary: for the chosen setting, 34 of 83 expressed protein and "
                  "cell type pairs (41%) fall below 85% coverage, though overall coverage is 91 to 92%. The inner "
                  "validation checks are set up to find why."),
            ("b", "Depth inflated in myeloid cells: they express many antibodies moderately, and the split can count "
                  "those as background (CD14 falls in the background group in more than half of myeloid cells in "
                  "every pool). Part of their median depth of 1.26 is real expression, which shrinks myeloid levels; "
                  "an ablation on the inner validation donors would size it."),
            ("b", "Only the 46 reference proteins: 7 have no gene of their own on the panel (the three CD45 "
                  "antibodies, HLA-DR, CD127, CD24 and CD69) and rely on correlated genes."),
            ("b", "A fixed gene list: a different panel means retraining, unless the planned gene token encoder is "
                  "built.")]))])

    # planned upgrades, numbered like the badges on the parts they would change; held back; ruled out
    y8 = y + 34
    ax.text(22, y8, "PLANNED UPGRADES", fontsize=10.5, fontweight="bold", color=GREY, va="center")
    y5, h5 = y8 + 16, 194
    for i, t in enumerate(["None of these change what stage A", "tests now.", "",
                           "Ruled out as the imputation model:", "VQ-VAE or VQ-GAN, and masked token",
                           "transformers such as MaskGIT; they", "would weaken calibrated uncertainty."]):
        ax.text(22, y5 + 18 + 17 * i, t, fontsize=9, color=GREY, va="center")
    box(ax, 296, y5, 540, h5, LAT, "Richer prior over z", "replaces the Gaussian one step at a time, only when needed",
        head=48, number=1, size=9.5, step=18, top=70,
        lines=["A two level prior (cell type first, then within type) is an alternative to the mixture",
               "and the flow. Diffusion only if the flow fails coverage or PIT; it is fit afterward, and",
               "the decoder and likelihood are unchanged. Each step must earn its place on inner validation",
               "donors with degraded RNA: coverage, PIT within cell groups, interval width and CRPS."])
    chips(fig, ax, 312, y5 + 58, [("Gaussian", "now"), ("Gaussian mixture", "several Gaussians"),
                                  ("Normalizing flow", "RealNVP or MAF"), ("Latent diffusion", "or rectified flow")], LAT)
    box(ax, 862, y5, 308, h5, ENC, "Gene token RNA encoder", "replaces the MLP", head=48, number=2, size=9.5, step=18,
        top=21, lines=["• A small transformer reads genes as tokens,", "  not as a fixed gene list, so one model",
                       "  can read any panel, at a higher cost per cell", "• Masked gene pretraining (some genes",
                       "  hidden) helps it cope with dropped genes", "  and with other panels"])
    box(ax, 1196, y5, 284, h5, HELD, "Held back until stage B works", "added later, or only if needed", head=48,
        size=9.5, step=18, top=21,
        lines=["• CD45 penalty (soft): scaled CD45RA plus", "  CD45RO can't exceed total CD45",
               "• COMET in training (milestone 2), undecided:", "  if used, fit on 100153F1S and frozen before",
               "  PSRGEN, or one protein left out",
               "• Sohn's hybrid objective (coded, off), if", "  predictions from RNA alone lag the fit"])
    height = y5 + h5 + 24                                             # cut the canvas to the content
    assert height <= H, "the content runs past the canvas"
    fig.set_size_inches(W / 72, height / 72)
    ax.set_ylim(height, 0)
    check_fits(fig, ax)

    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "imputation_model")
    for ext in ("pdf", "png", "svg"):
        fig.savefig(f"{out}.{ext}", dpi=150 if ext == "png" else None, facecolor="white")
    print(f"wrote {out}.pdf, .png, .svg")


if __name__ == "__main__":
    main()
