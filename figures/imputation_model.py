"""The imputation model in one figure, for readers outside the project, shown rather than told. Two panels share
the same parts: training on CITE-seq (top) and prediction (bottom). Each starts from one cell's inputs, drawn as data
parallelograms on the left: in training the cell's RNA, its 46 antibody counts, its antibody depth, its sequencing
pool and its sample; in prediction only the RNA, with the inputs it does not need drawn as dotted ghosts, in the same
order. The latent space is a plane holding the clouds the networks give. In training the encoder q(z | RNA, protein)
gives a narrow cloud, a point drawn from it is decoded into 46 values, the likelihood turns them into expected counts
(depth x pool background + depth^beta_i x gamma_s x value, the combined term with each training sample's scale
gamma_s, centered) and scores the measured counts, and the KL term pulls the prior network's (p(z | RNA)) wider cloud
toward the encoder's; an inset shows why the prior's cloud widens (two cells with the same RNA and different
protein). In prediction, draws from the prior's cloud are decoded into a median and a 90% range per protein. Then the
checks; the donors, fold by fold, from the inner validation split, with where each role is used in the model; the
donor effect, with D1 to D4 marking where in the model it shows; and the planned upgrades, each numbered like a badge
on the part it would change. Data are white parallelograms outside the panels and model parts are inside; dashed
parts and arrows are used only in training; purple is the training path, green prediction. Drawn in the plan
figure's style (protein_atlas_plan_v2: the same colors, boxes and solid against dashed borders).

    python figures/imputation_model.py --split work/phase1/splits_donor_k5_inner.csv

The split table has one row per fold and donor: fold, donor, role (train, inner_val or test) and stratum (OA for the
osteoarthritis donors); any role other than inner_val or test counts as training
(train_only_OA among them). Folds are numbered 0 to 4, as in the runs and the z figures. Writes
figures/imputation_model.pdf, .png and .svg.
"""
import argparse
import os

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
matplotlib.rcParams["font.family"] = "DejaVu Sans"   # the same text widths, and fit checks, on every machine
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import patheffects  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Circle, Ellipse, FancyArrowPatch, FancyBboxPatch, Patch, Polygon, Rectangle  # noqa: E402
from matplotlib.text import Text  # noqa: E402
from matplotlib.transforms import Affine2D  # noqa: E402

INK, GREY, FAINT = "#111111", "#555555", "#9aa1ab"
TRAIN, PRED, BOTH = "#6a3db8", "#2e7a4f", "#555555"   # paths, for arrows and data outlines: training, prediction, both
                                                        # (the plan figure's colors for CITE-seq data and output)
CHECK = ("#1f6a86", "#e3eef1")      # checks
ENC = ("#2b6cb0", "#e6eef9")        # networks (multilayer perceptrons) and the prior's cloud
LAT = ("#a66a00", "#f8efdc")        # the latent space; also inner validation donors, as in figures/stage_a.py
DEC = ("#c05621", "#fbebe2")        # the decoder
LIK = ("#3d4f63", "#e9edf2")        # likelihoods (measurement models)
HELD = ("#5b5b5b", "#efefef")       # off now, added only if needed
DONOR = ("#b3245a", "#f9e6ee")      # the donor effect: the D marks and their cards
ROLE = {"train": TRAIN, "inner_val": LAT[0], "test": PRED}
HIGH = ["300-0221", "300-2660", "301-1468"]   # inner donors furthest above the predictions, d 24 centered
LOW = ["300-0469", "300-0414", "300-0149"]    # and furthest below
W, H = 1500, 2100                   # drawing units (points); H is cut to the content at the end
FITS = []                           # (text, left, right) of every shape's text, checked against its shape after drawing


def badge(ax, cx, cy, number, color, r=10):
    """A numbered circle tying a model part to its planned upgrade below."""
    ax.add_patch(Circle((cx, cy), r, fc="white", ec=color, lw=1.8, zorder=6))
    ax.text(cx, cy, str(number), fontsize=9.5, fontweight="bold", color=color, ha="center", va="center", zorder=7)


def dmark(ax, cx, cy, k):
    """A D mark (D1 to D4): where in the model the donor effect shows, explained in its card below."""
    ax.add_patch(FancyBboxPatch((cx - 15, cy - 9), 30, 18, boxstyle="round,pad=0,rounding_size=4", fc=DONOR[0],
                                ec="white", lw=1.2, zorder=6))
    ax.text(cx, cy, f"D{k}", fontsize=9, fontweight="bold", color="white", ha="center", va="center", zorder=7)


def box(ax, x, y, w, h, color, title, sub="", tag="", lines=(), dashed=False, head=52, number=None, d=None, size=10.5,
        step=25, top=28):
    """A box with a tinted header (title, subtitle, tag) and lines of text, the first top below the header and
    the rest step apart; number puts an upgrade badge before the title, d a D mark. A line starting "• " starts a
    bulleted item and one starting with two spaces continues it, both indented after the bullet."""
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
    if d is not None:
        dmark(ax, x + 31, y + 24, d)
        tx = x + 54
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


def para(x, y, w, h, slant):
    return [(x + slant, y), (x + w, y), (x + w - slant, y + h), (x, y + h)]


def data_shape(ax, x, y, w, h, color, title, lines=(), slant=14):
    """Data: a parallelogram (the flowchart shape for data), white, outlined in the data set's color."""
    ax.add_patch(Polygon(para(x, y, w, h, slant), closed=True, fc="white", ec=color, lw=2, zorder=2))
    items = [(title, 11, color, True)] + [(t, 9, GREY, False) for t in lines]
    total = sum(sz * 1.75 for _, sz, _, _ in items) - items[-1][1] * 1.75
    label_lines(ax, x + w / 2, y + h / 2 - total / 2, items, x + slant + 4, x + w - slant - 4)


def ghost(ax, x, y, w, h, text, slant=10):
    """An input this cell does not need: a dotted, faded parallelogram."""
    ax.add_patch(Polygon(para(x, y, w, h, slant), closed=True, fc="white", ec=FAINT, lw=1.3, ls=(0, (1.5, 2.5)),
                         zorder=2))
    FITS.append((ax.text(x + w / 2, y + h / 2, text, fontsize=9, color=FAINT, ha="center", va="center", zorder=5),
                 x + slant, x + w - slant))


def funnel(ax, x, y, w, h, color, title, lines=(), widen=False, dashed=False, inset=14):
    """A model part that maps between sizes: an encoder narrows (wide side left), a decoder widens."""
    edge, tint = color
    pts = ([(x, y + inset), (x + w, y), (x + w, y + h), (x, y + h - inset)] if widen else
           [(x, y), (x + w, y + inset), (x + w, y + h - inset), (x, y + h)])
    ax.add_patch(Polygon(pts, closed=True, fc=tint, ec=edge, lw=2, ls=(0, (4, 3)) if dashed else "solid", zorder=2))
    items = [(title, 11, edge, True)] + [(t, 8.5, INK, False) for t in lines]
    total = sum(sz * 1.75 for _, sz, _, _ in items) - items[-1][1] * 1.75
    label_lines(ax, x + w / 2, y + h / 2 - total / 2, items, x + 8, x + w - 8)


def plane(ax, x, y, w, h, small=False):
    """The latent space, drawn as a plane: 24 coordinates in the model, 2 of them shown."""
    edge = LAT[0]
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=8", lw=1.6, ec=edge, fc="#fffbf3",
                                zorder=1.2))
    for k in (1, 2, 3):
        ax.add_line(Line2D([x + w * k / 4] * 2, [y + 5, y + h - 5], color="#f1e7d3", lw=0.8, zorder=1.3))
    for k in (1, 2):
        ax.add_line(Line2D([x + 5, x + w - 5], [y + h * k / 3] * 2, color="#f1e7d3", lw=0.8, zorder=1.3))
    if not small:
        ax.text(x + 10, y + 13, "latent space", fontsize=9, fontweight="bold", color=edge, va="center", zorder=5)
        ax.text(x + 86, y + 13, "2 of 24 coordinates shown", fontsize=8.5, color=GREY, va="center", zorder=5)


def cloud(ax, cx, cy, w, h, angle, color, dashed=False, z=3):
    """A Gaussian cloud: nested ellipses, densest at the center, outlined at about two SD."""
    for k, a in ((1.0, 0.10), (0.66, 0.15), (0.33, 0.22)):
        ax.add_patch(Ellipse((cx, cy), w * k, h * k, angle=angle, fc=color, ec="none", alpha=a, zorder=z))
    ax.add_patch(Ellipse((cx, cy), w, h, angle=angle, fc="none", ec=color, lw=1.6,
                         ls=(0, (4, 3)) if dashed else "solid", zorder=z + 0.1))


def draws(ax, cx, cy, w, h, angle, color, n=40, seed=4):
    """Points drawn from a cloud (inside its two SD outline)."""
    rng = np.random.default_rng(seed)
    u = rng.normal(size=(4 * n, 2))
    u = u[np.hypot(*u.T) < 1.9][:n]
    t = np.deg2rad(angle)
    px = cx + w / 4 * u[:, 0] * np.cos(t) - h / 4 * u[:, 1] * np.sin(t)
    py = cy + w / 4 * u[:, 0] * np.sin(t) + h / 4 * u[:, 1] * np.cos(t)
    for a, b in zip(px, py):
        ax.add_patch(Circle((a, b), 2.6, fc=color, ec="white", lw=0.5, zorder=5))


def bars(ax, x, y, w, h, heights, color, mark=None, mark_color=None):
    """A small bar chart from baseline y + h; bar mark in mark_color."""
    bw = w / len(heights)
    for i, v in enumerate(heights):
        ax.add_patch(Rectangle((x + i * bw + 0.8, y + h * (1 - v)), bw - 1.6, h * v, ec="none", zorder=4,
                               fc=mark_color if i == mark else color))
    ax.add_line(Line2D([x, x + w], [y + h, y + h], color=GREY, lw=0.8, zorder=4))


def forest(ax, x, y, w, rows, color, step=15):
    """Per protein: a 90% range (bar with caps) and the median (dot)."""
    for i, (lo, med, hi) in enumerate(rows):
        yy = y + i * step
        ax.add_line(Line2D([x, x + w], [yy, yy], color="#e3e7ec", lw=0.8, zorder=3))
        ax.add_line(Line2D([x + lo * w, x + hi * w], [yy, yy], color=color, lw=2.2, solid_capstyle="butt", zorder=4))
        for e in (lo, hi):
            ax.add_line(Line2D([x + e * w] * 2, [yy - 4, yy + 4], color=color, lw=1.6, zorder=4))
        ax.add_patch(Circle((x + med * w, yy), 3.8, fc=color, ec="white", lw=0.8, zorder=5))


def arrow(ax, pts, color, label="", label_at=None, dashed=False, ha="left", lw=2.2, over=False, both=False,
          zorder=None, size=9.5):
    """A polyline with an arrowhead at its end (both: at its start too); label in bold at label_at (x, y), with
    ha its alignment. over: drawn above other arrows with a white edge, so a crossing reads as one line over."""
    ls = (0, (4, 3)) if dashed else "solid"
    z = zorder if zorder is not None else 1.5 if over else 1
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
        ax.text(*label_at, label, color=color, fontsize=size, fontweight="bold", ha=ha, va="center", linespacing=1.25,
                zorder=5)


def right_edge(fig, ax, t):
    """Where text t ends, in drawing units."""
    ext = t.get_window_extent(fig.canvas.get_renderer())
    return ax.transData.inverted().transform((ext.x1, ext.y0))[0]


def key(fig, ax, x, y, s, color=GREY, bold=False, size=9.5):
    """Text starting at x; returns its right edge, where the next item can start."""
    return right_edge(fig, ax, ax.text(x, y, s, fontsize=size, color=color, fontweight="bold" if bold else "normal",
                                       va="center"))


def panel(fig, ax, x, y, w, h, name, sub, color):
    """A shaded panel holding model parts, named at its top left."""
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=14", lw=1.5, ec="#c9ced6",
                                fc="#f5f6f8", zorder=0))
    e = key(fig, ax, x + 16, y + 17, name, color, bold=True, size=11)
    key(fig, ax, e + 10, y + 17, sub)
    return e + 10


def role_chip(fig, ax, x, y, role, text):
    """A small square in the role's color and its text; returns the right edge."""
    ax.add_patch(Rectangle((x, y - 5), 10, 10, fc=ROLE[role], ec="none", zorder=5))
    return key(fig, ax, x + 15, y, text, ROLE[role], bold=True, size=9)


def legend(fig, ax, ly):
    x = 22
    ax.add_patch(Polygon(para(x, ly - 10, 44, 20, 8), closed=True, fc="white", ec=GREY, lw=1.6))
    x = key(fig, ax, x + 52, ly, "data") + 22
    ax.add_patch(Polygon(para(x, ly - 10, 44, 20, 8), closed=True, fc="white", ec=FAINT, lw=1.3, ls=(0, (1.5, 2.5))))
    x = key(fig, ax, x + 52, ly, "not needed") + 22
    ax.add_patch(Polygon([(x, ly - 11), (x + 36, ly - 5), (x + 36, ly + 5), (x, ly + 11)], closed=True, fc="#eef0f3",
                         ec=GREY, lw=1.6))
    x = key(fig, ax, x + 44, ly, "network") + 22
    ax.add_patch(FancyBboxPatch((x, ly - 11), 40, 22, boxstyle="round,pad=0,rounding_size=4", fc="#fffbf3",
                                ec=LAT[0], lw=1.4))
    ax.add_patch(Ellipse((x + 20, ly), 26, 10, fc=ENC[0], alpha=0.2, ec=ENC[0], lw=1.2))
    x = key(fig, ax, x + 48, ly, "latent space, a cloud") + 22
    ax.add_patch(FancyBboxPatch((x, ly - 10), 34, 20, boxstyle="round,pad=0,rounding_size=4", fc="#eef0f3", ec=GREY,
                                lw=1.6))
    x = key(fig, ax, x + 42, ly, "likelihood") + 22
    ax.add_line(Line2D([x, x + 34], [ly, ly], color=GREY, lw=2, ls=(0, (4, 3))))
    x = key(fig, ax, x + 42, ly, "dashed: used only in training") + 26
    for col, t, dashed in [(TRAIN, "training", True), (PRED, "prediction", False)]:
        arrow(ax, [(x, ly), (x + 34, ly)], col, dashed=dashed)
        x = key(fig, ax, x + 42, ly, t, col, bold=True) + 22
    badge(ax, x + 12, ly, 1, GREY)
    x = key(fig, ax, x + 30, ly, "planned upgrade") + 20
    dmark(ax, x + 15, ly, 1)
    x = key(fig, ax, x + 36, ly, "donor effect")
    assert x < W - 22, "the legend runs past the canvas"


def folds(fig, ax, x0, y0, split):
    """One row per fold, one square per donor, from the inner validation split: held out (green), inner validation
    (amber), training (purple). The RA donors are ordered by the fold that holds them out, so each fold's held out
    donors form a block; the 9 OA donors (right) are never held out. Triangles over a column mark the inner donors
    furthest above (up) and below (down) the predictions. Returns the bottom edge."""
    d = split.drop_duplicates(["fold", "donor"])
    test_fold = d[d.role == "test"].set_index("donor").fold
    donors = d.drop_duplicates("donor")[["donor", "stratum"]].assign(oa=lambda t: t.stratum == "OA")
    donors["held_in"] = donors.donor.map(test_fold).fillna(99)
    order = donors.sort_values(["oa", "held_in", "donor"]).donor.tolist()
    roles = d.pivot(index="donor", columns="fold", values="role")
    assert len(order) == 79 and (donors.oa.sum(), len(roles.columns)) == (9, 5)
    pitch, w, rh, rstep = 8.5, 7.4, 12, 17
    for k, fold in enumerate(sorted(roles.columns)):
        y = y0 + k * rstep
        for i, donor in enumerate(order):
            ax.add_patch(Rectangle((x0 + i * pitch, y), w, rh, fc=ROLE.get(roles.loc[donor, fold], TRAIN), ec="none", zorder=3))
        ax.text(x0 - 8, y + rh / 2, f"fold {k}", fontsize=8.5, color=GREY, ha="right", va="center")
    for donors_, up in ((HIGH, True), (LOW, False)):
        for donor in donors_:
            cx = x0 + order.index(donor) * pitch + w / 2
            ty = y0 - 7
            pts = [(cx - 4, ty + 3), (cx + 4, ty + 3), (cx, ty - 4)] if up else [(cx - 4, ty - 4), (cx + 4, ty - 4),
                                                                               (cx, ty + 3)]
            ax.add_patch(Polygon(pts, closed=True, fc=DONOR[0], ec="none", zorder=4))
    yb = y0 + 4 * rstep + rh + 9
    n_ra = len(order) - int(donors.oa.sum())
    for a, b, s in ((0, n_ra, f"{n_ra} RA donors, each held out once"), (n_ra, len(order), "9 OA, never")):
        xa, xb = x0 + a * pitch, x0 + b * pitch - (pitch - w)
        ax.add_line(Line2D([xa, xa, xb, xb], [yb - 4, yb, yb, yb - 4], color=GREY, lw=0.9))
        ax.text((xa + xb) / 2, yb + 12, s, fontsize=8.5, color=GREY, ha="center", va="center")
    return yb + 20, x0 + len(order) * pitch


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", default="work/phase1/splits_donor_k5_inner.csv")
    args = ap.parse_args()
    split = pd.read_csv(args.split)

    fig = plt.figure(figsize=(W / 72, H / 72))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(H, 0)
    ax.axis("off")

    ax.text(22, 34, "Imputation model: a conditional variational autoencoder (cVAE)", fontsize=16, fontweight="bold",
            color=INK, va="center")
    sub = ("Every cell has a hidden state, and RNA and protein are two readouts of it. CITE-seq, which measures both, "
           "teaches the model to find the state from RNA and read off the protein.")
    assert right_edge(fig, ax, ax.text(22, 60, sub, fontsize=10.5, color=GREY, va="center")) < W - 22
    legend(fig, ax, 90)

    # TRAINING on CITE-seq: one cell's five inputs, the encoder's cloud, a draw, the likelihood, the KL pull
    dy = 16                                                            # room for the header's second line
    dy2 = 48                                                           # room for the sample input
    x = panel(fig, ax, 280, 112, 870, 304 + dy + dy2, "TRAINING", "on CITE-seq: every part learns at once, "
              "maximizing the likelihood score minus KL (the ELBO),", TRAIN)
    e = key(fig, ax, x, 129 + dy, "with the KL's weight ramping up over the first 20 epochs; it stops on the score of")
    key(fig, ax, e + 4, 129 + dy, "the fold's 7 inner validation donors", LAT[0], bold=True)
    role_chip(fig, ax, 940, 129, "train", "the fold's 58 training donors")
    ax.text(22, 129, "CITE-SEQ CELL", fontsize=10, fontweight="bold", color=GREY, va="center")
    above = set(ax.get_children())                                     # all drawn after this moves down dy
    data_shape(ax, 22, 146, 230, 50, TRAIN, "RNA", ["5,009 genes, ~1,250 counts"])
    data_shape(ax, 22, 262, 230, 50, TRAIN, "Protein", ["46 antibody counts"])
    data_shape(ax, 22, 320, 230, 40, TRAIN, "Antibody depth", ["1 number per cell"])
    data_shape(ax, 22, 368, 230, 40, TRAIN, "Pool", ["1 of 7 sequencing pools"])
    data_shape(ax, 22, 416, 230, 40, TRAIN, "Sample", ["1 of 60 or 61 training samples"])
    funnel(ax, 336, 140, 128, 70, ENC, "Prior network", ["p(z | RNA)"])
    funnel(ax, 336, 238, 128, 70, ENC, "Encoder", ["q(z | RNA, protein)"], dashed=True)
    plane(ax, 520, 142, 250, 168)
    sx, sy, sw, sh, sa = 640, 196, 196, 62, 0                          # the prior's cloud (diagonal Gaussians:
                                                                       # axes along the coordinates)
    tx, ty = 676, 266                                                  # the encoder's cloud
    cloud(ax, sx, sy, sw, sh, sa, ENC[0])
    cloud(ax, tx, ty, 70, 26, sa, TRAIN, dashed=True)
    ax.add_patch(Circle((688, 263), 4.2, fc=TRAIN, ec="white", lw=0.8, zorder=6))
    arrow(ax, [(648, 214), (670, 252)], TRAIN, "KL", (640, 238), dashed=True, both=True, zorder=4, ha="right", lw=1.8)
    funnel(ax, 820, 228, 130, 74, DEC, "Decoder", widen=True)
    bars(ax, 975, 240, 66, 46, [.55, .2, .8, .35, .95, .15, .6, .4, .7, .25, .5, .3], DEC[0])
    ax.text(1008, 230, "46 values", fontsize=8.5, color=DEC[0], ha="center", va="center", zorder=5)
    ax.add_patch(FancyBboxPatch((880, 324), 250, 124, boxstyle="round,pad=0,rounding_size=8", lw=2, ec=LIK[0],
                                fc=LIK[1], ls=(0, (4, 3)), zorder=2))
    label_lines(ax, 892, 337, [("Likelihood", 11, LIK[0], True), ("depth × pool background", 9, INK, False),
                               (r"+ depth$^{\beta_i}$ × $\gamma_s$ × value", 9, INK, False),
                               ("negative binomial around it", 9, INK, False),
                               (r"$\gamma_s$: the sample's scale,", 8.5, GREY, False),
                               ("centered over the samples", 8.5, GREY, False)], 886, 1040, ha="left")
    bars(ax, 1048, 372, 70, 44, [.15, .45, .8, 1, .9, .7, .5, .33, .2, .12], LIK[0], mark=6, mark_color=TRAIN)
    ax.text(1083, 364, "measured", fontsize=8, color=TRAIN, ha="center", va="center", zorder=5)
    badge(ax, 474, 144, 2, ENC[0])                                     # on the parts the upgrades would change
    badge(ax, sx + 70, sy - 26, 1, LAT[0])
    dmark(ax, 452, 224, 2)                                             # where the donor effect shows
    dmark(ax, 990, 337, 3)

    arrow(ax, [(246, 171), (336, 171)], TRAIN, "log(1 + count)", (256, 160), dashed=True, size=8)
    arrow(ax, [(268, 171), (268, 254), (336, 254)], TRAIN, dashed=True)
    ax.add_patch(Circle((268, 171), 3.5, fc=TRAIN, ec="none", zorder=2))
    arrow(ax, [(246, 288), (336, 288)], TRAIN, "log(1 + count\n÷ depth)", (256, 273), dashed=True, size=8)
    arrow(ax, [(464, 175), (543, 190)], TRAIN, dashed=True, zorder=4)
    arrow(ax, [(464, 272), (641, 268)], TRAIN, dashed=True, zorder=4)
    arrow(ax, [(688, 263), (820, 265)], TRAIN, "a draw", (716, 278), dashed=True, zorder=4, size=8.5)
    arrow(ax, [(950, 265), (972, 265)], TRAIN, dashed=True)
    arrow(ax, [(1008, 290), (1008, 324)], TRAIN, dashed=True)
    arrow(ax, [(242, 340), (880, 340)], TRAIN, dashed=True)
    arrow(ax, [(242, 388), (880, 388)], TRAIN, dashed=True)
    arrow(ax, [(242, 436), (880, 436)], TRAIN, dashed=True)

    # how the prior learns: two cells with the same RNA and different protein
    plane(ax, 800, 140, 132, 74, small=True)
    cloud(ax, 866, 177, 120, 30, 0, ENC[0])
    for cx, cy, n in ((836, 177, "A"), (896, 177, "B")):
        cloud(ax, cx, cy, 34, 14, 0, TRAIN, dashed=True)
        ax.text(cx, cy - 13, n, fontsize=8, fontweight="bold", color=TRAIN, ha="center", va="center", zorder=6)
    for i, t in enumerate(["Two cells, same RNA,", "different protein: the", "prior's cloud widens",
                           "to cover both"]):
        ax.text(944, 154 + 15 * i, t, fontsize=9, color=GREY, va="center")

    ax.text(1168, 312, "COMPARED WITH", fontsize=10, fontweight="bold", color=GREY, va="center")
    data_shape(ax, 1168, 326, 312, 76, TRAIN, "Measured antibody counts", ["the same 46 counts as Protein"], slant=16)
    arrow(ax, [(1175, 364), (1130, 364)], TRAIN, dashed=True)           # the measured counts go in, to be scored
    mid = set(ax.get_children())                                       # all drawn after this moves down dy2 too

    # PREDICTION: only the RNA, through the trained prior network and decoder
    panel(fig, ax, 280, 436, 870, 190, "PREDICTION", "on Xenium, and on held out CITE-seq donors: the trained prior "
          "network and decoder", PRED)
    ax.text(22, 453, "XENIUM CELL", fontsize=10, fontweight="bold", color=GREY, va="center")
    data_shape(ax, 22, 468, 230, 50, PRED, "RNA", ["same genes; medians 285, 462"])
    ghost(ax, 22, 526, 230, 28, "Protein: none")
    ghost(ax, 22, 560, 230, 28, "Antibody depth: not needed")
    ghost(ax, 22, 594, 230, 28, "Pool, sample: not needed")
    funnel(ax, 336, 458, 128, 70, ENC, "Prior network", ["p(z | RNA)"])
    plane(ax, 520, 458, 250, 156)
    dmark(ax, 748, 471, 1)
    py0 = 538
    cloud(ax, sx, py0, sw, sh, sa, ENC[0])
    draws(ax, sx, py0, sw, sh, sa, PRED)
    ax.text(sx, 600, "draws from the prior's cloud", fontsize=8.5, color=PRED, ha="center", va="center", zorder=5)
    funnel(ax, 820, 502, 130, 74, DEC, "Decoder", widen=True)
    arrow(ax, [(246, 493), (336, 493)], PRED, "log(1 + count)", (256, 482), size=8)
    arrow(ax, [(464, 493), (543, 530)], PRED, zorder=4)
    arrow(ax, [(737, 539), (820, 539)], PRED, zorder=4)
    arrow(ax, [(950, 539), (1182, 539)], PRED)

    ax.text(1168, 453, "PRODUCED", fontsize=10, fontweight="bold", color=GREY, va="center")
    ax.add_patch(Polygon(para(1168, 468, 312, 150, 16), closed=True, fc="white", ec=PRED, lw=2, zorder=2))
    label_lines(ax, 1324, 484, [("Protein for each cell", 11, PRED, True)], 1188, 1460)
    forest(ax, 1214, 507, 200, [(.10, .22, .40), (.45, .62, .78), (.05, .12, .30), (.30, .55, .95), (.20, .31, .43),
                                (.55, .70, .82)], PRED)
    label_lines(ax, 1324, 600, [("median and 90% range, per protein", 8.5, GREY, False)], 1188, 1460)

    # checks
    y4, h4, bw = 676, 194, 377
    ax.text(22, y4 - 16, "CHECKS", fontsize=10.5, fontweight="bold", color=CHECK[0], va="center")
    box(ax, 296, y4, bw, h4, CHECK, "Held out donors", "CITE-seq, never seen in training", "stage A", head=48,
        size=9.5, step=18, top=21, d=4,
        lines=["• No worse than totalVI within cell types", "  (90% donor interval at or above −0.03,",
               "  no type below −0.04)", "• 90% count ranges hold 85 to 95% of counts,",
               "  overall and in most (protein, cell type) pairs",
               "• Randomized PIT near flat within each type"])
    box(ax, 699, y4, bw, h4, CHECK, "Held out, Xenium-like RNA", "after training with the simulator", "stage B",
        head=48, size=9.5, step=18, top=21,
        lines=["• Trained with the simulator: CITE-seq RNA", "  thinned to Xenium depth",
               "• Held out donors' RNA thinned to each slide's", "  profile: above totalVI on the same thinned",
               "  RNA (90% donor interval above 0, both slides)"])
    box(ax, 1102, y4, bw + 1, h4, CHECK, "COMET on the same sections", "10 shared proteins", "stage B", head=48,
        size=9.5, step=18, top=21,
        lines=["• AUC on PSRGEN at least totalVI's on most", "  of the 10 shared proteins",
               "• Agreement lower in the cells the model flags", "• A readout, not a likelihood: gain × (own",
               "  protein + a share of neighbors') + weighted", "  autofluorescence + offset"])
    arrow(ax, [(1324, 618), (1324, y4)], CHECK[0])

    # the donors, fold by fold, and where in the model each role is used
    y6 = y4 + h4 + 50
    ax.text(22, y6 - 16, "DONORS, FOLD BY FOLD", fontsize=10.5, fontweight="bold", color=GREY, va="center")
    for i, t in enumerate(["Each fold trains its own model on", "58 donors, chooses on 7 and is", "scored on 14 it never saw.",
                           "", "Folds numbered as in the runs", "and the z figures (0 to 4)."]):
        ax.text(22, y6 + 12 + 17 * i, t, fontsize=9, color=GREY, va="center")
    yb, xr = folds(fig, ax, 340, y6 + 8, split)
    rx = xr + 34
    rows = [("train", "58 training donors", "fit every weight and each training sample's $\\gamma_s$: TRAINING above"),
            ("inner_val", "7 inner validation donors", "when training stops, d and λ, the pass line: D4 below"),
            ("test", "14 held out RA donors", "scored once, at the end: CHECKS above")]
    for i, (role, name, what) in enumerate(rows):
        yy = y6 + 6 + 38 * i
        role_chip(fig, ax, rx, yy, role, name)
        FITS.append((ax.text(rx + 15, yy + 16, what, fontsize=8.5, color=GREY, va="center"), rx, W - 22))
    for i, t in enumerate(["The 9 OA donors are all surgical (joint replacement); each fold has one among its 7 "
                           "inner validation donors.",
                           "6 held out RA donors are surgical too (synovectomy); none is ever inner validation."]):
        FITS.append((ax.text(22, yb + 10 + 16 * i, t, fontsize=9, color=GREY, va="center"), 22, xr))
    ax.add_patch(Polygon([(rx - 4, yb + 7), (rx + 4, yb + 7), (rx, yb)], closed=True, fc=DONOR[0], ec="none"))
    ax.add_patch(Polygon([(rx + 10, yb), (rx + 18, yb), (rx + 14, yb + 7)], closed=True, fc=DONOR[0], ec="none"))
    FITS.append((ax.text(rx + 26, yb + 4, "the inner donors furthest above and below the predictions (D4)",
                         fontsize=8.5, color=DONOR[0], va="center"), rx, W - 22))
    y7 = yb + 26 + 50

    # the donor effect, D1 to D4, at the parts marked above
    h7 = 200
    ax.text(22, y7 - 16, "THE DONOR EFFECT, WHERE IT SHOWS", fontsize=10.5, fontweight="bold", color=DONOR[0],
            va="center")
    for i, t in enumerate(["D1 to D4 mark where in the model", "donor to donor differences show.", "",
                           "All from the inner validation", "donors. D1 and D2: λ = 0.1, before",
                           "the per sample scale. D3 and D4:", "d 24 centered, the chosen setting.",
                           "τ and the pass line come from the", "runs; the rest is Mac debugging."]):
        ax.text(22, y7 + 18 + 17 * i, t, fontsize=9, color=GREY, va="center")
    cw = (W - 22 - 296 - 3 * 18) / 4
    cards = [
        ("From RNA alone", "prior network, latent space",
         ["• Donors already differ in z from RNA", "  alone: 8% to 26% of z's variance", "  within a cell type (fold 0's inner",
          "  donors; random groups: 0.5% at most)", "• Partly biology: disease activity, cell",
          "  states, sequencing depth"]),
        ("The encoder sees protein", "encoder q, training only",
         ["• Protein moves each donor's cells further", "  in z, about twice what the model's own",
          "  counts give (median 0.68 against 0.33)", "• Most for the three upward standouts:",
          "  2.6 to 6 times the model's own counts", "• Prediction, from RNA alone, can't see it",
          "• Rerun on d 24 centered: not yet run"]),
        ("A scale per sample", "$\\gamma_s$ in the likelihood",
         ["• Multiplies a training sample's protein", "  part; one number per sample, centered",
          "• Its spread τ: 0.195 to 0.212 by fold", "• A new donor has no γ of its own: it is",
          "  integrated over N(0, τ²), which widens", "  the interval but can't move it"]),
        ("New donors vary more", "intervals for donors the model never saw",
         ["• New donors spread 1.3 to 1.5 times τ,", "  and differ protein by protein too",
          "• Pass line: item 1 fails, 14 of 78", "  expressed pairs under 85% (at most 10);",
          "  the other six items hold", "• Proposed, not adopted: calibrate each",
          "  pair's interval on the RA inner donors"]),
    ]
    for k, (title, sub_, lines) in enumerate(cards):
        box(ax, 296 + k * (cw + 18), y7, cw, h7, DONOR, title, sub_, head=48, d=k + 1, size=9.5, step=18, top=21,
            lines=lines)

    # planned upgrades, numbered like the badges on the parts they would change; off now; ruled out
    y5, h5 = y7 + h7 + 50, 212
    ax.text(22, y5 - 16, "PLANNED UPGRADES", fontsize=10.5, fontweight="bold", color=GREY, va="center")
    for i, t in enumerate(["Upgrades 1 and 2 are not part of", "stage A. On now: the own gene", "penalty (λ = 0.1) "
                           "and the", "per sample scale $\\gamma_s$.", "",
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
    box(ax, 1196, y5, 284, h5, HELD, "Off now, added only if needed", "each with what would add it", head=48,
        size=9.5, step=18, top=21,
        lines=["• Sohn's hybrid (coded): stage A, if", "  calibration from RNA alone falls short",
               "• CD45 penalty (soft): after stage B works",
               "• COMET in training (milestone 2), undecided:", "  if used, fit on 100153F1S and frozen before",
               "  PSRGEN, or one protein left out"])

    down = Affine2D().translate(0, dy) + ax.transData
    down2 = Affine2D().translate(0, dy + dy2) + ax.transData
    for a in ax.get_children():
        if a not in above and isinstance(a, (Patch, Line2D, Text)):
            a.set_transform(down if a in mid else down2)
    height = y5 + h5 + 24 + dy + dy2                                  # cut the canvas to the content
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
