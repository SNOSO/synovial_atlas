"""Stage A explained for someone new to the project: the problem, where stage A fits, what the model does for one
cell, how donors are split for the experiment, the evaluation metrics, and where it stands (as of 2026-10-22).
Plots are illustrations of what each test asks, not results. Colors follow figures/imputation_model.py; the facts
are the README's (section "Imputation model, stage A"), and the example genes are on the 5,009 gene panel.

    python figures/stage_a_explained.py

Writes figures/stage_a_explained.pdf, .png and .svg.
"""
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyBboxPatch, Rectangle, Polygon, FancyArrowPatch

INK, GREY, FAINT = "#111111", "#555555", "#9aa1ab"
TRAIN, PRED = "#6a3db8", "#2e7a4f"
CHECK = ("#1f6a86", "#e3eef1")
ENC = ("#2b6cb0", "#e6eef9")
LAT = ("#a66a00", "#f8efdc")
DEC = ("#c05621", "#fbebe2")
HELD = ("#5b5b5b", "#efefef")
PANEL_BG, PANEL_EDGE = "#f5f6f8", "#c9ccd3"
PROT = ["#c05621", "#2b6cb0", "#a66a00"]       # three antibody colors on the cell drawings
RNA = "#6a3db8"

W, H = 1500, 1364
fig = plt.figure(figsize=(W / 72, H / 72), facecolor="white")
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W)
ax.set_ylim(H, 0)
ax.axis("off")
rng = np.random.default_rng(7)


def T(x, y, s, size=10, color=INK, bold=False, ha="left", va="center", style="normal", z=6):
    return ax.text(x, y, s, fontsize=size, color=color, fontweight="bold" if bold else "normal", ha=ha, va=va,
                   style=style, zorder=z)


def rbox(x, y, w, h, ec=PANEL_EDGE, fc=PANEL_BG, lw=1.2, dashed=False, r=10, z=1):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", lw=lw, ec=ec, fc=fc,
                                ls=(0, (5, 3)) if dashed else "solid", zorder=z))


def panel(x, y, w, h, num, title, sub=None, color=INK, dashed=False):
    rbox(x, y, w, h, dashed=dashed, ec=PANEL_EDGE if not dashed else CHECK[0])
    ax.add_patch(Circle((x + 24, y + 26), 12, fc=color, ec="none", zorder=3))
    T(x + 24, y + 26, str(num), 10.5, "white", True, ha="center")
    T(x + 44, y + 26, title, 13, color, True)
    if sub:
        T(x + 44, y + 48, sub, 9.5, GREY)


def arrow(x1, y1, x2, y2, color=GREY, lw=2, label=None, lx=None, ly=None, size=9.5, ms=16):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=ms, lw=lw, color=color,
                                 zorder=4, shrinkA=0, shrinkB=0))
    if label:
        T(lx if lx is not None else (x1 + x2) / 2, ly if ly is not None else y1 - 12, label, size, color, ha="center")


def person(x, y, s, color, alpha=1.0, z=4):
    ax.add_patch(Circle((x, y - 0.30 * s), 0.24 * s, fc=color, ec="none", alpha=alpha, zorder=z))
    ax.add_patch(FancyBboxPatch((x - 0.40 * s, y + 0.0 * s), 0.80 * s, 0.55 * s,
                                boxstyle=f"round,pad=0,rounding_size={0.26 * s}", fc=color, ec="none", alpha=alpha,
                                zorder=z))


def squiggle(x, y, length, color=RNA, lw=1.3, amp=2.2, angle=0.0):
    t = np.linspace(0, 1, 30)
    xs, ys = t * length, amp * np.sin(t * 4 * np.pi)
    c, s = np.cos(angle), np.sin(angle)
    ax.plot(x + xs * c - ys * s, y + xs * s + ys * c, color=color, lw=lw, solid_capstyle="round", zorder=6)


def antibody(cx, cy, r, ang, color, size=10):
    """A Y on the membrane at angle ang (radians, y down), pointing outward."""
    ux, uy = np.cos(ang), np.sin(ang)
    bx, by = cx + r * ux, cy + r * uy
    sx, sy = bx + 0.55 * size * ux, by + 0.55 * size * uy
    ax.plot([bx, sx], [by, sy], color=color, lw=2.0, solid_capstyle="round", zorder=7)
    for d in (-0.6, 0.6):
        a = ang + d
        ax.plot([sx, sx + 0.5 * size * np.cos(a)], [sy, sy + 0.5 * size * np.sin(a)], color=color, lw=2.0,
                solid_capstyle="round", zorder=7)


def cell(cx, cy, r, rna=4, abs_=(), fc="#fdf7ee", ec="#c9a77a"):
    ax.add_patch(Circle((cx, cy), r, fc=fc, ec=ec, lw=1.6, zorder=5))
    ax.add_patch(Circle((cx - 0.18 * r, cy + 0.12 * r), 0.36 * r, fc="#ece1cf", ec="#c9a77a", lw=1.0, zorder=5))
    for k in range(rna):
        a = 2 * np.pi * k / max(rna, 1) + 0.6
        squiggle(cx + 0.42 * r * np.cos(a) - 0.15 * r, cy + 0.42 * r * np.sin(a) - 0.12 * r, 0.32 * r, angle=a * 0.3)
    for ang, col in abs_:
        antibody(cx, cy, r, ang, col)


def inset(x, y, w, h):
    a = fig.add_axes([x / W, 1 - (y + h) / H, w / W, h / H])
    for side in ("top", "right"):
        a.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        a.spines[side].set_color("#888888")
    a.tick_params(colors=GREY, labelsize=8.5, length=3)
    a.set_facecolor("none")
    return a


# ----------------------------------------------------------------------------------------------- title
T(22, 32, "Stage A in pictures: can a model read protein from RNA, and say honestly how sure it is?", 18, INK, True)
T(22, 56, "Stage A uses only a reference in which protein was measured in every cell, so every prediction can be "
          "checked. The small plots illustrate what each test asks; they are not results. As of 2026-10-22.",
  10.5, GREY)

T(22, 76, "Terms: validation donors = the README's inner validation donors; test donors = held out donors; ranked high "
          "= Spearman correlation within a cell type; honest ranges = calibration of 90% intervals; extra check = "
          "the x check.", 8.5, GREY)

# ----------------------------------------------------------------------------------------------- 1 the problem
px, py, pw, ph = 22, 88, 885, 282
panel(px, py, pw, ph, 1, "The problem", "the slides have RNA but no protein; a reference has both")

# reference cells
T(60, 165, "Reference: CITE-seq (AMP)", 11.5, TRAIN, True)
for k, cx in enumerate((95, 195, 295)):
    cell(cx, 234, 36, rna=4, abs_=[(-2.4, PROT[0]), (-1.4, PROT[1]), (-0.4, PROT[2]), (0.9, PROT[k % 3]),
                                    (2.2, PROT[(k + 1) % 3])])
T(60, 302, "314,011 cells from 79 donors", 10, INK)
T(60, 322, "RNA and protein measured in the same cell", 10, INK)
T(60, 342, "but the tissue was taken apart: no location", 10, GREY)

# arrow
arrow(395, 234, 545, 234, TRAIN, 2.4, ms=20)
T(470, 208, "learn how RNA", 10, TRAIN, True, ha="center")
T(470, 223, "predicts protein", 10, TRAIN, True, ha="center")
T(470, 252, "then use it", 10, PRED, True, ha="center")
T(470, 267, "on the slides", 10, PRED, True, ha="center")

# tissue
T(565, 165, "Tissue slides: Xenium (2 PsA donors)", 11.5, PRED, True)
rbox(565, 180, 320, 108, ec="#b9a7c9", fc="#f7f1fa", r=14, z=3)
for i in range(13):
    for j in range(4):
        cx = 585 + i * 23.5 + (j % 2) * 11 + rng.uniform(-2, 2)
        cy = 198 + j * 24 + rng.uniform(-2, 2)
        if cx > 873:
            continue
        ax.add_patch(Circle((cx, cy), 10.5, fc="#fdf7ee", ec="#c9a77a", lw=1.0, zorder=4))
        for _ in range(3):
            ax.add_patch(Circle((cx + rng.uniform(-5, 5), cy + rng.uniform(-5, 5)), 1.6, fc=RNA, ec="none", zorder=5))
for (qx, qy) in ((640, 222), (735, 248), (830, 212)):
    ax.add_patch(Circle((qx, qy), 11, fc="white", ec=DEC[0], lw=1.6, zorder=6))
    T(qx, qy + 1, "?", 12, DEC[0], True, ha="center", z=7)
T(565, 302, "845,600 cells, RNA for about 5,000 genes, in place", 10, INK)
T(565, 322, "no protein measured: that is what we want to predict", 10, INK)
T(565, 342, "(a separate imaging method, COMET, checks 10 proteins later)", 10, GREY)

# ----------------------------------------------------------------------------------------------- 2 where it fits
qx, qy, qw, qh = 925, 88, 553, 282
panel(qx, qy, qw, qh, 2, "Where stage A fits", "three steps; stage A is the first")
steps = [("Stage A, now", ["learn and test on the reference,", "where every cell's protein is measured"],
          (TRAIN, "#efe8f8"),
          False, 58),
         ("Stage B, later", ["make the reference RNA look like the slides', predict", "protein on the slides, check it against COMET"],
          (HELD[0], "white"), True, 58),
         ("Protein atlas", ["protein for every cell on the slides,", "each value with a range"], (PRED, "#e9f3ec"),
          False, 58)]
y = 150
for name, lines, (ec, fc), dashed, hh in steps:
    rbox(948, y, 508, hh, ec=ec, fc=fc, lw=1.8, dashed=dashed, r=8, z=3)
    T(964, y + 18, name, 11, ec, True)
    T(1100, y + 19, lines[0], 9.5, INK)
    T(1100, y + 38, lines[1], 9.5, INK)
    if y < 290:
        arrow(1010, y + hh + 2, 1010, y + hh + 16, GREY, 1.8, ms=12)
    y += hh + 18


# ----------------------------------------------------------------------------------------------- 3 one cell
cx0, cy0, cw, chh = 22, 392, 690, 392
panel(cx0, cy0, cw, chh, 3, "What the model does with one cell", "a T cell from a test donor, as an example")
cell(80, 570, 40, rna=5, abs_=[])
T(80, 630, "one cell", 10, GREY, ha="center")
arrow(126, 570, 150, 570, GREY, 1.8, ms=12)

genes = ["CD3E", "CD4", "CD2", "CD8A", "MS4A1", "CD14", "PDGFRA"]      # all on the panel the model reads
counts = [7, 4, 3, 0, 0, 0, 0]
a = inset(205, 495, 120, 150)
yy = np.arange(len(genes))
a.barh(yy, counts, color=RNA, height=0.62)
a.set_yticks(yy, genes, fontsize=8.5)
a.invert_yaxis()
a.set_xlim(0, 8.5)
a.set_xticks([0, 4, 8])
a.set_xlabel("RNA count", fontsize=8.5, color=GREY)
T(160, 478, "its RNA", 10.5, RNA, True)
T(160, 686, "… and 5,002 more genes", 9, GREY)

arrow(342, 570, 372, 570, GREY, 1.8, ms=12)
rbox(376, 525, 110, 90, ec=ENC[0], fc=ENC[1], lw=1.8, r=10, z=3)
T(431, 557, "the model", 11, ENC[0], True, ha="center")
T(431, 577, "learned from", 9, INK, ha="center")
T(431, 592, "training donors", 9, INK, ha="center")
arrow(490, 570, 520, 570, GREY, 1.8, ms=12)

prots = ["CD3", "CD4", "CD8a", "CD20", "CD14"]
guess = np.array([62, 40, 3, 2, 4])
lo = np.array([38, 22, 0, 0, 0])
hi = np.array([95, 66, 12, 9, 14])
meas = np.array([71, 33, 5, 1, 2])
b = inset(570, 495, 125, 150)
yy = np.arange(len(prots))
b.hlines(yy, lo, hi, color=PRED, lw=4, alpha=0.45)
b.plot(guess, yy, "o", color=PRED, ms=6, zorder=3)
b.plot(meas, yy, "x", color=INK, ms=6, mew=1.6, zorder=4)
b.set_yticks(yy, prots, fontsize=8.5)
b.invert_yaxis()
b.set_xlim(0, 105)
b.set_xticks([0, 50, 100])
b.set_xlabel("protein, on the antibody count scale", fontsize=8.5, color=GREY)
T(525, 478, "its predicted protein", 10.5, PRED, True)
T(525, 686, "… and 41 more proteins", 9, GREY)

ly = 716
ax.plot([46], [ly], "o", color=PRED, ms=6)
T(56, ly, "best guess", 9.5, INK)
ax.plot([140, 166], [ly, ly], color=PRED, lw=4, alpha=0.45)
T(172, ly, "range it is 90% sure of", 9.5, INK)
ax.plot([340], [ly], "x", color=INK, ms=6, mew=1.6)
T(350, ly, "measured protein (known only in the reference)", 9.5, INK)
T(46, 746, "In: one cell's RNA. Out: for each of 46 proteins, a best guess and a range. The model never sees the", 9.5,
  GREY)
T(46, 764, "measured protein when it predicts, so in the reference every prediction can be scored against it.", 9.5, GREY)

# ----------------------------------------------------------------------------------------------- 4 the experiment
ex, ey, ew, eh = 730, 392, 748, 392
panel(ex, ey, ew, eh, 4, "The experiment: five folds of train, validate, test",
      "79 donors in each fold (70 with RA, 9 with OA)")


def cluster(x0, y0, n, cols, color, n_light, s=17, gap=22):
    k = 0
    for r in range(int(np.ceil(n / cols))):
        for c in range(cols):
            if k >= n:
                return
            light = k >= n - n_light
            person(x0 + c * gap, y0 + r * (gap + 3), s, color, alpha=0.38 if light else 1.0)
            k += 1


T(752, 478, "Training: 58 donors", 11, TRAIN, True)
cluster(764, 512, 58, 10, TRAIN, 8)
T(752, 662, "the model learns from them", 9.5, INK)

T(1012, 478, "Validation: 7", 11, LAT[0], True)
cluster(1024, 512, 7, 3, LAT[0], 1)
T(1012, 662, "choose the model's size", 9.5, INK)
T(1012, 679, "and when to stop training", 9.5, INK)

T(1222, 478, "Test: 14", 11, PRED, True)
cluster(1234, 512, 14, 5, PRED, 0)
T(1222, 662, "never seen in training;", 9.5, INK)
T(1222, 679, "scored once, at the end", 9.5, INK)
person(1388, 512, 14, GREY, alpha=0.38)
T(1402, 514, "pale: OA", 9, GREY)

# the five folds, schematic: RA donors ordered by the fold that tests them, OA last; validation is 6 RA + 1 OA
T(752, 703, "The five folds (schematic)", 9.5, GREY, True)
sx0, sy0, pitch, sw, sh, step = 752, 713, 5.6, 4.4, 7, 10.5
srng = np.random.default_rng(4)
for k in range(5):
    test = set(range(14 * k, 14 * k + 14))
    ra_pool = [i for i in range(70) if i not in test]
    validation = set(srng.choice(ra_pool, 6, replace=False).tolist()) | {70 + (2 * k + 1) % 9}
    for i in range(79):
        col = PRED if i in test else LAT[0] if i in validation else TRAIN
        ax.add_patch(Rectangle((sx0 + i * pitch, sy0 + k * step), sw, sh, fc=col, ec="none",
                               alpha=0.4 if (i >= 70 and col != LAT[0]) else (0.55 if i >= 70 else 0.95), zorder=4))
    T(sx0 - 6, sy0 + k * step + sh / 2, str(k + 1), 7.5, GREY, ha="right")
T(sx0 + 35 * pitch, sy0 + 5 * step + 8, "70 RA donors", 8.5, GREY, ha="center")
T(sx0 + 74.5 * pitch, sy0 + 5 * step + 8, "9 OA", 8.5, GREY, ha="center")
T(1215, 720, "Each fold tests a different 14 RA", 9.5, INK)
T(1215, 737, "donors, so after five folds every", 9.5, INK)
T(1215, 754, "RA donor has been tested once.", 9.5, INK)

# ----------------------------------------------------------------------------------------------- 5 grading
T(22, 812, "5  Evaluation metrics: how the experiment is scored", 14, INK, True)
gy, gh = 828, 330
# (a) accuracy
panel(22, gy, 470, gh, "a", "Accurate", "does the model rank cells the way the measurement does?", color=CHECK[0])
a = inset(60, 908, 170, 145)
m = rng.gamma(3, 12, 70)
p = 0.65 * m + rng.normal(0, 9, 70) + 8
a.scatter(m, p, s=12, color=PRED, alpha=0.75, edgecolors="none")
a.set_xlabel("measured CD4", fontsize=8.5, color=GREY)
a.set_ylabel("predicted CD4", fontsize=8.5, color=GREY)
a.set_xticks([])
a.set_yticks([])
T(60, 896, "T cells from test donors", 9, GREY)
c = inset(272, 955, 190, 50)
c.spines["left"].set_visible(False)
c.set_yticks([])
c.set_xlim(-0.06, 0.06)
c.set_ylim(-1, 1)
c.axvline(-0.03, color=DEC[0], ls=(0, (4, 3)), lw=1.4)
c.axvline(0, color="#bbbbbb", lw=0.8)
c.hlines(0.1, -0.012, 0.028, color=PRED, lw=3)
c.plot(0.008, 0.1, "o", color=PRED, ms=6)
c.set_xticks([-0.03, 0, 0.03], ["−0.03", "0", "+0.03"], fontsize=8.5)
c.set_xlabel("our model minus totalVI", fontsize=8.5, color=GREY)
T(272, 906, "compared with totalVI,", 9.5, INK, True)
T(272, 922, "an existing method", 9.5, INK)
T(319.5, 945, "worst allowed", 8.5, DEC[0], ha="center")
T(44, 1086, "Within each cell type, cells ranked high by the model should also measure high.", 9.5, INK)
T(44, 1106, "Pass: even at the low end of its 90% range over donors, the model is at most", 9.5, INK)
T(44, 1124, "0.03 worse than totalVI overall, and no cell type is more than 0.04 worse.", 9.5, INK)

# (b) honest ranges
panel(512, gy, 476, gh, "b", "Honest about its uncertainty", "does a 90% range hold the measured value 9 times in 10?",
      color=CHECK[0])


def ranges(x, y, label, color, n_in, narrow):
    a = inset(x, y, 200, 145)
    rr = np.random.default_rng(11 if narrow else 5)
    centers = rr.uniform(25, 75, 10)
    half = rr.uniform(6, 10, 10) if narrow else rr.uniform(18, 26, 10)
    outside = set(rr.choice(10, 10 - n_in, replace=False).tolist())
    for i in range(10):
        ok = i not in outside
        mv = centers[i] + (rr.uniform(-0.75, 0.75) * half[i] if ok
                           else (half[i] + rr.uniform(4, 10)) * rr.choice([-1, 1]))
        a.hlines(i, centers[i] - half[i], centers[i] + half[i], color=PRED, lw=4, alpha=0.4)
        a.plot(mv, i, "x", color=INK if ok else DEC[0], ms=6, mew=1.8)
    a.set_xlim(0, 105)
    a.set_ylim(-0.8, 9.8)
    a.set_yticks([])
    a.set_xticks([])
    a.set_xlabel("ten test cells", fontsize=8.5, color=GREY)
    T(x, y - 12, label, 10, color, True)


ranges(540, 908, "honest: 9 of 10 inside", PRED, 9, False)
ranges(770, 908, "overconfident: 5 of 10 inside", DEC[0], 5, True)
T(534, 1086, "Each prediction comes with a range the model is 90% sure of (for the antibody count).", 9.5, INK)
T(534, 1106, "Pass: 85% to 95% of measured counts fall inside their ranges, overall and for", 9.5, INK)
T(534, 1124, "most protein and cell type pairs, and they spread evenly through the ranges", 9.5, INK)
T(534, 1142, "in each cell type (a flat PIT). Too few inside means overconfident.", 9.5, INK)

# (c) no protein where there is none
panel(1008, gy, 470, gh, "c", "No protein where there is none", "an extra check, added later", color=CHECK[0],
      dashed=True)
a = inset(1064, 900, 226, 150)
types = ["T cells", "B cells", "fibroblasts", "myeloid"]
vals = [82, 2.0, 1.2, 2.6]
a.bar(np.arange(4), vals, color=[PRED, "#9ac2a9", "#9ac2a9", "#9ac2a9"], width=0.62)
a.axhline(5, color=DEC[0], ls=(0, (4, 3)), lw=1.4)
a.set_xticks(np.arange(4), types, fontsize=8.5)
a.set_yticks([0, 50, 100], ["0", "50%", "100%"], fontsize=8.5)
a.set_ylim(0, 108)
a.set_ylabel("predicted CD3, % of its high end", fontsize=8.5, color=GREY)
T(1302, 960, "5% line:", 9, DEC[0], True)
T(1302, 976, "cells that lack", 9, DEC[0])
T(1302, 991, "CD3 should stay", 9, DEC[0])
T(1302, 1006, "below it", 9, DEC[0])
T(1030, 1086, "B cells, fibroblasts and myeloid cells carry no CD3, so its prediction there should", 9.5, INK)
T(1030, 1106, "stay under 5% of CD3's high end (the level only the top 5% of cells exceed), in", 9.5, INK)
T(1030, 1124, "at least 90% of protein and batch pairs. A check, not a pass rule.", 9.5, INK)

# ----------------------------------------------------------------------------------------------- 6 where it stands
T(22, 1190, "6  Where stage A stands", 14, INK, True)
by, bh = 1206, 136
cards = [("First try: set aside", (HELD[0], HELD[1]), False,
          ["Its ranges fell short: 134 of 276 protein and cell type", "pairs in range. Part of that was the model's estimate",
           "of each antibody's background (CD44 in blood vessel", "cells: 62% inside their 90% ranges); the rerun will",
           "show how much of the rest remains."]),
         ("Running now: the corrected model", (ENC[0], ENC[1]), False,
          ["6 model sizes, each through all 5 folds,", "plus repeats of 2 sizes from new random starts;",
           "totalVI is rerun on the same folds, so the", "comparison is like for like."]),
         ("Next", (CHECK[0], "white"), True,
          ["Two larger sizes and one optional training rule,", "all chosen on validation donors. Then the metrics",
           "decide: is the model accurate, and are its", "ranges honest? That is stage A's verdict."])]
x, cw3, gap = 22, 460, 38
for i, (title, (ec, fc), dashed, lines) in enumerate(cards):
    rbox(x, by, cw3, bh, ec=ec, fc=fc, lw=1.8, dashed=dashed, r=10, z=2)
    T(x + 18, by + 22, title, 11.5, ec, True)
    for j, line in enumerate(lines):
        T(x + 18, by + 46 + j * 18, line, 9.5, INK)
    if i < 2:
        arrow(x + cw3 + 4, by + bh / 2, x + cw3 + gap - 4, by + bh / 2, GREY, 1.8, ms=14)
    x += cw3 + gap

out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "stage_a_explained")
for ext in ("pdf", "png", "svg"):
    fig.savefig(f"{out}.{ext}", dpi=150 if ext == "png" else None, facecolor="white")
print(f"wrote {out}.pdf, .png, .svg")
