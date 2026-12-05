"""Stage A of the imputation model in one figure: where it sits in the project, how donors are used, what is chosen
on inner validation donors and what was changed after seeing results, the pass criteria, stage B's plan and tests,
and where stage A stands. Drawn in the model figure's style (figures/imputation_model.py, whose parts it reuses):
purple training donors, orange inner validation donors, green held out donors; dashed for what is planned and not
built, or a check rather than a pass criterion. The facts are the README's (section "Imputation model, stage A"),
as of 2026-10-22.

    python figures/stage_a.py --work work/phase1

The donor rows come from the inner validation split (<work>/splits_donor_k5_inner.csv): one square per donor, the RA
donors ordered by the fold that holds them out and the OA donors last, each colored by its role in each fold. Writes
figures/stage_a.pdf, .png and .svg.
"""
import argparse
import os
import sys

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Circle, FancyBboxPatch, Rectangle  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import imputation_model as M  # noqa: E402
from imputation_model import (BOTH, CHECK, DEC, ENC, FITS, GREY, HELD, INK, LAT, PRED, TRAIN, arrow, box,  # noqa: E402
                              check_fits, data_shape, key, panel, right_edge)

W, H = 1500, 1300
INNER = LAT[0]                                    # inner validation donors: the latent space's orange in the model figure


def heading(ax, x, y, text, color=INK, size=11):
    ax.text(x, y, text, fontsize=size, fontweight="bold", color=color, va="center")


def note(ax, x, y, text, color=GREY, size=9.5, bold=False, ha="left"):
    return ax.text(x, y, text, fontsize=size, color=color, va="center", ha=ha, fontweight="bold" if bold else "normal")


def chip(fig, ax, x, y, title, sub, color, dashed=False, w=None, h=44):
    """A small step box: title over a note; dashed when planned and not built. Returns its right edge."""
    edge, tint = color
    t1 = ax.text(x + 10, y + 15, title, fontsize=9.5, fontweight="bold", color=edge, va="center", zorder=5)
    t2 = ax.text(x + 10, y + 31, sub, fontsize=9, color=INK, va="center", zorder=5)
    width = w or max(right_edge(fig, ax, t1), right_edge(fig, ax, t2)) - x + 12
    ax.add_patch(FancyBboxPatch((x, y), width, h, boxstyle="round,pad=0,rounding_size=6", lw=1.6, ec=edge,
                                fc="white" if dashed else tint, ls=(0, (4, 3)) if dashed else "solid", zorder=4))
    FITS.append((t1, x, x + width - 4))
    FITS.append((t2, x, x + width - 4))
    return x + width


def folds(ax, x0, y0, split):
    """One row per fold, one square per donor, from the inner validation split: held out (green), inner validation
    (orange), training (purple). The RA donors are ordered by the fold that holds them out, so each fold's held
    out donors form a block; the 9 OA donors (right) are never held out here."""
    d = split.drop_duplicates(["fold", "donor"])
    test_fold = d[d.role == "test"].set_index("donor").fold
    donors = d.drop_duplicates("donor")[["donor", "stratum"]].assign(oa=lambda t: t.stratum == "OA")
    donors["held_in"] = donors.donor.map(test_fold).fillna(99)
    order = donors.sort_values(["oa", "held_in", "stratum", "donor"]).donor.tolist()
    roles = d.pivot(index="donor", columns="fold", values="role")
    pitch, w, h, step = 5.6, 4.4, 13, 21
    assert len(order) == 79 and (donors.oa.sum(), len(roles.columns)) == (9, 5)
    for k, fold in enumerate(sorted(roles.columns)):
        y = y0 + k * step
        for i, donor in enumerate(order):
            role = roles.loc[donor, fold]
            c = PRED if role == "test" else INNER if role == "inner_val" else TRAIN
            ax.add_patch(Rectangle((x0 + i * pitch, y), w, h, fc=c, ec="none", alpha=0.9, zorder=3))
        note(ax, x0 - 8, y + h / 2, f"fold {k + 1}", size=8.5, ha="right")
    xa, xb, yb = x0 + 70 * pitch, x0 + 79 * pitch - (pitch - w), y0 + 5 * step + 2
    ax.add_line(Line2D([x0, x0, x0 + 70 * pitch - (pitch - w), x0 + 70 * pitch - (pitch - w)],
                       [yb, yb + 5, yb + 5, yb], color=GREY, lw=1))
    note(ax, x0 + 35 * pitch, yb + 16, "70 RA donors", size=8.5, ha="center")
    ax.add_line(Line2D([xa, xa, xb, xb], [yb, yb + 5, yb + 5, yb], color=GREY, lw=1))
    note(ax, (xa + xb) / 2, yb + 16, "9 OA", size=8.5, ha="center")
    return y0 + 5 * step + 24


def numline(ax, x0, x1, y, lo, hi, ticks, interval, margin=None, margin_label=""):
    """A number line with tick labels below, an interval with its middle dot above, and a dashed margin."""
    f = lambda v: x0 + (v - lo) / (hi - lo) * (x1 - x0)
    ax.add_line(Line2D([x0, x1], [y, y], color=GREY, lw=1.2, zorder=3))
    for v, lab in ticks:
        ax.add_line(Line2D([f(v)] * 2, [y - 4, y + 4], color=GREY, lw=1.1, zorder=3))
        note(ax, f(v), y + 15, lab, size=8.5, ha="center")
    if margin is not None:
        ax.add_line(Line2D([f(margin)] * 2, [y - 26, y + 4], color=DEC[0], lw=1.8, ls=(0, (3, 2)), zorder=4))
        note(ax, f(margin) - 6, y - 26, margin_label, color=DEC[0], size=8.5, ha="right", bold=True)
    a, m, b = interval
    yi = y - 13
    ax.add_line(Line2D([f(a), f(b)], [yi, yi], color=PRED, lw=3, solid_capstyle="butt", zorder=5))
    for e in (a, b):
        ax.add_line(Line2D([f(e)] * 2, [yi - 5, yi + 5], color=PRED, lw=2, zorder=5))
    ax.add_patch(Circle((f(m), yi), 4.2, fc=PRED, ec="white", lw=0.8, zorder=6))
    return f


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", default="work/phase1")
    args = ap.parse_args()
    split = pd.read_csv(os.path.join(args.work, "splits_donor_k5_inner.csv"))
    fig = plt.figure(figsize=(W / 72, H / 72))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(H, 0)
    ax.axis("off")

    ax.text(22, 34, "Stage A: the imputation model's first test, on the CITE-seq reference", fontsize=16,
            fontweight="bold", color=INK, va="center")
    sub = ("Trained and scored only where every cell's protein is measured, before the model touches the Xenium "
           "slides. As of 2026-10-22; the small plots show what each test asks, not results.")
    assert right_edge(fig, ax, note(ax, 22, 60, sub, size=10.5)) < W - 22

    # the project's path
    heading(ax, 22, 96, "THE PROJECT", GREY, 10)
    data_shape(ax, 22, 112, 300, 56, BOTH, "CITE-seq reference", ["AMP synovium: RNA and 58 antibodies, 46 used"])
    arrow(ax, [(326, 140), (352, 140)], BOTH)
    box(ax, 356, 108, 330, 64, (TRAIN, "#efe9f8"), "Stage A", "train and test on the reference", tag="now",
        head=56)
    arrow(ax, [(690, 140), (716, 140)], BOTH)
    box(ax, 720, 108, 330, 64, HELD, "Stage B", "simulator, Xenium slides, COMET", tag="planned", head=56,
        dashed=True)
    arrow(ax, [(1054, 140), (1080, 140)], BOTH)
    data_shape(ax, 1084, 112, 394, 56, PRED, "Protein atlas", ["845,600 Xenium cells, 46 proteins, 90% intervals"])

    # STAGE A
    top = 196
    panel(fig, ax, 22, top, 1456, 514, "STAGE A", "on CITE-seq only: no Xenium, no simulator, no COMET", TRAIN)

    # donors
    heading(ax, 44, top + 46, "Donors in each fold")
    yb = folds(ax, 96, top + 64, split)
    for i, (c, n, what) in enumerate([(TRAIN, "58 training", "fit the model"),
                                      (INNER, "7 inner validation", "choose settings, decide when to stop"),
                                      (PRED, "14 held out", "scored")]):
        y = yb + 14 + i * 22
        ax.add_patch(Rectangle((44, y - 6), 12, 12, fc=c, ec="none", zorder=3))
        e = key(fig, ax, 64, y, n, c, bold=True)
        key(fig, ax, e + 8, y, what)
    for i, t in enumerate(["Each RA donor is held out once, scored by a model that", "never saw it; the OA donors "
                           "are never held out here;", "they're scored in a scheme of their own."]):
        note(ax, 44, yb + 92 + 18 * i, t, size=9.5, color=INK)

    # settings
    sx = 590
    heading(ax, sx, top + 46, "Chosen on inner validation donors", INNER)
    y = top + 66
    for title, sub_ in [("Latent size d", "the grid, running now"), ("Network width", "the grid, running now"),
                        ("Own gene penalty λ", "the λ sweep, after d 24 and d 32")]:
        chip(fig, ax, sx, y, title, sub_, (INNER, LAT[1]), w=300)
        y += 54
    heading(ax, sx, y + 20, "Changed after seeing results", GREY)
    note(ax, sx, y + 40, "labeled so in the README", size=9)
    y += 56
    for title, sub_ in [("Fixed background", "per fold, from floor cells; depth centers too"),
                        ("The x check's threshold", "set after the learned model reached 71%")]:
        chip(fig, ax, sx, y, title, sub_, HELD, w=300)
        y += 54

    # pass criteria
    cx, cw = 940, 518
    heading(ax, cx, top + 46, "Pass criteria and checks", CHECK[0])
    by = top + 62
    box(ax, cx, by, cw, 158, CHECK, "Accuracy: no worse than totalVI",
        "against phase 1's totalVI and its rerun on the same split", tag="written before any run", head=52)
    numline(ax, cx + 24, cx + 250, by + 118, -0.06, 0.04, [(-0.03, ""), (0, "0"), (0.02, "0.02")],
            (-0.012, 0.004, 0.019), margin=-0.03, margin_label="margin −0.03")
    note(ax, cx + 137, by + 146, "model − totalVI", size=8.5, ha="center")
    for i, t in enumerate(["Per cell type, the difference in median", "within type Spearman; the median over",
                           "the 6 types has its 90% donor interval", "at or above −0.03; no type below −0.04"]):
        FITS.append((note(ax, cx + 270, by + 72 + 19 * i, t, color=INK, size=9.5), cx, cx + cw - 8))

    by += 172
    box(ax, cx, by, cw, 130, CHECK, "Calibration", "held out counts inside their own 90% intervals",
        tag="written before any run", head=52)
    f = lambda v: cx + 24 + (v - 50) / 50 * 226                        # 50% to 100%
    ax.add_patch(Rectangle((f(85), by + 74), f(95) - f(85), 22, fc=CHECK[1], ec=CHECK[0], lw=1.2, zorder=3))
    ax.add_line(Line2D([f(50), f(100)], [by + 96, by + 96], color=GREY, lw=1.2, zorder=3))
    for v in (50, 85, 95, 100):
        ax.add_line(Line2D([f(v)] * 2, [by + 92, by + 100], color=GREY, lw=1.1, zorder=3))
    for v, dx in ((50, 0), (85, -6), (95, 6)):
        note(ax, f(v) + dx, by + 111, f"{v}%", size=8.5, ha="center")
    ax.add_patch(Circle((f(90), by + 85), 4.2, fc=PRED, ec="white", lw=0.8, zorder=5))
    for i, t in enumerate(["85% to 95% of the counts, overall", "and in most protein and type pairs;",
                           "PIT near flat in each type"]):
        FITS.append((note(ax, cx + 270, by + 72 + 19 * i, t, color=INK, size=9.5), cx, cx + cw - 8))
    hx = cx + 476                                                      # a flat PIT histogram
    for i in range(5):
        ax.add_patch(Rectangle((hx - 40 + i * 8, by + 104 - 16), 6.5, 16, fc=CHECK[0], alpha=0.55, ec="none"))

    by += 144
    box(ax, cx, by, cw, 124, CHECK, "x check, not a pass criterion", "added on 2026-10-22", head=52, dashed=True)
    bx, base = cx + 40, by + 114
    ax.add_patch(Rectangle((bx, base - 40), 22, 40, fc=DEC[1], ec=DEC[0], lw=1.2, zorder=3))
    ax.add_patch(Rectangle((bx + 34, base - 2), 22, 2, fc=DEC[0], ec=DEC[0], lw=1.2, zorder=3))
    ax.add_line(Line2D([bx - 6, bx + 64], [base - 2, base - 2], color=DEC[0], lw=1, ls=(0, (2, 2)), zorder=4))
    note(ax, bx + 11, base - 48, "c_i", size=8.5, ha="center")
    note(ax, bx + 45, base - 12, "x", size=8.5, ha="center")
    for i, t in enumerate(["In cells that lack a protein, x's median", "is at most 5% of c_i (its 95th percentile)",
                           "in at least 90% of pairs"]):
        FITS.append((note(ax, cx + 110, by + 76 + 17 * i, t, color=INK, size=9.5), cx, cx + cw - 8))

    # STAGE B
    top = 728
    panel(fig, ax, 22, top, 1456, 248, "STAGE B", "planned: the simulator, the Xenium slides and COMET", HELD[0])
    heading(ax, 44, top + 46, "The simulator makes CITE-seq RNA look like Xenium")
    x = 44
    for i, (title, sub_, dashed) in enumerate([
            ("Keep the 5,009 genes", "the model's panel", False),
            ("Mix in a neighbor's RNA", "planned, not built", True),
            ("Thin to Xenium depth", "thin.py: across all cells, one slide", False),
            ("Add false detections", "planned, not built", True)]):
        x = chip(fig, ax, x, top + 62, title, sub_, HELD, dashed=dashed)
        if i < 3:
            note(ax, x + 14, top + 84, "→", color=GREY, size=14, ha="center", bold=True)
            x += 28
    key(fig, ax, x + 22, top + 78, "solid: in code today", size=9)
    key(fig, ax, x + 22, top + 96, "dashed: planned, not built", size=9)

    ty, th = top + 124, 110
    box(ax, 44, ty, 440, th, HELD, "Depth test, the main test", "held out RNA thinned with thin.py to each slide",
        head=52)
    numline(ax, 70, 250, ty + 80, -0.02, 0.06, [(0, "0"), (0.04, "0.04")], (0.008, 0.022, 0.036))
    for i, t in enumerate(["model − totalVI on the same RNA:", "90% interval above 0, both slides"]):
        FITS.append((note(ax, 270, ty + 70 + 18 * i, t, color=INK, size=9.5), 44, 476))
    box(ax, 502, ty, 470, th, HELD, "COMET on the same sections", "10 proteins shared with the reference", head=52,
        lines=["• AUC on PSRGEN at least totalVI's on most", "• Agreement lower in the cells the model flags"],
        top=18, step=20, size=9.5)
    box(ax, 990, ty, 466, th, HELD, "Goal 5, degraded data", "accuracy by depth and by mixing", head=52,
        dashed=True)
    gx, gy = 1012, ty + 60
    for i in range(4):
        for j in range(4):
            ax.add_patch(Rectangle((gx + i * 9, gy + j * 9), 7.5, 7.5, fc=HELD[0], alpha=0.15 + 0.15 * (i + j) / 2,
                                   ec="none", zorder=3))
    for i, t in enumerate(["Pass line needs numbers before stage B;", "a proposal awaits approval"]):
        FITS.append((note(ax, 1064, ty + 68 + 18 * i, t, color=INK, size=9.5), 990, 1448))

    # where stage A stands
    top = 1000
    heading(ax, 22, top, "WHERE STAGE A STANDS", GREY, 10)
    y = top + 16
    box(ax, 22, y, 450, 128, HELD, "Set aside: the first grid", "learned background, before the fix", head=52,
        lines=["• Chose d 20 at width 256", "• 134 of 276 pairs in 85% to 95% coverage;",
               "  34 of 83 expressed pairs under 85%"], top=18, step=19, size=9.5)
    arrow(ax, [(476, y + 64), (504, y + 64)], GREY)
    box(ax, 508, y, 450, 128, ENC, "Running now", "submitted from commit 5cf3588", head=52,
        lines=["• Per fold inputs, the fixed background", "• 6 grid settings, seed 1 for d 16 and d 20",
               "• totalVI rerun on the same split"], top=18, step=19, size=9.5)
    arrow(ax, [(962, y + 64), (990, y + 64)], GREY)
    box(ax, 994, y, 484, 128, CHECK, "Next", "then stage A's verdict", head=52, dashed=True,
        lines=["• d 24 and d 32, then the λ sweep", "• x check, stress test on thinned RNA",
               "• Tests against totalVI: accuracy and calibration"], top=18, step=19, size=9.5)

    height = y + 128 + 22
    assert height <= H
    fig.set_size_inches(W / 72, height / 72)
    ax.set_ylim(height, 0)
    check_fits(fig, ax)
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "stage_a")
    for ext in ("pdf", "png", "svg"):
        fig.savefig(f"{out}.{ext}", dpi=150 if ext == "png" else None, facecolor="white")
    print(f"wrote {out}.pdf, .png, .svg")


if __name__ == "__main__":
    main()
