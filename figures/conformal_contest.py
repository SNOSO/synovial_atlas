"""How conformal calibration's version was chosen, in one figure, for the PI: Alpine's contest on the 27 RA validation
donors, each left out in turn and scored on ranges calibrated on the others (notes/conformal_calibration.md; the
results README's entry of 2026-11-05). (A) the pass line as a scorecard, one row per version, the model's own 90%
ranges first: its four rules, each cell the count (or for rule 4 the folds' range) with a check or a cross, failing
cells in bold; CDF pooling, the version the pick rule chose and the only one to meet all four, marked by an amber bar
and a bold label. (B) what each version costs, on the same rows: each expressed pair's range width against the model's
own (the median over 20 cells per cell type and fold), the median marked and labeled. Coverage is read by the exact
randomized PIT, the recorded measure. One color job each, as figures/conformal_heldout.py: the model's own ranges gray
and hollow, CDF pooling amber and filled, the other calibrations gray and filled; text in ink. Panel titles state each
panel's reading. The figure has no title, footer or source lines, only the key above the panels.

    python figures/conformal_contest.py

Reads results/phase1_cvae/conformal_<run>/summary.json and contest.csv (Alpine, job 35266116). Writes
figures/conformal_contest.pdf, .png and .svg.
"""
import argparse
import json
import os

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
matplotlib.rcParams["font.family"] = "DejaVu Sans"   # the same text widths on every machine, as the other PI figures
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402
from matplotlib.ticker import FixedLocator, NullLocator  # noqa: E402

RUN = "cvae_fixbg_combc_d24_w256_own0.1"
INK, GREY, GRID, RULE = "#111111", "#555555", "#e5e7eb", "#c9ccd2"
OWN = "#8c959f"                                     # the model's own ranges, and the calibrations the rule did not choose
CAL = "#a66a00"                                     # CDF pooling, as the calibrated ranges in figures/conformal_heldout.py
VERSIONS = [("plain", "the model's own ranges"), ("pool", "CDF pooling"), ("subsample", "repeated subsampling"),
            ("tau", "one τ factor for all pairs")]
RULES = [("expressed_below_85", "item1", "expressed pairs\nbelow 85%\n(at most 10)"),
         ("expressed_above_95", "item2", "expressed pairs\nabove 95%\n(at most 5)"),
         ("unexpressed_outside", "item3", "unexpressed\npairs outside\n85% to 95%\n(at most 4)"),
         (None, "item4", "every fold\ninside\n85% to 95%")]
YES, NO = "✓", "✗"
TITLE, BODY, SMALL, CELL = 15, 13, 12, 14             # text sizes, large enough for a small screen
HEADER = 1.8                                        # the scorecard's header, in rows; the cost panel starts below it


def title(fig, ax, y, letter, text):
    """A panel's letter and its reading, at the figure height y, so that both panels' titles line up."""
    fig.text(ax.get_position().x0, y, f"{letter}  {text}", fontsize=TITLE, fontweight="bold", color=INK, va="bottom",
             linespacing=1.3)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default="results/phase1_cvae")
    ap.add_argument("--out", default="figures/conformal_contest")
    args = ap.parse_args()
    folder = os.path.join(args.results, f"conformal_{RUN}")
    cs = json.load(open(os.path.join(folder, "summary.json")))
    assert cs["stage"] == "contest" and cs["device"] == "cuda" and cs["pick"] == "pool", "not Alpine's contest"
    assert [k for k, _ in VERSIONS if cs["items"][k]["items_1_to_4"]] == ["pool"], "the rule's pick is not alone"
    c = pd.read_csv(os.path.join(folder, "contest.csv"))
    width = c[c.expressed_in_type].pivot_table(index=["cell_type", "protein"], columns="entry",
                                                 values="width_ratio_median")
    assert len(width) == cs["expressed_pairs"]
    n = len(VERSIONS)

    fig = plt.figure(figsize=(16, 6.8))
    gs = fig.add_gridspec(2, 2, left=0.02, right=0.98, top=0.76, bottom=0.17, hspace=0, wspace=0.06,
                          height_ratios=[HEADER, n], width_ratios=[1.8, 1.0])
    keys = [Line2D([], [], marker="o", ls="", ms=10, mfc="white", mec=OWN, mew=1.8, label="the model's own ranges"),
            Line2D([], [], marker="o", ls="", ms=10, color=CAL, mec="white",
                   label="CDF pooling, the calibration the rule chose"),
            Line2D([], [], marker="o", ls="", ms=10, color=OWN, mec="white", label="the other calibrations")]
    fig.legend(handles=keys, loc="upper left", bbox_to_anchor=(0.015, 0.995), ncol=3, frameon=False, fontsize=BODY,
               handletextpad=0.4, columnspacing=2.2, labelcolor=GREY)

    # A: the scorecard, one row per version
    ax = fig.add_subplot(gs[:, 0])
    ax.axis("off")
    ax.set_xlim(0, 1)
    ax.set_ylim(n - 0.5, -0.5 - HEADER)
    cols = (0.385, 0.56, 0.735, 0.905)
    for x, (_, _, head) in zip(cols, RULES):
        ax.text(x, -0.5 - HEADER / 2, head, ha="center", va="center", fontsize=SMALL, color=INK, fontweight="bold",
                linespacing=1.25)
    ax.plot([0, 1], [-0.5, -0.5], color=INK, lw=0.9)
    for y, (k, name) in enumerate(VERSIONS):
        pick = k == "pool"
        if pick:
            ax.add_patch(Rectangle((-0.012, y - 0.34), 0.008, 0.68, color=CAL, clip_on=False))
        ax.text(0.01, y, name, ha="left", va="center", fontsize=CELL, color=INK, fontweight="bold" if pick else "normal")
        it = cs["items"][k]
        for x, (key, flag, _) in zip(cols, RULES):
            f = [100 * v for v in it["fold_coverage"].values()]
            value = it[key] if key else f"{min(f):.1f} to {max(f):.1f}%"
            ok = it[flag]
            ax.text(x, y, f"{value}   {YES if ok else NO}", ha="center", va="center", fontsize=CELL if key else BODY,
                    color=INK, fontweight="normal" if ok else "bold")
        if y < n - 1:
            ax.plot([0, 1], [y + 0.5, y + 0.5], color=GRID, lw=1)

    # B: what each version costs, on the same rows
    bx = fig.add_subplot(gs[1, 1])
    bx.set_ylim(n - 0.5, -0.5)
    rng = np.random.default_rng(4)
    for y, (k, _) in enumerate(VERSIONS):
        w = width[k].to_numpy()
        jy = y + rng.uniform(-0.22, 0.22, len(w))
        if k == "plain":
            bx.scatter(w, jy, s=16, facecolor="white", edgecolor=OWN, lw=0.9, zorder=3)
        else:
            bx.scatter(w, jy, s=16, color=CAL if k == "pool" else OWN, alpha=0.85, lw=0, zorder=3)
        med = cs["width_ratio_median_expressed"][k]
        bx.plot([med, med], [y - 0.3, y + 0.3], color=INK, lw=2, zorder=4, solid_capstyle="round")
        if k == "plain":                                 # left of its tick, clear of the line's own label
            bx.text(med * 0.97, y, f"{med:.2f}", ha="right", va="center", fontsize=SMALL, color=INK)
        else:
            bx.text(med * 1.04, y - 0.3, f"median {med:.2f}", ha="left", va="bottom", fontsize=SMALL, color=INK)
    bx.axvline(1, color=RULE, lw=1, zorder=1)
    bx.text(1.0, -0.56, "same width as the model's own", ha="left", va="bottom", fontsize=SMALL, color=GREY,
            clip_on=False)
    bx.set_xscale("log")
    bx.xaxis.set_major_locator(FixedLocator([0.8, 1, 1.5, 2, 4, 8]))
    bx.xaxis.set_minor_locator(NullLocator())
    bx.set_xticklabels(["0.8", "1", "1.5", "2", "4", "8"])
    bx.set_xlim(0.75, 13)
    bx.set_yticks([])
    bx.grid(axis="x", color=GRID, lw=0.8)
    bx.set_axisbelow(True)
    for side in ("top", "right", "left"):
        bx.spines[side].set_visible(False)
    bx.spines["bottom"].set_color(RULE)
    bx.tick_params(colors=GREY, labelsize=SMALL, length=3)
    bx.set_xlabel(f"each expressed pair's range width against\nthe model's own ({len(width)} pairs, log scale)",
                  fontsize=BODY, color=GREY)

    top = ax.get_position().y1 + 0.03
    title(fig, ax, top, "A", "On the 27 validation donors, each left out in turn,\nonly CDF pooling meets all four rules")
    pool = cs["width_ratio_median_expressed"]["pool"]
    title(fig, bx, top, "B", f"What it costs: CDF pooling's ranges are\n{pool:.2f} times as wide at the median")

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    for ext, kw in (("pdf", {}), ("png", {"dpi": 200}), ("svg", {})):
        fig.savefig(f"{args.out}.{ext}", facecolor="white", bbox_inches="tight", pad_inches=0.25, **kw)
    print(f"wrote {args.out}.pdf, .png, .svg")


if __name__ == "__main__":
    main()
