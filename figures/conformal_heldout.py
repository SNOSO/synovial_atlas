"""Conformal calibration's held out check in one figure, for the PI: the model's own 90% ranges against the calibrated
ranges (CDF pooling, fitted on the 27 RA validation donors) on the 43 held out donors that never calibrated, the
recorded pass line's donors (README, "Conformal calibration: recorded", and its result of 2026-11-05). (A) the pass
line as a scorecard: its four rules in plain words, the limit, and each set of ranges' number with a check or a cross;
(B) each held out donor's coverage over the proteins its cells make, own range to calibrated; (C) the pairs whose cell
type makes the protein, by cell type: the ones whose own range was inside the target as faint dots at their calibrated
value, the ones that started below 85% as arrows from own to calibrated; (D) the pairs whose cell type does not make
the protein. Coverage is the share of cells whose count falls inside the range, read by the exact randomized PIT, the
recorded measure. One color job each: the model's own ranges gray and hollow, the calibrated ranges amber and filled
(the talk's validation amber), the target a gray band; text in ink. Panel titles state each panel's reading, built
from the numbers they state. The figure has no title, footer or source lines, only the key above the panels.

    python figures/conformal_heldout.py

Reads results/phase1_cvae/conformal_<run>/heldout.csv and heldout_summary.json (Alpine, job 35268342), the pass
line's reading. Writes figures/conformal_heldout.pdf, .png and .svg.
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
from matplotlib.patches import Patch  # noqa: E402

RUN = "cvae_fixbg_combc_d24_w256_own0.1"
INK, GREY, GRID, RULE = "#111111", "#555555", "#e5e7eb", "#c9ccd2"
OWN = "#8c959f"                                     # the model's own 90% ranges: hollow markers
CAL = "#a66a00"                                     # the calibrated ranges: filled markers (VALID in talk_figures.py)
BAND = dict(color="#e4e8ed", lw=0)                  # the target, 85% to 95%
LINK = "#d0d4da"                                    # a donor's own coverage joined to its calibrated one
TYPES = ["B cell", "Endothelial", "Fibroblast", "Myeloid", "NK", "T cell"]
YES, NO = "✓", "✗"
TITLE, BODY, SMALL, CELL = 15, 13, 12, 14             # text sizes, large enough for a small screen


def style(ax, ylabel=None, xlabel=None, grid="y"):
    """Hairline grid, light left and bottom axes, muted ticks."""
    if grid:
        ax.grid(axis=grid, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(RULE)
    ax.tick_params(colors=GREY, labelsize=SMALL, length=3)
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=BODY, color=GREY)
    if xlabel:
        ax.set_xlabel(xlabel, fontsize=BODY, color=GREY)


def head(ax, letter, title):
    """A panel's letter and its reading."""
    ax.set_title(f"{letter}  {title}", loc="left", fontsize=TITLE, fontweight="bold", color=INK, pad=10)


def target(ax, lo=85, hi=95):
    """The target band and 90%, the range's promise."""
    ax.axhspan(lo, hi, zorder=0.5, **BAND)
    ax.axhline(90, color=RULE, lw=1, zorder=1)


def cell(value, ok):
    """A scorecard cell: the number and a check or a cross."""
    return f"{value}   {YES if ok else NO}"


def scorecard(ax, items, folds):
    """The pass line's four rules: the limit, then the model's own ranges and the calibrated ones, each a number with a
    check or a cross, failing cells in bold; the calibrated column's header in amber."""
    ax.axis("off")
    ax.set_xlim(0, 1)
    ax.set_ylim(3.6, -1.25)
    cols = (0.38, 0.62, 0.865)
    for x, text, color in zip(cols, ("limit", "the model's\nown ranges", "calibrated\nranges"), (GREY, INK, CAL)):
        ax.text(x, -0.8, text, ha="center", va="center", fontsize=BODY, color=color, fontweight="bold", linespacing=1.25)
    ax.plot([0, 1], [-0.36, -0.36], color=INK, lw=0.9)
    rows = [("expressed pairs\nbelow 85%", "at most 10", "expressed_below_85", 10),
            ("expressed pairs\nabove 95%", "at most 5", "expressed_above_95", 5),
            ("unexpressed pairs\noutside 85% to 95%", "at most 4", "unexpressed_outside", 4)]
    for y, (rule, limit, key, n) in enumerate(rows):
        cells = [cell(items[k][key], items[k][key] <= n) for k in ("plain", "pool")]
        oks = [items[k][key] <= n for k in ("plain", "pool")]
        draw_row(ax, y, rule, limit, cells, oks, cols)
    span = {k: f"{min(folds[k]):.1f} to {max(folds[k]):.1f}%" for k in ("plain", "pool")}
    oks = [items[k]["item4"] for k in ("plain", "pool")]
    draw_row(ax, 3, "every fold inside\n85% to 95%", "all 5", [cell(span[k], ok) for k, ok in zip(("plain", "pool"), oks)],
             oks, cols, size=BODY)


def draw_row(ax, y, rule, limit, cells, oks, cols, size=CELL):
    ax.text(0.0, y, rule, ha="left", va="center", fontsize=BODY, color=INK, linespacing=1.25)
    ax.text(cols[0], y, limit, ha="center", va="center", fontsize=BODY, color=GREY)
    for x, text, ok in zip(cols[1:], cells, oks):
        ax.text(x, y, text, ha="center", va="center", fontsize=size, color=INK, fontweight="normal" if ok else "bold")
    if y < 3:
        ax.plot([0, 1], [y + 0.5, y + 0.5], color=GRID, lw=1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default="results/phase1_cvae")
    ap.add_argument("--out", default="figures/conformal_heldout")
    args = ap.parse_args()
    folder = os.path.join(args.results, f"conformal_{RUN}")
    s = json.load(open(os.path.join(folder, "heldout_summary.json")))
    assert s["stage"] == "heldout" and not s["debug_inner"] and s["device"] == "cuda", "not the held out check"
    r = s["readings"]["pass_line"]
    items = r["items"]
    h = pd.read_csv(os.path.join(folder, "heldout.csv"))
    p = (h[h.reading == "pass_line"].pivot_table(index=["cell_type", "protein", "expressed_in_type"], columns="entry",
                                                 values="coverage").reset_index())
    p[["plain", "pool"]] *= 100
    e, u = p[p.expressed_in_type], p[~p.expressed_in_type]
    for k, name in (("plain", "the model's own"), ("pool", "calibrated")):     # the panels' counts are the summary's
        assert int((e[k] < 85).sum()) == items[k]["expressed_below_85"], name
        assert int((e[k] > 95).sum()) == items[k]["expressed_above_95"], name
        assert int(((u[k] < 85) | (u[k] > 95)).sum()) == items[k]["unexpressed_outside"], name
    assert len(e) == r["expressed_pairs"] and r["donors"] == 43 and sorted(set(p.cell_type)) == TYPES
    folds = {k: [100 * items[k]["fold_coverage"][f] for f in sorted(items[k]["fold_coverage"], key=int)]
             for k in ("plain", "pool")}

    fig = plt.figure(figsize=(16, 11.4))
    gs = fig.add_gridspec(2, 4, left=0.06, right=0.975, top=0.87, bottom=0.08, hspace=0.5, wspace=0.36,
                          width_ratios=[1.15, 1.15, 0.85, 1.0])
    keys = [Line2D([], [], marker="o", ls="", ms=10, mfc="white", mec=OWN, mew=1.8, label="the model's own 90% ranges"),
            Line2D([], [], marker="o", ls="", ms=10, color=CAL, mec="white",
                   label="calibrated ranges (CDF pooling, fitted on the 27 validation donors)"),
            Patch(label="the target, 85% to 95%", **BAND)]
    fig.legend(handles=keys, loc="upper left", bbox_to_anchor=(0.055, 0.99), ncol=3, frameon=False, fontsize=BODY,
               handletextpad=0.4, columnspacing=2.2, labelcolor=GREY)

    # A: the pass line as a scorecard
    ax = fig.add_subplot(gs[0, 0:2])
    scorecard(ax, items, folds)
    fails = [n for n, key in ((1, "item1"), (2, "item2"), (3, "item3"), (4, "item4")) if not items["plain"][key]]
    assert items["pool"]["items_1_to_4"] and fails == [1, 3]
    head(ax, "A", "On the 43 held out donors, calibrated ranges\nmeet all four rules; the model's own ranges fail two")

    # B: each held out donor, over the proteins its cells make
    ax = fig.add_subplot(gs[0, 2:])
    target(ax)
    d = pd.DataFrame(r["per_donor"]).T
    assert len(d) == 43 and not d.calibrated.astype(bool).any()
    own = 100 * d.coverage_expressed_plain.astype(float)
    cal = 100 * d.coverage_expressed_pool.astype(float)
    order = own.sort_values(kind="stable").index
    x = np.arange(len(order))
    ax.vlines(x, own[order], cal[order], color=LINK, lw=1.4, zorder=2)
    ax.scatter(x, own[order], s=34, facecolor="white", edgecolor=OWN, lw=1.4, zorder=3)
    ax.scatter(x, cal[order], s=40, color=CAL, edgecolor="white", lw=0.8, zorder=4)
    ax.set_xticks([])
    ax.set_xlim(-1, len(order))
    ax.set_ylim(70, 100)
    up, under = int((cal > own).sum()), int((cal < 85).sum())
    style(ax, "cells inside their 90% range (%)", "the 43 held out donors, in order of coverage\nunder the model's own "
          "ranges")
    head(ax, "B", f"{up} of {len(d)} donors move up; {under} stay under 85%")

    # C: each pair whose cell type makes the protein
    ax = fig.add_subplot(gs[1, 0:3])
    target(ax)
    rng = np.random.default_rng(2)
    started = e[e.plain < 85]
    inside = e[(e.plain >= 85) & (e.plain <= 95)]
    assert len(started) + len(inside) == len(e)                     # none started above 95%
    assert ((inside.pool >= 85) & (inside.pool <= 95)).all()          # those inside stay inside
    moved_in = int(((started.pool >= 85) & (started.pool <= 95)).sum())
    stays = started[started.pool < 85]
    for i, t in enumerate(TYPES):
        g = inside[inside.cell_type == t]
        ax.scatter(i + rng.uniform(-0.3, 0.3, len(g)), g.pool, s=16, color=CAL, alpha=0.3, lw=0, zorder=2)
        a = started[started.cell_type == t].sort_values("plain")
        for xi, (_, row) in zip(np.linspace(-0.22, 0.22, len(a)) if len(a) > 1 else [0.0], a.iterrows()):
            ax.scatter(i + xi, row.plain, s=40, facecolor="white", edgecolor=OWN, lw=1.4, zorder=4)
            ax.annotate("", xy=(i + xi, row.pool), xytext=(i + xi, row.plain), zorder=3,
                        arrowprops=dict(arrowstyle="-|>", color=CAL, lw=1.7, mutation_scale=10, shrinkA=3, shrinkB=0))
            if row.plain == e.plain.min():
                ax.text(i + xi - 0.08, row.plain, f"{row.cell_type.lower()} {row.protein}\n{row.plain:.1f}% to "
                        f"{row.pool:.1f}%", ha="right", va="center", fontsize=SMALL, color=INK, linespacing=1.3)
            if row.name in stays.index:
                ax.text(i + xi, row.pool - 1.3, f"{row.cell_type} {row.protein}\n{row.plain:.1f}% to {row.pool:.1f}%",
                        ha="center", va="top", fontsize=SMALL, color=INK, linespacing=1.3)
    ax.set_xticks(range(len(TYPES)), [f"{t} ({int((e.cell_type == t).sum())})" for t in TYPES], fontsize=BODY,
                  color=INK)
    ax.set_xlim(-0.6, len(TYPES) - 0.4)
    ax.set_ylim(74, 97)
    style(ax, "cells inside their 90% range (%)")
    ax.tick_params(axis="x", length=0)
    assert len(stays) == 1
    head(ax, "C", f"Expressed pairs: {moved_in} of the {len(started)} below 85% move into the target;\nthe "
         f"{len(inside)} already inside stay inside (faint dots)")

    # D: the pairs whose cell type does not make the protein
    ax = fig.add_subplot(gs[1, 3])
    target(ax)
    rng = np.random.default_rng(5)
    j = rng.uniform(-0.28, 0.28, len(u))
    ax.scatter(0 + j, u.plain, s=22, facecolor="white", edgecolor=OWN, lw=1.1, zorder=3)
    ax.scatter(1 + j, u.pool, s=24, color=CAL, edgecolor="white", lw=0.6, zorder=3)
    n_own, n_cal = items["plain"]["unexpressed_outside"], items["pool"]["unexpressed_outside"]
    for k, n in ((0, n_own), (1, n_cal)):
        ax.text(k, 96.4, f"{n} outside", ha="center", fontsize=BODY, color=INK)
    ax.set_xticks([0, 1], ["own", "calibrated"], fontsize=BODY, color=INK)
    ax.set_xlim(-0.6, 1.6)
    ax.set_ylim(83, 97.6)
    style(ax, "cells inside their 90% range (%)")
    ax.tick_params(axis="x", length=0)
    head(ax, "D", f"Unexpressed pairs ({len(u)}):\n{n_own} outside become {n_cal}")

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    for ext, kw in (("pdf", {}), ("png", {"dpi": 200}), ("svg", {})):
        fig.savefig(f"{args.out}.{ext}", facecolor="white", bbox_inches="tight", pad_inches=0.25, **kw)
    print(f"wrote {args.out}.pdf, .png, .svg")


if __name__ == "__main__":
    main()
