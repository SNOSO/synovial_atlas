"""The donor effect in one figure, for the PI: where the inner donors' departures from their predictions come from on
the current model, d 24 centered (cvae_fixbg_combc_d24_w256_own0.1). Six panels follow the results README's entry of
2026-11-02: (A) donors sit off their predictions more than the model's own counts do; (B) a donor's background, its
shift on unexpressed proteins, follows its antibody depth factor; (C) its specific signal, the shift on expressed
proteins, does not, and a line on depth accounts for only part of the largest shifts; (D) pool 7 holds four of the six
standouts, both ways; (E) the cells with several proteins above every predictive draw gather in the same three donors;
(F) the repeat biopsies, the one handle within a donor. Every panel names its source, Alpine or Mac debugging; the
footer carries the z check (λ = 0.1, Mac debugging), whose tables were not kept, as the record gives it.

    python figures/donor_effect.py

Reads, by default: results/phase1_cvae/inner_<run>/donors_inner.csv (Alpine); phase1/donor_effect_check.py's folder,
work/phase1/debug_donor_effect_<run>/ (donors.csv, repeat_samples.csv, summary.json; Mac debugging from Alpine's
files); phase1/tail_cells_check.py's folder, work/phase1/debug_tail_cells_<run>/ (per_donor.csv with each donor's
share on the model's own counts, written from 2026-11-02; Mac debugging from Alpine's inner predictions). Writes
figures/donor_effect.pdf, .png and .svg.
"""
import argparse
import json
import os
import textwrap

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
matplotlib.rcParams["font.family"] = "DejaVu Sans"   # the same text widths on every machine, as the model figure
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

RUN = "cvae_fixbg_combc_d24_w256_own0.1"
INK, GREY, MUTED, GRID = "#111111", "#555555", "#8a8f99", "#e5e7eb"
OTHER = "#9aa1ab"                                   # the other inner donors (context)
DONOR = ("#b3245a", "#f9e6ee")                      # the standouts, as the model figure's donor effect marks
SAMPLE = "#2b6cb0"                                  # the repeat biopsies' samples
UP = ["300-0221", "300-2660", "301-1468"]           # the three largest upward shifts on d 24 centered
DOWN = ["300-0469", "300-0414", "300-0149"]         # and the three largest downward


def style(ax, ylabel=None, xlabel=None):
    """Hairline grid on y, light left and bottom axes, muted ticks."""
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#c9ccd2")
    ax.tick_params(colors=GREY, labelsize=9, length=3)
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=9.5, color=GREY)
    if xlabel:
        ax.set_xlabel(xlabel, fontsize=9.5, color=GREY)


def head(ax, letter, title, source, pad=22):
    """A panel's letter and headline, and its source in muted text below (pad 34 leaves room for two lines)."""
    ax.set_title(f"{letter}  {title}", loc="left", fontsize=11.5, fontweight="bold", color=INK, pad=pad)
    ax.text(0, 1.035, source, transform=ax.transAxes, fontsize=8.5, color=MUTED, va="bottom", linespacing=1.3)


def donors_scatter(ax, x, y, donors):
    """The inner donors: the six standouts as triangles in the donor effect color, the rest as gray dots."""
    for d, xi, yi in zip(donors, x, y):
        if d in UP or d in DOWN:
            continue
        ax.scatter(xi, yi, s=34, color=OTHER, edgecolor="white", lw=1.2, zorder=3)
    for group, marker in ((UP, "^"), (DOWN, "v")):
        for d, xi, yi in zip(donors, x, y):
            if d in group:
                ax.scatter(xi, yi, s=78, marker=marker, color=DONOR[0], edgecolor="white", lw=1.2, zorder=4)


def zero(ax, horizontal=True):
    (ax.axhline if horizontal else ax.axvline)(0, color="#b8bcc4", lw=1, zorder=1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default="results/phase1_cvae")
    ap.add_argument("--work", default="work/phase1")
    ap.add_argument("--out", default="figures/donor_effect")
    args = ap.parse_args()
    dn = pd.read_csv(os.path.join(args.results, f"inner_{RUN}", "donors_inner.csv")).set_index("donor")
    check = os.path.join(args.work, f"debug_donor_effect_{RUN}")
    t = pd.read_csv(os.path.join(check, "donors.csv")).set_index("donor")
    summ = json.load(open(os.path.join(check, "summary.json")))
    rep = pd.read_csv(os.path.join(check, "repeat_samples.csv"))
    tail_dir = os.path.join(args.work, f"debug_tail_cells_{RUN}")
    tail = pd.read_csv(os.path.join(tail_dir, "per_donor.csv"))
    assert "share_null" in tail, "per_donor.csv predates each donor's share on the model's own counts (2026-11-02)"
    assert np.allclose(t.mean_shift.reindex(dn.index), dn.mean_shift), "the check's table is not this run's"
    assert set(dn.mean_shift.nlargest(3).index) == set(UP) and set(dn.mean_shift.nsmallest(3).index) == set(DOWN)

    fig = plt.figure(figsize=(16, 11.4))
    gs = fig.add_gridspec(2, 3, left=0.055, right=0.985, top=0.785, bottom=0.215, hspace=0.72, wspace=0.27)
    fig.text(0.055, 0.965, "Where the donor effect comes from", fontsize=19, fontweight="bold", color=INK)
    for i, line in enumerate([
            "The current model, d 24 centered (d 24, width 256, λ = 0.1, a centered scale per training sample), on its "
            "31 inner validation donors.",
            "A donor's shift is how far its measured protein sits above (+) or below (−) its prediction: the median PIT "
            "minus 0.5 in each of its cell type and protein pairs",
            "with at least 20 cells, averaged over the pairs. 0 is on target; +0.25 puts the median cell, on average, at "
            "the 75th percentile of its prediction."]):
        fig.text(0.055, 0.937 - 0.02 * i, line, fontsize=10.5, color=GREY)
    keys = [Line2D([], [], marker="^", ls="", ms=9, color=DONOR[0], mec="white", label="the three largest upward shifts: "
                   + ", ".join(UP)),
            Line2D([], [], marker="v", ls="", ms=9, color=DONOR[0], mec="white", label="the three largest downward: "
                   + ", ".join(DOWN)),
            Line2D([], [], marker="o", ls="", ms=7, color=OTHER, mec="white", label="the other 25 inner donors")]
    fig.legend(handles=keys, loc="upper left", bbox_to_anchor=(0.05, 0.882), ncol=3, frameon=False, fontsize=9.5,
               handletextpad=0.3, columnspacing=1.6, labelcolor=GREY)

    # A: measured against the model's own counts
    ax = fig.add_subplot(gs[0, 0])
    rng = np.random.default_rng(3)
    both = dn[["mean_shift", "mean_shift_null"]].to_numpy()
    y_lo, y_hi = both.min() - 0.09, both.max() + 0.04
    for k, col in enumerate(("mean_shift", "mean_shift_null")):
        y = dn[col].to_numpy()
        x = k + rng.uniform(-0.16, 0.16, len(y))
        if k == 0:
            donors_scatter(ax, x, y, dn.index)
        else:
            ax.scatter(x, y, s=34, facecolor="white", edgecolor=OTHER, lw=1.3, zorder=3)
        ax.text(k, y_lo + 0.025, f"SD {np.std(y, ddof=1):.3f}", ha="center", fontsize=9.5, color=INK)
    zero(ax)
    ax.set_xticks([0, 1], ["measured", "the model's own counts\n(one γ drawn per sample)"])
    ax.set_xlim(-0.6, 1.6)
    ax.set_ylim(y_lo, y_hi)
    style(ax, "donor's shift, expressed proteins")
    head(ax, "A", "Donors sit off their predictions more\nthan the model's own counts do",
         "Alpine: inner checks, donors_inner.csv")

    # B and C: the shifts against the donor's antibody depth factor
    dep = t.depth_factor.reindex(dn.index).to_numpy()
    x_lo, x_hi = dep.min() / 1.12, dep.max() * 1.07              # from the data, so no donor falls off the panel
    ticks = [v for v in (0.5, 0.6, 0.7, 0.8, 1.0, 1.2, 1.5, 2.0) if x_lo < v < x_hi]
    for col, gpos, letter, title, ylab in (
            ("unexpressed_mean_shift", gs[0, 1], "B", "The background shift follows the\ndonor's antibody depth factor",
             "donor's shift, unexpressed proteins"),
            ("mean_shift", gs[0, 2], "C", "The shift on expressed proteins doesn't;\ndepth explains a part of the "
             "largest shifts", "donor's shift, expressed proteins")):
        ax = fig.add_subplot(gpos)
        y = dn[col].to_numpy()
        zero(ax)
        donors_scatter(ax, dep, y, dn.index)
        ax.set_xscale("log")
        ax.set_xticks(ticks, [f"{v:g}" for v in ticks])
        ax.minorticks_off()
        ax.set_xlim(x_lo, x_hi)
        rho = spearmanr(y, dep)[0]
        style(ax, ylab, "donor's depth factor (its cells' median, relative to their type's)")
        ax.grid(axis="x", color=GRID, lw=0.8)
        if col == "mean_shift":
            line = summ["line_log_depth_factor"]
            xs = np.linspace(x_lo, x_hi, 50)
            ax.plot(xs, line["intercept"] + line["slope"] * np.log(xs), color=GREY, lw=2, solid_capstyle="round",
                    zorder=2)
            share = line["share_of_departure_from_mean"]
            ax.text(0.98, 0.03, "line: shift = {:.3f} − {:.3f} × log(depth factor)\nit accounts for {}\nof their "
                    "departures from the donors' mean".format(
                        line["intercept"], -line["slope"], ", ".join(f"{d} {share[d]:.0%}" for d in ("300-2660",
                                                                                                      "300-0221",
                                                                                                      "301-1468"))),
                    transform=ax.transAxes, ha="right", va="bottom", fontsize=8.8, color=GREY, linespacing=1.4)
            ax.set_ylim(-0.53, 0.32)
        else:
            ax.set_ylim(y.min() - 0.04, y.max() + 0.06)
        y0, y1 = ax.get_ylim()
        assert len(y) == 31 and ((dep > x_lo) & (dep < x_hi) & (y > y0) & (y < y1)).all(), f"{letter}: a donor off the panel"
        right = col == "mean_shift"
        ax.text(0.98 if right else 0.02, 0.96, f"Spearman {rho:+.2f}".replace("-", "−"), transform=ax.transAxes,
                ha="right" if right else "left", va="top", fontsize=10, fontweight="bold", color=INK)
        head(ax, letter, title, "Mac debugging from Alpine's files: phase1/donor_effect_check.py")

    # D: by sequencing pool
    ax = fig.add_subplot(gs[1, 0])
    pools = sorted({p for s in t.pool.astype(str) for p in s.split()}, key=int)
    ax.axvspan(len(pools) - 1 - 0.45, len(pools) - 1 + 0.45, color=DONOR[1], zorder=0, lw=0)
    rng = np.random.default_rng(5)
    fixed = {**dict(zip(UP, (-0.2, 0.0, 0.2))), **{d: 0.0 for d in DOWN}}   # the standouts apart, all three ▲ showing
    labels = []
    for k, p in enumerate(pools):
        m = [d for d in dn.index if p in str(t.loc[d, "pool"]).split()]
        y = dn.loc[m, "mean_shift"].to_numpy()
        jitter = rng.uniform(-0.2, 0.2, len(m))
        donors_scatter(ax, [k + fixed.get(d, j) for d, j in zip(m, jitter)], y, m)
        labels.append(f"{p}\nn = {len(m)}\nSD {np.std(y, ddof=1):.2f}")
    zero(ax)
    ax.set_xticks(range(len(pools)), labels)
    ax.set_xlim(-0.6, len(pools) - 0.4)
    ax.set_ylim(-0.6, 0.32)
    for d, dx, dy, ha in (("300-0469", -0.25, -0.012, "right"), ("300-0414", 0.25, -0.012, "left"),
                          ("300-0149", -0.3, -0.012, "right")):
        k = next(i for i, p in enumerate(pools) if p in str(t.loc[d, "pool"]).split())
        ax.text(k + dx, dn.loc[d, "mean_shift"] + dy, d, fontsize=8.3, color=GREY, ha=ha, va="center")
    ax.text(len(pools) - 1 - 0.3, 0.29, ", ".join(UP), fontsize=8.3, color=GREY, ha="right", va="center")
    ch = summ["chance_three_share_a_pool"]["share"]
    ax.text(0.01, 0.03, "The pools' SDs mostly follow where the standouts sit,\nso they add little to the count. Three "
            f"inner donors\ndrawn at random share a pool {ch:.1%} of the time;\ncomputed after the pattern was noticed, "
            "a weak hint.\n300-0464 is in pools 1 and 2.", transform=ax.transAxes, fontsize=8.5, color=GREY,
            va="bottom", linespacing=1.35)
    style(ax, "donor's shift, expressed proteins", "sequencing pool: its inner donors, and the SD of their shifts")
    head(ax, "D", "Pool 7 holds four of the six standouts,\nboth ways",
         "Alpine shifts; pools from the reference (Mac debugging)", pad=34)

    # E: the tail cells
    ax = fig.add_subplot(gs[1, 1])
    top = tail.sort_values("share", ascending=False).head(10).iloc[::-1]
    rest = tail.sort_values("share", ascending=False).iloc[10:]
    colors = [DONOR[0] if d in UP else OTHER for d in top.donor]
    ax.barh(range(len(top)), top.share, height=0.62, color=colors, zorder=3)
    for i, (d, s) in enumerate(zip(top.donor, top.share)):
        ax.text(s + 0.006, i, f"{s:.1%}", va="center", fontsize=8.5, color=GREY)
    ax.set_yticks(range(len(top)), top.donor)
    ax.scatter(top.share_null, range(len(top)), s=30, facecolor="white", edgecolor=INK, lw=1.2, zorder=5)
    hi_null = tail.loc[tail.share_null.idxmax()]
    ax.scatter([0.012], [len(top) + 0.2], s=30, facecolor="white", edgecolor=INK, lw=1.2, zorder=5)
    ax.text(0.02, len(top) + 0.2, f"the same donor on the model's own counts: at most {hi_null.share_null:.1%} "
            f"({hi_null.donor}),\nmedian {tail.share_null.median():.2%}", fontsize=8.5, color=INK, va="center",
            linespacing=1.3)
    ax.set_xlim(0, 0.33)
    ax.set_ylim(-0.7, len(top) + 1.0)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    style(ax, None, "share of the donor's inner cells with 3 or more expressed proteins\nat a randomized PIT above 0.999 "
          "(above all 100 predictive draws,\nor tied with the highest)")
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.text(0.98, 0.03, f"the other {len(rest)} donors: {rest.share.min():.1%} to {rest.share.max():.1%}",
            transform=ax.transAxes, ha="right", fontsize=8.5, color=GREY)
    head(ax, "E", "Tail cells gather in the same three donors",
         "Mac debugging from Alpine's inner predictions: phase1/tail_cells_check.py", pad=34)

    # F: the repeat biopsies
    ax = fig.add_subplot(gs[1, 2])
    order = ["300-0464", "300-0462", "300-0251"]
    rows = [1.4 * i for i in range(len(order))]
    gap = summ["median_gap_two_training_samples_by_fold"]
    for yi, d in zip(rows, order):
        g = rep[rep.donor == d]
        mids = g.groupby("sample").log_gamma.median().sort_values()
        for j, (s, mid) in enumerate(mids.items()):              # the left sample's label below, the right one's above
            gs_ = g[g["sample"] == s]
            filled = str(gs_["pool"].iloc[0]) == "1"
            ax.plot([gs_.log_gamma.min(), gs_.log_gamma.max()], [yi, yi], color=SAMPLE, lw=2, solid_capstyle="round",
                    zorder=3)
            ax.scatter(mid, yi, s=70, facecolor=SAMPLE if filled else "white", edgecolor=SAMPLE, lw=1.8, zorder=4)
            ax.text(mid, yi + (0.2 if j else -0.2), f"{s}, {int(gs_.training_cells.iloc[0])} cells", ha="center",
                    va="bottom" if j else "top", fontsize=8, color=GREY)
        ax.plot(mids.to_numpy(), [yi, yi], color=SAMPLE, lw=1, alpha=0.35, zorder=2)
    zero(ax, horizontal=False)
    lo_gap, hi_gap = min(gap.values()), max(gap.values())
    yb = -0.7                                                     # a scale bar in the empty bottom left
    ax.annotate("", xy=(-0.40, yb), xytext=(-0.40 + 0.20, yb),
                arrowprops=dict(arrowstyle="|-|", color=INK, lw=1.2, mutation_scale=4))
    ax.text(-0.17, yb, f"two training samples of a fold\ndiffer by {lo_gap:.2f} to {hi_gap:.2f} at the median",
            ha="left", va="center", fontsize=8.5, color=INK, linespacing=1.3)
    ax.set_yticks(rows, order)
    ax.set_ylim(-1.0, rows[-1] + 0.9)
    ax.set_xlim(-0.42, 0.62)
    keys = [Line2D([], [], marker="o", ls="", ms=8, color=SAMPLE, label="original, pool 1"),
            Line2D([], [], marker="o", ls="", ms=8, mfc="white", mec=SAMPLE, mew=1.8, label="repeat, pool 2")]
    ax.legend(handles=keys, loc="upper right", frameon=False, fontsize=8.5, labelcolor=GREY, handletextpad=0.2)
    style(ax, None, "the sample's log γ (0 is the training samples' average scale);\nline: its range over the folds "
          "that train both samples")
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", color=GRID, lw=0.8)
    head(ax, "F", "Repeat biopsies: two of three keep their\nside; visit and pool change together",
         "Alpine: each fold's sample_scale.csv;\npools from the reference (Mac debugging)", pad=34)

    reading = ("Reading. From RNA alone, z already separates donors (z check on λ = 0.1, Mac debugging: 8% to 26% of z's "
               "within type variance between fold 0's inner donors, against 0.5% at most for random groups), and "
               "prediction uses it; the misses are the protein beyond the RNA. There it leans technical (B to E: "
               "background and specific staining vary separately between samples, with four of the six standouts in pool "
               "7), with room for biology (F, and broad surface changes such as activation). These data can't settle it; "
               "repeat staining or spike-ins would. A new donor has no γ of its own, so the model can widen its interval "
               "but not move it, and the depth factor, the one partial predictor, exists only on CITE-seq, not on Xenium. "
               "Record: results/phase1_cvae/README.md, 2026-11-02.")
    for i, line in enumerate(textwrap.wrap(reading, 168)):
        fig.text(0.055, 0.098 - 0.021 * i, line, fontsize=10, color=GREY)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    for ext, kw in (("pdf", {}), ("png", {"dpi": 200}), ("svg", {})):
        fig.savefig(f"{args.out}.{ext}", facecolor="white", **kw)
    print(f"wrote {args.out}.pdf, .png, .svg")


if __name__ == "__main__":
    main()
