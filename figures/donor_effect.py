"""The donor effect in one figure, for the PI: where the inner donors' departures from their predictions come from on
the current model, d 24 centered (cvae_fixbg_combc_d24_w256_own0.1). Six panels follow the results README's entry of
2026-11-02. The top row asks whether the effect is real and of what kind: (A) donors sit off their predictions more
than the model's own counts do; (B) a donor's background shift, on the proteins its cells don't make, follows its
antibody depth factor; (C) its shift on the proteins its cells make does not, and a line on depth accounts for only
part of the largest shifts. The bottom row gives clues to the cause, strongest first: (D) the cells with several
proteins above every predictive draw gather in the same three donors; (E) pool 7 holds four of the six standouts, both
ways; (F) the repeat biopsies, the one handle within a donor, each drawn as an arrow from the original sample to its
repeat, level on its row, in fold units. A, B, C and E show where a donor's median cell falls in its prediction, as a percentile (50 +
100 × the donor's mean PIT shift; 50 is on target), with the range the model's own counts give across the donors as a
gray band, as D has for its tail cells. Every panel names its source, Alpine or Mac debugging. The figure has no title
or footer, only the key above the panels; the reading is in the record.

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

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
matplotlib.rcParams["font.family"] = "DejaVu Sans"   # the same text widths on every machine, as the model figure
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

RUN = "cvae_fixbg_combc_d24_w256_own0.1"
INK, GREY, MUTED, GRID = "#111111", "#555555", "#8a8f99", "#e5e7eb"
OTHER = "#9aa1ab"                                   # the other inner donors (context)
DONOR = ("#b3245a", "#f9e6ee")                      # the standouts, as the model figure's donor effect marks
SAMPLE = "#2b6cb0"                                  # the repeat biopsies' samples
BAND = dict(color="#c3c9d1", alpha=0.35, lw=0)      # the range the model's own counts give
UP = ["300-0221", "300-2660", "301-1468"]           # the three largest upward shifts on d 24 centered
DOWN = ["300-0469", "300-0414", "300-0149"]         # and the three largest downward
YLAB = "where the donor's median cell falls\nin its prediction (percentile),\n{} proteins"           # expressed or unexpressed


def pct(shift):
    """A mean PIT shift as the percentile where the donor's median cell falls in its prediction (50 is on target)."""
    return 50 + 100 * np.asarray(shift, dtype=np.float64)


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


def target(ax, band):
    """The model's own counts' range as a gray band, and 50, on target, as a line marked just outside the panel."""
    ax.axhspan(*band, zorder=0.6, **BAND)
    ax.axhline(50, color="#b8bcc4", lw=1, zorder=1)
    ax.text(1.01, 50, "on target", transform=ax.get_yaxis_transform(), fontsize=8, color=MUTED, va="center", ha="left",
            clip_on=False)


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
    null_band = tuple(pct([dn.mean_shift_null.min(), dn.mean_shift_null.max()]))

    fig = plt.figure(figsize=(16, 10.2))
    gs = fig.add_gridspec(2, 3, left=0.06, right=0.95, top=0.875, bottom=0.12, hspace=0.66, wspace=0.42)
    keys = [Line2D([], [], marker="^", ls="", ms=9, color=DONOR[0], mec="white", label="the three largest upward shifts"),
            Line2D([], [], marker="v", ls="", ms=9, color=DONOR[0], mec="white", label="the three largest downward shifts"),
            Line2D([], [], marker="o", ls="", ms=7, color=OTHER, mec="white", label="the other 25 inner donors"),
            Patch(label="the model's own counts", **BAND)]
    fig.legend(handles=keys, loc="upper left", bbox_to_anchor=(0.055, 0.995), ncol=4, frameon=False, fontsize=9.5,
               handletextpad=0.4, columnspacing=1.8, labelcolor=GREY)

    # A: measured against the model's own counts
    ax = fig.add_subplot(gs[0, 0])
    target(ax, null_band)
    rng = np.random.default_rng(3)
    both = pct(dn[["mean_shift", "mean_shift_null"]].to_numpy())
    y_lo, y_hi = both.min() - 9, both.max() + 4
    for k, col in enumerate(("mean_shift", "mean_shift_null")):
        y = pct(dn[col])
        x = k + rng.uniform(-0.16, 0.16, len(y))
        if k == 0:
            donors_scatter(ax, x, y, dn.index)
        else:
            ax.scatter(x, y, s=34, facecolor="white", edgecolor=OTHER, lw=1.3, zorder=3)
        ax.text(k, y_lo + 2.5, f"SD {np.std(y, ddof=1):.1f}", ha="center", fontsize=9.5, color=INK)
    ax.set_xticks([0, 1], ["measured", "the model's own counts\n(one γ drawn per sample)"])
    ax.set_xlim(-0.6, 1.6)
    ax.set_ylim(y_lo, y_hi)
    style(ax, YLAB.format("expressed"))
    head(ax, "A", "Donors sit off their predictions more\nthan the model's own counts do",
         "Alpine: inner checks, donors_inner.csv")

    # B and C: the shifts against the donor's antibody depth factor
    dep = t.depth_factor.reindex(dn.index).to_numpy()
    x_lo, x_hi = dep.min() / 1.12, dep.max() * 1.07              # from the data, so no donor falls off the panel
    ticks = [v for v in (0.5, 0.6, 0.7, 0.8, 1.0, 1.2, 1.5, 2.0) if x_lo < v < x_hi]
    for col, letter, title, pos in (
            ("unexpressed_mean_shift", "B", "The background shift follows the\ndonor's antibody depth factor", gs[0, 1]),
            ("mean_shift", "C", "The shift on expressed proteins doesn't;\ndepth explains a part of the largest shifts",
             gs[0, 2])):
        ax = fig.add_subplot(pos)
        y = pct(dn[col])
        target(ax, tuple(pct([dn[f"{col}_null"].min(), dn[f"{col}_null"].max()])))
        donors_scatter(ax, dep, y, dn.index)
        ax.set_xscale("log")
        ax.set_xticks(ticks, [f"{v:g}" for v in ticks])
        ax.minorticks_off()
        ax.set_xlim(x_lo, x_hi)
        rho = spearmanr(y, dep)[0]
        style(ax, YLAB.format("expressed" if col == "mean_shift" else "unexpressed"),
              "donor's antibody depth factor (low = less background binding)")
        ax.grid(axis="x", color=GRID, lw=0.8)
        if col == "mean_shift":
            line = summ["line_log_depth_factor"]
            xs = np.linspace(x_lo, x_hi, 50)
            ax.plot(xs, pct(line["intercept"] + line["slope"] * np.log(xs)), color=GREY, lw=2, solid_capstyle="round",
                    zorder=2)
            share = line["share_of_departure_from_mean"]
            ax.text(0.98, 0.03, "the depth line explains {}, {}\n{} of their departures\nfrom the donors' mean".format(
                        *(f"{d} {share[d]:.0%}" for d in ("300-2660", "300-0221", "301-1468"))),
                    transform=ax.transAxes, ha="right", va="bottom", fontsize=8.8, color=GREY, linespacing=1.4)
            ax.set_ylim(y.min() - 19, y.max() + 5)                # from the data, with room for the note below
        else:
            ax.set_ylim(y.min() - 4, y.max() + 6)
        y0, y1 = ax.get_ylim()
        assert len(y) == 31 and ((dep > x_lo) & (dep < x_hi) & (y > y0) & (y < y1)).all(), f"{letter}: a donor off the panel"
        right = col == "mean_shift"
        ax.text(0.98 if right else 0.02, 0.96, f"Spearman {rho:+.2f}".replace("-", "−"), transform=ax.transAxes,
                ha="right" if right else "left", va="top", fontsize=10, fontweight="bold", color=INK)
        head(ax, letter, title, "Mac debugging from Alpine's files: phase1/donor_effect_check.py")

    # D: the tail cells
    ax = fig.add_subplot(gs[1, 0])
    top = tail.sort_values("share", ascending=False).head(10).iloc[::-1]
    rest = tail.sort_values("share", ascending=False).iloc[10:]
    hi_null = tail.share_null.max()
    ax.axvspan(0, hi_null, zorder=0.6, **BAND)
    colors = [DONOR[0] if d in UP else OTHER for d in top.donor]
    ax.barh(range(len(top)), top.share, height=0.62, color=colors, zorder=3)
    for i, s in enumerate(top.share):
        ax.text(s + 0.006, i, f"{s:.1%}", va="center", fontsize=8.5, color=GREY)
    ax.set_yticks(range(len(top)), top.donor)
    ax.text(hi_null + 0.006, len(top) - 0.25, f"the model's own counts: at most {hi_null:.1%}", fontsize=8.5, color=GREY,
            va="bottom")
    ax.set_xlim(0, 0.33)
    ax.set_ylim(-0.7, len(top) + 0.45)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    style(ax, None, "share of the donor's cells with 3 or more expressed\nproteins far above their prediction")
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.text(0.98, 0.03, f"the other {len(rest)} donors: {rest.share.min():.1%} to {rest.share.max():.1%}",
            transform=ax.transAxes, ha="right", fontsize=8.5, color=GREY)
    head(ax, "D", "Tail cells gather in the same three donors",
         "Mac debugging from Alpine's inner predictions: phase1/tail_cells_check.py", pad=34)

    # E: by sequencing pool
    ax = fig.add_subplot(gs[1, 1])
    pools = sorted({p for s in t.pool.astype(str) for p in s.split()}, key=int)
    ax.axvspan(len(pools) - 1 - 0.45, len(pools) - 1 + 0.45, color=DONOR[1], zorder=0, lw=0)
    target(ax, null_band)
    rng = np.random.default_rng(5)
    fixed = {**dict(zip(UP, (-0.2, 0.0, 0.2))), **{d: 0.0 for d in DOWN}}   # the standouts apart, all three ▲ showing
    labels = []
    for k, p in enumerate(pools):
        m = [d for d in dn.index if p in str(t.loc[d, "pool"]).split()]
        jitter = rng.uniform(-0.2, 0.2, len(m))
        donors_scatter(ax, [k + fixed.get(d, j) for d, j in zip(m, jitter)], pct(dn.loc[m, "mean_shift"]), m)
        labels.append(f"{p}\nn = {len(m)}")
    ax.set_xticks(range(len(pools)), labels)
    ax.set_xlim(-0.6, len(pools) - 0.4)
    ax.set_ylim(22, 83)
    for d, dx, ha in (("300-0469", -0.25, "right"), ("300-0414", 0.25, "left"), ("300-0149", -0.3, "right")):
        k = next(i for i, p in enumerate(pools) if p in str(t.loc[d, "pool"]).split())
        ax.text(k + dx, pct(dn.loc[d, "mean_shift"]) - 1.2, d, fontsize=8.3, color=GREY, ha=ha, va="center")
    ax.text(len(pools) - 1 - 0.3, 79.5, ", ".join(UP), fontsize=8.3, color=GREY, ha="right", va="center")
    style(ax, YLAB.format("expressed"), "sequencing pool, with its number of inner donors")
    head(ax, "E", "Pool 7 holds four of the six standouts,\nboth ways",
         "Alpine shifts; pools from the reference (Mac debugging)", pad=34)

    # F: the repeat biopsies, each donor's two samples on its row and a level arrow from the original to the repeat
    ax = fig.add_subplot(gs[1, 2])
    order = ["300-0464", "300-0462", "300-0251"]
    rows = [1.4 * i for i in range(len(order))]
    gamma = np.exp(rep.log_gamma.to_numpy())
    g_lo, g_hi = gamma.min() / 1.05, gamma.max() * 1.05
    ax.set_xscale("log")
    ax.set_xlim(g_lo, g_hi)
    ax.set_ylim(-1.3, rows[-1] + 1.3)
    ends = {}
    for yi, d in zip(rows, order):
        g = rep[rep.donor == d]
        mids = g.groupby("sample").log_gamma.median().sort_values()
        for j, (s, mid) in enumerate(mids.items()):              # the left sample's label below, the right one's above
            gs_ = g[g["sample"] == s]
            original = str(gs_["pool"].iloc[0]) == "1"
            ax.plot(np.exp([gs_.log_gamma.min(), gs_.log_gamma.max()]), [yi, yi], color=SAMPLE, lw=1.4,
                    solid_capstyle="round", zorder=3)
            ax.scatter(np.exp(mid), yi, s=70, facecolor=SAMPLE if original else "white", edgecolor=SAMPLE, lw=1.8,
                       zorder=4)
            ax.text(np.exp(mid), yi + (0.2 if j else -0.2), f"{s}, {int(gs_.training_cells.iloc[0])} cells", ha="center",
                    va="bottom" if j else "top", fontsize=8, color=GREY)
            ends[d, "original" if original else "repeat"] = (float(np.exp(mid)), yi)
    for d in order:                       # edge to edge; where the markers touch (300-0464), a short arrow over them
        a, b = ends[d, "original"], ends[d, "repeat"]
        gap_pt = abs(float(np.diff(ax.transData.transform([a, b])[:, 0])[0])) * 72 / fig.dpi
        shrink = min(5.5, max(0.0, (gap_pt - 7) / 2))
        ax.annotate("", xy=b, xytext=a, zorder=5, arrowprops=dict(arrowstyle="-|>", color=SAMPLE, lw=1.3, shrinkA=shrink,
                    shrinkB=shrink, mutation_scale=10 if gap_pt > 20 else 7))
    ax.axvline(1, color="#b8bcc4", lw=1, zorder=1)
    gap = summ["median_gap_two_training_samples_by_fold"]
    fold = float(np.exp(np.median(list(gap.values()))))
    x0, yb = 0.76, -0.95                                          # a scale bar in fold units, in the empty bottom left
    ax.annotate("", xy=(x0, yb), xytext=(x0 * fold, yb),
                arrowprops=dict(arrowstyle="|-|", color=INK, lw=1.2, mutation_scale=4))
    ax.text(x0 * fold * 1.03, yb, "two random training samples of a fold:\nabout {:.1f} fold apart at the median".format(
            fold), ha="left", va="center", fontsize=8.5, color=INK, linespacing=1.3)
    fticks = [v for v in (0.75, 1.0, 1.25, 1.5, 1.75) if g_lo < v < g_hi]
    ax.set_xticks(fticks, [f"×{v:g}" for v in fticks])
    ax.minorticks_off()
    ax.set_xlim(g_lo, g_hi)
    ax.set_yticks(rows, order)
    keys = [Line2D([], [], marker="o", ls="", ms=8, color=SAMPLE, label="original, pool 1"),
            Line2D([], [], marker="o", ls="", ms=8, mfc="white", mec=SAMPLE, mew=1.8, label="repeat, pool 2")]
    ax.legend(handles=keys, loc="upper right", frameon=False, fontsize=8.5, labelcolor=GREY, handletextpad=0.2)
    style(ax, None, "the sample's scale γ (×1 is the training samples' average);\nline: its range over the folds that "
          "train both samples")
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", color=GRID, lw=0.8)
    head(ax, "F", "Repeat biopsies: two of three keep their\nside; visit and pool change together",
         "Alpine: each fold's sample_scale.csv;\npools from the reference (Mac debugging)", pad=34)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    for ext, kw in (("pdf", {}), ("png", {"dpi": 200}), ("svg", {})):
        fig.savefig(f"{args.out}.{ext}", facecolor="white", bbox_inches="tight", pad_inches=0.25, **kw)
    print(f"wrote {args.out}.pdf, .png, .svg")


if __name__ == "__main__":
    main()
