"""Figures for the per pair reliability of the 12 antibodies left out of the model (the plan of 2026-12-03 in
results/phase1_cvae/README.md; Alpine job 36821258), drawn for a reader new to the project in the per protein figures'
words and colors (phase1/per_protein_tables.py). Made on the Mac from Alpine's committed tables, with no new runs.

    python phase1/left_out_figures.py

  - fig_reliability_by_cell_type.png: the 12 antibodies by the six cell types, each pair colored by its floored
    reliability (seed 0) where the cell type expresses the antibody, light gray where it doesn't, the judged pairs
    (meaningful and stable) outlined, and each antibody's judged types out of its expressed ones on the right;
  - fig_left_out_beside_kept.png: all 58 antibodies, each at its highest floored reliability over the cell types that
    express it, the 46 the model predicts in its green and the 12 left out in purple.

Reads results/phase1_cvae/protein_reliability_left_out/reliability.csv and protein_reliability/reliability.csv; writes
to --figures (figures/protein_reliability_left_out/).
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import per_protein_tables as P  # noqa: E402

KEPT, LEFT = P.MODEL[0], P.OTHER[0]                  # the model's green, and PRGn's purple (color blind checked)
NAMES = {"CD119/IFN-gamma-R-alpha-chain": "CD119 (IFNγR1)", "CD140a/PDGFR-alpha": "CD140a (PDGFRα)",
         "CD196/CCR6": "CD196 (CCR6)", "CD209/DC-SIGN": "CD209 (DC-SIGN)", "CD226/DNAM-1(11A8)": "CD226 (DNAM-1)",
         "CD273/B7-DC/PD-L2": "CD273 (PD-L2)", "CD274/B7-H1/PD-L1": "CD274 (PD-L1)", "CD309/VEGFR2": "CD309 (VEGFR2)"}
def label(v):
    """Two decimals, half away from zero, a true minus sign, and 0.00 for what rounds to zero."""
    s = P.fmt(v, 2)
    return "0.00" if s in ("−0.00", "0.00") else s


def grid(lo, path):
    import matplotlib.pyplot as plt
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import LinearSegmentedColormap, Normalize
    from matplotlib.patches import Rectangle
    types = sorted(lo.cell_type.unique())
    per = lo.groupby("antibody").agg(judged=("group", lambda s: (s == P.MS).sum()),
                                     expressed=("expressed_in_type", "sum"),
                                     best=("reliability_floored_seed0", lambda s: s[lo.loc[s.index,
                                                                                 "expressed_in_type"]].max()))
    order = per.sort_values(["judged", "best"], ascending=False).index.tolist()
    rel = lo.pivot(index="antibody", columns="cell_type", values="reliability_floored_seed0").reindex(order)[types]
    ex = lo.pivot(index="antibody", columns="cell_type", values="expressed_in_type").reindex(order)[types]
    ms = lo.assign(j=lo.group == P.MS).pivot(index="antibody", columns="cell_type", values="j").reindex(order)[types]
    base = plt.get_cmap("Blues")
    cmap = LinearSegmentedColormap.from_list("rel", base(np.linspace(0.12, 0.95, 256)))
    norm = Normalize(0, 1)
    n_j, n_e = int(ms.to_numpy().sum()), int(ex.to_numpy().sum())
    W, H = 12.5, 9.2                                                     # the title, then the grid; no subtitle
    fig = plt.figure(figsize=(W, H))
    left, cw, top = 2.55, 1.0, 7.55                                      # inches; one square per inch
    ax = fig.add_axes([left / W, (top - len(order) * 0.5) / H, len(types) * cw / W, len(order) * 0.5 / H])
    for i, a in enumerate(order):
        for j, t in enumerate(types):
            v, on, judged = rel.loc[a, t], bool(ex.loc[a, t]), bool(ms.loc[a, t])
            face = cmap(norm(max(v, 0))) if on else P.NOT_JUDGED
            ax.add_patch(Rectangle((j - 0.46, i - 0.42), 0.92, 0.84, facecolor=face, linewidth=1.6 if judged else 0,
                                   edgecolor=P.INK if judged else "none"))
            if on:
                ax.text(j, i, label(v), ha="center", va="center", fontsize=11.5,
                        color="white" if v > 0.62 else P.INK, fontweight="bold" if judged else "normal")
            elif np.isfinite(v):                         # not expressed: the reliability still shown, muted
                ax.text(j, i, label(v), ha="center", va="center", fontsize=11.5, color=P.MUTED)
        ax.text(len(types) - 0.3, i, f"{per.loc[a, 'judged']} of {per.loc[a, 'expressed']}", ha="left",
                va="center", fontsize=12, color=P.INK if per.loc[a, "judged"] else P.MUTED)
    ax.set_xlim(-0.55, len(types) - 0.45)
    ax.set_ylim(len(order) - 0.5, -0.5)
    ax.set_xticks(range(len(types)), types, fontsize=12.5, color=P.INK)
    ax.xaxis.tick_top()
    ax.set_yticks(range(len(order)), [NAMES.get(a, a) for a in order], fontsize=12.5, color=P.INK)
    ax.tick_params(length=0, pad=6)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.text(len(types) - 0.3, -0.85, "judged in\nexpressing types", ha="left", va="bottom", fontsize=10.5,
            color=P.GREY, linespacing=1.2)
    counts = per.judged.value_counts()
    if not (counts.get(4) == 1 and counts.get(3) == 1 and counts.get(2, 0) + counts.get(1, 0) == 5
            and counts.get(0) == 5 and per.loc["IgM", "judged"] == 4 and per.loc["IgG-Fc", "judged"] == 3):
        raise SystemExit(f"the title's counts don't hold: {per.judged.to_dict()}; nothing drawn")
    fig.text(0.6 / W, (H - 0.35) / H, "Seven of the 12 antibodies left out of the model are measured reliably in a "
             "cell type that expresses them:\nIgM in four types, IgG-Fc in three and five more in one or two; the "
             "other five in none", fontsize=16.5, fontweight="bold", color=P.INK, ha="left", va="top",
             linespacing=1.25)
    yl = top - len(order) * 0.5 - 0.95                                   # the legend's row, under the grid
    fig.text(left / W, (yl + 0.3) / H, "reliability", fontsize=11.5, color=P.INK, ha="left", va="bottom")
    cax = fig.add_axes([left / W, yl / H, 3.0 / W, 0.18 / H])
    cb = fig.colorbar(ScalarMappable(norm=norm, cmap=cmap), cax=cax, orientation="horizontal",
                      ticks=[0, 0.25, 0.5, 0.75, 1])
    cb.ax.set_xticklabels(["0", "0.25", "0.5", "0.75", "1"])
    cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=10.5, colors=P.GREY, length=0, pad=3)
    cb.ax.axvline(0.5, color=P.INK, lw=1.2)
    fig.text((left - 0.1) / W, (yl + 0.09) / H, "counting noise", fontsize=11, color=P.GREY, ha="right",
             va="center")                                                 # the scale's ends, as per_protein's grids
    fig.text((left + 3.1) / W, (yl + 0.09) / H, "reproducible", fontsize=11, color=P.GREY, ha="left", va="center")
    x0 = left + 4.6
    for row, (face, edge, text) in enumerate([("white", P.INK, f"judged ({n_j} of the {n_e} expressing pairs)"),
                                              (P.NOT_JUDGED, "none", f"not expressed ({ex.size - n_e})")]):
        yy = yl + 0.12 - 0.33 * row
        fig.patches.append(Rectangle((x0 / W, yy / H), 0.17 / W, 0.17 / H, transform=fig.transFigure,
                                     facecolor=face, edgecolor=edge, linewidth=1.2))
        fig.text((x0 + 0.25) / W, (yy + 0.085) / H, text, fontsize=11, color=P.INK, ha="left", va="center")
    fig.savefig(path, dpi=200, facecolor="white", bbox_inches="tight", pad_inches=0.3)
    plt.close(fig)
    return per.loc[order]


def beside(kept, lo, path):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    rows = []
    for df, is_kept in ((kept, True), (lo, False)):
        name = df.protein if is_kept else df.antibody
        e = df[df.expressed_in_type].assign(name=name)
        for a, g in e.groupby("name"):
            k = g.reliability_floored_seed0.idxmax()
            rows.append({"name": a, "kept": is_kept, "best": g.loc[k, "reliability_floored_seed0"],
                         "type": g.loc[k, "cell_type"]})
    d = pd.DataFrame(rows).sort_values("best", ascending=True).reset_index(drop=True)
    low_kept = d[d.kept].best.min()
    above = d[~d.kept & (d.best >= low_kept)]
    if set(above.name) != {"IgM", "IgG-Fc"}:
        raise SystemExit(f"the title's claim doesn't hold: left out at or above {low_kept:.3f}: "
                         f"{above.name.tolist()}; nothing drawn")
    W, H = 11.5, 15.7                                    # the title, the legend, the plot; no subtitle
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([2.3 / W, 1.55 / H, 8.4 / W, 12.35 / H])
    y = np.arange(len(d))
    ax.hlines(y, 0, d.best, color=P.GRID, lw=1.2, zorder=1)
    ax.scatter(d.best[d.kept], y[d.kept], s=46, color=KEPT, edgecolor="white", lw=0.6, zorder=3)
    ax.scatter(d.best[~d.kept], y[~d.kept], s=64, color=LEFT, edgecolor="white", lw=0.6, zorder=4)
    ax.axvline(0.5, color=P.GREY, lw=1.2, ls=(0, (4, 3)), zorder=2)
    ax.text(0.5, len(d) - 0.1, "  reliable from 0.5", fontsize=11, color=P.GREY, ha="left", va="bottom")
    shown = [P.SHOWN.get(n, NAMES.get(n, n)) for n in d.name]
    ax.set_ylim(-0.8, len(d) - 0.2)
    ax.set_xlim(0, 1.0)
    ax.set_xticks(np.arange(0, 1.01, 0.2), ["0", "0.2", "0.4", "0.6", "0.8", "1"])
    ax.set_xlabel("reliability in the cell type where the antibody is measured most reliably", fontsize=12,
                  color=P.INK, labelpad=8)
    ax.grid(axis="x", color=P.GRID, lw=1)
    ax.set_axisbelow(True)
    ax.tick_params(axis="x", labelsize=10.5, colors=P.GREY, length=0, pad=5)
    ax.tick_params(axis="y", length=0, pad=5)
    ax.set_yticks(y, shown, fontsize=10)                     # after tick_params, which would reset the colors
    for tick, is_kept in zip(ax.get_yticklabels(), d.kept):
        tick.set_color(P.INK if is_kept else LEFT)
        if not is_kept:
            tick.set_fontweight("bold")
    for s in ax.spines.values():
        s.set_visible(False)
    fig.text(0.5 / W, (H - 0.3) / H, "Apart from IgM and IgG-Fc, every antibody left out of the model is measured "
             "less reliably\nthan every antibody kept in it", fontsize=16.5, fontweight="bold", color=P.INK,
             ha="left", va="top", linespacing=1.25)
    handles =[Line2D([], [], marker="o", ls="", ms=8, color=KEPT, mec="white",
                      label=f"kept in the model ({int(d.kept.sum())})"),
               Line2D([], [], marker="o", ls="", ms=9, color=LEFT, mec="white",
                      label=f"left out of the model ({int((~d.kept).sum())})")]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.5 / W, (H - 1.2) / H), ncol=2,
               frameon=False, fontsize=12, handletextpad=0.3, columnspacing=2.2)
    fig.savefig(path, dpi=200, facecolor="white", bbox_inches="tight", pad_inches=0.3)
    plt.close(fig)
    return d, low_kept, above


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default=os.path.join(ROOT, "results", "phase1_cvae"))
    ap.add_argument("--figures", default=os.path.join(ROOT, "figures", "protein_reliability_left_out"))
    args = ap.parse_args(argv)
    lo = pd.read_csv(os.path.join(args.results, "protein_reliability_left_out", "reliability.csv"),
                     float_precision="round_trip")
    kept = pd.read_csv(os.path.join(args.results, "protein_reliability", "reliability.csv"),
                       float_precision="round_trip")
    if len(lo) != 72 or lo.antibody.nunique() != 12 or len(kept) != 276 or kept.protein.nunique() != 46:
        raise SystemExit("the tables don't hold the 12 by 6 and 46 by 6 pairs; nothing drawn")
    import matplotlib
    matplotlib.use("Agg")
    matplotlib.rcParams.update({"font.family": ["Arial", "DejaVu Sans"], "svg.fonttype": "none"})  # as per_protein's
    os.makedirs(args.figures, exist_ok=True)
    per = grid(lo, os.path.join(args.figures, "fig_reliability_by_cell_type.png"))
    d, low_kept, above = beside(kept, lo, os.path.join(args.figures, "fig_left_out_beside_kept.png"))
    print(per.to_string())
    print(f"lowest kept antibody's highest reliability {low_kept:.3f}; left out at or above it: "
          + ", ".join(f"{r.name} {r.best:.3f} ({r.type})" for r in above.itertuples()))
    print(f"wrote {args.figures}")


if __name__ == "__main__":
    main()
