"""Distribution of each COMET marker over the measured cells, overall and by the slide's own
lineages. Measured data only: no imputed values are used.

    python phase2/comet_distributions.py --comet <slide>/comet/<name>_comet_registered.parquet \
        --labels <slide>/imputed_totalvi.parquet --out <slide>/comet/fig_comet_distributions.png

--labels is any table with cell_id and --label-column (default xenium_lineage, the slide's own
annotation, which the mapping tables carry). Values are each cell's whole cell mean intensity
after autofluorescence subtraction (comet_table.py), shown on a log scale.
--kind density (default): per marker, density curves of mean intensity per cell, one per group.
--kind violin: per marker, one violin per group.
"""
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
PALETTE = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#7b61c9", "#8c8b86"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--comet", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--label-column", default="xenium_lineage")
    ap.add_argument("--markers", default=os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                      "comet_markers.json"))
    ap.add_argument("--drop", default="Unassigned", help="comma separated labels to leave out")
    ap.add_argument("--kind", choices=["density", "violin"], default="density")
    ap.add_argument("--title", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--dpi", type=int, default=600, help="figure resolution")
    args = ap.parse_args()

    markers = {k: v["column"] for k, v in json.load(open(args.markers)).items() if not k.startswith("_")}
    comet = pd.read_parquet(args.comet, columns=["cell_id"] + list(markers.values()))
    lab = pd.read_parquet(args.labels, columns=["cell_id", args.label_column])
    d = comet.merge(lab, on="cell_id", how="inner")
    d = d[~d[args.label_column].isin([s for s in args.drop.split(",") if s])]
    groups = d[args.label_column].value_counts().index.tolist()
    names = ["all cells"] + groups
    rng = np.random.default_rng(0)
    ticks = [0, 10, 30, 100, 300, 1000, 3000]

    fig, axes = plt.subplots(5, 2, figsize=(12, 15))
    if args.kind == "density":
        density_panels(axes, d, markers, groups, args.label_column, ticks, rng)
    else:
        violin_panels(axes, d, markers, groups, names, args.label_column, ticks, rng)
    counts = ", ".join(f"{g} {int((d[args.label_column] == g).sum()):,}" for g in groups)
    what = ("Density of each cell's mean intensity after autofluorescence subtraction (log scale)."
            if args.kind == "density" else
            "Whole cell mean intensity after autofluorescence subtraction (log scale). "
            "Violins: distribution; bar: middle half; dot: median.")
    fig.suptitle(args.title or f"COMET protein by the slide's own lineages ({len(d):,} cells)",
                 x=0.02, ha="left", fontsize=12, color=INK)
    fig.text(0.02, 0.005, what + "\nCells: " + counts, fontsize=8, color=INK2, va="bottom")
    fig.tight_layout(rect=(0, 0.035, 1, 0.975))
    fig.savefig(args.out, dpi=args.dpi)
    print(f"wrote {args.out}")


def style(ax):
    ax.grid(color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)


def density_panels(axes, d, markers, groups, label_column, ticks, rng):
    from scipy.stats import gaussian_kde
    grid = np.linspace(0, np.log1p(4095), 500)
    for ax, (prot, col) in zip(axes.ravel(), markers.items()):
        v = np.log1p(np.clip(d[col].to_numpy(float), 0, None))
        sample = v if len(v) <= 40000 else rng.choice(v, 40000, replace=False)
        ax.fill_between(grid, gaussian_kde(sample)(grid), color=GRID, label="all cells", lw=0)
        for k, g in enumerate(groups):
            s = v[(d[label_column] == g).to_numpy()]
            s = s if len(s) <= 20000 else rng.choice(s, 20000, replace=False)
            ax.plot(grid, gaussian_kde(s)(grid), color=PALETTE[k % len(PALETTE)], lw=1.5, label=g)
        ax.set_title(prot, fontsize=11, color=INK, loc="left")
        ax.set_xticks(np.log1p(ticks), [str(t) for t in ticks], fontsize=7.5, color=INK2)
        ax.set_xlim(0, np.log1p(4095))
        ax.set_ylim(bottom=0)
        ax.tick_params(axis="y", labelsize=7.5, colors=INK2)
        ax.set_xlabel("mean intensity per cell, μ", fontsize=8, color=INK2)
        ax.set_ylabel("density", fontsize=8, color=INK2)
        style(ax)
    axes.ravel()[0].legend(fontsize=7.5, frameon=False, loc="upper left")


def violin_panels(axes, d, markers, groups, names, label_column, ticks, rng):
    for ax, (prot, col) in zip(axes.ravel(), markers.items()):
        v = np.log1p(np.clip(d[col].to_numpy(float), 0, None))
        series = [v] + [v[(d[label_column] == g).to_numpy()] for g in groups]
        shapes = [s if len(s) <= 20000 else rng.choice(s, 20000, replace=False) for s in series]
        parts = ax.violinplot(shapes, positions=range(len(names)), widths=0.85, showextrema=False)
        for k, body in enumerate(parts["bodies"]):
            body.set_facecolor(INK2 if k == 0 else PALETTE[(k - 1) % len(PALETTE)])
            body.set_edgecolor("none")
            body.set_alpha(0.75)
        for k, s in enumerate(series):
            q1, med, q3 = np.percentile(s, [25, 50, 75])
            ax.vlines(k, q1, q3, color=INK, lw=2.2)
            ax.scatter([k], [med], color="white", edgecolor=INK, s=18, zorder=3)
        ax.set_title(prot, fontsize=11, color=INK, loc="left")
        ax.set_yticks(np.log1p(ticks), [str(t) for t in ticks], fontsize=7.5, color=INK2)
        ax.set_ylim(0, np.log1p(4095))
        ax.set_xticks(range(len(names)), [n.replace(" / ", "/\n").replace(" lymphoid", "") for n in names],
                      fontsize=7.5, color=INK2)
        style(ax)
        ax.grid(axis="x", visible=False)


if __name__ == "__main__":
    main()
