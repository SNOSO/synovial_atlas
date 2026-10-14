"""Distribution of each COMET marker over the measured cells, overall and by the slide's own
lineages. Measured data only: no imputed values are used.

    python phase2/comet_distributions.py --comet <slide>/comet/<name>_comet_registered.parquet \
        --labels <slide>/imputed_totalvi.parquet --out <slide>/comet/fig_comet_distributions.png

--labels is any table with cell_id and --label-column (default xenium_lineage, the slide's own
annotation, which the mapping tables carry). Values are each cell's whole cell mean intensity
after autofluorescence subtraction (comet_table.py), shown on a log scale.
--kind density (default): per marker, density curves of mean intensity per cell, one per group.
--kind violin: per marker, one violin per group.
--comet-unclipped (for the fitted autofluorescence table): <column>_raw minus <column>_af, the value
before comet_table.py floors it at 0, on an asinh scale whose cofactor is the marker's robust SD
(MAD x 1.4826) in its anchor cells on that slide (--labels must then carry the AMP transfer:
pred_cell_type, agree_cell_type, xenium_transcript_counts); the panel title states the cofactor.
"""
import argparse
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from synatlas.scoring import ANCHOR_COLUMNS, anchor_negatives, asinh_cofactor  # noqa: E402

INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
PALETTE = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#7b61c9", "#8c8b86"]
TICKS = [0, 10, 30, 100, 300, 1000, 3000]
TOP = np.log1p(4095)                                     # 12 bit maximum


def log_scale(x):
    """The default: log1p of the table's values (floored at 0 there), ticks in intensity."""
    return {"v": np.log1p(np.clip(x, 0, None)), "ticks": np.log1p(TICKS), "labels": [str(t) for t in TICKS],
            "lim": (0, TOP), "axis": "mean intensity per cell, μ (log scale)", "title": ""}


def asinh_scale(u, c):
    """Unclipped values on asinh(u / c), ticks in intensity, thinned where they would crowd near 0."""
    lo, hi = np.arcsinh(min(0.0, float(np.nanquantile(u, 0.001))) / c), np.arcsinh(4095 / c)
    chosen = []
    for t in [0] + [s * t for t in TICKS[1:] for s in (1, -1)]:
        p = np.arcsinh(t / c)
        if lo <= p <= hi and all(abs(p - np.arcsinh(q / c)) >= 0.06 * (hi - lo) for q in chosen):
            chosen.append(t)
    chosen.sort()
    return {"v": np.arcsinh(u / c), "ticks": np.arcsinh(np.array(chosen, float) / c),
            "labels": [str(t) if t >= 0 else f"\u2212{-t}" for t in chosen], "lim": (lo, hi),
            "axis": "mean intensity per cell, μ (asinh scale)", "title": f"  (asinh cofactor {c:.0f})"}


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
    ap.add_argument("--comet-unclipped", action="store_true",
                    help="<column>_raw minus <column>_af (not floored at 0) on an asinh scale, cofactor the marker's "
                         "anchor cell robust SD")
    args = ap.parse_args()

    markers = {k: v["column"] for k, v in json.load(open(args.markers)).items() if not k.startswith("_")}
    cols = list(markers.values())
    extra = [f"{c}{x}" for c in cols for x in ("_raw", "_af")] if args.comet_unclipped else []
    comet = pd.read_parquet(args.comet, columns=["cell_id"] + cols + extra)
    lab = pd.read_parquet(args.labels, columns=["cell_id", args.label_column]
                          + (ANCHOR_COLUMNS if args.comet_unclipped else []))
    d = comet.merge(lab, on="cell_id", how="inner")
    scales = {}
    for prot, col in markers.items():                  # anchors before --drop: they follow the AMP transfer
        if args.comet_unclipped:
            u = (d[f"{col}_raw"] - d[f"{col}_af"]).to_numpy(float)
            scales[prot] = asinh_scale(u, asinh_cofactor(u, anchor_negatives(d, col[len("comet_"):])[0]))
        else:
            scales[prot] = log_scale(d[col].to_numpy(float))
    keep = ~d[args.label_column].isin([s for s in args.drop.split(",") if s]).to_numpy()
    d = d[keep]
    for sc in scales.values():
        sc["v"] = sc["v"][keep]
    groups = d[args.label_column].value_counts().index.tolist()
    names = ["all cells"] + groups
    rng = np.random.default_rng(0)

    fig, axes = plt.subplots(5, 2, figsize=(12, 15))
    if args.kind == "density":
        density_panels(axes, d, scales, groups, args.label_column, rng)
    else:
        violin_panels(axes, d, scales, groups, names, args.label_column, rng)
    fig.suptitle(args.title or f"COMET protein by the slide's own lineages ({len(d):,} cells)",
                 x=0.02, ha="left", fontsize=12, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.975))
    fig.savefig(args.out, dpi=args.dpi)
    print(f"wrote {args.out}")


def style(ax):
    ax.grid(color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)


def density_panels(axes, d, scales, groups, label_column, rng):
    from scipy.stats import gaussian_kde
    for ax, (prot, sc) in zip(axes.ravel(), scales.items()):
        v, grid = sc["v"], np.linspace(*sc["lim"], 500)
        sample = v if len(v) <= 40000 else rng.choice(v, 40000, replace=False)
        ax.fill_between(grid, gaussian_kde(sample)(grid), color=GRID, label="all cells", lw=0)
        for k, g in enumerate(groups):
            s = v[(d[label_column] == g).to_numpy()]
            s = s if len(s) <= 20000 else rng.choice(s, 20000, replace=False)
            ax.plot(grid, gaussian_kde(s)(grid), color=PALETTE[k % len(PALETTE)], lw=1.5, label=g)
        ax.set_title(prot + sc["title"], fontsize=11, color=INK, loc="left")
        ax.set_xticks(sc["ticks"], sc["labels"], fontsize=7.5, color=INK2)
        ax.set_xlim(*sc["lim"])
        ax.set_ylim(bottom=0)
        ax.tick_params(axis="y", labelsize=7.5, colors=INK2)
        ax.set_xlabel(sc["axis"], fontsize=8, color=INK2)
        ax.set_ylabel("density", fontsize=8, color=INK2)
        style(ax)
    axes.ravel()[0].legend(fontsize=7.5, frameon=False, loc="upper left")


def violin_panels(axes, d, scales, groups, names, label_column, rng):
    for ax, (prot, sc) in zip(axes.ravel(), scales.items()):
        v = sc["v"]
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
        ax.set_title(prot + sc["title"], fontsize=11, color=INK, loc="left")
        ax.set_yticks(sc["ticks"], sc["labels"], fontsize=7.5, color=INK2)
        ax.set_ylim(*sc["lim"])
        ax.set_xticks(range(len(names)), [n.replace(" / ", "/\n").replace(" lymphoid", "") for n in names],
                      fontsize=7.5, color=INK2)
        ax.set_ylabel(sc["axis"], fontsize=8, color=INK2)
        ax.set_xlabel("cell group (the slide's own lineages)", fontsize=8, color=INK2)
        style(ax)
        ax.grid(axis="x", visible=False)


if __name__ == "__main__":
    main()
