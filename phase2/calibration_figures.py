"""Imputed protein against COMET, before and after the calibration, one figure per run.

    python phase2/calibration_figures.py --calibration <slide>/calibration_asinh_totalvi \
        --title "totalVI, COMET asinh background"

    (a compact version, e.g. for slides: --proteins CD3,CD4,CD8a,CD14,CD68,HLA-DR
    --groups positive,negative --text-scale 1.6 --intervals --out <png>)

For each shared protein, three panels: all fitted cells, cells in positive lineages (transferred
type outside the protein's negative set) and cells in its negative lineages. Each panel shows the
distribution of COMET (y, the anchored values the calibration fits), the imputed values before
correction (x, anchored, on the imputation's own scale) and after correction (the corrected
median, on COMET's scale). Cells are the ones the calibration fitted (fit_values).
With a background floored at 0 many COMET values sit exactly at 0 (anchored); that spike is cut
off so the rest stays readable, and each panel states its share of cells at 0.
--proteins and --groups pick and order the rows and columns, --text-scale enlarges every label,
and --intervals prints beneath the panels the pooled 90% interval for a protein COMET did not
measure (pooled.json): its shift d and its ratio.
Writes fig_calibration_<run>.png into the calibration folder unless --out is given, and
sd_by_group.csv there: for every shared protein and group (all cells, positive lineages, negative
lineages) the SD of COMET and of the imputed values before and after correction, and after over
COMET. The calibration matches the SDs over all cells; within the groups they can differ.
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
METHOD_COLOR = {"totalvi": "#2a78d6", "knn_mean": "#eda100"}
GROUPS = {"all": "all cells", "positive": "positive lineages", "negative": "negative lineages"}


def read_table(folder, stem):
    for ext in (".parquet", ".csv.gz"):
        path = os.path.join(folder, stem + ext)
        if os.path.exists(path):
            return pd.read_parquet(path) if ext == ".parquet" else pd.read_csv(path)
    raise SystemExit(f"no {stem} table in {folder}; rerun phase2/calibrate_slide.py")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--calibration", required=True, help="calibrate_slide.py output folder")
    ap.add_argument("--title", default="")
    ap.add_argument("--out", default=None)
    ap.add_argument("--dpi", type=int, default=600, help="figure resolution")
    ap.add_argument("--proteins", default="", help="comma separated shared proteins to draw, in order (default all)")
    ap.add_argument("--groups", default="all,positive,negative",
                    help="comma separated columns to draw, from all, positive and negative")
    ap.add_argument("--text-scale", type=float, default=1.0, help="multiply every font size by this")
    ap.add_argument("--intervals", action="store_true",
                    help="print the pooled 90%% interval for an unmeasured protein's shift and ratio beneath")
    args = ap.parse_args()
    rep = json.load(open(os.path.join(args.calibration, "calibration_report.json")))
    fit = read_table(args.calibration, "fit_values")
    cor = read_table(args.calibration, "corrected")
    shared = rep["shared"]
    cor = cor.set_index("cell_id")[[f"{p}_median" for p in shared]].reindex(fit["cell_id"])
    method = next((m for m in METHOD_COLOR if m in os.path.basename(rep["imputed"])), "totalvi")
    after_color = METHOD_COLOR[method]
    sr = pd.read_csv(os.path.join(args.calibration, "shift_ratio.csv")).set_index("protein")

    def negative_mask(p):
        """Fit cells in the protein's negative set, by the labels its anchor used."""
        col = rep["anchors"][p].get("negative_column", "pred_cell_type")
        return np.isin(fit[col].astype(str).to_numpy(), rep["anchors"][p]["negative"])

    def values(p):
        return fit[f"y_{p}"].to_numpy(), fit[f"x_{p}"].to_numpy(), cor[f"{p}_median"].to_numpy()

    rows = []                                   # the SDs the calibration matches over all cells, by group
    for p in shared:
        is_neg = negative_mask(p)
        y, x, after = values(p)
        for g, m in (("all cells", np.ones(len(y), bool)), ("positive lineages", ~is_neg), ("negative lineages", is_neg)):
            sd_y, sd_x, sd_a = (float(np.nanstd(v[m])) if m.any() else np.nan for v in (y, x, after))
            rows.append({"protein": p, "group": g, "n_cells": int(m.sum()), "sd_comet": sd_y, "sd_imputed_before": sd_x,
                         "sd_imputed_after": sd_a, "after_over_comet": sd_a / sd_y if sd_y else np.nan})
    pd.DataFrame(rows).to_csv(os.path.join(args.calibration, "sd_by_group.csv"), index=False)

    proteins = [p.strip() for p in args.proteins.split(",") if p.strip()] or shared
    groups = [g.strip() for g in args.groups.split(",") if g.strip()]
    bad = [p for p in proteins if p not in shared] + [g for g in groups if g not in GROUPS]
    if bad:
        raise SystemExit(f"unknown proteins or groups {bad}; proteins: {shared}; groups: {list(GROUPS)}")
    s = args.text_scale
    big = s > 1                                 # larger text: more room above the curves, legend under the title
    grow = 1 + 0.35 * (s - 1)                   # larger text needs larger panels
    foot = 0.9 * s if args.intervals else 0.0   # inches beneath the panels for the intervals
    head = 1.75 if big else 1.15                # y headroom over the tallest curve, for the panel notes
    height = (1.95 * len(proteins) + 0.8) * grow + foot
    xlabel = ("protein level, COMET asinh, imputed log (0 = negatives' median)" if rep.get("comet_background") == "asinh"
              else "protein level, log scale (0 = negative cells' median)")
    if s > 1:                                   # on two lines, so it stays inside its panel
        xlabel = xlabel.replace(" (0 =", "\n(0 =")

    fig, axes = plt.subplots(len(proteins), len(groups), figsize=(11.5 * len(groups) / 3 * grow, height), squeeze=False)
    for i, p in enumerate(proteins):
        neg = rep["anchors"][p]["negative"]
        is_neg = negative_mask(p)
        y, x, after = values(p)
        lo, hi = np.nanquantile(np.r_[y, x, after], [0.002, 0.998])
        bins = np.linspace(lo, hi, 81)
        masks = {"all": np.ones(len(y), bool), "positive": ~is_neg, "negative": is_neg}
        for j, g in enumerate(groups):
            name, m = GROUPS[g], masks[g]
            ax = axes[i, j]
            top = 0.0
            zero_bin = np.searchsorted(bins, 0.0, side="right") - 1
            at_zero = np.mean(np.isclose(y[m], 0.0, atol=1e-2)) if m.any() else 0.0
            for v, lab, kw in ((y, "COMET", dict(color=INK, lw=1.6)),
                               (x, "imputed, before", dict(color=INK2, lw=1.1, ls="--")),
                               (after, "imputed, after", dict(color=after_color, lw=1.6))):
                vv = v[m]
                vv = vv[np.isfinite(vv)]
                if len(vv):
                    h, _, _ = ax.hist(vv, bins=bins, density=True, histtype="step", label=lab, **kw)
                    if lab == "COMET" and at_zero > 0.05 and 0 <= zero_bin < len(h):
                        h = np.delete(h, zero_bin)
                    top = max(top, float(np.max(h)))
            if top > 0:
                ax.set_ylim(0, top * head)
            if at_zero > 0.05:
                ax.text(0.01, 0.92, f"COMET at 0: {at_zero:.0%}", transform=ax.transAxes, ha="left",
                        va="top", fontsize=6.5 * s, color=INK)
            ax.set_yticks([])
            ax.set_ylabel("density", fontsize=7 * s, color=INK2)
            ax.set_xlabel(xlabel, fontsize=7 * s, color=INK2)
            ax.tick_params(labelsize=7 * s, colors=INK2)
            for side in ("top", "right", "left"):
                ax.spines[side].set_visible(False)
            ax.spines["bottom"].set_color(GRID)
            if i == 0:
                ax.set_title(name, fontsize=9 * s, color=INK)
            if j == 0:                                         # row label, left of the density label
                ax.annotate(f"{p}\nratio {sr.loc[p, 'ratio']:.2f}, d {sr.loc[p, 'd']:+.2f}", xy=(0, 0.5),
                            xycoords="axes fraction", xytext=(-18 * s, 0), textcoords="offset points",
                            fontsize=8 * s, ha="right", va="center", color=INK)
            ax.text(0.99, 0.97 if big else 0.92, f"{int(m.sum()):,} cells", transform=ax.transAxes, ha="right",
                    va="top", fontsize=6.5 * s, color=INK2)
            if g == "negative":
                ax.text(0.99, 0.84 if big else 0.72, ("negative: " if i == 0 else "") + ", ".join(neg),
                        transform=ax.transAxes, ha="right", va="top", fontsize=6 * s, color=INK2)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    title = args.title or os.path.basename(args.calibration)
    if big:                                     # title, then the legend on its own line beneath it
        fig.suptitle(title, y=1 - 0.12 / height, x=0.02, ha="left", va="top", fontsize=11 * s, color=INK)
        fig.legend(handles, labels, loc="upper left", ncol=3, frameon=False, fontsize=9 * s,
                   bbox_to_anchor=(0.01, 1 - 0.42 * s / height))
        top_rect = 1 - 0.85 * s / height
    else:
        fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, fontsize=9 * s,
                   bbox_to_anchor=(0.5, 1.0))
        fig.suptitle(title, y=0.985, x=0.02, ha="left", fontsize=11 * s, color=INK)
        top_rect = 0.97
    bottom = 0.0
    if args.intervals:
        pj = json.load(open(os.path.join(args.calibration, "pooled.json")))
        (dl, dh), (rl, rh) = pj["d"]["new_protein_90"], np.exp(pj["logr"]["new_protein_90"])
        fig.text(0.02, 0.15 * foot / height,
                 f"A protein COMET did not measure, 90% interval from the {len(rep['pooled_over'])} pooled proteins:\n"
                 f"shift d {dl:+.2f} to {dh:+.2f} (in imputed SDs)\n"
                 f"ratio {rl:.2f} to {rh:.2f} (COMET SD over imputed SD)",
                 ha="left", va="bottom", fontsize=9.5 * s, color=INK, linespacing=1.5)
        bottom = foot / height
    fig.tight_layout(rect=(0, bottom, 1, top_rect))
    out = args.out or os.path.join(args.calibration, f"fig_calibration_{os.path.basename(args.calibration)}.png")
    fig.savefig(out, dpi=args.dpi)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
