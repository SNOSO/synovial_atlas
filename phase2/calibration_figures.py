"""Imputed protein against COMET, before and after the calibration, one figure per run.

    python phase2/calibration_figures.py --calibration <slide>/calibration_bg_totalvi \
        --title "totalVI, COMET background subtracted"

For each shared protein, three panels: all fitted cells, cells in positive lineages (transferred
type outside the protein's negative set) and cells in its negative lineages. Each panel shows the
distribution of COMET (y, the anchored log1p values the calibration fits), the imputed values
before correction (x, anchored, on the imputation's own scale) and after correction (the
corrected median, on COMET's scale). Cells are the ones the calibration fitted (fit_values).
With background subtraction many COMET values sit exactly at 0 (anchored); that spike is cut off
so the rest stays readable, and each panel states its share of cells at 0.
Writes fig_calibration_<run>.png into the calibration folder unless --out is given.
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
    args = ap.parse_args()
    rep = json.load(open(os.path.join(args.calibration, "calibration_report.json")))
    fit = read_table(args.calibration, "fit_values")
    cor = read_table(args.calibration, "corrected")
    shared = rep["shared"]
    cor = cor.set_index("cell_id")[[f"{p}_median" for p in shared]].reindex(fit["cell_id"])
    method = next((m for m in METHOD_COLOR if m in os.path.basename(rep["imputed"])), "totalvi")
    after_color = METHOD_COLOR[method]
    ctype = fit["pred_cell_type"].astype(str).to_numpy()
    sr = pd.read_csv(os.path.join(args.calibration, "shift_ratio.csv")).set_index("protein")

    fig, axes = plt.subplots(len(shared), 3, figsize=(11.5, 1.95 * len(shared) + 0.8), squeeze=False)
    for i, p in enumerate(shared):
        neg = rep["anchors"][p]["negative"]
        is_neg = np.isin(ctype, neg)
        y, x, after = fit[f"y_{p}"].to_numpy(), fit[f"x_{p}"].to_numpy(), cor[f"{p}_median"].to_numpy()
        lo, hi = np.nanquantile(np.r_[y, x, after], [0.002, 0.998])
        bins = np.linspace(lo, hi, 81)
        for j, (name, m) in enumerate((("all cells", np.ones(len(y), bool)),
                                       ("positive lineages", ~is_neg), ("negative lineages", is_neg))):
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
                ax.set_ylim(0, top * 1.15)
            if at_zero > 0.05:
                ax.text(0.01, 0.92, f"COMET at 0: {at_zero:.0%}", transform=ax.transAxes, ha="left",
                        va="top", fontsize=6.5, color=INK)
            ax.set_yticks([])
            ax.set_ylabel("density", fontsize=7, color=INK2)
            ax.set_xlabel("protein level, COMET asinh, imputed log (0 = negatives' median)"
                          if rep.get("comet_background") == "asinh" else
                          "protein level, log scale (0 = negative cells' median)", fontsize=7, color=INK2)
            ax.tick_params(labelsize=7, colors=INK2)
            for side in ("top", "right", "left"):
                ax.spines[side].set_visible(False)
            ax.spines["bottom"].set_color(GRID)
            if i == 0:
                ax.set_title(name, fontsize=9, color=INK)
            if j == 0:                                         # row label, left of the density label
                ax.annotate(f"{p}\nratio {sr.loc[p, 'ratio']:.2f}, d {sr.loc[p, 'd']:+.2f}", xy=(0, 0.5),
                            xycoords="axes fraction", xytext=(-18, 0), textcoords="offset points", fontsize=8,
                            ha="right", va="center", color=INK)
            ax.text(0.99, 0.92, f"{int(m.sum()):,} cells", transform=ax.transAxes, ha="right", va="top",
                    fontsize=6.5, color=INK2)
            if j == 2 and i == 0:
                ax.text(0.99, 0.72, "negative: " + ", ".join(neg), transform=ax.transAxes, ha="right",
                        va="top", fontsize=6, color=INK2)
            elif j == 2:
                ax.text(0.99, 0.72, ", ".join(neg), transform=ax.transAxes, ha="right", va="top",
                        fontsize=6, color=INK2)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, fontsize=9,
               bbox_to_anchor=(0.5, 1.0))
    fig.suptitle(args.title or os.path.basename(args.calibration), y=0.985, x=0.02, ha="left", fontsize=11,
                 color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    out = args.out or os.path.join(args.calibration, f"fig_calibration_{os.path.basename(args.calibration)}.png")
    fig.savefig(out, dpi=args.dpi)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
