"""Summarize sim_calibration.py outputs into tables (markdown) and one figure.

Monte Carlo standard errors are clustered by replicate slide, because the proteins on one
slide share fields and their errors are strongly correlated.

    python phase2/summarize_sim.py --main sim_main --close sim_close --out sim_summary
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402


def clustered(df, col, by):
    """Mean of col by group, with an SE from per replicate means."""
    per = df.groupby(by + ["rep"])[col].mean().reset_index()
    g = per.groupby(by)[col]
    return pd.DataFrame({"mean": g.mean(), "mc_se": g.std(ddof=1) / np.sqrt(g.size()), "reps": g.size()})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--main", required=True)
    ap.add_argument("--close", required=True)
    ap.add_argument("--out", default="sim_summary")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    md = []

    # ---- E1: measured proteins, 95% intervals by resampling scheme ----
    e1 = pd.read_csv(Path(a.main) / "e1_measured_coverage.csv.gz")
    e1["err"] = e1["est"] - e1["true"]
    cov = clustered(e1, "covered", ["scheme", "param"])
    calib = e1.groupby(["scheme", "param"]).apply(
        lambda g: pd.Series({"mean_se": g["se"].mean(), "true_sd": g["err"].std(ddof=1)}), include_groups=False)
    t1 = cov.join(calib)
    t1["se_ratio"] = t1["mean_se"] / t1["true_sd"]
    order = ["cells"] + sorted([s for s in t1.index.get_level_values(0).unique() if s != "cells"],
                               key=lambda s: int(s.split("_")[1]))
    t1 = t1.reindex(pd.MultiIndex.from_product([order, ["d", "logr"]], names=["scheme", "param"]))
    t1.to_csv(out / "e1_table.csv")
    md.append("## E1 Measured proteins: 95% interval coverage by resampling scheme\n")
    md.append(t1.round(3).to_markdown())

    # ---- E2: leave one protein out ----
    rows = []
    for tag, folder in (("main", a.main), ("close", a.close)):
        e2 = pd.read_csv(Path(folder) / "e2_lopo.csv.gz")
        e2["setting"] = tag
        rows.append(e2)
    e2 = pd.concat(rows)
    by = ["setting", "scenario", "param", "errors", "prior"]
    t2 = clustered(e2, "covered", by).rename(columns={"mean": "true_cover"})
    t2["observable_cover"] = clustered(e2, "est_cover", by)["mean"]
    t2["width"] = e2.groupby(by)["width"].mean()
    t2.to_csv(out / "e2_table.csv")
    md.append("\n## E2 Leave one protein out: 90% interval coverage of the true value, and of the "
              "estimate (the only version checkable on real data)\n")
    md.append(t2.round(3).to_markdown())

    # how often the observable check (count of 10 covered) looks fine
    cnt = (e2[e2.prior == "halfnormal"].groupby(["setting", "scenario", "param", "errors", "rep"])["est_cover"]
           .sum().reset_index())
    pw = cnt.groupby(["setting", "scenario", "param", "errors"])["est_cover"].agg(
        mean_covered="mean", frac_ge9=lambda v: (v >= 9).mean(), frac_ge8=lambda v: (v >= 8).mean())
    pw.to_csv(out / "e2_check_power.csv")
    md.append("\n## E2 Check: proteins (of 10) whose estimate falls in its leave one out interval\n")
    md.append(pw.round(3).to_markdown())

    mis = e2[(e2.scenario == "misspecified") & (e2.prior == "halfnormal")]
    md.append("\n## E2 Misspecified: true coverage by held out protein kind (half normal prior)\n")
    md.append(clustered(mis, "covered", ["setting", "param", "errors", "intra"]).round(3).to_markdown())

    # ---- E3: unmeasured proteins predicted from all 10 ----
    rows = []
    for tag, folder in (("main", a.main), ("close", a.close)):
        e3 = pd.read_csv(Path(folder) / "e3_new_protein.csv.gz")
        e3["setting"] = tag
        rows.append(e3)
    e3 = pd.concat(rows)
    by3 = ["setting", "scenario", "param", "errors", "prior", "new_kind"]
    t3 = clustered(e3, "covered_general", by3).rename(columns={"mean": "cover_general", "mc_se": "se_general"})
    t3b = clustered(e3, "covered_slide", by3)
    t3["cover_slide"], t3["se_slide"] = t3b["mean"], t3b["mc_se"]
    g = e3.groupby(by3)
    t3["width"] = g["width"].mean()
    t3["tau_median"] = g["tau_tau_median"].median()
    t3.to_csv(out / "e3_table.csv")
    md.append("\n## E3 Unmeasured protein from all 10: 90% interval coverage of its general value "
              "(exact) and of what it would read on this slide\n")
    md.append(t3.round(3).to_markdown())
    (out / "summary.md").write_text("\n".join(md) + "\n")

    # ---- figure ----
    BLUE, ORANGE, VIOLET, AQUA = "#2a78d6", "#eb6834", "#6250d6", "#008300"
    INK, INK2, GRID = "#1a1a1a", "#52514e", "#e6e6e6"
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11})
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6), gridspec_kw={"width_ratios": [1.15, 1]})

    ax = axes[0]
    labels = ["cells" if s == "cells" else s.split("_")[1] + " µm" for s in order]
    xs = np.arange(len(order))
    for off, par, col, name in ((-0.12, "d", VIOLET, "Shift"), (0.12, "logr", AQUA, "Log scale ratio")):
        m = t1.xs(par, level="param").loc[order]
        ax.errorbar(xs + off, m["mean"], yerr=1.96 * m["mc_se"], fmt="o", ms=8, color=col, ecolor=col,
                    elinewidth=2, capsize=0, label=name, markeredgecolor="white", markeredgewidth=1.2)
    ax.axhline(0.95, color=INK2, lw=1.2, ls="--")
    ax.text(len(order) - 0.55, 0.955, "nominal 95%", color=INK2, fontsize=10, ha="right", va="bottom")
    ax.set_xticks(xs, labels)
    ax.set_xlabel("Resampling unit (block side)", color=INK)
    ax.set_ylabel("Coverage of 95% interval", color=INK)
    ax.set_ylim(0, 1.02)
    ax.set_title("Measured protein: resample spatial blocks, not cells", loc="left", fontsize=12, color=INK)
    ax.legend(frameon=False, loc="lower right")

    ax = axes[1]
    cats = [("main", "correct", "surface", "Model correct"),
            ("close", "correct", "surface", "Model correct,\nSE ≈ spread"),
            ("main", "misspecified", "surface", "Misspecified,\nnew surface"),
            ("main", "misspecified", "intracellular", "Misspecified,\nnew intracellular")]
    for errors, col, name, off in (("indep", ORANGE, "Errors treated as independent", -0.12),
                                   ("cov", BLUE, "Shared error modeled", 0.12)):
        vals = [t3.loc[(s_, sc, "d", errors, "halfnormal", k)] for s_, sc, k, _ in cats]
        ax.errorbar(np.arange(len(cats)) + off, [v["cover_general"] for v in vals],
                    yerr=[1.96 * v["se_general"] for v in vals], fmt="o", ms=8, color=col, ecolor=col,
                    elinewidth=2, capsize=0, label=name, markeredgecolor="white", markeredgewidth=1.2)
    ax.axhline(0.90, color=INK2, lw=1.2, ls="--")
    ax.text(len(cats) - 0.55, 0.905, "nominal 90%", color=INK2, fontsize=10, ha="right", va="bottom")
    ax.set_xticks(np.arange(len(cats)), [c[3] for c in cats], fontsize=10)
    ax.set_ylabel("Coverage of 90% interval (shift)", color=INK)
    ax.set_ylim(0, 1.02)
    ax.set_title("Unmeasured protein, predicted from 10 measured", loc="left", fontsize=12, color=INK)
    ax.legend(frameon=False, loc="lower left")

    for ax in axes:
        ax.yaxis.grid(True, color=GRID, lw=1)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.spines["left"].set_color("#bbbbbb")
        ax.spines["bottom"].set_color("#bbbbbb")
        ax.tick_params(colors=INK2)
    n_reps = int(t1["reps"].max())
    fig.text(0.01, 0.01, f"Simulated slides ({n_reps} per setting) on 60,000 real 100153F1S cell positions; 10 "
             "proteins; spatially correlated tissue and background fields.\nWhiskers: 95% Monte Carlo interval, "
             "clustered by slide. Right panel: 1000 µm blocks, half normal prior; misspecified = 2 of 10 proteins "
             "mostly intracellular.", fontsize=9, color=INK2)
    from matplotlib.lines import Line2D
    for ax in axes:
        hs, ls_ = ax.get_legend_handles_labels()
        cols_ = [h[0].get_color() if hasattr(h, "__getitem__") else h.get_color() for h in hs]
        ax.legend([Line2D([], [], marker="o", ls="", ms=8, color=c) for c in cols_], ls_, frameon=False,
                  loc="lower right" if ax is axes[0] else "lower left")
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(out / "fig_calibration_sim.png", dpi=200, facecolor="white")
    print((out / "summary.md").read_text())


if __name__ == "__main__":
    main()
