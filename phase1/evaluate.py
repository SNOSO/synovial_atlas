"""Phase 1, step 3: score all folds of a scheme against the baselines.

    python phase1/evaluate.py --work work/ --scheme donor_k5

Reads work/<scheme>/fold*/predictions.h5ad (every held out cell is predicted once)
and writes work/<scheme>/eval/:
    spearman_by_type.csv          per cell type, method, protein (cells pooled over folds)
    spearman_by_type_ctap.csv     the same within each CTAP stratum
    spearman_by_type_donor.csv    per held out donor, then the median across donors
    spearman_within_state.csv     median over states inside each cell type
    bootstrap_ci.csv              donor bootstrap CIs, including totalVI minus each baseline
    calibration_*.csv             error by confidence decile, error retention curves
    summary.md                    headline numbers and the phase 1 gate
    fig_*.png

The headline is within cell type Spearman. Summaries use, for each cell type, only
the proteins expressed in it (mean CLR in the type at or above the protein's overall
mean), because ranking cells on a protein they do not express measures noise.
"""
import argparse
import glob
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from synatlas import metrics as M  # noqa: E402
from synatlas.proteins import MOSTLY_INTRACELLULAR, short_name  # noqa: E402

METHODS = ["totalvi", "state_mean", "state_mean_pred", "knn_mean", "rna", "type_mean"]
# state_mean uses the published annotation (an upper bound if the states were clustered
# with protein); state_mean_pred uses labels transferred through the RNA only latent
BASELINES = ["state_mean", "state_mean_pred", "rna"]
IMMUNE = {"T cell", "B cell", "NK", "Myeloid"}
GATE_TYPES = ["T cell", "B cell"]
# reference palette slots 1 to 4 (dataviz skill), fixed per method
COLORS = {"totalvi": "#2a78d6", "state_mean": "#eb6834", "rna": "#1baf7a", "knn_mean": "#eda100",
          "state_mean_pred": "#e87ba4"}
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"


def load(work, scheme):
    import anndata as ad
    files = sorted(glob.glob(os.path.join(work, scheme, "fold*", "predictions.h5ad")))
    if not files:
        raise SystemExit(f"no predictions under {work}/{scheme}")
    parts = [ad.read_h5ad(f) for f in files]
    a = ad.concat(parts, merge="first", uns_merge="first")
    assert a.obs_names.is_unique, "a cell was predicted in more than one fold"
    print(f"{len(files)} folds, {a.n_obs:,} held out cells, {a.obs.donor.nunique()} donors")
    return a


def expressed_mask(truth, cell_type, proteins):
    overall = truth.mean(0)
    df = pd.DataFrame(truth, columns=proteins).groupby(np.asarray(cell_type)).mean()
    return (df >= overall).stack().rename("expressed_in_type")


def setup_axes(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.grid(color=GRID, lw=0.6)
    ax.set_axisbelow(True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True)
    ap.add_argument("--scheme", default="donor_k5")
    ap.add_argument("--n-boot", type=int, default=200)
    ap.add_argument("--min-cells", type=int, default=50)
    args = ap.parse_args()
    out = os.path.join(args.work, args.scheme, "eval")
    os.makedirs(out, exist_ok=True)

    a = load(args.work, args.scheme)
    prots = list(a.var_names)
    truth = np.asarray(a.X, dtype=np.float64)
    preds = {m: a.obsm[m].to_numpy(dtype=np.float64) for m in METHODS}
    obs = a.obs.copy()
    obs["cell_type"] = obs["cell_type"].astype(str)
    obs["stratum"] = obs["stratum"].astype(str)
    obs["lineage"] = np.where(obs["cell_type"].isin(IMMUNE), "immune", "stromal")
    expr = expressed_mask(truth, obs["cell_type"], prots)
    expr.index.names = ["cell_type", "protein"]

    def add_expr(df):
        return df.merge(expr.reset_index(), on=["cell_type", "protein"], how="left")

    # 1. within cell type, cells pooled across held out donors
    by_type = add_expr(M.grouped_spearman(truth, preds, obs[["cell_type"]], prots, args.min_cells))
    by_type["lineage"] = np.where(by_type["cell_type"].isin(IMMUNE), "immune", "stromal")
    by_type["mostly_intracellular"] = by_type["protein"].isin({short_name(p) for p in MOSTLY_INTRACELLULAR})
    by_type.to_csv(os.path.join(out, "spearman_by_type.csv"), index=False)

    # 2. stratified by CTAP
    by_ctap = add_expr(M.grouped_spearman(truth, preds, obs[["cell_type", "stratum"]], prots,
                                          args.min_cells))
    by_ctap.to_csv(os.path.join(out, "spearman_by_type_ctap.csv"), index=False)

    # 3. per donor, then median across donors
    by_donor = M.grouped_spearman(truth, preds, obs[["cell_type", "donor"]].astype(str), prots,
                                  args.min_cells)
    by_donor.to_csv(os.path.join(out, "spearman_by_type_donor_long.csv"), index=False)
    donor_med = add_expr(by_donor.groupby(["cell_type", "method", "protein"]).spearman
                         .median().reset_index())
    donor_med.to_csv(os.path.join(out, "spearman_by_type_donor.csv"), index=False)

    # 4. within state: the state mean is constant here by construction, so this asks
    # whether the method resolves variation that annotation cannot
    ws = M.grouped_spearman(truth, {m: preds[m] for m in ["totalvi", "knn_mean", "rna"]},
                            obs[["cell_type", "cluster_number"]].astype(str), prots, args.min_cells)
    ws = add_expr(ws.groupby(["cell_type", "method", "protein"]).spearman.median().reset_index())
    ws.to_csv(os.path.join(out, "spearman_within_state.csv"), index=False)

    # 5. donor bootstrap CIs
    boot = M.donor_bootstrap(truth, preds, obs["cell_type"].to_numpy(), obs["donor"].astype(str).to_numpy(),
                             prots, ["totalvi", "state_mean", "state_mean_pred", "rna", "knn_mean"], n_boot=args.n_boot,
                             min_cells=args.min_cells)
    boot.to_csv(os.path.join(out, "bootstrap_ci.csv"), index=False)

    # 6. calibration of per cell error
    err = M.per_cell_error(truth, preds["totalvi"], obs["cell_type"].to_numpy())
    sd = a.obsm["totalvi_sd"].to_numpy()
    sd_scaled = np.nanmean(sd / (np.nanstd(preds["totalvi"], axis=0) + 1e-6), axis=1)
    confidences = {"label_agreement": obs["agree_state"].to_numpy(),
                   "neighbor_distance": -obs["knn_dist_pct"].to_numpy(),
                   "posterior_sd": -sd_scaled}
    cal_rows, ret_rows, share_rows = [], [], []
    for cname, c in confidences.items():
        for lin in ["all", "immune", "stromal"]:
            sel = np.ones(len(err), bool) if lin == "all" else (obs["lineage"] == lin).to_numpy()
            ok = sel & np.isfinite(err) & np.isfinite(c)
            t = M.calibration_table(err[ok], c[ok]).assign(confidence_measure=cname, lineage=lin)
            cal_rows.append(t)
            r = M.error_retention(err[ok], c[ok]).assign(confidence_measure=cname, lineage=lin)
            ret_rows.append(r)
            sh = M.share_of_error(err[ok], c[ok])
            sh.update(confidence_measure=cname, lineage=lin,
                      spearman_conf_vs_error=pd.Series(c[ok]).corr(pd.Series(err[ok]), method="spearman"))
            share_rows.append(sh)
    cal = pd.concat(cal_rows)
    ret = pd.concat(ret_rows)
    share = pd.DataFrame(share_rows)
    cal.to_csv(os.path.join(out, "calibration_deciles.csv"), index=False)
    ret.to_csv(os.path.join(out, "calibration_retention.csv"), index=False)
    share.to_csv(os.path.join(out, "calibration_share.csv"), index=False)
    mis = (obs["pred_cell_type"].astype(str) != obs["cell_type"]).to_numpy()

    # 7. the gate: totalVI beats the cell state mean within T and B cells
    wide = by_type.pivot_table(index=["cell_type", "protein", "expressed_in_type"], columns="method",
                               values="spearman").reset_index()
    wide.to_csv(os.path.join(out, "spearman_by_type_wide.csv"), index=False)
    diffs = boot[boot.kind.eq("difference")].copy()
    gate_rows = []
    for ct in sorted(wide.cell_type.unique()):
        w = wide[(wide.cell_type == ct) & wide.expressed_in_type]
        row = {"cell_type": ct, "n_proteins": len(w)}
        for m in ["totalvi", "state_mean", "state_mean_pred", "knn_mean", "rna"]:
            row[f"median_{m}"] = w[m].median()
        for b in BASELINES:
            d = (w["totalvi"] - w[b])
            row[f"median_gain_vs_{b}"] = d.median()
            row[f"n_win_vs_{b}"] = int((d > 0).sum())
            dd = diffs[(diffs.cell_type == ct) & (diffs.method == f"totalvi-minus-{b}")
                       & diffs.protein.isin(w.protein)]
            row[f"n_sig_win_vs_{b}"] = int((dd.ci_lo > 0).sum())
            row[f"n_sig_loss_vs_{b}"] = int((dd.ci_hi < 0).sum())
        gate_rows.append(row)
    gate = pd.DataFrame(gate_rows)
    gate.to_csv(os.path.join(out, "summary_by_type.csv"), index=False)
    g = gate.set_index("cell_type")
    passed = {b: all(ct in g.index and g.loc[ct, f"median_gain_vs_{b}"] > 0 for ct in GATE_TYPES)
              for b in ["state_mean", "state_mean_pred"]}

    figures(out, wide, by_ctap, cal, ret)
    write_summary(out, a, gate, passed, share, ws, mis, prots)
    print(f"gate vs annotated state mean: {'PASSED' if passed['state_mean'] else 'NOT PASSED'}; "
          f"vs transferred state mean: {'PASSED' if passed['state_mean_pred'] else 'NOT PASSED'}; "
          f"see {out}/summary.md")


def figures(out, wide, by_ctap, cal, ret):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "text.color": INK, "axes.labelcolor": INK2})

    # totalVI against each baseline, one panel per cell type (small multiples, not 6 hues)
    types = sorted(wide.cell_type.unique())
    for b in BASELINES:
        fig, axes = plt.subplots(2, 3, figsize=(10, 6.5), sharex=True, sharey=True)
        for ax, ct in zip(axes.ravel(), types):
            w = wide[wide.cell_type == ct]
            setup_axes(ax)
            ax.plot([-0.2, 1], [-0.2, 1], color=INK2, lw=1, ls="--", zorder=1)
            for expressed, alpha in [(False, 0.3), (True, 1.0)]:
                s = w[w.expressed_in_type == expressed]
                ax.scatter(s[b], s["totalvi"], s=16, color=COLORS["totalvi"], alpha=alpha,
                           edgecolor="white", linewidth=0.8, zorder=2,
                           label="expressed in type" if expressed else "not expressed")
            top = w[w.expressed_in_type].assign(gain=lambda d: d["totalvi"] - d[b]).nlargest(4, "gain")
            for _, r in top.iterrows():
                ax.annotate(r.protein.split("/")[0], (r[b], r["totalvi"]), fontsize=7, color=INK2,
                            xytext=(3, 3), textcoords="offset points")
            ax.set_title(ct, fontsize=9, color=INK, loc="left")
        for ax in axes[-1]:
            ax.set_xlabel(f"Spearman, {b.replace('_', ' ')}")
        for ax in axes[:, 0]:
            ax.set_ylabel("Spearman, totalVI")
        axes[0, 0].legend(frameon=False, fontsize=7, loc="upper left")
        fig.suptitle(f"Within cell type Spearman per protein: totalVI against {b.replace('_', ' ')}",
                     x=0.01, ha="left", fontsize=10)
        fig.tight_layout()
        fig.savefig(os.path.join(out, f"fig_totalvi_vs_{b}.png"), dpi=160)
        plt.close(fig)

    # T and B cell proteins, methods side by side
    for ct in GATE_TYPES:
        w = wide[(wide.cell_type == ct) & wide.expressed_in_type].sort_values("totalvi")
        if w.empty:
            continue
        fig, ax = plt.subplots(figsize=(6, 0.28 * len(w) + 1.2))
        setup_axes(ax)
        y = np.arange(len(w))
        for k, m in enumerate(["totalvi", "state_mean", "rna"]):
            ax.scatter(w[m], y, s=28, color=COLORS[m], edgecolor="white", linewidth=1,
                       label=m.replace("_", " "), zorder=3 - k * 0.1)
        ax.set_yticks(y, [p.split("/")[0] for p in w.protein], fontsize=8)
        ax.axvline(0, color=INK2, lw=0.8)
        ax.set_xlabel("Within cell type Spearman")
        ax.set_title(f"{ct}: proteins expressed in type", loc="left", fontsize=10)
        ax.legend(frameon=False, fontsize=8, loc="lower right")
        fig.tight_layout()
        fig.savefig(os.path.join(out, f"fig_methods_{ct.split()[0]}.png"), dpi=160)
        plt.close(fig)

    # gain over the state mean by CTAP
    c = by_ctap[by_ctap.expressed_in_type].pivot_table(index=["cell_type", "stratum", "protein"],
                                                     columns="method", values="spearman").reset_index()
    c["gain"] = c["totalvi"] - c["state_mean"]
    h = c.groupby(["cell_type", "stratum"]).gain.median().unstack()
    if not h.empty:
        fig, ax = plt.subplots(figsize=(1 + 0.8 * h.shape[1], 0.5 * h.shape[0] + 1.2))
        lim = np.nanmax(np.abs(h.to_numpy())) or 0.1
        im = ax.imshow(h.to_numpy(), cmap="RdBu", vmin=-lim, vmax=lim, aspect="auto")
        ax.set_xticks(range(h.shape[1]), h.columns, rotation=30, ha="right", fontsize=8)
        ax.set_yticks(range(h.shape[0]), h.index, fontsize=8)
        for i in range(h.shape[0]):
            for j in range(h.shape[1]):
                v = h.iat[i, j]
                if np.isfinite(v):
                    ax.text(j, i, f"{v:+.2f}", ha="center", va="center", fontsize=7, color=INK)
        fig.colorbar(im, ax=ax, label="median gain over state mean")
        ax.set_title("totalVI minus state mean, by CTAP", loc="left", fontsize=10)
        fig.tight_layout()
        fig.savefig(os.path.join(out, "fig_gain_by_ctap.png"), dpi=160)
        plt.close(fig)

    # calibration: error by confidence decile, and error after masking
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    names = {"label_agreement": "label agreement", "neighbor_distance": "neighbor distance",
             "posterior_sd": "posterior SD"}
    cols = dict(zip(names, ["#2a78d6", "#eb6834", "#1baf7a"]))
    for cname, lab in names.items():
        t = cal[(cal.confidence_measure == cname) & (cal.lineage == "all")]
        axes[0].plot(t.decile, t.mean_error, color=cols[cname], lw=2, marker="o", ms=5, label=lab)
        r = ret[(ret.confidence_measure == cname) & (ret.lineage == "all")]
        axes[1].plot(r.masked_fraction, r.mean_error_kept, color=cols[cname], lw=2, label=lab)
    r = ret[(ret.confidence_measure == "label_agreement") & (ret.lineage == "all")]
    axes[1].plot(r.masked_fraction, r.oracle_mean_error_kept, color=INK2, lw=1, ls="--", label="oracle")
    for ax in axes:
        setup_axes(ax)
        ax.legend(frameon=False, fontsize=8)
    axes[0].set_xlabel("Confidence decile (1 = least confident)")
    axes[0].set_ylabel("Mean per cell rank error")
    axes[1].set_xlabel("Fraction of cells masked, least confident first")
    axes[1].set_ylabel("Mean error of cells kept")
    axes[0].set_title("Error by confidence", loc="left", fontsize=10)
    axes[1].set_title("Error after masking", loc="left", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig_calibration.png"), dpi=160)
    plt.close(fig)


def md_table(df, index=True):
    df = df.reset_index() if index else df
    fmt = lambda x: f"{x:.3f}" if isinstance(x, float) else str(x)  # noqa: E731
    rows = ["| " + " | ".join(map(str, df.columns)) + " |", "|" + "---|" * df.shape[1]]
    rows += ["| " + " | ".join(fmt(v) for v in r) + " |" for r in df.itertuples(index=False)]
    return "\n".join(rows)


def write_summary(out, a, gate, passed, share, ws, mis, prots):
    f = lambda x: "" if pd.isna(x) else f"{x:.3f}"  # noqa: E731
    lines = [f"# Phase 1 benchmark: {a.uns.get('scheme', '')}", ""]
    lines.append(f"{a.n_obs:,} held out cells from {a.obs.donor.nunique()} donors, {len(prots)} proteins. "
                 "Spearman is within cell type, on proteins expressed in that type.")
    lines.append("")
    word = lambda ok: "PASSED" if ok else "NOT PASSED"  # noqa: E731
    lines.append("Gate: median gain of totalVI over the cell state mean, across proteins expressed "
                 "in the type, is positive in both T and B cells.")
    lines.append("")
    lines.append(f"* against the annotated state mean (upper bound baseline): **{word(passed['state_mean'])}**")
    lines.append(f"* against the state mean of RNA transferred labels: **{word(passed['state_mean_pred'])}**")
    lines.append("")
    cols = ["cell_type", "n_proteins", "median_totalvi", "median_state_mean", "median_state_mean_pred",
            "median_knn_mean", "median_rna", "median_gain_vs_state_mean", "n_win_vs_state_mean",
            "n_sig_win_vs_state_mean", "n_sig_loss_vs_state_mean", "median_gain_vs_state_mean_pred",
            "n_sig_win_vs_state_mean_pred", "n_sig_loss_vs_state_mean_pred"]
    lines.append("| " + " | ".join(c.replace("_", " ") for c in cols) + " |")
    lines.append("|" + "---|" * len(cols))
    for _, r in gate[cols].iterrows():
        lines.append("| " + " | ".join(str(r[c]) if not isinstance(r[c], float) else f(r[c]) for c in cols) + " |")
    lines.append("")
    lines.append("Significant wins and losses use a 95% donor bootstrap interval on the difference.")
    unseen = int(np.isnan(a.obsm["state_mean"].to_numpy()).any(1).sum())
    lines.append(f"Held out cells whose annotated state never occurs in their training donors "
                 f"(no state mean, dropped from that baseline only): {unseen:,}.")
    lines.append("")
    lines.append("## Within state (variation the annotation cannot explain)")
    w = ws[ws.expressed_in_type].groupby(["cell_type", "method"]).spearman.median().unstack()
    lines.append("")
    lines.append(md_table(w))
    lines.append("")
    lines.append("## Calibration")
    lines.append("")
    lines.append(f"Cells whose predicted cell type disagrees with the annotation: {mis.mean():.1%}.")
    lines.append("")
    s = share[share.lineage == "all"][["confidence_measure", "share_err_bottom10", "share_err_bottom20",
                                       "spearman_conf_vs_error"]]
    lines.append("Share of total error in the least confident 10% and 20% of cells "
                 "(0.10 and 0.20 mean confidence carries no information):")
    lines.append("")
    lines.append(md_table(s, index=False))
    lines.append("")
    if a.uns.get("standin_panel"):
        lines.append("> These results use a stand in gene set, not the Xenium panel.")
    with open(os.path.join(out, "summary.md"), "w") as fh:
        fh.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
