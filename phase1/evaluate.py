"""Phase 1, step 3: score all folds of a scheme against the baselines.

    python phase1/evaluate.py --work work/ --scheme donor_k5

Reads work/<scheme>/fold*/predictions.h5ad (every held out cell is predicted once)
and writes results/phase1/ (results/phase1_<scheme>/ for other schemes):
    README.md                     what was run: data, panel, splits, model settings, versions
    spearman_overall.csv          all held out cells pooled, per method and protein
    spearman_by_lineage.csv       cells pooled within immune and within stromal
    spearman_by_type.csv          per cell type, method, protein (cells pooled over folds)
    spearman_within_cluster.csv   per cluster_number (the cluster mean is constant here)
    summary_by_lineage.csv        medians of within cell type Spearman, immune vs stromal
    summary_by_ctap.csv           the same per CTAP
    spearman_by_type_ctap.csv     the same within each CTAP stratum
    spearman_by_type_donor.csv    per held out donor, then the median across donors
    spearman_within_state.csv     median over states inside each cell type
    bootstrap_ci.csv              donor bootstrap CIs, including totalVI minus each baseline
--add-run RUN scores the methods of work/<scheme>_<RUN>/ (for example cvae, from train_cvae.py) beside
these, on the same held out cells, as extra candidates (with RUN minus totalVI in bootstrap_ci.csv), and
writes results/phase1_cvae/compare_<RUN>/ by default, leaving results/phase1/ as phase 1's record. It also writes
noninferiority.csv, the stage A pass criterion against totalVI: per cell type, the added method minus
totalVI in median within cell type Spearman over the expressed proteins; the pooled statistic, the
median of those differences over the cell types, with its 90% donor bootstrap interval (donors
resampled once per draw across all types), passes when the interval's lower end is at least --margin
(-0.03, set before any run of the model by phase1/margin_noise.py),
and the guard when no cell type's difference is below --guard.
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
from synatlas.proteins import COMET_OVERLAP, ENCODING_GENE, MOSTLY_INTRACELLULAR, short_name  # noqa: E402

METHODS = ["totalvi", "state_mean", "state_mean_pred", "knn_mean", "rna", "type_mean"]
# the two imputation methods compared on equal terms: totalVI's posterior mean, and the
# mean protein of the k nearest reference cells in totalVI's latent space
CANDIDATES = ["totalvi", "knn_mean"]
# state_mean uses the published annotation (an upper bound if the states were clustered
# with protein); state_mean_pred uses labels transferred through the RNA only latent
BASELINES = ["state_mean", "state_mean_pred", "rna"]
IMMUNE = {"T cell", "B cell", "NK", "Myeloid"}
GATE_TYPES = ["T cell", "B cell"]
# reference palette slots 1 to 4 (dataviz skill), fixed per method
COLORS = {"totalvi": "#2a78d6", "state_mean": "#eb6834", "rna": "#1baf7a", "knn_mean": "#eda100",
          "state_mean_pred": "#e87ba4", "cvae": "#6a3d9a"}
LABELS = {"totalvi": "totalVI", "knn_mean": "neighbor mean (totalVI latent)", "cvae": "conditional VAE"}
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"


def load(work, scheme, folds=None):
    import anndata as ad
    files = sorted(glob.glob(os.path.join(work, scheme, "fold*", "predictions.h5ad")))
    if folds:
        files = [f for f in files if int(os.path.basename(os.path.dirname(f))[4:]) in folds]
    if not files:
        raise SystemExit(f"no predictions under {work}/{scheme}")
    parts = [ad.read_h5ad(f) for f in files]
    folds = [dict(p.uns) | {"n_test_cells": p.n_obs, "n_test_donors": p.obs.donor.nunique(), "dir": os.path.dirname(f)}
             for f, p in zip(files, parts)]
    a = ad.concat(parts, merge="first", uns_merge="first")
    assert a.obs_names.is_unique, "a cell was predicted in more than one fold"
    print(f"{len(files)} folds, {a.n_obs:,} held out cells, {a.obs.donor.nunique()} donors")
    return a, folds


def training_epochs(folds):
    """Per fold of a totalVI run: the epochs its reference and query models trained (counted in history.csv, else
    the run's own record) against its caps (--max-epochs, --query-epochs). A fold that reached a cap was ended by
    it, not by early stopping, so the baseline may be undertrained. A reference reused from another run
    (--ref-model-from) is not checked here; its own run is."""
    rows = []
    for f in folds:
        targs = json.loads(f.get("args", "{}"))
        ep = dict(f.get("epochs", {}))
        h = os.path.join(f.get("dir", ""), "history.csv")
        if os.path.exists(h):
            hist = pd.read_csv(h, index_col=[0, 1])
            for phase in ("reference", "query"):
                if phase in hist.index.get_level_values(0) and "elbo_train" in hist:
                    ep[phase] = int(hist.loc[phase]["elbo_train"].notna().sum())
        reused = bool(f.get("ref_model_from"))
        rows.append({"fold": f.get("fold"), "reference_epochs": None if reused else ep.get("reference"),
                     "reference_cap": None if reused else targs.get("max_epochs"),
                     "query_epochs": ep.get("query"), "query_cap": targs.get("query_epochs")})
    t = pd.DataFrame(rows, columns=["fold", "reference_epochs", "reference_cap", "query_epochs", "query_cap"])
    for phase in ("reference", "query"):
        e, c = pd.to_numeric(t[f"{phase}_epochs"]), pd.to_numeric(t[f"{phase}_cap"])
        t[f"{phase}_reached_cap"] = (e >= c).where(e.notna() & c.notna())
    return t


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
    ap.add_argument("--run", default="", help="run name used with train_fold.py --run-name (e.g. e300, "
                                              "thin_100153F1S); reads work/<scheme>_<run>/")
    ap.add_argument("--folds", type=int, nargs="*", help="score only these folds (e.g. 0 to compare a one "
                                                         "fold rerun with the same fold of the main run)")
    ap.add_argument("--n-boot", type=int, default=200)
    ap.add_argument("--min-cells", type=int, default=50)
    ap.add_argument("--out", help="default: results/phase1 in the repo (results/phase1_<scheme> "
                                  "for schemes other than donor_k5)")
    ap.add_argument("--add-run", default="", help="also score the methods of work/<scheme>_<this>/ (e.g. cvae)")
    ap.add_argument("--add-methods", nargs="*", default=["cvae"], help="obsm keys of --add-run to score")
    ap.add_argument("--margin", type=float, default=-0.03,
                    help="non-inferiority margin: the pooled 90%% interval's lower end must be at least this "
                         "(-0.03, set by phase1/margin_noise.py before any run; see the README)")
    ap.add_argument("--guard", type=float, default=-0.04, help="no single cell type's difference may be below this")
    ap.add_argument("--n-boot-margin", type=int, default=1000, help="donor draws for the non-inferiority interval")
    args = ap.parse_args()
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    tag = args.scheme + (f"_{args.run}" if args.run else "")
    ftag = ("_fold" + "".join(map(str, args.folds))) if args.folds else ""
    out = args.out or os.path.join(repo, "results",
                                   os.path.join("phase1_cvae", f"compare_{args.add_run}{ftag}") if args.add_run else
                                   "phase1" + ftag if tag == "donor_k5" else f"phase1_{tag}{ftag}")
    os.makedirs(out, exist_ok=True)

    a, folds = load(args.work, tag, args.folds)
    epochs = training_epochs(folds)
    epochs.to_csv(os.path.join(out, "baseline_epochs.csv"), index=False)
    capped = epochs[epochs.reference_reached_cap.eq(True) | epochs.query_reached_cap.eq(True)]
    if len(capped):
        print(f"WARNING: totalVI reached its epoch cap in folds {capped.fold.tolist()} (baseline_epochs.csv): early "
              f"stopping did not end training there, so the baseline may be undertrained")
    added = []
    if args.add_run:
        b, _ = load(args.work, f"{args.scheme}_{args.add_run}", args.folds)
        common = a.obs_names.intersection(b.obs_names)
        if len(common) < a.n_obs:
            print(f"WARNING: {args.add_run} predicts {len(common):,} of the {a.n_obs:,} held out cells; scoring those only")
            a = a[common].copy()
        assert (b.obs["donor"].astype(str).reindex(a.obs_names) == a.obs["donor"].astype(str)).all()
        for k in b.obsm:
            if k.split("_")[0] in args.add_methods:
                a.obsm[k] = pd.DataFrame(b.obsm[k], index=b.obs_names).loc[a.obs_names]
        for m in args.add_methods:
            METHODS.append(m)
            CANDIDATES.append(m)
            added.append(m)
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

    # 0. overall (all held out cells pooled) and within lineage; identity inflates these
    obs["all"] = "all"
    overall = M.grouped_spearman(truth, preds, obs[["all"]], prots, args.min_cells).drop(columns="all")
    overall.to_csv(os.path.join(out, "spearman_overall.csv"), index=False)
    by_lin = M.grouped_spearman(truth, preds, obs[["lineage"]], prots, args.min_cells)
    by_lin.to_csv(os.path.join(out, "spearman_by_lineage.csv"), index=False)

    # 1. within cell type, cells pooled across held out donors
    by_type = add_expr(M.grouped_spearman(truth, preds, obs[["cell_type"]], prots, args.min_cells))
    by_type["lineage"] = np.where(by_type["cell_type"].isin(IMMUNE), "immune", "stromal")
    by_type["mostly_intracellular"] = by_type["protein"].isin({short_name(p) for p in MOSTLY_INTRACELLULAR})
    comet = {short_name(p) for p in COMET_OVERLAP}
    by_type["comet_overlap"] = by_type["protein"].isin(comet)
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
    wc = add_expr(M.grouped_spearman(truth, {m: preds[m] for m in ["totalvi", "knn_mean", "rna"] + added},
                                     obs[["cell_type", "cluster_number"]].astype(str), prots,
                                     args.min_cells))
    wc.to_csv(os.path.join(out, "spearman_within_cluster.csv"), index=False)
    ws = wc.groupby(["cell_type", "method", "protein", "expressed_in_type"]).spearman.median().reset_index()
    ws.to_csv(os.path.join(out, "spearman_within_cluster_median.csv"), index=False)

    # lineage and CTAP summaries of the within cell type metric
    e = by_type[by_type.expressed_in_type]
    sum_lin = (e.groupby(["lineage", "method"]).spearman.agg(["median", "mean", "count"])
                .reset_index())
    sum_lin.to_csv(os.path.join(out, "summary_by_lineage.csv"), index=False)
    ec = by_ctap[by_ctap.expressed_in_type].assign(
        lineage=lambda d: np.where(d.cell_type.isin(IMMUNE), "immune", "stromal"))
    sum_ctap = (ec.groupby(["stratum", "lineage", "method"]).spearman.agg(["median", "count"])
                  .reset_index())
    sum_ctap.to_csv(os.path.join(out, "summary_by_ctap.csv"), index=False)

    # 5. donor bootstrap CIs: each candidate against each baseline and against each other,
    # always scored on the same resampled donors
    pairs = [(c, b) for c in CANDIDATES for b in BASELINES] + [("totalvi", "knn_mean")] + [(m, "totalvi") for m in added]
    boot = M.donor_bootstrap(truth, preds, obs["cell_type"].to_numpy(), obs["donor"].astype(str).to_numpy(),
                             prots, CANDIDATES + BASELINES, n_boot=args.n_boot, min_cells=args.min_cells,
                             pairs=pairs)
    boot.to_csv(os.path.join(out, "bootstrap_ci.csv"), index=False)
    if added:
        expressed_pairs = set(expr[expr].index)
        rows = []
        for m in added:
            ni_pooled, ni_types = M.pooled_median_difference_bootstrap(
                truth, preds, obs["cell_type"].to_numpy(), obs["donor"].astype(str).to_numpy(), prots, expressed_pairs,
                m, "totalvi", n_boot=args.n_boot_margin, level=0.9, min_cells=args.min_cells)
            guard_ok = bool((ni_types.difference >= args.guard).all())
            primary_ok = ni_pooled["ci_lo"] >= args.margin
            rows.append(ni_types.assign(method=m, test="cell type", passed=ni_types.difference >= args.guard))
            rows.append(pd.DataFrame([{"cell_type": "pooled (median over cell types)", "difference": ni_pooled["point"],
                                       "ci_lo": ni_pooled["ci_lo"], "ci_hi": ni_pooled["ci_hi"], "sd": ni_pooled["sd"],
                                       "method": m, "test": "pooled", "passed": primary_ok and guard_ok}]))
            print(f"{m} against totalVI: pooled difference {ni_pooled['point']:+.3f}, 90% interval {ni_pooled['ci_lo']:+.3f} to "
                  f"{ni_pooled['ci_hi']:+.3f} (margin {args.margin}: {'met' if primary_ok else 'NOT met'}); guard "
                  f"{args.guard}: {'met' if guard_ok else 'NOT met'}")
        ni = pd.concat(rows, ignore_index=True).assign(margin=args.margin, guard=args.guard)
        ni.to_csv(os.path.join(out, "noninferiority.csv"), index=False)
        print(ni.round(3).to_string(index=False))

    # 6. calibration of per cell error, for each candidate with its own uncertainty
    def scaled_sd(key, m):
        sd = a.obsm[key].to_numpy()
        return np.nanmean(sd / (np.nanstd(preds[m], axis=0) + 1e-6), axis=1)
    shared_conf = {"label_agreement": obs["agree_state"].to_numpy(),
                   "neighbor_distance": -obs["knn_dist_pct"].to_numpy()}
    own_conf = {"totalvi": {"posterior_sd": -scaled_sd("totalvi_sd", "totalvi")}}
    if "knn_sd" in a.obsm:
        own_conf["knn_mean"] = {"neighbor_sd": -scaled_sd("knn_sd", "knn_mean")}
    for m in added:
        if f"{m}_q95" in a.obsm:
            width = np.asarray(a.obsm[f"{m}_q95"], dtype=np.float64) - np.asarray(a.obsm[f"{m}_q05"], dtype=np.float64)
            own_conf[m] = {"interval_width": -np.nanmean(width / (np.nanstd(preds[m], axis=0) + 1e-6), axis=1)}
    cal_rows, ret_rows, share_rows = [], [], []
    for m in CANDIDATES:
        err = M.per_cell_error(truth, preds[m], obs["cell_type"].to_numpy())
        for cname, c in {**shared_conf, **own_conf.get(m, {})}.items():
            for lin in ["all", "immune", "stromal"]:
                sel = np.ones(len(err), bool) if lin == "all" else (obs["lineage"] == lin).to_numpy()
                ok = sel & np.isfinite(err) & np.isfinite(c)
                tag = dict(method=m, confidence_measure=cname, lineage=lin)
                cal_rows.append(M.calibration_table(err[ok], c[ok]).assign(**tag))
                ret_rows.append(M.error_retention(err[ok], c[ok]).assign(**tag))
                sh = M.share_of_error(err[ok], c[ok])
                sh.update(tag, spearman_conf_vs_error=pd.Series(c[ok]).corr(pd.Series(err[ok]), method="spearman"))
                share_rows.append(sh)
    cal = pd.concat(cal_rows)
    ret = pd.concat(ret_rows)
    share = pd.DataFrame(share_rows)
    cal.to_csv(os.path.join(out, "calibration_deciles.csv"), index=False)
    ret.to_csv(os.path.join(out, "calibration_retention.csv"), index=False)
    share.to_csv(os.path.join(out, "calibration_share.csv"), index=False)
    mis = (obs["pred_cell_type"].astype(str) != obs["cell_type"]).to_numpy()

    # 7. the gate, for each candidate: it beats the cell state mean within T and B cells
    wide = by_type.pivot_table(index=["cell_type", "protein", "expressed_in_type"], columns="method",
                               values="spearman").reset_index()
    wide.to_csv(os.path.join(out, "spearman_by_type_wide.csv"), index=False)
    diffs = boot[boot.kind.eq("difference")].copy()
    gate_rows = []
    for c in CANDIDATES:
        for ct in sorted(wide.cell_type.unique()):
            w = wide[(wide.cell_type == ct) & wide.expressed_in_type]
            row = {"method": c, "cell_type": ct, "n_proteins": len(w)}
            for m in CANDIDATES + BASELINES:
                row[f"median_{m}"] = w[m].median()
            for b in BASELINES:
                d = (w[c] - w[b])
                row[f"median_gain_vs_{b}"] = d.median()
                row[f"n_win_vs_{b}"] = int((d > 0).sum())
                dd = diffs[(diffs.cell_type == ct) & (diffs.method == f"{c}-minus-{b}")
                           & diffs.protein.isin(w.protein)]
                row[f"n_sig_win_vs_{b}"] = int((dd.ci_lo > 0).sum())
                row[f"n_sig_loss_vs_{b}"] = int((dd.ci_hi < 0).sum())
            gate_rows.append(row)
    gate = pd.DataFrame(gate_rows)
    gate.to_csv(os.path.join(out, "summary_by_type.csv"), index=False)
    g = gate.set_index(["method", "cell_type"])
    passed = {(c, b): all((c, ct) in g.index and g.loc[(c, ct), f"median_gain_vs_{b}"] > 0 for ct in GATE_TYPES)
              for c in CANDIDATES for b in ["state_mean", "state_mean_pred"]}

    # the 10 proteins phase 2 can validate against COMET SeqIF, in the cell types that express them
    enc = a.uns.get("encoding_gene", {})
    cw = wide[wide.protein.isin(comet) & wide.expressed_in_type].copy()
    cw["encoding_gene"] = cw.protein.map(lambda p: enc.get(p) or ENCODING_GENE.get(
        a.uns.get("protein_full_name", {}).get(p, p), ""))
    cw["rna_on_panel"] = cw["rna"].notna()
    cols = ["protein", "cell_type", "encoding_gene", "rna_on_panel", "totalvi", "knn_mean", *added, "state_mean",
            "state_mean_pred", "rna"]
    cw = cw[[c for c in cols if c in cw.columns]].sort_values(["protein", "cell_type"])
    cw.to_csv(os.path.join(out, "summary_comet_overlap.csv"), index=False)

    # gain of each candidate over each cluster mean baseline, with its paired donor interval
    gains = []
    for c in CANDIDATES:
        for b in ["state_mean", "state_mean_pred"]:
            d = diffs[diffs.method == f"{c}-minus-{b}"][["cell_type", "protein", "ci_lo", "ci_hi"]]
            gg = wide[wide.expressed_in_type][["cell_type", "protein", c, b]].rename(
                columns={c: "method_spearman", b: "baseline"})
            gg = gg.assign(method=c, baseline_name=b, gain=gg.method_spearman - gg.baseline)
            gg = gg.merge(d, on=["cell_type", "protein"], how="left")
            gg["verdict"] = np.select([gg.ci_lo > 0, gg.ci_hi < 0], ["gain", "loss"], "unclear")
            gains.append(gg)
    gains = pd.concat(gains)
    gains.to_csv(os.path.join(out, "gain_ci.csv"), index=False)
    gain_figure(out, gains)

    # 8. method choice for the atlas: per cell type and per lineage, which candidate ranks
    # cells better, whether the difference is clear, and whether it beats the cluster mean
    choice = method_choice(truth, preds, obs, prots, expr, wide, diffs, args)
    choice.to_csv(os.path.join(out, "method_choice.csv"), index=False)

    figures(out, wide, by_ctap, cal, ret)
    write_summary(out, a, gate, passed, share, ws, mis, prots)
    write_readme(out, args, a, folds, prots, gate, passed, sum_lin, overall, cw, gains, choice)
    for c in CANDIDATES:
        print(f"{c}: gate vs annotated cluster mean {'PASSED' if passed[(c, 'state_mean')] else 'NOT PASSED'}; "
              f"vs transferred {'PASSED' if passed[(c, 'state_mean_pred')] else 'NOT PASSED'}")
    print(f"see {out}/README.md and {out}/method_choice.csv")


def method_choice(truth, preds, obs, prots, expr, wide, diffs, args):
    """Pick totalVI or the neighbor mean per (cell type, protein) and per (lineage, protein).

    The pick is the higher within cell type Spearman. 'clear' means the paired donor
    interval of totalvi minus knn_mean excludes zero; otherwise the two tie and either
    can be used. 'vs_cluster_mean' says whether the pick beats the annotated cluster mean.
    """
    rows = []
    # per cell type, from the per type bootstrap
    d = diffs.set_index(["cell_type", "method", "protein"])
    for _, r in wide[wide.expressed_in_type].iterrows():
        key = (r.cell_type, "totalvi-minus-knn_mean", r.protein)
        lo, hi = (d.loc[key, "ci_lo"], d.loc[key, "ci_hi"]) if key in d.index else (np.nan, np.nan)
        pick = "totalvi" if r.totalvi >= r.knn_mean else "knn_mean"
        bk = (r.cell_type, f"{pick}-minus-state_mean", r.protein)
        blo, bhi = (d.loc[bk, "ci_lo"], d.loc[bk, "ci_hi"]) if bk in d.index else (np.nan, np.nan)
        rows.append(dict(level="cell_type", group=r.cell_type, protein=r.protein, totalvi=r.totalvi,
                         knn_mean=r.knn_mean, cluster_mean=r.state_mean, diff=r.totalvi - r.knn_mean,
                         ci_lo=lo, ci_hi=hi, pick=pick, clear=bool(lo > 0 or hi < 0),
                         vs_cluster_mean=_verdict(blo, bhi)))
    # per lineage: donors resampled once across all the lineage's cell types
    expressed = set(expr[expr].index)
    methods = ["totalvi", "knn_mean", "state_mean"]          # the pick is between these two
    point, draws = M.lineage_bootstrap(truth, preds, obs["cell_type"].to_numpy(), obs["lineage"].to_numpy(),
                                       obs["donor"].astype(str).to_numpy(), prots, expressed, methods,
                                       n_boot=args.n_boot, min_cells=args.min_cells)
    lins, cols = point["totalvi"].index, point["totalvi"].columns
    dlo, dhi = np.nanpercentile(draws["totalvi"] - draws["knn_mean"], [2.5, 97.5], axis=0)
    for i, L in enumerate(lins):
        for j, p in enumerate(cols):
            tv, kn, cm = (point[m].iat[i, j] for m in methods)
            if not np.isfinite(tv) or not np.isfinite(kn):
                continue
            pick = "totalvi" if tv >= kn else "knn_mean"
            blo, bhi = np.nanpercentile(draws[pick][:, i, j] - draws["state_mean"][:, i, j], [2.5, 97.5])
            rows.append(dict(level="lineage", group=L, protein=p, totalvi=tv, knn_mean=kn, cluster_mean=cm,
                             diff=tv - kn, ci_lo=dlo[i, j], ci_hi=dhi[i, j], pick=pick,
                             clear=bool(dlo[i, j] > 0 or dhi[i, j] < 0), vs_cluster_mean=_verdict(blo, bhi)))
    return pd.DataFrame(rows)


def _verdict(lo, hi):
    if not (np.isfinite(lo) and np.isfinite(hi)):
        return "n/a"
    return "gain" if lo > 0 else "loss" if hi < 0 else "unclear"


def gain_figure(out, gains):
    """Gain of each candidate over the annotated cluster mean per protein, with 95% paired
    donor bootstrap intervals. The transferred cluster mean is in gain_ci.csv."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    for ct in GATE_TYPES:
        g = gains[(gains.cell_type == ct) & (gains.baseline_name == "state_mean")]
        if g.empty:
            continue
        order = g[g.method == "totalvi"].sort_values("gain").protein.tolist()
        y = {p: i for i, p in enumerate(order)}
        fig, ax = plt.subplots(figsize=(6.4, 0.32 * len(order) + 1.4))
        setup_axes(ax)
        ax.axvline(0, color=INK2, lw=1)
        for m, off in zip(CANDIDATES, np.linspace(0.15, -0.15, len(CANDIDATES))):
            h = g[g.method == m]
            yy = h.protein.map(y).to_numpy() + off
            ax.errorbar(h.gain, yy, xerr=[np.maximum(h.gain - h.ci_lo, 0), np.maximum(h.ci_hi - h.gain, 0)], fmt="o", ms=5,
                        color=COLORS[m], ecolor=COLORS[m], elinewidth=1.5, capsize=0, label=LABELS.get(m, m))
        ax.set_yticks(range(len(order)), [p.split("/")[0] for p in order], fontsize=8)
        ax.set_xlabel("Spearman gain over the annotated cluster mean (95% donor bootstrap interval)")
        ax.set_title(f"{ct}: gain over the cluster mean", loc="left", fontsize=10)
        ax.legend(frameon=False, fontsize=8, loc="lower right")
        fig.tight_layout()
        fig.savefig(os.path.join(out, f"fig_gain_ci_{ct.split()[0]}.png"), dpi=160)
        plt.close(fig)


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
        for k, m in enumerate(["totalvi", *[c for c in CANDIDATES if c not in ("totalvi", "knn_mean")], "state_mean", "rna"]):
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

    # calibration, one figure per candidate: error by confidence decile, error after masking
    names = {"label_agreement": "label agreement", "neighbor_distance": "neighbor distance",
             "posterior_sd": "posterior SD", "neighbor_sd": "neighbor SD", "interval_width": "interval width"}
    cols = {"label_agreement": "#2a78d6", "neighbor_distance": "#eb6834", "posterior_sd": "#1baf7a",
            "neighbor_sd": "#1baf7a", "interval_width": "#1baf7a"}
    for m in CANDIDATES:
        cm, rm = cal[cal.method == m], ret[ret.method == m]
        if cm.empty:
            continue
        fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
        for cname in [c for c in names if c in set(cm.confidence_measure)]:
            t = cm[(cm.confidence_measure == cname) & (cm.lineage == "all")]
            axes[0].plot(t.decile, t.mean_error, color=cols[cname], lw=2, marker="o", ms=5, label=names[cname])
            r = rm[(rm.confidence_measure == cname) & (rm.lineage == "all")]
            axes[1].plot(r.masked_fraction, r.mean_error_kept, color=cols[cname], lw=2, label=names[cname])
        r = rm[(rm.confidence_measure == "label_agreement") & (rm.lineage == "all")]
        axes[1].plot(r.masked_fraction, r.oracle_mean_error_kept, color=INK2, lw=1, ls="--", label="oracle")
        for ax in axes:
            setup_axes(ax)
            ax.legend(frameon=False, fontsize=8)
        axes[0].set_xlabel("Confidence decile (1 = least confident)")
        axes[0].set_ylabel("Mean per cell rank error")
        axes[1].set_xlabel("Fraction of cells masked, least confident first")
        axes[1].set_ylabel("Mean error of cells kept")
        title = {"knn_mean": "neighbor mean"}.get(m, LABELS.get(m, m))
        axes[0].set_title(f"{title}: error by confidence", loc="left", fontsize=10)
        axes[1].set_title(f"{title}: error after masking", loc="left", fontsize=10)
        fig.tight_layout()
        fig.savefig(os.path.join(out, "fig_calibration.png" if m == "totalvi" else f"fig_calibration_{m}.png"),
                    dpi=160)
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
    lines.append("Gate: median gain over the cell state mean, across proteins expressed in the type, "
                 "is positive in both T and B cells.")
    lines.append("")
    for c in CANDIDATES:
        lines.append(f"* {c} against the annotated state mean (upper bound baseline): "
                     f"**{word(passed[(c, 'state_mean')])}**; against the state mean of RNA transferred labels: "
                     f"**{word(passed[(c, 'state_mean_pred')])}**")
    lines.append("")
    cols = ["method", "cell_type", "n_proteins", "median_totalvi", "median_knn_mean", "median_state_mean",
            "median_state_mean_pred",
            "median_rna", "median_gain_vs_state_mean", "n_win_vs_state_mean",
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
    s = share[share.lineage == "all"][["method", "confidence_measure", "share_err_bottom10", "share_err_bottom20",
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


def write_readme(out, args, a, folds, prots, gate, passed, sum_lin, overall, cw, gains, choice):
    """README.md describing exactly what produced the files in this folder."""
    import datetime
    import subprocess
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    try:
        commit = subprocess.run(["git", "-C", repo, "rev-parse", "--short", "HEAD"],
                                capture_output=True, text=True).stdout.strip() or "unknown"
    except OSError:
        commit = "unknown"
    pr_path = os.path.join(args.work, "panel_report.json")
    pr = json.load(open(pr_path)) if os.path.exists(pr_path) else {}
    sp_path = os.path.join(args.work, f"splits_{args.scheme}.csv")
    sp = pd.read_csv(sp_path) if os.path.exists(sp_path) else None
    targs = json.loads(folds[0].get("args", "{}"))
    v = folds[0].get("versions", {})
    word = lambda ok: "PASSED" if ok else "NOT PASSED"  # noqa: E731
    L = [f"# Phase 1 benchmark ({args.scheme}{', run ' + args.run if args.run else ''})", "",
         f"Generated {datetime.date.today().isoformat()} by `phase1/evaluate.py` at commit `{commit}`.", "",
         "## What was run", "",
         f"* **Reference:** AMP phase 2 synovial CITE-seq, {a.n_obs:,} held out cells scored, "
         f"{len(prots)} antibodies (η² ≥ 0.2).",
         f"* **Genes:** RNA restricted to the Xenium panel "
         f"({', '.join('`' + os.path.basename(os.path.dirname(p)) + '/' + os.path.basename(p) + '`' for p in pr.get('panel_files', [])) or 'stand in'}): "
         f"{pr.get('n_found', '?')} of {pr.get('n_panel', '?')} panel genes found in the reference "
         f"({len(pr.get('matched_by_old_symbol', {}))} through an older symbol; missing: "
         f"{', '.join(pr.get('missing', [])) or 'none'}).",
         ]
    if sp is not None:
        roles = sp.groupby("role").agg(samples=("sample", "size"), donors=("donor", "nunique"))
        role_txt = "; ".join(f"{r}: {int(x.samples)} samples from {int(x.donors)} donors"
                             for r, x in roles.iterrows())
        L.append(f"* **Splits:** {sp.loc[sp.fold >= 0, 'fold'].nunique()} folds of whole donors, "
                 f"stratified by CTAP; repeat biopsies grouped with their originals "
                 f"(BRI-629 with BRI-627, BRI-633R with BRI-631, BRI-637R with BRI-635). {role_txt}.")
        oa = sp.loc[sp.stratum.eq("OA"), "sample"].tolist()
        if oa:
            L.append(f"* **OA samples** (never in a test fold; role `{sp.loc[sp.stratum.eq('OA'), 'role'].iat[0]}`): "
                     f"{', '.join(oa)}.")
    th = [f.get("thinning") for f in folds if f.get("thinning")]
    if th:
        t0 = th[0]
        L.append(f"* **Thinned to Xenium slide {t0.get('profile')}:** held out RNA thinned to that slide's depth and "
                 f"per gene detection before mapping. Per fold, median transcripts per cell went "
                 + "; ".join(f"{float(t['median_counts_before']):.0f} to {float(t['median_counts_after']):.0f}" for t in th)
                 + f" (slide median {float(t0['target_median_counts']):.0f}), median genes per cell to "
                 + ", ".join(f"{float(t['median_genes_after']):.0f}" for t in th)
                 + f" (slide {float(t0['target_median_genes']):.0f}); cells that could not reach their target depth: "
                 + ", ".join(f"{float(t['frac_cells_capped']):.1%}" for t in th) + ". The reference model is unchanged.")
    if folds[0].get("ref_model_from"):
        L.append(f"* **Reference model reused** from `{folds[0]['ref_model_from']}`; only the query mapping was rerun.")
    L += [f"* **Model:** totalVI (scvi-tools {v.get('scvi', '?')}, torch {v.get('torch', '?')}) on raw protein "
          f"counts, batch key `{targs.get('batch_key')}`, {targs.get('n_latent')} latent dimensions, up to "
          f"{targs.get('max_epochs')} epochs with early stopping. Held out donors mapped with scArches "
          f"(protein hidden, one query batch per pool), protein predicted from RNA only as the mean of "
          f"{targs.get('n_samples')} posterior samples.",
          "* **Baselines:** RNA of the encoding gene (log normalized, NaN when the gene is not on the panel); "
          "mean CLR protein per `cluster_number` from training donors, using the annotated cluster "
          "(`state_mean`) and the cluster transferred from the RNA latent (`state_mean_pred`).",
          f"* **Second method:** `knn_mean`, the mean measured CLR protein of the {targs.get('k', 30)} nearest "
          "training cells in "
          "totalVI's latent space, with the spread across those neighbors as its uncertainty. It is "
          "evaluated on equal terms with totalVI (gate, intervals, calibration).",
          "* **Metric:** Spearman per protein against measured CLR protein: overall, within lineage, "
          "within each `cell_type`, within each `cluster_number`, and within cell type by CTAP.",
          "", "| fold | test donors | test cells | train donors | train cells | epochs (ref, query) |",
          "|---|---|---|---|---|---|"]
    for f in folds:
        ep = f.get("epochs", {})
        L.append(f"| {f.get('fold')} | {f['n_test_donors']} | {f['n_test_cells']:,} | {f.get('n_train_donors', '?')} | "
                 f"{f.get('n_train_cells', 0):,} | {ep.get('reference', '?')}, {ep.get('query', '?')} |")
    ep = training_epochs(folds)
    capped = ep.fold[ep.reference_reached_cap.eq(True) | ep.query_reached_cap.eq(True)].tolist()
    if capped:
        L += ["", f"Folds whose training reached its epoch cap, so early stopping did not end it: "
                  f"{', '.join(map(str, capped))} (`baseline_epochs.csv`)."]
    lin = sum_lin.pivot_table(index="method", columns="lineage", values="median")
    ov = overall.groupby("method").spearman.median()
    L += ["", "## Headline", "",
          "Gate, the method beats the cluster mean within T and B cells:", "",
          *[f"* **{c}:** against the annotated cluster mean **{word(passed[(c, 'state_mean')])}**, against the "
            f"transferred cluster mean **{word(passed[(c, 'state_mean_pred')])}**" for c in CANDIDATES],
          "", "Median Spearman across proteins (within cell type, proteins expressed in the type), "
          "and overall with all cells pooled:", "",
          "| method | immune | stromal | overall |", "|---|---|---|---|"]
    for m in ["totalvi", "knn_mean", "state_mean", "state_mean_pred", "rna"]:
        if m in lin.index:
            L.append(f"| {m} | {lin.loc[m].get('immune', np.nan):.3f} | {lin.loc[m].get('stromal', np.nan):.3f} | "
                     f"{ov.get(m, np.nan):.3f} |")
    gt = gains[gains.cell_type.isin(GATE_TYPES) & (gains.baseline_name == "state_mean")]
    if len(gt):
        L += ["", "## Gain over the annotated cluster mean, T and B cells", "",
              "Paired bootstrap over held out donors (method and baseline scored on the same resampled donors); "
              "`gain` means the 95% interval of the difference is above zero, `loss` below, `unclear` "
              "crosses zero. `gain_ci.csv` has the same against the transferred cluster mean.", "",
              "| cell type | protein | method | Spearman | cluster mean | gain | 95% interval | verdict |",
              "|---|---|---|---|---|---|---|---|"]
        for _, r in gt.sort_values(["cell_type", "protein", "method"], ascending=[True, True, False]).iterrows():
            L.append(f"| {r.cell_type} | {r.protein} | {r.method} | {r.method_spearman:.3f} | {r.baseline:.3f} | "
                     f"{r.gain:+.3f} | {r.ci_lo:+.3f} to {r.ci_hi:+.3f} | {r.verdict} |")
    ch = choice[choice.level == "lineage"]
    if len(ch):
        L += ["", "## Method choice for the atlas, per lineage", "",
              "Within cell type Spearman averaged over the lineage's cell types that express the protein "
              "(weighted by cells). `pick` is the better of totalVI and the neighbor mean; `clear` means the "
              "paired donor interval of their difference excludes zero, otherwise they tie. `vs cluster mean` "
              "is the pick against the annotated cluster mean. Per cell type picks are in `method_choice.csv`. "
              "The picks are made on this benchmark, so the phase 2 COMET comparison is their independent test.",
              "", "| lineage | protein | totalvi | knn_mean | cluster mean | totalvi minus knn (95%) | pick | clear | "
              "vs cluster mean |", "|---|---|---|---|---|---|---|---|---|"]
        for _, r in ch.sort_values(["group", "protein"]).iterrows():
            L.append(f"| {r.group} | {r.protein} | {r.totalvi:.3f} | {r.knn_mean:.3f} | {r.cluster_mean:.3f} | "
                     f"{r['diff']:+.3f} ({r.ci_lo:+.3f} to {r.ci_hi:+.3f}) | {r.pick} | "
                     f"{'yes' if r.clear else 'tie'} | {r.vs_cluster_mean} |")
    if len(cw):
        L += ["", "## COMET SeqIF overlap proteins", "",
              "The proteins phase 2 can validate on the PsA slides, within each cell type that expresses "
              "them. `rna` is blank when the encoding gene is not on the Xenium panel.", "",
              "| protein | cell type | gene on panel | totalvi | knn_mean | state_mean | state_mean_pred | rna |",
              "|---|---|---|---|---|---|---|---|"]
        f3 = lambda x: "" if pd.isna(x) else f"{x:.3f}"  # noqa: E731
        for _, r in cw.iterrows():
            L.append(f"| {r.protein} | {r.cell_type} | {'yes' if r.rna_on_panel else 'no'} | {f3(r.totalvi)} | "
                     f"{f3(r.knn_mean)} | "
                     f"{f3(r.state_mean)} | {f3(r.state_mean_pred)} | {f3(r.rna)} |")
    L += ["", "Overall Spearman is inflated by cell identity; the within cell type numbers are the headline. "
          "Full tables and the calibration analysis are in `summary.md` and the CSVs below.", "",
          "## Files", ""]
    L += [f"* `{fn}`" for fn in sorted(os.listdir(out)) if fn != "README.md"]
    if a.uns.get("standin_panel"):
        L += ["", "> These results use a stand in gene set, not the Xenium panel."]
    with open(os.path.join(out, "README.md"), "w") as fh:
        fh.write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
