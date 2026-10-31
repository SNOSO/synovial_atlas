"""Mac debugging, not reported: three checks before calibration option B, and option E (the prior's SD scaled at
prediction), on a run's inner validation donors, from each fold's model.pt (no retraining).

    python phase1/calibration_probe.py --work work/phase1 --run cvae_fixbg_d24_w256_own0.1 \\
        --reliability <phase1/depth_reliability.py's output> --folds 0 --out <folder>      (one process per fold)
    python phase1/calibration_probe.py --work work/phase1 --run cvae_fixbg_d24_w256_own0.1 --combine --out <folder>

Per inner validation cell, the prior's S draws (cvae.predict's generator and order) decoded, and from them:
  - now: the predictive counts NB(l_c (bg + x), theta) with cvae.predict's NumPy generator in its order, so the
    90% interval checks and randomized PITs are the inner checks' (results/phase1_cvae/inner_<run>/);
  - a model based null for the PIT clustering: one more draw z* from the prior, counts a* ~ NB(l_c (bg + x(z*)),
    theta) in place of the measured ones, and their PITs against now's predictive. A cell's counts then share one z,
    as under a correct model;
  - C' (phase1/depth_draw_check.py): the protein term's depth drawn around the cell's pool and type mean, with the
    depth reliability of phase1/depth_reliability.py, shift and spread, and spread only;
  - E: the prior's SD times k, z = mu + k sd eps on the same eps as now, for each k in --scales.
With the per sample term (the combined term, 2026-10-30) the predictive counts of now, C' and E take one log gamma per
prior draw, cvae.predict's draws, so now still reproduces the inner checks; the model's own counts take one log gamma per
sample, shared by its cells (cvae.draw_log_gamma); and C''s drawn depth enters the protein term as l^beta gamma.
Each fold writes cells.npz (per cell: row, fold, the checks of now, C' and the null) and e_grid.csv (per k, cell type
and protein: cells, inside the 90% interval, randomized PIT inside 0.05 to 0.95). --combine pools the folds and
prints: now against the inner checks; C' on the inner checks' 30 expressed pairs under 85% (the same basis for every
variant); per cell type, the l_c trend of expressed proteins (inner_checks.pit_clustering's high minus low against
log l_c) beside the coverage, now and under C'; the PIT clustering of the model's own counts against the measured
ones; the 30 pairs' misses by inner donor and sample; and E per k, with the smallest k for all cells, and per cell
type, that leaves at most 10 expressed pairs under 85%, and the pass line's other parts at it. It also writes (d) the
donor table, per inner donor (a donor inner in two folds pools both folds' cells), over its cell types with at least 20
inner cells: each pair's shift (median PIT minus 0.5), the mean shift on expressed and on unexpressed proteins, a sign
test on how many of its expressed pairs sit above 0.5 (measured, and on the model's own counts), its pools, disease
groups and median log l_c, and the depth line, a least squares line of the donors' mean shift on their median log l_c
(donors.csv, donor_pairs.csv).
"""
import argparse
import glob
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
from synatlas import cvae, io  # noqa: E402
from synatlas.splits import inner_masks  # noqa: E402
import train_cvae as T  # noqa: E402
import inner_checks as I  # noqa: E402

CPRIME = {"cpt": "C' pool and type", "cpts": "C' pool and type, spread only"}


def nb_counts(mean, theta, rng):
    p = theta[None, None] / (theta[None, None] + mean)
    return rng.negative_binomial(theta[None, None] * np.ones_like(mean), p).astype(np.float64)


def checks(cnt, obs, rng):
    """cvae.predict's randomized PIT (drawn first) and 90% interval check of obs against the S counts cnt."""
    below, equal = (cnt < obs[None]).sum(0), (cnt == obs[None]).sum(0)
    pit = (below + rng.random(obs.shape) * equal) / cnt.shape[0]
    lo, hi = np.quantile(cnt, [0.05, 0.95], axis=0, method="inverted_cdf")
    return (obs >= lo) & (obs <= hi), pit


def run_fold(args, k):
    import torch
    torch.set_float32_matmul_precision("high")
    run_dir = os.path.join(args.work, f"{args.scheme}_{args.run}")
    model, ck = cvae.load(os.path.join(run_dir, f"fold{k}", "model.pt"))
    model.eval()
    split = ck["args"].get("inner_split") or ""
    if split and not os.path.exists(split):
        split = io.in_work(os.path.basename(split), args.work)
    a, proteins, genes, inner, ell, _, pools, pool = T.load_inputs(args.work, args.scheme, split, k, "fixed")
    data = cvae.Data(a.X.tocsr().astype(np.float32), a.obsm["protein_counts"][proteins].to_numpy(dtype=np.float32),
                     ell, pool, torch.device("cpu"), on_device=False)
    names = a.obs_names.astype(str)
    ct = a.obs["cell_type"].astype(str).to_numpy()
    pool_name = np.asarray(pools)[pool]
    seed = int(ck["args"].get("seed", 0))
    ell_k = T.fold_depth(args.work, args.scheme, k, names, split).astype(np.float32)
    data.ell = ell_k
    log_ell = np.log(ell_k.astype(np.float64))
    tr, va, _ = inner_masks(a.obs["sample"], inner, k)
    va_idx = np.flatnonzero(va)
    f = os.path.join(args.reliability, f"fold{k}", "reliability_by_pool.csv")
    rel = pd.read_csv(f if os.path.exists(f) else os.path.join(args.reliability, "reliability_by_pool.csv"))
    rel = rel[rel.fold == k].assign(pool=lambda d: d.pool.astype(str)).set_index("pool")
    c_pool = pd.Series(log_ell[tr]).groupby(pool_name[tr]).mean()
    c_type = pd.Series(log_ell[tr]).groupby([pool_name[tr], ct[tr]]).mean()
    theta = model.theta().detach().numpy()                                   # float32, as predict
    gen = torch.Generator().manual_seed(seed)                                # cvae.predict's prior draws
    rng_now = np.random.default_rng(seed)                                    # cvae.predict's counts and PIT
    gen_null = torch.Generator().manual_seed(seed + 31)
    gen_g = torch.Generator().manual_seed(seed + 11)                         # cvae.predict's gamma draws (per sample term)
    lg_null = cvae.draw_log_gamma(model, a.obs["sample"].astype(str).to_numpy()[va_idx], seed + 33)
    beta = model.ell_exponent.detach().numpy().astype(np.float64) if model.n_samples else None
    rng_null = np.random.default_rng([seed, 3000 + k])
    rng_c = {v: np.random.default_rng([seed, 1002 + i]) for i, v in enumerate(CPRIME)}            # as depth_draw_check.py
    rng_depth = np.random.default_rng([seed, 2000 + k])
    rng_e = {s: np.random.default_rng([seed, 4000 + i]) for i, s in enumerate(args.scales)}
    keep = {key: [] for key in ["in90_now", "pit_now", "pit_null"] + [f"{p}_{v}" for v in CPRIME for p in ("in90", "pit")]}
    e_rows = []
    with torch.no_grad():
        start = 0
        for b in cvae.batches(va_idx, 1024):
            u, ab, el, pl = data.get(b)
            mu_p, ls_p = model.prior(model.summary(u))
            sd_p = torch.exp(ls_p)
            eps = torch.randn((args.s_pred,) + tuple(mu_p.shape), generator=gen)
            x_t = model.decode(mu_p + sd_p * eps)
            obs = ab.numpy().astype(np.float64)
            lg = model.tau() * torch.randn((args.s_pred, len(b)), generator=gen_g) if model.n_samples else None
            cnt = nb_counts(model.mean(x_t, el, pl, lg).numpy(), theta, rng_now)
            i90, pit = checks(cnt, obs, rng_now)
            keep["in90_now"].append(i90), keep["pit_now"].append(pit.astype(np.float32))
            # the model's own counts: one more prior draw per cell, its PITs against now's predictive counts
            z1 = mu_p + sd_p * torch.randn(tuple(mu_p.shape), generator=gen_null)
            g1 = torch.from_numpy(lg_null[start:start + len(b)]) if model.n_samples else None
            start += len(b)
            a1 = nb_counts(model.mean(model.decode(z1), el, pl, g1).numpy()[None], theta, rng_null)[0]
            below, equal = (cnt < a1[None]).sum(0), (cnt == a1[None]).sum(0)
            keep["pit_null"].append(((below + rng_null.random(a1.shape) * equal) / args.s_pred).astype(np.float32))
            # C': the protein term's depth drawn around the pool and type mean
            x = x_t.numpy().astype(np.float64)
            bg = model.bg(pl).numpy().astype(np.float64)
            le, ln = log_ell[b], pool_name[b]
            r_t = rel.loc[ln, "r_full_within_types"].to_numpy()
            v_t = rel.loc[ln, "log_ell_sd_within_types"].to_numpy() ** 2
            cpt = c_type.reindex(list(zip(ln, ct[b]))).to_numpy()
            cpt = np.where(np.isfinite(cpt), cpt, c_pool.loc[ln].to_numpy())
            s = np.sqrt(r_t * (1 - r_t) * v_t)
            xi = rng_depth.standard_normal((args.s_pred, len(b)))
            for v, m in zip(CPRIME, (cpt + r_t * (le - cpt), le)):
                ell_s = np.exp(m[None, :] + s[None, :] * xi)
                prot = (ell_s[:, :, None] * x if beta is None else
                        np.exp(beta[None, None] * np.log(ell_s)[:, :, None] + lg.numpy().astype(np.float64)[:, :, None]) * x)
                i90c, pitc = checks(nb_counts(np.exp(le)[None, :, None] * bg[None] + prot, theta, rng_c[v]), obs, rng_c[v])
                keep[f"in90_{v}"].append(i90c), keep[f"pit_{v}"].append(pitc.astype(np.float32))
            # E: the prior's SD times k, on the same draws
            for sc in args.scales:
                xk = model.decode(mu_p + sc * sd_p * eps)
                i90e, pite = checks(nb_counts(model.mean(xk, el, pl, lg).numpy(), theta, rng_e[sc]), obs, rng_e[sc])
                types = ct[b]
                for t in np.unique(types):
                    m = types == t
                    pin = (pite[m] >= I.LO) & (pite[m] <= I.HI)
                    e_rows.append(pd.DataFrame({"fold": k, "scale": sc, "cell_type": t, "protein": proteins,
                                                "cells": int(m.sum()), "in90": i90e[m].sum(0), "pit_inside": pin.sum(0)}))
    os.makedirs(args.out, exist_ok=True)
    np.savez_compressed(os.path.join(args.out, f"fold{k}_cells.npz"), row=va_idx, fold=np.full(len(va_idx), k),
                        log_ell=log_ell[va_idx], **{key: np.concatenate(val) for key, val in keep.items()})
    pd.concat(e_rows).groupby(["fold", "scale", "cell_type", "protein"], as_index=False).sum().to_csv(
        os.path.join(args.out, f"fold{k}_e_grid.csv"), index=False)
    print(f"fold {k}: {len(va_idx):,} inner validation cells; now's 90% coverage {np.concatenate(keep['in90_now']).mean():.3f}",
          flush=True)


def donor_pairs(pit, ct, donor, proteins, expressed, target, min_cells=20):
    """Per donor and cell type with at least min_cells cells, per protein: the median PIT minus 0.5 (the shift), the shares
    of PITs above 0.95 and below 0.05, whether the type expresses the protein, and whether the pair is one of the 30."""
    rows = []
    for (dn, t), idx in pd.Series(np.arange(len(ct))).groupby([donor, ct]):
        if len(idx) < min_cells:
            continue
        P = pit[idx.to_numpy()]
        rows.append(pd.DataFrame({"donor": dn, "cell_type": t, "protein": proteins, "cells": len(idx),
                                  "expressed": [bool(expressed.loc[(t, p)]) for p in proteins],
                                  "in_30": [(t, p) in target for p in proteins], "median_pit": np.median(P, axis=0),
                                  "high": (P > 0.95).mean(0), "low": (P < 0.05).mean(0)}))
    dp = pd.concat(rows, ignore_index=True)
    dp["shift"] = dp.median_pit - 0.5
    return dp


def sign_test(dp):
    """Per donor, over its expressed pairs: how many, the share and mean of their shifts above 0, and a two sided sign
    test of the count above against half."""
    from scipy.stats import binomtest
    per = dp[dp.expressed].groupby("donor").agg(pairs=("shift", "size"), share_above=("shift", lambda s: float((s > 0).mean())),
                                                mean_shift=("shift", "mean"), mean_high=("high", "mean"), mean_low=("low", "mean"))
    per["p_sign"] = [binomtest(int(round(r.share_above * r.pairs)), int(r.pairs), 0.5).pvalue for r in per.itertuples()]
    return per


def donor_table(args, cat, obs, proteins, alpine, target):
    """(d) The donor table and the depth line (the module's docstring), printed with the numbers the record cites."""
    from scipy.stats import spearmanr
    row = cat["row"]
    o = obs.iloc[row].reset_index(drop=True).assign(fold=cat["fold"], log_ell=cat["log_ell"])
    ct, donor = o.cell_type.to_numpy(), o.donor.to_numpy()
    expressed = alpine.expressed_in_type
    dp = donor_pairs(cat["pit_now"].astype(np.float64), ct, donor, proteins, expressed, set(target))
    null = sign_test(donor_pairs(cat["pit_null"].astype(np.float64), ct, donor, proteins, expressed, set(target)))
    meta = o.groupby("donor").agg(pools=("sequencing_pool", lambda s: ";".join(sorted(set(s)))),
                                  stratum=("stratum", lambda s: ";".join(sorted(set(s)))), samples=("sample", "nunique"),
                                  folds=("fold", lambda s: ";".join(map(str, sorted(set(s))))), inner_cells=("cell_type", "size"),
                                  median_log_ell=("log_ell", "median"))
    per = sign_test(dp)
    t30 = dp[dp.expressed & dp.in_30].assign(extremes=lambda d: d.high + d.low).groupby("donor").agg(
        pairs_30=("shift", "size"), share_above_30=("shift", lambda s: float((s > 0).mean())), pit_extremes_30=("extremes", "mean"))
    out = meta.join(per).join(t30).join(dp[~dp.expressed].groupby("donor")["shift"].mean().rename("unexpressed_mean_shift"))
    c = out.dropna(subset=["mean_shift"])
    slope, intercept = np.polyfit(c.median_log_ell, c.mean_shift, 1)
    out["depth_line"] = intercept + slope * out.median_log_ell
    out["from_depth_line"] = out.mean_shift - out.depth_line
    c = out.dropna(subset=["mean_shift"])
    out.sort_values("pit_extremes_30", ascending=False).to_csv(os.path.join(args.out, "donors.csv"))
    dp.to_csv(os.path.join(args.out, "donor_pairs.csv"), index=False)
    print(f"\n(d) inner donors ({len(c)}), over their cell types with at least 20 inner cells")
    print(f"sign test p < 0.01 on the expressed pairs: {int((c.p_sign < 0.01).sum())} of {len(c)} donors; on the model's own "
          f"counts {int((null.p_sign < 0.01).sum())} of {len(null)}; at least 75% of the pairs on one side: "
          f"{int(((c.share_above >= 0.75) | (c.share_above <= 0.25)).sum())}")
    print(f"SD of the donors' mean shift: expressed {c.mean_shift.std():.3f} (the model's own counts {null.mean_shift.std():.3f}), "
          f"unexpressed {c.unexpressed_mean_shift.std():.3f}")
    print(f"Spearman, mean shift against median log l_c: {spearmanr(c.mean_shift, c.median_log_ell).statistic:.3f}")
    resid_sd = float(np.sqrt((c.from_depth_line ** 2).sum() / (len(c) - 2)))
    print(f"depth line, least squares over the {len(c)} donors: mean shift = {intercept:+.3f} {slope:+.3f} x median log l_c "
          f"(residual SD {resid_sd:.3f})")
    top = c.sort_values("mean_shift", ascending=False).head(3)
    print("the three largest shifts:")
    print(top.assign(line_share=top.depth_line / top.mean_shift)[["pools", "stratum", "median_log_ell", "mean_shift",
                                                                   "unexpressed_mean_shift", "depth_line", "line_share",
                                                                   "from_depth_line"]].round(3).to_string())
    pools = c.groupby("pools").mean_shift.agg(["size", "min", "max"])
    rest = c[~c.index.isin(top.index)].groupby("pools").mean_shift.agg(["size", "min", "max"])
    print("mean shift by pool, all donors and without the three largest:")
    print(pools.join(rest, rsuffix=" without the three").round(3).to_string())
    print("the largest departures from the depth line:")
    print(c.reindex(c.from_depth_line.abs().sort_values(ascending=False).index)[
        ["pools", "median_log_ell", "mean_shift", "depth_line", "from_depth_line"]].head(8).round(3).to_string())


def combine(args):
    import anndata as ad
    a = ad.read_h5ad(os.path.join(args.work, "ref_panel.h5ad"), backed="r")
    proteins = list(a.obsm["protein_counts"].columns)
    obs = a.obs[["cell_type", "donor", "sample", "stratum", "sequencing_pool"]].astype(str).reset_index(drop=True)
    clr = np.asarray(a.obsm["protein_clr"][proteins], dtype=np.float64)
    a.file.close()
    parts = [dict(np.load(f)) for f in sorted(glob.glob(os.path.join(args.out, "fold*_cells.npz")))]
    cat = {key: np.concatenate([p[key] for p in parts]) for key in parts[0]}
    row = cat["row"]
    ct = obs.cell_type.to_numpy()[row]
    expr = I.expressed_in_type(clr[row], ct, proteins)
    calib = pd.read_csv(os.path.join(os.path.dirname(HERE), "results", "phase1_cvae", f"inner_{args.run}", "calibration_inner.csv"))
    alpine = calib.set_index(["cell_type", "protein"])
    target = alpine.index[(alpine.coverage90 < 0.85) & alpine.expressed_in_type]
    report = {}

    def pairs(in90, pit):
        rows = []
        for t in np.unique(ct):
            m = ct == t
            for j, p in enumerate(proteins):
                x = pit[m, j]
                rows.append({"cell_type": t, "protein": p, "expressed": bool(expr.loc[t, p]), "cells": int(m.sum()),
                             "coverage90": float(in90[m, j].mean()), "pit_inside": float(((x >= I.LO) & (x <= I.HI)).mean())})
        return pd.DataFrame(rows).set_index(["cell_type", "protein"])

    def line(d):
        e, u = d[d.expressed], d[~d.expressed]
        return {"expressed_below_85": int((e.coverage90 < 0.85).sum()), "expressed_above_95": int((e.coverage90 > 0.95).sum()),
                "unexpressed_inside_by_pit": int(u.pit_inside.between(0.85, 0.95).sum()),
                "of_the_30_at_or_above_85": int((d.loc[target].coverage90 >= 0.85).sum())}

    folds = cat["fold"]
    per = {"now": pairs(cat["in90_now"], cat["pit_now"])}
    for v, name in CPRIME.items():
        per[name] = pairs(cat[f"in90_{v}"], cat[f"pit_{v}"])
    key_of = {"now": "now", **{name: v for v, name in CPRIME.items()}}
    diff = (per["now"].coverage90 - alpine.coverage90).abs()
    print(f"now against the inner checks' coverage per pair: largest difference {diff.max():.4f}; the 30 pairs are the inner "
          f"checks' expressed pairs under 85% ({len(target)})")
    for v, d in per.items():
        fc = [float(cat[f"in90_{key_of[v]}"][folds == k].mean()) for k in np.unique(folds)]
        report[v] = {**line(d), "coverage90_by_fold": [round(c, 4) for c in fc]}
        print(f"{v}: {report[v]}")

    # (a) the l_c trend of expressed proteins, per type, beside the coverage; (b) the model's own counts
    clus = {}
    for name, key in [("measured, now", "pit_now"), ("model's own counts", "pit_null")] + [(f"measured, {n}", f"pit_{v}") for v, n in CPRIME.items()]:
        clus[name] = pd.concat([I.pit_clustering(cat[key].astype(np.float64), ct, cat["log_ell"], None).assign(proteins="all"),
                                I.pit_clustering(cat[key].astype(np.float64), ct, cat["log_ell"], expr).assign(proteins="expressed")])
    trend = pd.DataFrame({name: c[c.proteins == "expressed"].set_index("cell_type").spearman_high_minus_low_vs_log_ell
                          for name, c in clus.items()})
    below = pd.DataFrame({v: [int(((d.loc[t].coverage90 < 0.85) & d.loc[t].expressed).sum()) for t in trend.index[:-1]] + [None]
                          for v, d in per.items()}, index=trend.index)
    print("\n(a) expressed proteins: Spearman of each cell's high minus low extremes with log l_c, per type, and the type's "
          "expressed pairs under 85%")
    print(pd.concat([trend.round(3), below.add_prefix("under 85%: ")], axis=1).to_string())
    print("\n(b) PIT clustering, measured counts against the model's own (ratios to the shuffle null)")
    for prot in ("all", "expressed"):
        rows = {}
        for name in ("measured, now", "model's own counts"):
            c = clus[name][clus[name].proteins == prot].set_index("cell_type")
            rows[f"{name}: same side"] = c.same_side_ratio
            rows[f"{name}: opposite"] = c.opposite_ratio
        print(f"proteins: {prot}")
        print(pd.DataFrame(rows).round(2).to_string())

    # (c) the 30 pairs' misses by inner donor and sample
    donor, sample = obs.donor.to_numpy()[row], obs["sample"].to_numpy()[row]
    rows = []
    for t, p in target:
        m = ct == t
        j = proteins.index(p)
        miss = ~cat["in90_now"][m, j]
        d = pd.DataFrame({"donor": donor[m], "sample": sample[m], "miss": miss})
        g = d.groupby("donor").agg(cells=("miss", "size"), misses=("miss", "sum"))
        g = g[g.cells >= 20]
        g["coverage"] = 1 - g.misses / g.cells
        top2 = g.sort_values("misses", ascending=False).head(2)
        rows.append({"cell_type": t, "protein": p, "donors": len(g), "donors_under_85": int((g.coverage < 0.85).sum()),
                     "donor_coverage_min": g.coverage.min(), "donor_coverage_median": g.coverage.median(),
                     "top2_share_of_misses": top2.misses.sum() / g.misses.sum(), "top2_share_of_cells": top2.cells.sum() / g.cells.sum(),
                     "top2_donors": "; ".join(top2.index), "samples": d["sample"].nunique()})
    don = pd.DataFrame(rows)
    print("\n(c) the 30 pairs, now: misses by inner donor (donors with at least 20 cells of the type)")
    print(don.round(3).to_string(index=False))
    don.to_csv(os.path.join(args.out, "misses_by_donor.csv"), index=False)
    worst = {}
    for t, p in target:
        m = ct == t
        dd = pd.DataFrame({"donor": donor[m], "miss": ~cat["in90_now"][m, proteins.index(p)]}).groupby("donor").miss.agg(["size", "mean"])
        for dn, r_ in dd[dd["size"] >= 20].iterrows():
            worst.setdefault(dn, []).append(r_["mean"])
    w = pd.Series({dn: np.mean(v) for dn, v in worst.items()}).sort_values(ascending=False)
    print("donors' mean miss rate over the 30 pairs (0.10 when calibrated), highest first:")
    print(w.round(3).head(10).to_string())
    donor_table(args, cat, obs, proteins, alpine, target)

    # E: the prior's SD times k
    eg = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(args.out, "fold*_e_grid.csv")))])
    eg = eg.groupby(["scale", "cell_type", "protein"], as_index=False)[["cells", "in90", "pit_inside"]].sum()
    eg["coverage90"], eg["pit_share"] = eg.in90 / eg.cells, eg.pit_inside / eg.cells
    eg["expressed"] = [bool(expr.loc[t, p]) for t, p in zip(eg.cell_type, eg.protein)]
    fold_e = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(args.out, "fold*_e_grid.csv")))])

    def guards(sel):
        """sel: per cell type, its scale. The pass line's parts with each type at its own scale."""
        d = pd.concat([eg[(eg.cell_type == t) & (eg.scale == s)] for t, s in sel.items()])
        e, u = d[d.expressed], d[~d.expressed]
        fe = pd.concat([fold_e[(fold_e.cell_type == t) & (fold_e.scale == s)] for t, s in sel.items()])
        fc = fe.groupby("fold").apply(lambda g: g.in90.sum() / (g.cells.sum()), include_groups=False)
        return {"expressed_below_85": int((e.coverage90 < 0.85).sum()), "expressed_above_95": int((e.coverage90 > 0.95).sum()),
                "unexpressed_inside_by_pit": int(u.pit_share.between(0.85, 0.95).sum()),
                "coverage90_by_fold": [round(float(c), 4) for c in fc]}

    types = sorted(eg.cell_type.unique())
    print("\nE, one scale for all cells:")
    for s in sorted(eg.scale.unique()):
        print(f"  k {s}: {guards({t: s for t in types})}")
    ok = [s for s in sorted(eg.scale.unique()) if guards({t: s for t in types})["expressed_below_85"] <= 10]
    report["E_one_scale"] = {"smallest_scale": ok[0] if ok else None, **(guards({t: ok[0] for t in types}) if ok else {})}
    per_type = {}
    for t in types:
        need = [s for s in sorted(eg.scale.unique())
                if ((eg.cell_type == t) & (eg.scale == s) & eg.expressed & (eg.coverage90 < 0.85)).sum() == 0]
        per_type[t] = need[0] if need else max(eg.scale)
    report["E_per_type"] = {"scales": per_type, **guards(per_type)}
    print(f"E, one scale per type (the smallest with none of the type's expressed pairs under 85%): {report['E_per_type']}")
    print(f"E, the smallest one scale with at most 10 expressed pairs under 85%: {report['E_one_scale']}")
    with open(os.path.join(args.out, "summary.json"), "w") as fh:
        json.dump(report, fh, indent=1, default=str)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", required=True)
    ap.add_argument("--scheme", default="donor_k5")
    ap.add_argument("--run", required=True)
    ap.add_argument("--reliability", default="")
    ap.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--scales", type=float, nargs="+", default=[1.0, 1.1, 1.2, 1.3, 1.4, 1.5, 1.75, 2.0, 2.5])
    ap.add_argument("--s-pred", type=int, default=100)
    ap.add_argument("--combine", action="store_true")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    if args.combine:
        combine(args)
    else:
        for k in args.folds:
            run_fold(args, k)


if __name__ == "__main__":
    main()
