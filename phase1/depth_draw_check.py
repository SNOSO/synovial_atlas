"""Mac debugging, not reported: what calibration option C' (the depth on the protein term drawn from its posterior
at prediction, the observed depth kept on the background) would do to a run's inner validation donors' intervals,
before it is built.

    python phase1/depth_draw_check.py --work work/phase1 --run cvae_fixbg_d24_w256_own0.1 \\
        --reliability results/phase1_cvae/depth_reliability

Per fold, from the fold's model.pt: the prior's draws for each inner validation cell (cvae.predict's draws, the same
generator and order), decoded, and the predictive counts NB(mean, theta) with the run's fitted theta per protein. "now"
is cvae.predict's mean l_c (bg + x), with its NumPy generator in its order, so its coverage reproduces the inner checks'
(results/phase1_cvae/inner_<run>/calibration_inner.csv, the check printed per pair set). The variants keep l_c on the
background and give the protein term its own depth per draw, l_c bg + l_s x: log l_s ~ N(m, s^2), with the depth
reliability r and log l_c's variance V of phase1/depth_reliability.py (reliability_by_pool.csv, per fold and pool):
  - pool: m = c + r (log l_c - c), c the pool's mean of log l_c over the fold's training cells, s^2 = r (1 - r) V;
  - pool and type: the same around the mean of the cell's pool and cell type, with the reliability and variance
    within types;
  - each also as spread only: m = log l_c, the same s, which widens without moving the center.
Reports, per variant: the pairs below 85%, inside and above 95% by interval, expressed and not; the pairs inside by
randomized PIT; overall 90% coverage per fold; for the expressed pairs below 85% now, each one's coverage and the
median width of its intervals against now's, with its protein's theta. With the per sample term (the combined term,
2026-10-30) now's mean is l_c bg + l_c^beta gamma x, with one log gamma per prior draw, cvae.predict's draws, and a
variant's protein term l_s^beta gamma x on the same gamma.
"""
import argparse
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

LO, HI = 0.05, 0.95
VARIANTS = ["now", "pool", "pool, spread only", "pool and type", "pool and type, spread only"]


def counts_and_checks(mean, theta, obs, rng):
    """One NB count per draw (as cvae.predict), then each cell's 90% interval check, interval width and randomized PIT."""
    p = theta[None, None] / (theta[None, None] + mean)
    cnt = rng.negative_binomial(theta[None, None] * np.ones_like(mean), p).astype(np.float64)
    below, equal = (cnt < obs[None]).sum(0), (cnt == obs[None]).sum(0)
    pit = (below + rng.random(obs.shape) * equal) / mean.shape[0]
    lo, hi = np.quantile(cnt, [0.05, 0.95], axis=0, method="inverted_cdf")
    return (obs >= lo) & (obs <= hi), hi - lo, pit


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", required=True)
    ap.add_argument("--scheme", default="donor_k5")
    ap.add_argument("--run", required=True, help="a finished train_cvae.py run (work/<scheme>_<run>/)")
    ap.add_argument("--reliability", required=True, help="phase1/depth_reliability.py's output (one folder, or fold<k>/)")
    ap.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--s-pred", type=int, default=100)
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    import torch
    torch.set_float32_matmul_precision("high")
    run_dir = os.path.join(args.work, f"{args.scheme}_{args.run}")
    _, ck0 = cvae.load(os.path.join(run_dir, f"fold{args.folds[0]}", "model.pt"))
    split = ck0["args"].get("inner_split") or ""
    if split and not os.path.exists(split):
        split = io.in_work(os.path.basename(split), args.work)
    assert ck0["config"].get("fixed_bg"), "written for the fixed background's per fold depth factors"
    a, proteins, genes, inner, ell, _, pools, pool = T.load_inputs(args.work, args.scheme, split, args.folds[0], "fixed")
    data = cvae.Data(a.X.tocsr().astype(np.float32), a.obsm["protein_counts"][proteins].to_numpy(dtype=np.float32),
                     ell, pool, torch.device("cpu"), on_device=False)
    names = a.obs_names.astype(str)
    ct = a.obs["cell_type"].astype(str).to_numpy()
    pool_name = np.asarray(pools)[pool]
    rel = []
    for k in args.folds:
        f = os.path.join(args.reliability, f"fold{k}", "reliability_by_pool.csv")
        rel.append(pd.read_csv(f if os.path.exists(f) else os.path.join(args.reliability, "reliability_by_pool.csv")))
    rel = pd.concat(rel).drop_duplicates(["fold", "pool"])
    rel["pool"] = rel["pool"].astype(str)

    parts = []
    for k in args.folds:
        model, ck = cvae.load(os.path.join(run_dir, f"fold{k}", "model.pt"))
        model.eval()
        seed = int(ck["args"].get("seed", 0))
        ell_k = T.fold_depth(args.work, args.scheme, k, names, split).astype(np.float32)
        data.ell = ell_k
        log_ell = np.log(ell_k.astype(np.float64))
        tr, va, _ = inner_masks(a.obs["sample"], inner, k)
        va_idx = np.flatnonzero(va)
        r_k = rel[rel.fold == k].set_index("pool")
        # centers from the fold's training cells: the pool's mean, and the pool and type's
        c_pool = pd.Series(log_ell[tr]).groupby(pool_name[tr]).mean()
        c_type = pd.Series(log_ell[tr]).groupby([pool_name[tr], ct[tr]]).mean()
        theta = model.theta().detach().numpy()                     # float32, as predict
        gen = torch.Generator().manual_seed(seed)                 # cvae.predict's prior draws
        gen_g = torch.Generator().manual_seed(seed + 11)          # cvae.predict's gamma draws (per sample term)
        beta = model.ell_exponent.detach().numpy().astype(np.float64) if model.n_samples else None
        rng_now = np.random.default_rng(seed)                     # cvae.predict's counts and PIT
        rng_var = {v: np.random.default_rng([seed, 1000 + i]) for i, v in enumerate(VARIANTS[1:])}
        rng_depth = np.random.default_rng([seed, 2000 + k])
        out = {v: {"in90": [], "width": [], "pit": []} for v in VARIANTS}
        with torch.no_grad():
            for b in cvae.batches(va_idx, 1024):
                u, ab, el, pl = data.get(b)
                mu_p, ls_p = model.prior(model.summary(u))
                eps = torch.randn((args.s_pred,) + tuple(mu_p.shape), generator=gen)
                x_t = model.decode(mu_p + torch.exp(ls_p) * eps)                                 # S x n x p
                lg = model.tau() * torch.randn((args.s_pred, len(b)), generator=gen_g) if model.n_samples else None
                now = model.mean(x_t, el, pl, lg).numpy()                                      # float32, as predict
                x = x_t.numpy().astype(np.float64)
                bg = model.bg(pl).numpy().astype(np.float64)                                     # n x p
                obs = ab.numpy().astype(np.float64)
                le = log_ell[b]
                ln = pool_name[b]
                r_p, v_p = r_k.loc[ln, "r_full"].to_numpy(), r_k.loc[ln, "log_ell_sd"].to_numpy() ** 2
                r_t, v_t = r_k.loc[ln, "r_full_within_types"].to_numpy(), r_k.loc[ln, "log_ell_sd_within_types"].to_numpy() ** 2
                cp = c_pool.loc[ln].to_numpy()
                cpt = c_type.reindex(list(zip(ln, ct[b]))).to_numpy()
                cpt = np.where(np.isfinite(cpt), cpt, cp)                # a type absent from the pool's training cells
                xi = rng_depth.standard_normal((args.s_pred, len(b)))
                ell_b = np.exp(le)
                means = {"now": now}
                for v, (m, s) in {"pool": (cp + r_p * (le - cp), np.sqrt(r_p * (1 - r_p) * v_p)),
                                  "pool, spread only": (le, np.sqrt(r_p * (1 - r_p) * v_p)),
                                  "pool and type": (cpt + r_t * (le - cpt), np.sqrt(r_t * (1 - r_t) * v_t)),
                                  "pool and type, spread only": (le, np.sqrt(r_t * (1 - r_t) * v_t))}.items():
                    ell_s = np.exp(m[None, :] + s[None, :] * xi)                                 # S x n
                    prot = (ell_s[:, :, None] * x if beta is None else
                            np.exp(beta[None, None] * np.log(ell_s)[:, :, None] + lg.numpy().astype(np.float64)[:, :, None]) * x)
                    means[v] = ell_b[None, :, None] * bg[None] + prot
                for v in VARIANTS:
                    i90, w, pit = counts_and_checks(means[v], theta, obs, rng_now if v == "now" else rng_var[v])
                    out[v]["in90"].append(i90), out[v]["width"].append(w), out[v]["pit"].append(pit)
        for v in VARIANTS:
            parts.append({"fold": k, "variant": v, "cells": va_idx, "theta": theta,
                          **{key: np.concatenate(val) for key, val in out[v].items()}})
        print(f"fold {k}: {len(va_idx):,} inner validation cells; 90% coverage " + ", ".join(
            f"{v} {np.concatenate(out[v]['in90']).mean():.3f}" for v in VARIANTS), flush=True)

    calib = pd.read_csv(os.path.join(os.path.dirname(HERE), "results", "phase1_cvae", f"inner_{args.run}", "calibration_inner.csv"))
    expressed = calib.set_index(["cell_type", "protein"])["expressed_in_type"]
    rows = []
    for v in VARIANTS:
        ps = [q for q in parts if q["variant"] == v]
        cells = np.concatenate([q["cells"] for q in ps])
        i90, w, pit = (np.concatenate([q[key] for q in ps]) for key in ("in90", "width", "pit"))
        types = ct[cells]
        for t in sorted(set(types)):
            m = types == t
            for j, prot in enumerate(proteins):
                rows.append({"variant": v, "cell_type": t, "protein": prot, "theta": float(ps[0]["theta"][j]),
                             "coverage90": float(i90[m, j].mean()), "median_width90": float(np.median(w[m, j])),
                             "pit_inside": float(((pit[m, j] >= LO) & (pit[m, j] <= HI)).mean())})
    t = pd.DataFrame(rows)
    t["expressed_in_type"] = [bool(expressed.get((a_, b_), False)) for a_, b_ in zip(t.cell_type, t.protein)]
    where = lambda c: np.where(c < 0.85, "below", np.where(c > 0.95, "above", "inside"))
    t["by_interval"], t["by_pit"] = where(t.coverage90), where(t.pit_inside)
    now = t[t.variant == "now"].set_index(["cell_type", "protein"])
    check = (now.coverage90 - calib.set_index(["cell_type", "protein"]).coverage90).abs()
    print(f"now against the inner checks' coverage per pair: largest difference {check.max():.4f}")
    target = now.index[(now.by_interval == "below") & now.expressed_in_type]
    summary = {}
    for v in VARIANTS:
        d = t[t.variant == v].set_index(["cell_type", "protein"])
        e, u = d[d.expressed_in_type], d[~d.expressed_in_type]
        fold_cov = [float(np.concatenate([q["in90"] for q in parts if q["variant"] == v and q["fold"] == k]).mean())
                    for k in args.folds]
        tg = d.loc[target]
        summary[v] = {"expressed_below": int((e.by_interval == "below").sum()), "expressed_inside": int((e.by_interval == "inside").sum()),
                      "expressed_above": int((e.by_interval == "above").sum()),
                      "unexpressed_inside_by_interval": int((u.by_interval == "inside").sum()),
                      "unexpressed_above_by_interval": int((u.by_interval == "above").sum()),
                      "unexpressed_inside_by_pit": int((u.by_pit == "inside").sum()),
                      "coverage90_by_fold": [round(c, 4) for c in fold_cov],
                      "targets_reaching_85": int((tg.coverage90 >= 0.85).sum()), "targets": len(tg),
                      "target_width_ratio_median": float(np.median(tg.median_width90 / now.loc[target].median_width90))}
        s = summary[v]
        print(f"{v}: expressed below/inside/above {s['expressed_below']}/{s['expressed_inside']}/{s['expressed_above']}; "
              f"unexpressed inside/above by interval {s['unexpressed_inside_by_interval']}/{s['unexpressed_above_by_interval']}, "
              f"inside by PIT {s['unexpressed_inside_by_pit']}; coverage by fold {s['coverage90_by_fold']}; the "
              f"{s['targets']} now below reach 85% in {s['targets_reaching_85']} (median width x{s['target_width_ratio_median']:.2f})")
    if args.out:
        os.makedirs(args.out, exist_ok=True)
        t.to_csv(os.path.join(args.out, "pairs.csv"), index=False)
        with open(os.path.join(args.out, "summary.json"), "w") as fh:
            json.dump(summary, fh, indent=1)
        tg = t.set_index(["cell_type", "protein"]).loc[target].reset_index()
        tg.pivot_table(index=["cell_type", "protein", "theta"], columns="variant", values="coverage90").to_csv(
            os.path.join(args.out, "targets_coverage.csv"))


if __name__ == "__main__":
    main()
