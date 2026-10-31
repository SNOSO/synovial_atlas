"""Mac debugging (2026-10-31), not a reported number: each inner validation sample's maximum likelihood log gamma with z
from the prior, against the fold's tau. tau is fitted on training samples, whose cells' z comes from the helper, which
sees their protein, so part of a sample's shift may sit in z rather than in gamma; a new sample's z comes from the
prior, so its shift would show in full here.

    python phase1/inner_log_gamma_check.py --work work/phase1 --run cvae_fixbg_combc_d24_w256_own0.1 --out <folder>

For each fold and each of its inner validation samples, the sample's log likelihood as a function of one log gamma g
shared by all its cells,
    L(g) = sum over its cells of log mean_s prod_i NB(a_ci | l_c bg_i + l_c^beta_i e^g x_i(z_cs), theta_i),
with z_cs the run's prior draws as cvae.predict draws them (the run's seed, --s-pred per cell, the inner cells in the
inner checks' order), over at most --max-cells of the sample's inner cells (a seeded draw), on a grid of g from -3
to 3 in steps of 0.05 and then in steps of 0.005 around the best. Its argmax is the sample's maximum likelihood log
gamma with z from the prior, and a parabola through the best fine grid point and its neighbors gives a standard error.
Per fold: the mean, SD (ddof 0) and root mean square of these over the fold's inner samples, against the fold's tau
(the training samples' centered SD at the kept epoch). Beside them, the same estimate on the model's own counts for
the same cells (cvae.simulate on the inner checks' null seed, one prior draw per cell and one log gamma per sample
from N(0, tau^2)), whose true log gamma is known: with finite prior draws a cell's log mean is led by its best draws,
so the estimate can be biased or spread even when the model is right, and the null shows by how much. --exclude
CSV (columns fold and cell, as phase1/tail_cells_check.py writes) leaves those cells out after the seeded draw, so
every other cell is the same as without it (for reading only). Writes
<out>/inner_log_gamma.csv (per fold and sample) and <out>/summary.csv (per fold and pooled), and prints both; nothing is
written into the run's fold folders.
"""
import argparse
import os
import sys
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
from synatlas import cvae, io  # noqa: E402
from synatlas.splits import inner_masks  # noqa: E402
import train_cvae as T  # noqa: E402

COARSE = np.round(np.arange(-3.0, 3.0 + 1e-9, 0.05), 6)
FINE = np.round(np.arange(-0.05, 0.05 + 1e-9, 0.005), 6)


def profile(model, b, s, a, grid, chunk=256):
    """L(g) on the grid, up to a constant: per cell the log mean over draws of the product over proteins of the NB terms
    that depend on g (b: cells x proteins, s: draws x cells x proteins, a: cells x proteins)."""
    import torch
    th = model.theta()
    out = torch.zeros(len(grid), dtype=torch.float64)
    for j, g in enumerate(grid):
        tot = 0.0
        for c0 in range(0, a.shape[0], chunk):
            sl = slice(c0, c0 + chunk)
            mu = b[sl] + s[:, sl] * float(np.exp(g))
            ll = (a[sl] * torch.log(mu + 1e-8) - (a[sl] + th) * torch.log(th + mu + 1e-8)).sum(-1)    # draws x cells
            tot += float((torch.logsumexp(ll, 0) - np.log(ll.shape[0])).cpu().double().sum())
        out[j] = tot
    return out.numpy()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", required=True)
    ap.add_argument("--scheme", default="donor_k5")
    ap.add_argument("--run", required=True)
    ap.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--s-pred", type=int, default=100)
    ap.add_argument("--max-cells", type=int, default=2000)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--exclude", default="", help="CSV of fold and cell: cells left out after the seeded draw")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    excluded = pd.read_csv(args.exclude) if args.exclude else pd.DataFrame(columns=["fold", "cell"])
    import torch
    torch.set_float32_matmul_precision("high")
    dev = T.pick_device(args.device)
    run_dir = os.path.join(args.work, f"{args.scheme}_{args.run}")
    os.makedirs(args.out, exist_ok=True)
    _, ck0 = cvae.load(os.path.join(run_dir, f"fold{args.folds[0]}", "model.pt"))
    if not ck0["config"].get("n_samples"):
        raise SystemExit(f"{args.run} has no per sample term")
    split = ck0["args"].get("inner_split") or ""
    if split and not os.path.exists(split):
        split = io.in_work(os.path.basename(split), args.work)
    a, proteins, genes, inner, ell, _, pools, pool = T.load_inputs(args.work, args.scheme, split, args.folds[0], "fixed")
    sample, donor = a.obs["sample"].astype(str).to_numpy(), a.obs["donor"].astype(str).to_numpy()
    data = cvae.Data(a.X.tocsr().astype(np.float32), a.obsm["protein_counts"][proteins].to_numpy(dtype=np.float32),
                     ell, pool, dev)
    T.log(f"{args.run}: folds {args.folds}, {args.s_pred} prior draws per cell, at most {args.max_cells:,} cells per "
          f"sample, device {dev}; batches: {data.path()}")
    rows, summ = [], []
    for k in args.folds:
        t0 = time.time()
        model, ck = cvae.load(os.path.join(run_dir, f"fold{k}", "model.pt"))
        model = model.to(dev).eval()
        seed = int(ck["args"].get("seed", 0))
        data.ell = T.fold_depth(args.work, args.scheme, k, a.obs_names.astype(str), split).astype(np.float32)
        va = np.flatnonzero(inner_masks(a.obs["sample"], inner, k)[1])
        keep = np.zeros(len(va), dtype=bool)                     # at most max_cells per sample, a seeded draw
        for j, sm in enumerate(sorted(set(sample[va]))):
            pos = np.flatnonzero(sample[va] == sm)
            if len(pos) > args.max_cells:
                pos = np.random.default_rng([seed, k, j]).choice(pos, args.max_cells, replace=False)
            keep[pos] = True
        out_k = set(excluded.cell[excluded.fold == k].astype(str))
        if out_k:
            keep &= ~np.isin(a.obs_names[va].astype(str), list(out_k))
        null, lg_null = cvae.simulate(model, data, va, sample[va], seed=seed + 31)     # the inner checks' null
        null_t = torch.from_numpy(null[keep].astype(np.float32)).to(dev)
        gen = torch.Generator().manual_seed(seed)                 # the prior draws as cvae.predict draws them
        bs, ss, aa, start = [], [], [], 0
        with torch.no_grad():
            for b in cvae.batches(va, 1024):
                u, cnt, l, pl = data.get(b)
                mu_p, ls_p = model.prior(model.summary(u))
                eps = torch.randn((args.s_pred,) + tuple(mu_p.shape), generator=gen).to(dev)
                m = torch.from_numpy(keep[start:start + len(b)]).to(dev)
                start += len(b)
                if not bool(m.any()):
                    continue
                x = model.decode(mu_p[m] + torch.exp(ls_p[m]) * eps[:, m])
                bs.append(l[m, None] * model.bg(pl[m]))
                ss.append(torch.exp(model.ell_exponent * torch.log(l[m])[:, None]) * x)
                aa.append(cnt[m])
            b_all, s_all, a_all = torch.cat(bs), torch.cat(ss, 1), torch.cat(aa)
            smp, lg_keep = sample[va][keep], lg_null[keep]

            def ml(counts, c):
                """The grid's maximum likelihood log gamma for the cells c, its standard error and whether the coarse
                grid's best sat at its edge."""
                bb, sv, av = b_all[c], s_all[:, c], counts[c]
                g1 = COARSE[int(np.argmax(profile(model, bb, sv, av, COARSE)))]
                fine = np.round(g1 + FINE, 6)
                lf = profile(model, bb, sv, av, fine)
                i = int(np.argmax(lf))
                se = np.nan
                if 0 < i < len(fine) - 1:
                    curv = (lf[i + 1] - 2 * lf[i] + lf[i - 1]) / (fine[1] - fine[0]) ** 2
                    se = float(1 / np.sqrt(-curv)) if curv < 0 else np.nan
                return float(fine[i]), se, bool(abs(g1) >= 3.0 - 1e-9)

            for sm in sorted(set(smp)):
                pos = np.flatnonzero(smp == sm)
                c = torch.from_numpy(pos).to(dev)
                g, se, edge = ml(a_all, c)
                g0, se0, edge0 = ml(null_t, c)
                rows.append({"fold": k, "sample": sm, "donor": donor[va][keep][pos[0]],
                             "inner_cells": int((sample[va] == sm).sum()), "cells_used": len(pos), "ml_log_gamma": g,
                             "se": se, "at_grid_edge": edge, "null_true_log_gamma": float(lg_keep[pos[0]]),
                             "null_ml_log_gamma": g0, "null_se": se0, "null_at_grid_edge": edge0})
        tau = float(model.tau())
        f = pd.DataFrame([r for r in rows if r["fold"] == k])
        v, v0, tr = f.ml_log_gamma.to_numpy(), f.null_ml_log_gamma.to_numpy(), f.null_true_log_gamma.to_numpy()
        summ.append({"fold": k, "inner_samples": len(v), "mean": float(v.mean()), "sd": float(v.std()),
                     "root_mean_square": float(np.sqrt((v ** 2).mean())), "tau": tau,
                     "training_centered_sd": float(model.sample_log_gamma().detach().cpu().std(unbiased=False)),
                     "null_true_sd": float(tr.std()), "null_ml_sd": float(v0.std()),
                     "null_ml_minus_true_mean": float((v0 - tr).mean()), "null_ml_minus_true_sd": float((v0 - tr).std())})
        T.log(f"fold {k}: {len(v)} inner samples, ML log gamma {v.min():+.3f} to {v.max():+.3f} (mean {v.mean():+.3f}, SD "
              f"{v.std():.3f}) against tau {tau:.3f}; on the model's own counts, estimate minus truth {(v0 - tr).mean():+.3f} "
              f"(SD {(v0 - tr).std():.3f}) ({time.time() - t0:.0f}s)")
    t, s = pd.DataFrame(rows), pd.DataFrame(summ)
    v, v0, tr = t.ml_log_gamma.to_numpy(), t.null_ml_log_gamma.to_numpy(), t.null_true_log_gamma.to_numpy()
    s = pd.concat([s, pd.DataFrame([{"fold": "pooled", "inner_samples": len(v), "mean": float(v.mean()),
                                     "sd": float(v.std()), "root_mean_square": float(np.sqrt((v ** 2).mean())),
                                     "tau": float(s.tau.mean()), "training_centered_sd": float(s.training_centered_sd.mean()),
                                     "null_true_sd": float(tr.std()), "null_ml_sd": float(v0.std()),
                                     "null_ml_minus_true_mean": float((v0 - tr).mean()),
                                     "null_ml_minus_true_sd": float((v0 - tr).std())}])], ignore_index=True)
    t.to_csv(os.path.join(args.out, "inner_log_gamma.csv"), index=False)
    s.to_csv(os.path.join(args.out, "summary.csv"), index=False)
    print(t.round(4).to_string(index=False))
    print(s.round(4).to_string(index=False))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
