"""Mac debugging, not reported: the integral over log gamma in the combined term's scores (cvae.log_integral_gamma, adaptive
Gauss-Hermite inside each draw) against a fine grid, beside plain Gauss-Hermite on the prior and gamma sampled from its prior,
as the scores did before 2026-10-30.

    python phase1/gamma_integral_check.py --toy
    python phase1/gamma_integral_check.py --work work/phase1 --run cvae_fixbg_d24_w256_own0.1 --fold 0 --cells 3000

--toy: ADT like counts, 2,000 cells by 46 proteins (backgrounds 0.3 to 15 counts, about 10 proteins per cell expressed at 80
to 900 counts and the rest at 0 to 3, a cell scale with SD 0.3 on the log scale, dispersions 4 to 30), each cell's counts drawn
at its own gamma from N(0, tau^2), for tau 0.1, 0.2, 0.3 and 0.5, in float64. Per cell, against the integral on a 30,001 point
grid over log gamma from -3 to 3: adaptive Gauss-Hermite with 5, 7, 9 and 15 nodes, and 9 in float32; plain Gauss-Hermite with
9 nodes placed on the prior; and the log mean likelihood over 32 draws of gamma from N(0, tau^2).

Real counts (--run): a seeded sample of --cells of the fold's inner validation cells, their measured counts and the fold's
depth factors, with a run's weights (a run without the term) and the term added untrained, beta_i = 1 and tau set by hand to
each of --taus. The importance weighted score on --draws helper draws, as CVAE.evaluate computes it with gamma integrated
inside each draw, against the same score with gamma sampled once per helper draw from N(0, tau^2), the scores' earlier
code; and, for the first 100 cells, each draw's integral against a 12,001 point grid over log gamma from -3 to 3, in float64.
"""
import argparse
import math
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
from synatlas import cvae, io  # noqa: E402
from synatlas.splits import inner_masks  # noqa: E402
import train_cvae as T  # noqa: E402

F64 = torch.float64


def grid_integral(a, b, s, theta, tau, lo=-3.0, hi=3.0, m=30001, chunk=100):
    """log of the integral over g ~ N(0, tau^2) of prod_i NB(a_i | b_i + s_i e^g, theta_i), per cell, on a grid (float64)."""
    g = torch.linspace(lo, hi, m, dtype=F64)
    out = []
    for c in range(0, len(a), chunk):
        sl = slice(c, c + chunk)
        f = cvae.nb_logpmf(a[None, sl], b[None, sl] + s[None, sl] * torch.exp(g)[:, None, None], theta).sum(-1)
        f = f - 0.5 * (g[:, None] / tau) ** 2 - math.log(tau) - 0.5 * math.log(2 * math.pi)
        out.append(torch.logsumexp(f, 0) + math.log(float(g[1] - g[0])))
    return torch.cat(out)


def toy():
    rng = np.random.default_rng(0)
    n, p = 2000, 46
    theta = torch.tensor(rng.uniform(4, 30, p))
    b = torch.tensor(rng.uniform(0.3, 15, (n, p)))
    expressed = rng.random((n, p)) < 10 / 46
    s = torch.tensor(np.where(expressed, rng.uniform(80, 900, (n, p)), rng.uniform(0, 3, (n, p))) * np.exp(rng.normal(0, 0.3, (n, 1))))
    th = theta.numpy()[None]
    for tau in (0.1, 0.2, 0.3, 0.5):
        gs = torch.tensor(rng.normal(0, tau, n))
        mu = (b + s * torch.exp(gs)[:, None]).numpy()
        a = torch.tensor(rng.negative_binomial(th * np.ones_like(mu), th / (th + mu)).astype(float))
        ref = grid_integral(a, b, s, theta, tau)
        row = [f"tau {tau}:"]
        for J in (5, 7, 9, 15):
            row.append(f"AGH {J} max {float((cvae.log_integral_gamma(a, b, s, theta, tau, n_nodes=J) - ref).abs().max()):.1e}")
        e32 = (cvae.log_integral_gamma(a.float(), b.float(), s.float(), theta.float(), tau).double() - ref).abs()
        row.append(f"AGH 9 float32 max {float(e32.max()):.1e} mean {float(e32.mean()):.1e}")
        t, w = np.polynomial.hermite.hermgauss(9)
        plain = torch.logsumexp(torch.stack([cvae.nb_logpmf(a, b + s * math.exp(math.sqrt(2) * tau * tj), theta).sum(-1)
                                             + math.log(wj / math.sqrt(math.pi)) for tj, wj in zip(t, w)]), 0)
        row.append(f"plain GH 9 on the prior: mean {float((plain - ref).mean()):+.3f}, worst {float((plain - ref).abs().max()):.2f}")
        G = torch.tensor(rng.normal(0, tau, (32, n)))
        samp = torch.logsumexp(cvae.nb_logpmf(a[None], b[None] + s[None] * torch.exp(G)[..., None], theta).sum(-1), 0) - math.log(32)
        row.append(f"sampled 32: mean {float((samp - ref).mean()):+.3f} (SD over cells {float((samp - ref).std()):.3f})")
        print("  ".join(row), flush=True)


def real(args):
    run_dir = os.path.join(args.work, f"{args.scheme}_{args.run}")
    base, ck = cvae.load(os.path.join(run_dir, f"fold{args.fold}", "model.pt"))
    assert not base.n_samples, "the check adds the term to a run without it"
    split = ck["args"].get("inner_split") or ""
    if split and not os.path.exists(split):
        split = io.in_work(os.path.basename(split), args.work)
    a_, prots, genes, inner, ell, _, pools, pool = T.load_inputs(args.work, args.scheme, split, args.fold, "fixed")
    data = cvae.Data(a_.X.tocsr().astype(np.float32), a_.obsm["protein_counts"][prots].to_numpy(np.float32), ell, pool,
                     torch.device("cpu"))
    va = np.flatnonzero(inner_masks(a_.obs["sample"], inner, args.fold)[1])
    cells = np.sort(np.random.default_rng(0).choice(va, min(args.cells, len(va)), replace=False))
    comb = cvae.CVAE(**{**ck["config"], "n_samples": 1})                 # beta_i starts at 1; the one gamma is never used
    comb.load_state_dict(base.state_dict(), strict=False)
    comb.eval()
    K = args.draws
    for tau in args.taus:
        with torch.no_grad():
            comb.log_tau.fill_(math.log(tau))
        gen, gen_g = torch.Generator().manual_seed(1), torch.Generator().manual_seed(2)
        agh, samp, err, secs = [], [], [], [0.0, 0.0]
        with torch.no_grad():
            for c in range(0, len(cells), 500):
                b = cells[c:c + 500]
                u, a, el, pl = data.get(b)
                mu_p, ls_p = comb.prior(comb.summary(u))
                mu_q, ls_q = comb.posterior(u, torch.log1p(a / el[:, None]))
                ek = torch.randn((K,) + tuple(mu_q.shape), generator=gen)
                zk = mu_q + torch.exp(ls_q) * ek
                lp = (-0.5 * (((zk - mu_p) / torch.exp(ls_p)) ** 2) - ls_p).sum(-1)
                lq = (-0.5 * ek ** 2 - ls_q).sum(-1)
                x = comb.decode(zk)
                t0 = time.time()
                L = comb.loglik_gamma(a, x, el, pl)
                secs[0] += time.time() - t0
                t0 = time.time()
                Ls = comb.loglik(a, x, el, pl, tau * torch.randn((K, len(b)), generator=gen_g))
                secs[1] += time.time() - t0
                agh.append(torch.logsumexp(L + lp - lq, 0) - math.log(K))
                samp.append(torch.logsumexp(Ls + lp - lq, 0) - math.log(K))
                if c == 0:
                    g = torch.linspace(-3, 3, 12001, dtype=F64)
                    bb = (el[:100, None] * comb.bg(pl[:100])).double()
                    ss = (torch.exp(comb.ell_exponent * torch.log(el[:100])[:, None]) * x[:, :100]).double()
                    th, aa = comb.theta().double(), a[:100].double()
                    for k in range(K):
                        f = cvae.nb_logpmf(aa[None], bb[None] + ss[k][None] * torch.exp(g)[:, None, None], th).sum(-1)
                        f = f - 0.5 * (g[:, None] / tau) ** 2 - math.log(tau) - 0.5 * math.log(2 * math.pi)
                        err.append((L[k, :100].double() - (torch.logsumexp(f, 0) + math.log(float(g[1] - g[0])))).abs())
        d = torch.cat(samp) - torch.cat(agh)
        e = torch.cat(err)
        print(f"tau {tau}: {len(cells):,} inner cells, {K} helper draws: score with gamma integrated {float(torch.cat(agh).mean()):.3f}, "
              f"with gamma sampled {float(torch.cat(samp).mean()):.3f}, sampled minus integrated {float(d.mean()):+.3f} per cell "
              f"(SD {float(d.std()):.3f}); integral against the grid (100 cells x {K} draws): max {float(e.max()):.1e}, mean "
              f"{float(e.mean()):.1e}; seconds for the likelihoods: integrated {secs[0]:.1f}, sampled {secs[1]:.1f}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--toy", action="store_true", help="the ADT like toy, no data")
    ap.add_argument("--work", default="work/phase1")
    ap.add_argument("--scheme", default="donor_k5")
    ap.add_argument("--run", default="cvae_fixbg_d24_w256_own0.1", help="a run without the per sample term")
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--cells", type=int, default=3000)
    ap.add_argument("--draws", type=int, default=32, help="helper draws, as the inner score")
    ap.add_argument("--taus", type=float, nargs="+", default=[0.1, 0.2, 0.3])
    args = ap.parse_args()
    toy() if args.toy else real(args)


if __name__ == "__main__":
    main()
