"""Simulation study for the calibration component (synatlas/calibrate.py).

Real cell positions from a Xenium slide, synthetic protein values with known platform
shifts. Each replicate slide draws, for P proteins,
    d_p    ~ N(m_d, tau_d^2)       standardized location shift
    logr_p ~ N(m_r, tau_r^2)       log scale ratio
and per cell
    x = mu_c + sigma_c * u                        imputed protein
    y = mu_c + sigma_c * (d_p + exp(logr_p) * v)  COMET on the same cells
where u and v have mean 0 and sd 1 over the tissue process but are spatially correlated:
both share a tissue niche field (part common to all proteins, part protein specific),
v also carries a COMET background field shared by all markers (illumination,
autofluorescence), and the remainder is cell level noise. So the true d_p and logr_p are
known exactly, and one slide's sample moments scatter around them more than independent
cells would.

Experiments
  E1  95% intervals for measured proteins: cell bootstrap vs block bootstrap, by block size.
  E2  Leave one protein out: do 90% predictive intervals for a held out protein cover?
  E3  Misspecification: 2 of the P proteins are mostly intracellular with a larger shift
      and ratio. How often does the leave one protein out check notice, and what coverage
      does an unmeasured intracellular protein actually get?

Usage
  python phase2/sim_calibration.py --cells cells.csv.gz --out sim_out --reps 200
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scipy import stats  # noqa: E402

from synatlas.calibrate import (boot_weights, fit_pooled, heldout_estimate_samples,  # noqa: E402
                                joint_covariance, shift_ratio, spatial_blocks)


# ----------------------------------------------------------------------------
# spatial fields
# ----------------------------------------------------------------------------

class FieldMaker:
    """Stationary Gaussian fields with unit variance, sampled at cell positions."""

    def __init__(self, xy, px_um=20.0, length_um=150.0, pad_um=None):
        self.px = px_um
        # padding of 4 kernel sds keeps wraparound correlation on the periodic grid below e^-16
        pad_um = max(600.0, 4 * length_um) if pad_um is None else pad_um
        lo = xy.min(axis=0) - pad_um
        hi = xy.max(axis=0) + pad_um
        self.shape = tuple(int(np.ceil(v)) for v in (hi - lo) / px_um)
        self.idx = tuple(((xy - lo) / px_um).astype(int).T)
        s = length_um / px_um
        ky = np.fft.fftfreq(self.shape[0])[:, None]
        kx = np.fft.fftfreq(self.shape[1])[None, :]
        # transfer function of a Gaussian kernel with sd s pixels
        self.H = np.exp(-2 * (np.pi * s) ** 2 * (kx ** 2 + ky ** 2))
        # variance of the filtered white noise = mean of |H|^2 (Parseval), so this is exact
        self.scale = 1 / np.sqrt(np.mean(self.H ** 2))

    def draw(self, rng):
        w = rng.standard_normal(self.shape)
        f = np.fft.ifft2(np.fft.fft2(w) * self.H).real * self.scale
        return f[self.idx]


# ----------------------------------------------------------------------------
# one simulated slide
# ----------------------------------------------------------------------------

def simulate_slide(fm, n, P, truth, rng, a_niche=0.3, share_common=0.6, c_bg=0.15, rho_e=0.3):
    common = fm.draw(rng)
    bg = fm.draw(rng)
    X, Y = np.empty((P, n)), np.empty((P, n))
    mu_c = rng.normal(0, 1, P)
    sd_c = rng.uniform(0.5, 1.5, P)
    for p in range(P):
        niche = np.sqrt(share_common) * common + np.sqrt(1 - share_common) * fm.draw(rng)
        e1 = rng.standard_normal(n)
        e2 = rho_e * e1 + np.sqrt(1 - rho_e ** 2) * rng.standard_normal(n)
        u = np.sqrt(a_niche) * niche + np.sqrt(1 - a_niche) * e1
        v = np.sqrt(a_niche) * niche + np.sqrt(c_bg) * bg + np.sqrt(1 - a_niche - c_bg) * e2
        X[p] = mu_c[p] + sd_c[p] * u
        Y[p] = mu_c[p] + sd_c[p] * (truth["d"][p] + np.exp(truth["logr"][p]) * v)
    return X, Y


def draw_truth(P, rng, m_d, tau_d, m_r, tau_r, n_intra=0, intra_d=0.0, intra_r=0.0):
    d = rng.normal(m_d, tau_d, P)
    logr = rng.normal(m_r, tau_r, P)
    intra = np.zeros(P, bool)
    intra[:n_intra] = True
    d[intra] += intra_d
    logr[intra] += intra_r
    return {"d": d, "logr": logr, "intra": intra}


# ----------------------------------------------------------------------------
# experiments
# ----------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cells", required=True, help="Xenium cells.csv.gz (x_centroid, y_centroid)")
    ap.add_argument("--out", default="sim_out")
    ap.add_argument("--reps", type=int, default=200)
    ap.add_argument("--n-cells", type=int, default=60000, help="random subsample of real positions")
    ap.add_argument("--proteins", type=int, default=10)
    ap.add_argument("--n-boot", type=int, default=300)
    ap.add_argument("--length-um", type=float, default=150.0, help="sd of the field smoothing kernel")
    ap.add_argument("--blocks-um", default="100,250,500,1000")
    ap.add_argument("--fit-block-um", type=float, default=1000.0, help="block size used for E2 and E3")
    ap.add_argument("--m-d", type=float, default=0.5)
    ap.add_argument("--tau-d", type=float, default=0.5)
    ap.add_argument("--m-r", type=float, default=float(np.log(1.2)))
    ap.add_argument("--tau-r", type=float, default=0.3)
    ap.add_argument("--n-intra", type=int, default=2)
    ap.add_argument("--intra-d", type=float, default=1.0)
    ap.add_argument("--intra-r", type=float, default=0.6)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    t0 = time.time()

    cells = pd.read_csv(args.cells, usecols=["x_centroid", "y_centroid"])
    xy_all = cells.to_numpy(float)
    keep = rng.choice(len(xy_all), size=min(args.n_cells, len(xy_all)), replace=False)
    xy = xy_all[keep]
    n, P = len(xy), args.proteins
    fm = FieldMaker(xy, length_um=args.length_um)
    block_sizes = [float(b) for b in args.blocks_um.split(",")]
    if args.fit_block_um not in block_sizes:
        block_sizes.append(args.fit_block_um)
    blocks = {b: spatial_blocks(xy, b) for b in block_sizes}
    nblocks = {b: int(v.max() + 1) for b, v in blocks.items()}
    cell_ids = np.arange(n)
    print(f"{n:,} cells (of {len(xy_all):,}), slide {np.ptp(xy[:, 0]):.0f} x {np.ptp(xy[:, 1]):.0f} um; "
          f"blocks: {nblocks}", flush=True)

    e1_rows, e2_rows, e3_rows = [], [], []
    hyper = dict(m_d=args.m_d, tau_d=args.tau_d, m_r=args.m_r, tau_r=args.tau_r)
    for rep in range(args.reps):
        for scenario in ("correct", "misspecified"):
            n_intra = args.n_intra if scenario == "misspecified" else 0
            truth = draw_truth(P + 2, rng, **hyper, n_intra=n_intra, intra_d=args.intra_d, intra_r=args.intra_r)
            # proteins P and P + 1 are never measured: one surface, one intracellular (the
            # latter shifted only in the misspecified scenario); they share the slide's fields
            new_kinds = {"surface": P, "intracellular": P + 1}
            for key, j in (("d", P + 1), ("logr", P + 1)):
                truth[key][j] = rng.normal(*{"d": (args.m_d, args.tau_d), "logr": (args.m_r, args.tau_r)}[key])
                if scenario == "misspecified":
                    truth[key][j] += {"d": args.intra_d, "logr": args.intra_r}[key]
            truth["intra"][P + 1] = scenario == "misspecified"
            X, Y = simulate_slide(fm, n, P + 2, truth, rng)

            # E1 (correct scenario only): interval coverage by resampling scheme
            if scenario == "correct":
                schemes = [("cells", cell_ids, None)] + [(f"block_{int(b)}", blocks[b], b) for b in block_sizes]
                for name, ids, b in schemes:
                    w = (rng.poisson(1.0, (args.n_boot, n)).astype(float) if b is None
                         else boot_weights(nblocks[b], args.n_boot, rng))
                    for p in range(P):
                        est = shift_ratio(X[p], Y[p], ids, weights=w)
                        for par, e, se in (("d", est.d, est.se_d), ("logr", est.logr, est.se_logr)):
                            tv = truth[par][p]
                            e1_rows.append({"rep": rep, "scheme": name, "protein": p, "param": par,
                                            "true": tv, "est": e, "se": se,
                                            "covered": abs(e - tv) <= 1.96 * se})

            # E2 / E3: pooled model with the chosen block size; shared weights give joint draws
            b = args.fit_block_um
            w = boot_weights(nblocks[b], args.n_boot, rng)
            ests = [shift_ratio(X[p], Y[p], blocks[b], weights=w) for p in range(P)]
            # what each unmeasured protein's COMET would read on THIS slide (its sample moments)
            slide_new = {kind: shift_ratio(X[j], Y[j], blocks[b], weights=w[:2]) for kind, j in new_kinds.items()}
            hp = {"d": (args.m_d, args.tau_d, args.intra_d), "logr": (args.m_r, args.tau_r, args.intra_r)}
            for par in ("d", "logr"):
                est = np.array([getattr(e, par) for e in ests])
                full_cov = joint_covariance(ests, par)
                covs = {"indep": np.diag(np.diag(full_cov)), "cov": full_cov}
                for errors, C in covs.items():
                    for prior, scale in (("halfnormal", 1.0), ("uniform", 1.0)):
                        kw = dict(tau_prior=prior, tau_scale=scale)
                        for k in range(P):
                            m = np.arange(P) != k
                            f = fit_pooled(est[m], cov=C[np.ix_(m, m)], **kw)
                            lo, hi = f.predictive_interval(0.9, n=40_000, rng=rng)
                            ed = heldout_estimate_samples(est, C, k, n=40_000, rng=rng, **kw)
                            olo, ohi = np.quantile(ed, [0.05, 0.95])
                            e2_rows.append({"rep": rep, "scenario": scenario, "param": par, "errors": errors,
                                            "prior": prior, "protein": k, "intra": bool(truth["intra"][k]),
                                            "true": truth[par][k], "est": est[k], "lo": lo, "hi": hi,
                                            "covered": lo <= truth[par][k] <= hi, "width": hi - lo,
                                            "est_cover": olo <= est[k] <= ohi})
                        # unmeasured proteins, predicted from all P measured ones
                        f = fit_pooled(est, cov=C, **kw)
                        lo, hi = f.predictive_interval(0.9, n=40_000, rng=rng)
                        for kind, j in new_kinds.items():
                            if kind == "intracellular" and scenario == "correct":
                                continue
                            mu_new = hp[par][0] + (hp[par][2] if kind == "intracellular" else 0.0)
                            # general target: exact probability over the population of such proteins
                            cov_general = stats.norm.cdf(hi, mu_new, hp[par][1]) - stats.norm.cdf(lo, mu_new, hp[par][1])
                            slide_val = getattr(slide_new[kind], par)
                            e3_rows.append({"rep": rep, "scenario": scenario, "param": par, "errors": errors,
                                            "prior": prior, "new_kind": kind, "lo": lo, "hi": hi,
                                            "covered_general": cov_general,
                                            "covered_slide": float(lo <= slide_val <= hi),
                                            "width": hi - lo,
                                            **{f"tau_{q}": v for q, v in f.tau_summary().items()}})
        if (rep + 1) % 10 == 0:
            print(f"  rep {rep + 1}/{args.reps}  ({time.time() - t0:.0f}s)", flush=True)

    e1, e2, e3 = pd.DataFrame(e1_rows), pd.DataFrame(e2_rows), pd.DataFrame(e3_rows)
    e1.to_csv(out / "e1_measured_coverage.csv.gz", index=False)
    e2.to_csv(out / "e2_lopo.csv.gz", index=False)
    e3.to_csv(out / "e3_new_protein.csv.gz", index=False)
    meta = {**vars(args), "n_cells_used": n, "n_blocks": {str(k): v for k, v in nblocks.items()},
            "runtime_s": time.time() - t0}
    (out / "sim_meta.json").write_text(json.dumps(meta, indent=2))
    print(f"done in {time.time() - t0:.0f}s -> {out}")


if __name__ == "__main__":
    main()
