"""Calibrate imputed protein to the spatial (COMET) measurement scale.

For a protein measured on both sides, on the SAME Xenium cells:
    x = imputed protein (totalVI log1p, or knn_mean CLR; fit each method separately)
                                                   mean mu_c, sd sigma_c
    y = COMET intensity (log scale)                mean mu_s, sd sigma_s

    standardized shift   d     = (mu_s - mu_c) / sigma_c
    log scale ratio      logr  = log(sigma_s / sigma_c)
    correction           corrected = mu_c + d * sigma_c + exp(logr) * (x - mu_c)
                                   = mu_s + (sigma_s / sigma_c) * (x - mu_c)

The shift is pooled in units of the imputed sd so that proteins with different spreads
are comparable. Uncertainty for a measured protein comes from a spatial block bootstrap
(cells in a tissue are correlated, so resampling cells understates it). For an unmeasured
protein, d and logr are drawn from a normal hierarchical model fitted to the measured
proteins; its posterior is computed exactly on a grid over the between protein sd (tau),
so there is no MCMC and nothing to check for chain convergence.

Units caveat: COMET intensities are in antibody specific units (dilution, exposure).
Pooling raw shifts across antibodies is only meaningful on a common scale, for example
after anchoring each marker at its negative population (see `anchor`). Decide this before
fitting real data; the simulation in phase2/sim_calibration.py assumes it has been done.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats


# ----------------------------------------------------------------------------
# scale and blocks
# ----------------------------------------------------------------------------

def anchor(values: np.ndarray, negative_mask: np.ndarray | None = None, q: float = 0.2) -> np.ndarray:
    """Shift a marker so its negative population sits at 0.

    With `negative_mask` (cells known not to express the marker, e.g. CD3 in myeloid cells)
    the anchor is their median; otherwise the q quantile of all cells.
    """
    v = np.asarray(values, dtype=float)
    ref = np.median(v[negative_mask]) if negative_mask is not None else np.quantile(v, q)
    return v - ref


def spatial_blocks(xy: np.ndarray, block_um: float) -> np.ndarray:
    """Integer block id for each cell on a square grid of side block_um (same units as xy)."""
    xy = np.asarray(xy, dtype=float)
    ij = np.floor((xy - xy.min(axis=0)) / block_um).astype(np.int64)
    _, ids = np.unique(ij[:, 0] * (ij[:, 1].max() + 1) + ij[:, 1], return_inverse=True)
    return ids


# ----------------------------------------------------------------------------
# per protein shift and ratio
# ----------------------------------------------------------------------------

def _block_sums(x, y, blocks):
    nb = blocks.max() + 1
    out = np.zeros((5, nb))
    out[0] = np.bincount(blocks, minlength=nb)
    out[1] = np.bincount(blocks, x, nb)
    out[2] = np.bincount(blocks, x * x, nb)
    out[3] = np.bincount(blocks, y, nb)
    out[4] = np.bincount(blocks, y * y, nb)
    return out


def _stats_from_sums(S, w=None, standardize=True):
    """S: (5, nb) block sums; w: (B, nb) resampling counts or None. Returns d, logr."""
    tot = S.sum(axis=1) if w is None else w @ S.T  # (5,) or (B, 5)
    tot = np.atleast_2d(tot)
    n = tot[:, 0]
    mx, my = tot[:, 1] / n, tot[:, 3] / n
    vx = np.maximum(tot[:, 2] / n - mx ** 2, 1e-12)
    vy = np.maximum(tot[:, 4] / n - my ** 2, 1e-12)
    sx, sy = np.sqrt(vx), np.sqrt(vy)
    d = (my - mx) / sx if standardize else my - mx
    logr = np.log(sy / sx)
    return d, logr, mx, sx


@dataclass
class ShiftEstimate:
    d: float
    logr: float
    se_d: float
    se_logr: float
    mu_c: float
    sd_c: float
    boot_d: np.ndarray
    boot_logr: np.ndarray
    n_cells: int
    n_blocks: int
    boot_mu_c: np.ndarray | None = None   # resampled mean and sd of x, paired with boot_d
    boot_sd_c: np.ndarray | None = None


def boot_weights(n_blocks: int, n_boot: int, rng=None) -> np.ndarray:
    """Multinomial resampling counts over blocks, shape (n_boot, n_blocks)."""
    rng = np.random.default_rng(rng)
    return rng.multinomial(n_blocks, np.full(n_blocks, 1 / n_blocks), size=n_boot).astype(float)


def shift_ratio(x, y, blocks, n_boot: int = 500, rng=None, standardize: bool = True,
                weights: np.ndarray | None = None) -> ShiftEstimate:
    """Shift and log ratio for one protein, with a block bootstrap over `blocks`.

    Pass blocks=np.arange(len(x)) for an ordinary cell bootstrap (for comparison only).
    `weights` lets several proteins on the same cells share one set of resamples, which
    keeps their bootstrap draws jointly consistent; it must match the number of blocks.
    """
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    if weights is not None and not ok.all():
        raise ValueError("shared weights need complete data; drop missing cells first")
    x, y = x[ok], y[ok]
    _, b = np.unique(np.asarray(blocks)[ok], return_inverse=True)
    S = _block_sums(x, y, b)
    nb = S.shape[1]
    d, logr, mx, sx = _stats_from_sums(S, standardize=standardize)
    w = boot_weights(nb, n_boot, rng) if weights is None else weights
    bd, bl, bmx, bsx = _stats_from_sums(S, w, standardize=standardize)
    return ShiftEstimate(float(d[0]), float(logr[0]), float(bd.std(ddof=1)), float(bl.std(ddof=1)),
                         float(mx[0]), float(sx[0]), bd, bl, int(len(x)), int(nb), bmx, bsx)


# ----------------------------------------------------------------------------
# pooled (hierarchical) model across proteins
# ----------------------------------------------------------------------------

@dataclass
class PooledFit:
    """theta_p ~ N(m, tau^2); est ~ N(theta, Sigma); flat prior on m; prior on tau.

    Sigma is the sampling covariance of the estimates. Its diagonal is se^2; off diagonal
    terms matter when the proteins share error, e.g. a COMET background or illumination
    field common to all markers on a slide, which shifts every estimate together. With a
    diagonal Sigma this is the normal hierarchical model of BDA3 section 5.4; the posterior
    over tau is exact on a grid, using the eigendecomposition Sigma = U diag(lam) U^T so
    that Sigma + tau^2 I is inverted cheaply at every grid point.
    """
    est: np.ndarray
    se: np.ndarray
    tau: np.ndarray
    post: np.ndarray       # probability mass per grid point
    m_hat: np.ndarray      # E[m | tau, data]
    v_m: np.ndarray        # Var[m | tau, data]
    U: np.ndarray
    lam: np.ndarray

    def tau_summary(self, level=0.9):
        c = np.cumsum(self.post)
        lo, md, hi = (self.tau[min(np.searchsorted(c, q), len(c) - 1)]
                      for q in ((1 - level) / 2, 0.5, (1 + level) / 2))
        return {"tau_median": md, "tau_lo": lo, "tau_hi": hi}

    def _draw_grid(self, n, rng):
        return rng.choice(len(self.tau), size=n, p=self.post)

    def predictive_samples(self, n=100_000, rng=None):
        """Draws of theta for a protein not in the fit."""
        rng = np.random.default_rng(rng)
        i = self._draw_grid(n, rng)
        m = rng.normal(self.m_hat[i], np.sqrt(self.v_m[i]))
        return rng.normal(m, self.tau[i])

    def posterior_samples(self, n=100_000, rng=None):
        """Draws of theta_p for the fitted proteins (shrunk toward the group), shape (n, P).

        Given m and tau: theta ~ N(m + tau^2 V^-1 (y - m), tau^2 I - tau^4 V^-1), V = Sigma + tau^2 I.
        """
        rng = np.random.default_rng(rng)
        i = self._draw_grid(n, rng)
        P = len(self.est)
        out = np.empty((n, P))
        for g in np.unique(i):
            idx = np.flatnonzero(i == g)
            t2 = self.tau[g] ** 2
            Vinv = (self.U / (self.lam + t2)) @ self.U.T
            m = rng.normal(self.m_hat[g], np.sqrt(self.v_m[g]), len(idx))
            resid = self.est[None, :] - m[:, None]
            mean = m[:, None] + t2 * resid @ Vinv.T
            C = t2 * np.eye(P) - t2 ** 2 * Vinv
            L = np.linalg.cholesky(C + 1e-12 * np.eye(P))
            out[idx] = mean + rng.standard_normal((len(idx), P)) @ L.T
        return out

    def predictive_interval(self, level=0.9, n=100_000, rng=None, obs_se: float = 0.0):
        """Interval for a new protein's true value; with obs_se > 0, for its ESTIMATE instead.

        Use obs_se when checking against an estimate (leave one protein out on real data),
        because the estimate scatters around the true value by its own standard error.
        This marginal version ignores error shared with the fitted proteins, which makes
        the check blind to it: see leave_one_protein_out.
        """
        rng = np.random.default_rng(rng)
        s = self.predictive_samples(n, rng)
        if obs_se > 0:
            s = s + rng.normal(0.0, obs_se, len(s))
        return np.quantile(s, [(1 - level) / 2, (1 + level) / 2])


def fit_pooled(est, se=None, cov=None, tau_prior: str = "halfnormal", tau_scale: float = 1.0,
               n_grid: int = 600, tau_max: float | None = None) -> PooledFit:
    """Fit the hierarchical normal model to per protein estimates.

    Give either se (independent errors) or cov, the full sampling covariance of the
    estimates (e.g. np.cov of block bootstrap draws that share resampling weights across
    proteins; see joint_covariance). tau_prior: "halfnormal" or "halfcauchy" (scale
    tau_scale) or "uniform".
    """
    y = np.asarray(est, float)
    if cov is None:
        if se is None:
            raise ValueError("give se or cov")
        cov = np.diag(np.asarray(se, float) ** 2)
    cov = np.asarray(cov, float)
    cov = (cov + cov.T) / 2
    lam, U = np.linalg.eigh(cov)
    lam = np.clip(lam, 1e-12, None)
    s = np.sqrt(np.diag(cov))
    if tau_max is None:
        tau_max = 4 * (np.std(y, ddof=1) + s.max()) + 1e-6
        if tau_prior != "uniform":
            tau_max = max(tau_max, 6 * tau_scale)
    tau = np.linspace(0, tau_max, n_grid)
    yp = U.T @ y
    op = U.T @ np.ones_like(y)
    d = lam[None, :] + tau[:, None] ** 2                 # eigenvalues of Sigma + tau^2 I
    a = (op ** 2 / d).sum(axis=1)                        # 1' V^-1 1
    b = (op * yp / d).sum(axis=1)                        # 1' V^-1 y
    c = (yp ** 2 / d).sum(axis=1)                        # y' V^-1 y
    m_hat, v_m = b / a, 1 / a
    loglik = -0.5 * np.log(d).sum(axis=1) - 0.5 * np.log(a) - 0.5 * (c - b ** 2 / a)
    if tau_prior == "halfnormal":
        logprior = stats.halfnorm.logpdf(tau, scale=tau_scale)
    elif tau_prior == "halfcauchy":
        logprior = stats.halfcauchy.logpdf(tau, scale=tau_scale)
    elif tau_prior == "uniform":
        logprior = np.zeros_like(tau)
    else:
        raise ValueError(tau_prior)
    lp = loglik + logprior
    p = np.exp(lp - lp.max())
    p /= p.sum()
    return PooledFit(y, s, tau, p, m_hat, v_m, U, lam)


def joint_covariance(estimates, param: str = "d") -> np.ndarray:
    """Sampling covariance across proteins from ShiftEstimates that shared bootstrap weights."""
    draws = np.column_stack([getattr(e, "boot_" + param) for e in estimates])
    return np.cov(draws, rowvar=False)


def heldout_estimate_samples(est, cov, k, n=40_000, rng=None, **fit_kw) -> np.ndarray:
    """Predictive draws of protein k's ESTIMATE given the other proteins' estimates.

    Fits the pooled model without k, then uses the joint normal model
    [est_k, est_rest] ~ N(m 1, Sigma + tau^2 I): given m, tau and est_rest, est_k is normal with
    mean m + c' V^-1 (est_rest - m 1) and variance Sigma_kk + tau^2 - c' V^-1 c, where
    c = Sigma[k, rest] and V = Sigma_rest + tau^2 I. With a diagonal Sigma, c = 0 and this
    is N(m, se_k^2 + tau^2). Error shared with the other proteins (c > 0) is then credited
    correctly instead of being counted as protein to protein spread.
    """
    rng = np.random.default_rng(rng)
    est = np.asarray(est, float)
    cov = np.asarray(cov, float)
    rest = np.arange(len(est)) != k
    f = fit_pooled(est[rest], cov=cov[np.ix_(rest, rest)], **fit_kw)
    i = f._draw_grid(n, rng)
    m = rng.normal(f.m_hat[i], np.sqrt(f.v_m[i]))
    c = cov[k, rest]
    out = np.empty(n)
    for g in np.unique(i):
        idx = np.flatnonzero(i == g)
        t2 = f.tau[g] ** 2
        Vinv = (f.U / (f.lam + t2)) @ f.U.T
        wv = Vinv @ c
        mean = m[idx] + (est[rest][None, :] - m[idx][:, None]) @ wv
        var = cov[k, k] + t2 - c @ wv
        out[idx] = rng.normal(mean, np.sqrt(max(var, 1e-12)))
    return out


def leave_one_protein_out(names, est, se=None, cov=None, level=0.9, rng=0, **fit_kw) -> pd.DataFrame:
    """Predict each protein's estimate from the others; report interval and whether it covers.

    Give cov (joint_covariance of bootstrap draws that shared weights) whenever the proteins
    were measured on the same slide; with se alone, errors are treated as independent.
    The interval is for the held out ESTIMATE, so it carries that estimate's own error.
    Treat the count of covered proteins as a sanity check: with about 10 proteins it has
    little power to detect miscalibration.
    """
    est = np.asarray(est, float)
    cov = np.diag(np.asarray(se, float) ** 2) if cov is None else np.asarray(cov, float)
    rows = []
    for k, name in enumerate(names):
        draws = heldout_estimate_samples(est, cov, k, rng=rng, **fit_kw)
        lo, hi = np.quantile(draws, [(1 - level) / 2, (1 + level) / 2])
        rows.append({"protein": name, "estimate": est[k], "se": float(np.sqrt(cov[k, k])), "lo": lo, "hi": hi,
                     "covered": bool(lo <= est[k] <= hi), "width": hi - lo})
    return pd.DataFrame(rows)


def heterogeneity(est, se) -> dict:
    """Cochran's Q across groups (e.g. one protein's shift in each cell type)."""
    est, se = np.asarray(est, float), np.asarray(se, float)
    w = 1 / se ** 2
    m = (w * est).sum() / w.sum()
    q = float((w * (est - m) ** 2).sum())
    df = len(est) - 1
    return {"Q": q, "df": df, "p": float(stats.chi2.sf(q, df)), "pooled": float(m)}


# ----------------------------------------------------------------------------
# apply to cells
# ----------------------------------------------------------------------------

def apply_correction(x, mu_c, sd_c, d_samples, logr_samples, quantiles=(0.05, 0.5, 0.95),
                     standardized: bool = True, n_grid: int = 401) -> np.ndarray:
    """Corrected value per cell with an interval from the (d, logr) draws.

    corrected = mu_c + d * sd_c + exp(logr) * (x - mu_c). For a measured protein pass its
    bootstrap draws; for an unmeasured one pass draws from the pooled predictive.
    mu_c and sd_c may be scalars (the slide's imputed mean and sd) or arrays paired with
    the draws (ShiftEstimate.boot_mu_c, boot_sd_c), which keeps a measured protein's
    bootstrap draws internally consistent. Quantiles are computed on a grid of x and
    interpolated, so this scales to whole slides. Returns (n_cells, len(quantiles)).
    """
    x = np.asarray(x, float)
    d = np.asarray(d_samples, float)
    r = np.exp(np.asarray(logr_samples, float))
    mu = np.broadcast_to(np.asarray(mu_c, float), d.shape)
    sd = np.broadcast_to(np.asarray(sd_c, float), d.shape)
    shift = d * sd if standardized else d
    g = np.linspace(x.min(), x.max(), n_grid)
    vals = mu[None, :] + shift[None, :] + r[None, :] * (g[:, None] - mu[None, :])  # (grid, draws)
    qg = np.quantile(vals, quantiles, axis=1).T                                      # (grid, q)
    return np.column_stack([np.interp(x, g, qg[:, j]) for j in range(len(quantiles))])
