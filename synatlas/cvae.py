"""Conditional VAE with an explicit CITE-seq readout, for imputing protein from RNA (stage A trains
on clean CITE-seq). The design is in the README section "Imputation model".

    RNA network   h = h_phi(u), u = log1p(RNA counts) on the panel genes, no library size normalization
    prior         p_phi(z | h) = N(mu_p(h), sd_p(h)^2), d dimensions
    helper        q_psi(z | u, log1p(a / ell)), Gaussian, training only (it sees protein)
    decoder       x_omega(z) = c * softplus(o(z)) >= 0, one value per protein; it never sees RNA. c is a
                  fixed unit per protein (set from the training cells' background corrected counts),
                  so the network's outputs are of order 1 for every protein whatever its count range;
                  it is not learned, so it adds no redundancy with x (s_i stays fixed at 1)
    readout       a_ci ~ NB(ell_c (bg[pool(c), i] + x_i(z)), theta_i), s_i fixed at 1

bg is either fixed (fixed_bg=True: a buffer set before training from the fold's training cells, the way
ell is; the likelihood cannot set the level of bg against x, since lowering every pool's bg by a
constant and raising x by it in every cell leaves every expected count unchanged) or learned from a
starting value (softplus(bg_raw), the design before 2026-10-22, kept so earlier runs load and rerun).

The per sample term (n_samples > 0, the combined term recorded on 2026-10-30) changes the readout's mean to
    ell_c bg[pool(c), i] + ell_c^beta_i gamma_s(c) x_i(z)
with beta_i one exponent per protein, learned from 1 (the background still scales as ell, which is measured on it),
and gamma_s one scale per training sample, shared by its cells and proteins, learned with log gamma_s ~ N(0, tau^2)
and tau learned with them (the prior enters the objective once per sample). A sample the model never trained on has
no gamma of its own, so gamma is integrated over N(0, tau^2): the predictive counts draw one log gamma per prior draw
of z, shared by the cell's proteins, and the scores (the prior draw estimate and the importance weighted one, which
stops training and chooses d) integrate it deterministically inside each draw, on that draw's x (log_integral_gamma).
x itself, the model's protein output, carries neither ell^beta nor gamma. Without the term (n_samples = 0) everything
computes as before.

With center_gamma (recorded on 2026-10-30, after d 20's inner checks), the training samples' log gamma are centered:
log gamma_s = g_s - the mean of g over the training samples, with the prior N(0, tau^2) on the centered values and tau
learned as before. Raising every gamma_s and lowering x by one factor leaves the counts nearly unchanged, so without it
the level drifted through training and tau took in the offset (d 20's run); centered, x carries the level, a new
sample's N(0, tau^2) is centered on the training samples, and tau is their spread. Without center_gamma (every run
before it) log gamma_s is the parameter g_s itself.

Training maximizes E_q[log NB] - beta KL(q || p) per cell (beta ramps from 0 to 1), or with
hybrid alpha, alpha times that plus (1 - alpha) log mean_s p(a | z_s) with z_s from the prior
(Sohn et al. 2015). Stopping and model choice use the inner validation donors' RNA only predictive
log likelihood, log p(a | u) = log integral p(a | z) p(z | u) dz, estimated by importance weighting
with K helper draws as proposals, on fixed draws; the helper only proposes. The estimate from prior
draws alone, log mean_s p(a | z_s), is logged beside it with the ELBO: with few draws it is biased
low, most for wide priors (46 counts make p(a | z) sharply peaked in z, so few wide draws land where
it is high), so stopping on it would favor narrow, overconfident priors.
"""
import copy
import math
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

LOGSD_MIN, LOGSD_MAX = -7.0, 3.0
TAU_MIN = 1e-4                                   # tau's floor, so the per sample prior stays finite
GH_NODES = 9                                     # adaptive Gauss-Hermite nodes over log gamma, per cell and draw


def nb_logpmf(a, mean, theta, eps=1e-8):
    """log NB(a | mean, theta), dispersion theta (variance mean + mean^2 / theta)."""
    return (torch.lgamma(a + theta) - torch.lgamma(theta) - torch.lgamma(a + 1)
            + theta * (torch.log(theta + eps) - torch.log(theta + mean + eps))
            + a * (torch.log(mean + eps) - torch.log(theta + mean + eps)))


def log_integral_gamma(a, b, s, theta, tau, n_nodes=GH_NODES, max_steps=30, tol=1e-5):
    """log of the integral over g = log gamma ~ N(0, tau^2) of prod_i NB(a_i | b_i + s_i e^g, theta_i), per cell and draw:
    b is the mean's background part (ell bg) and s its protein part at gamma = 1 (ell^beta x), with the proteins last
    and any leading draw dimensions, a and theta broadcasting against them. Adaptive Gauss-Hermite: Newton steps from
    g = 0 find the integrand's peak for each cell and draw (a step clipped to 1 in g, and a gradient step where the
    integrand is not concave), and the n_nodes nodes are centered there and scaled by the curvature there (the scale at
    most twice the prior's SD), so a peak far narrower than the prior, as when a cell's expressed proteins pin its gamma,
    is not stepped over, as plain Gauss-Hermite on the prior can."""
    tau = torch.as_tensor(tau, dtype=s.dtype, device=s.device)
    prec = 1.0 / tau ** 2
    g = torch.zeros(s.shape[:-1], dtype=s.dtype, device=s.device)
    if g.numel() == 0:
        return g

    def slopes(g):
        m = s * torch.exp(g)[..., None]
        mu = b + m
        r = a / mu - (a + theta) / (theta + mu)
        return ((m * r).sum(-1) - g * prec,
                (m * r + m ** 2 * ((a + theta) / (theta + mu) ** 2 - a / mu ** 2)).sum(-1) - prec)

    for _ in range(max_steps):
        d1, d2 = slopes(g)
        step = torch.where(d2 < 0, -d1 / d2, d1 / prec).clamp(-1.0, 1.0)
        g = (g + step).clamp(-10.0, 10.0)
        if float(step.abs().max()) < tol:
            break
    sd = torch.rsqrt(torch.clamp(-slopes(g)[1], min=prec / 4))
    t, w = np.polynomial.hermite.hermgauss(n_nodes)
    terms = []
    for tj, lwj in zip(t.tolist(), np.log(w).tolist()):
        gj = g + math.sqrt(2) * sd * tj
        terms.append(nb_logpmf(a, b + s * torch.exp(gj)[..., None], theta).sum(-1) - 0.5 * gj ** 2 * prec + (lwj + tj ** 2))
    return torch.logsumexp(torch.stack(terms), 0) + torch.log(math.sqrt(2) * sd) - torch.log(tau) - 0.5 * math.log(2 * math.pi)


def kl_normal(mu_q, logsd_q, mu_p, logsd_p):
    """KL(N(mu_q, sd_q^2) || N(mu_p, sd_p^2)) for diagonal Gaussians, summed over the last axis."""
    vq, vp = torch.exp(2 * logsd_q), torch.exp(2 * logsd_p)
    return 0.5 * torch.sum(2 * (logsd_p - logsd_q) + (vq + (mu_q - mu_p) ** 2) / vp - 1, dim=-1)


def inv_softplus(y):
    y = torch.as_tensor(y, dtype=torch.float32)
    return y + torch.log(-torch.expm1(-y))


def _block(n_in, width, dropout):
    return [nn.Linear(n_in, width), nn.LayerNorm(width), nn.GELU(), nn.Dropout(dropout)]


class CVAE(nn.Module):
    def __init__(self, n_genes, n_prot, n_pools, d=16, width=256, dec_width=128, dropout=0.1,
                 bg_init=None, theta_init=10.0, x_scale=None, fixed_bg=False, n_samples=0, tau_init=0.1,
                 center_gamma=False):
        super().__init__()
        self.config = dict(n_genes=n_genes, n_prot=n_prot, n_pools=n_pools, d=d, width=width,
                           dec_width=dec_width, dropout=dropout, theta_init=theta_init, fixed_bg=fixed_bg,
                           n_samples=n_samples, tau_init=tau_init, center_gamma=center_gamma)
        self.fixed_bg = fixed_bg
        self.n_samples = n_samples
        self.center_gamma = bool(center_gamma)
        self.d = d
        # the RNA network's first layer is kept apart so a slope along one gene touches one column
        self.rna_first = nn.Linear(n_genes, width)
        self.rna_rest = nn.Sequential(nn.LayerNorm(width), nn.GELU(), nn.Dropout(dropout),
                                      *_block(width, width, dropout))
        self.prior_head = nn.Linear(width, 2 * d)
        self.helper = nn.Sequential(*_block(n_genes + n_prot, width, dropout), *_block(width, width, dropout))
        self.helper_head = nn.Linear(width, 2 * d)
        self.decoder = nn.Sequential(nn.Linear(d, dec_width), nn.LayerNorm(dec_width), nn.GELU(),
                                     nn.Linear(dec_width, n_prot))
        bg = torch.ones(n_pools, n_prot) if bg_init is None else torch.as_tensor(bg_init, dtype=torch.float32)
        if fixed_bg:
            self.register_buffer("bg_fixed", bg.clamp_min(1e-3))
        else:
            self.bg_raw = nn.Parameter(inv_softplus(bg.clamp_min(1e-3)))
        self.log_theta = nn.Parameter(torch.full((n_prot,), math.log(theta_init)))
        xs = torch.ones(n_prot) if x_scale is None else torch.as_tensor(x_scale, dtype=torch.float32)
        self.register_buffer("x_scale", xs.clamp_min(1e-3))
        if n_samples:                                # the per sample term; none of it draws random numbers
            self.ell_exponent = nn.Parameter(torch.ones(n_prot))
            self.log_gamma = nn.Parameter(torch.zeros(n_samples))
            self.log_tau = nn.Parameter(torch.tensor(math.log(tau_init)))

    # parts
    def summary(self, u):
        return self.rna_rest(self.rna_first(u))

    def prior(self, h):
        mu, logsd = self.prior_head(h).chunk(2, dim=-1)
        return mu, logsd.clamp(LOGSD_MIN, LOGSD_MAX)

    def posterior(self, u, a_norm):
        mu, logsd = self.helper_head(self.helper(torch.cat([u, a_norm], dim=-1))).chunk(2, dim=-1)
        return mu, logsd.clamp(LOGSD_MIN, LOGSD_MAX)

    def decode(self, z):
        return self.x_scale * F.softplus(self.decoder(z))

    def theta(self):
        return torch.exp(self.log_theta)

    def background(self):
        """The background per pool and protein (counts per unit depth), fixed or learned."""
        return self.bg_fixed if self.fixed_bg else F.softplus(self.bg_raw)

    def bg(self, pool):
        return self.background()[pool]

    def tau(self):
        """The spread of log gamma between samples (per sample term only)."""
        return torch.exp(self.log_tau.clamp_min(math.log(TAU_MIN)))

    def sample_log_gamma(self):
        """The training samples' log gamma_s, as the readout and the prior take them: the parameter g itself, or with
        center_gamma g_s minus the mean of g over the training samples (per sample term only)."""
        return self.log_gamma - self.log_gamma.mean() if self.center_gamma else self.log_gamma

    def gamma_log_prior(self):
        """Sum over the training samples of log N(log gamma_s; 0, tau^2), which the objective takes once per sample."""
        t = self.tau()
        lg = self.sample_log_gamma()
        return (-0.5 * (lg / t) ** 2 - torch.log(t) - 0.5 * math.log(2 * math.pi)).sum()

    def mean(self, x, ell, pool, log_gamma=None):
        """The readout's mean: ell (bg + x), or with the per sample term ell bg + ell^beta_i gamma x, with gamma =
        exp(log_gamma) per cell (log_gamma: cells, or draws x cells, shared by the cell's proteins; None is gamma = 1).
        x may carry leading draw dimensions."""
        if not self.n_samples:
            return ell[..., None] * (self.bg(pool) + x)
        scale = torch.exp(self.ell_exponent * torch.log(ell)[..., None])
        if log_gamma is not None:
            scale = scale * torch.exp(log_gamma)[..., None]
        return ell[..., None] * self.bg(pool) + scale * x

    def loglik(self, a, x, ell, pool, log_gamma=None):
        """Per cell log p(a | x), summed over proteins; x may carry leading draw dimensions, and log_gamma is as mean's."""
        return nb_logpmf(a, self.mean(x, ell, pool, log_gamma), self.theta()).sum(-1)

    def loglik_gamma(self, a, x, ell, pool):
        """Per cell (and draw) log p(a | x) for a cell whose sample the model did not train on: gamma integrated over
        N(0, tau^2) inside the draw, on the draw's x (log_integral_gamma). Per sample term only."""
        return log_integral_gamma(a, ell[..., None] * self.bg(pool),
                                  torch.exp(self.ell_exponent * torch.log(ell)[..., None]) * x, self.theta(), self.tau())

    # objectives
    def objective(self, u, a, ell, pool, beta=1.0, hybrid=None, n_hybrid=8, sample=None):
        """Per cell training objective and its parts (to maximize). sample: with the per sample term, each cell's
        index into the training samples, whose gamma it takes (the prior on log gamma is fit's, once per sample)."""
        h = self.summary(u)
        mu_p, ls_p = self.prior(h)
        mu_q, ls_q = self.posterior(u, torch.log1p(a / ell[:, None]))
        z = mu_q + torch.exp(ls_q) * torch.randn_like(mu_q)
        lg = self.sample_log_gamma()[sample] if self.n_samples else None
        rec = self.loglik(a, self.decode(z), ell, pool, lg)
        kl = kl_normal(mu_q, ls_q, mu_p, ls_p)
        obj = rec - beta * kl
        parts = {"rec": rec, "kl": kl, "elbo": rec - kl}
        if hybrid is not None:
            eps = torch.randn((n_hybrid,) + mu_p.shape, device=u.device)
            ll = self.loglik(a, self.decode(mu_p + torch.exp(ls_p) * eps), ell, pool, lg)
            gsnn = torch.logsumexp(ll, 0) - math.log(n_hybrid)
            obj = hybrid * obj + (1 - hybrid) * gsnn
            parts["gsnn"] = gsnn
        return obj, parts

    @torch.no_grad()
    def evaluate(self, u, a, ell, pool, eps_prior, eps_q=None, n_iw=0, eps_iw=None):
        """Per cell: the prior predictive log likelihood log mean_s p(a | z_s), z_s from the prior on
        the given draws eps_prior (S x cells x d); the ELBO on the draw eps_q (helper sees ADT); and the
        importance weighted log likelihood with the helper as proposal, on the draws eps_iw (K x cells
        x d), or on n_iw fresh draws. With the per sample term the cells' samples are new to the model,
        so inside every prior and helper draw p(a | z) integrates gamma over N(0, tau^2) on that draw's
        x (loglik_gamma); the ELBO is taken at gamma = 1."""
        h = self.summary(u)
        mu_p, ls_p = self.prior(h)
        S = eps_prior.shape[0]
        lik = self.loglik_gamma if self.n_samples else self.loglik
        ll = lik(a, self.decode(mu_p + torch.exp(ls_p) * eps_prior), ell, pool)
        out = {"pred_ll": torch.logsumexp(ll, 0) - math.log(S)}
        mu_q, ls_q = self.posterior(u, torch.log1p(a / ell[:, None]))
        e = torch.zeros_like(mu_q) if eps_q is None else eps_q
        rec = self.loglik(a, self.decode(mu_q + torch.exp(ls_q) * e), ell, pool)
        out["elbo"] = rec - kl_normal(mu_q, ls_q, mu_p, ls_p)
        if eps_iw is not None or n_iw:
            ek = eps_iw if eps_iw is not None else torch.randn((n_iw,) + mu_q.shape, device=u.device)
            zk = mu_q + torch.exp(ls_q) * ek
            lp = (-0.5 * (((zk - mu_p) / torch.exp(ls_p)) ** 2) - ls_p).sum(-1)
            lq = (-0.5 * ek ** 2 - ls_q).sum(-1)
            w = lik(a, self.decode(zk), ell, pool) + lp - lq
            out["iw_ll"] = torch.logsumexp(w, 0) - math.log(ek.shape[0])
        return out

    def own_slopes(self, u, pairs, method=None, step=1e-3):
        """Slope of each protein's prediction from RNA alone (the decoder at the prior mean) along its
        own gene's input, d x_i / d u_g(i), for pairs [(protein index, gene index), ...]; cells x pairs.
        Forward mode products (torch.func.jvp) from the first layer's output, where the tangent is the
        gene's column. On Apple GPUs (torch 2.5) training through forward mode fails, so there method
        "difference" takes a central difference of the same function with a step of 1e-3 in u (it
        matches the forward mode slope to about 1e-4)."""
        method = method or ("difference" if u.device.type == "mps" else "jvp")
        pre = self.rna_first(u)

        def f(p):
            return self.decode(self.prior(self.rna_rest(p))[0])

        cols = []
        for i, g in pairs:
            tangent = self.rna_first.weight[:, g].unsqueeze(0).repeat(pre.shape[0], 1)
            if method == "jvp":
                _, dx = torch.func.jvp(f, (pre,), (tangent,))
                cols.append(dx[:, i])
            else:
                cols.append((f(pre + step * tangent)[:, i] - f(pre - step * tangent)[:, i]) / (2 * step))
        return torch.stack(cols, dim=1)


def protein_unit(A, ell, bg, q=0.95):
    """Fixed unit per protein for the decoder: the q quantile over cells of the background corrected
    count per unit depth, max(0, a / ell - bg); at least 1."""
    corrected = np.maximum(np.asarray(A, dtype=np.float64) / np.asarray(ell, dtype=np.float64)[:, None]
                           - np.asarray(bg, dtype=np.float64), 0)
    return np.maximum(np.quantile(corrected, q, axis=0), 1.0)


def batches(idx, size, rng=None):
    idx = np.asarray(idx)
    if rng is not None:
        idx = idx[rng.permutation(len(idx))]
    for s in range(0, len(idx), size):
        yield idx[s:s + size]


class Data:
    """The reference on the device side: RNA counts (CSR), protein counts, depth factors, pools.

    get(idx) gives the rows idx, in their order: u = log1p(RNA counts) as a dense float32 matrix, the protein
    counts, depth factors and pools. With on_device (the default since 2026-10-26), all of it is copied to the
    device once, the counts as a CSR whose values already went through log1p (numpy, float32, as the host path
    does; log1p(0) = 0, so the zeros need nothing), and each batch is written there into a matrix of zeros. The
    host path (on_device=False, every run before) builds each batch on the CPU, log1p(X[idx].toarray()) in
    float32, and copies it over; on Alpine that kept the GPU waiting most of the time. The two give the same bits:
    at construction the device path is compared with the host path on `check` batches of random rows, and if any
    value differs the device copy is dropped for the host path (check_differences counts the differing values).
    sample: each cell's index into the model's training samples (the per sample term), -1 for a cell whose sample
    the model does not train on; samples(idx) gives the rows idx's. set_counts replaces stored counts in both places
    (stage B's simulator, from 2026-11-24); without it nothing changes."""

    def __init__(self, X, A, ell, pool, device, on_device=True, check=3, sample=None):
        self._own_counts = False
        self.X, self.A = X.tocsr(), np.asarray(A, dtype=np.float32)
        self.pool, self.device, self._dev = np.asarray(pool, dtype=np.int64), device, None
        self.sample = np.full(self.X.shape[0], -1, dtype=np.int64) if sample is None else np.asarray(sample, dtype=np.int64)
        self.ell = ell
        self.check_batches, self.check_differences = check, None
        if on_device:
            self._dev = self._copy_to_device()
            if check:
                self.check_differences = self.differences(check)
                if self.check_differences:
                    self._dev = None

    @property
    def on_device(self):
        return self._dev is not None

    @property
    def ell(self):
        return self._ell

    @ell.setter
    def ell(self, v):
        self._ell = np.asarray(v, dtype=np.float32)
        if self._dev is not None:
            self._dev["ell"] = torch.from_numpy(self._ell).to(self.device)

    def _copy_to_device(self, chunk=1 << 24):
        X = self.X
        if not X.has_canonical_format:              # duplicates summed and columns sorted, as toarray() sums them
            X = X.copy()
            X.sum_duplicates()
        t = lambda v: torch.from_numpy(np.ascontiguousarray(v)).to(self.device)
        values = torch.empty(X.nnz, dtype=torch.float32, device=self.device)
        for s in range(0, X.nnz, chunk):
            values[s:s + chunk] = t(np.log1p(X.data[s:s + chunk].astype(np.float32)))
        self._indptr = X.indptr.astype(np.int64)    # on the host too, for each batch's size without waiting
        return {"values": values, "indices": t(X.indices.astype(np.int32)), "indptr": t(self._indptr),
                "A": t(self.A), "ell": t(self._ell), "pool": t(self.pool)}

    def _host_get(self, idx):
        u = torch.from_numpy(np.log1p(self.X[idx].toarray().astype(np.float32)))
        t = lambda v: torch.from_numpy(v[idx])
        return (u.to(self.device), t(self.A).to(self.device), t(self.ell).to(self.device),
                t(self.pool).to(self.device))

    def get(self, idx):
        if self._dev is None:
            return self._host_get(idx)
        d, dev = self._dev, self.device
        idx = np.asarray(idx, dtype=np.int64)
        total = int((self._indptr[idx + 1] - self._indptr[idx]).sum())
        rows = torch.from_numpy(idx).to(dev)
        start = d["indptr"][rows]
        n = d["indptr"][rows + 1] - start
        # entry j of row b sits at start_b + j, which is its place in the batch's entries plus start_b - first_b
        where = torch.repeat_interleave(torch.arange(len(idx), device=dev), n, output_size=total)
        k = torch.arange(total, device=dev) + torch.repeat_interleave(start - (torch.cumsum(n, 0) - n), n,
                                                                      output_size=total)
        u = torch.zeros((len(idx), self.X.shape[1]), dtype=torch.float32, device=dev)
        u[where, d["indices"][k].long()] = d["values"][k]
        return u, d["A"][rows], d["ell"][rows], d["pool"][rows]

    def samples(self, idx):
        return torch.from_numpy(self.sample[np.asarray(idx, dtype=np.int64)]).to(self.device)

    def entries(self, idx):
        """The stored entries of the rows idx, in idx's order and each row's stored order (as X[idx] lists them): their
        positions in the matrix's values, for set_counts."""
        idx = np.asarray(idx, dtype=np.int64)
        ip = self.X.indptr.astype(np.int64)
        start, n = ip[idx], ip[idx + 1] - ip[idx]
        return np.arange(int(n.sum()), dtype=np.int64) + np.repeat(start - (np.cumsum(n) - n), n)

    def set_counts(self, pos, counts):
        """Replace the counts of the stored entries pos (a slice or positions, as entries gives them) with counts, on
        the host and in the device copy, whose values take log1p in numpy float32 as at construction, so the two paths
        keep the same bits. The matrix's pattern stays: a count set to 0 stays a stored 0, which every batch reads as 0.
        The first call copies the values, so the matrix given at construction is never changed. Stage B's simulator
        degrades the training cells' RNA this way (2026-11-24)."""
        assert self.X.has_canonical_format, "set_counts needs the canonical matrix the device copy was made from"
        counts = np.asarray(counts, dtype=np.float32)
        if not self._own_counts:
            import scipy.sparse as sp
            self.X = sp.csr_matrix((self.X.data.copy(), self.X.indices, self.X.indptr), shape=self.X.shape)
            self._own_counts = True
        self.X.data[pos] = counts
        if self._dev is not None:
            values = torch.from_numpy(np.log1p(counts)).to(self.device)
            if isinstance(pos, slice):
                self._dev["values"][pos] = values
            else:
                self._dev["values"][torch.from_numpy(np.asarray(pos, dtype=np.int64)).to(self.device)] = values

    def differences(self, n=3, sizes=(512, 1024, 2048), seed=20261026):
        """Values that differ, bit for bit, between get() and the host path on n batches of random rows, of the
        sizes in turn that training, validation and prediction use (a generator of its own, so no draw of
        training or prediction changes)."""
        rng = np.random.default_rng(seed)
        bits = lambda v: v.cpu().view(torch.int32) if v.dtype == torch.float32 else v.cpu()
        out = 0
        for b in range(n):
            idx = rng.choice(self.X.shape[0], min(sizes[b % len(sizes)], self.X.shape[0]), replace=False)
            out += sum(int((bits(x) != bits(y)).sum()) for x, y in zip(self._host_get(idx), self.get(idx)))
        return out

    def path(self):
        """Where batches are built, for logs: "device", or "host" with the reason."""
        if self.on_device:
            return "device" + (f" (the same bits as the host path on {self.check_batches} batches of random rows)"
                               if self.check_differences == 0 else " (not checked against the host path)")
        if self.check_differences:
            return f"host (the device path differed from it in {self.check_differences} values and was dropped)"
        return "host"


def fit(model, data, train_idx, val_idx, *, lr=1e-3, batch_size=512, max_epochs=200, warmup=20,
        patience=15, s_stop=32, n_iw=32, stop_on="iw_ll", hybrid=None, lambda_own=0.0, own_pairs=(),
        own_k=8, seed=0, log=print, before_epoch=None):
    """Train on train_idx, stopping on the inner validation cells' importance weighted log likelihood
    (stop_on="iw_ll", n_iw helper draws) or prior predictive log likelihood ("pred_ll", s_stop prior
    draws), both on draws fixed for the whole run. With the per sample term, every training cell takes its
    sample's gamma (data.sample), the prior on log gamma enters the loss once per sample (divided by the training
    cells, as the batch mean divides the cells' terms), and the inner validation cells, whose samples are new,
    integrate gamma inside each draw (CVAE.evaluate); each epoch's tau goes in the history, with center_gamma beside the
    raw g's mean and SD (g_mean, g_sd), so tau's approach to their spread can be read. before_epoch (stage B's
    simulator, from 2026-11-24): a function of the epoch called at the start of each epoch, before its batches, which
    may change data's training rows (Data.set_counts) and returns a dict of fields for that epoch's history row, or
    None; it draws nothing from this function's generators, and without it (None) nothing changes. Returns the best
    model's state and the history."""
    dev = data.device
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    gen = torch.Generator().manual_seed(seed + 1)
    val_eps = torch.randn((s_stop, len(val_idx), model.d), generator=gen)
    val_eps_q = torch.randn((len(val_idx), model.d), generator=gen)
    val_eps_iw = torch.randn((n_iw, len(val_idx), model.d), generator=gen) if n_iw else None
    if model.n_samples:
        assert (data.sample[np.asarray(train_idx)] >= 0).all(), "a training cell whose sample has no gamma"
    own_pairs = list(own_pairs)
    best, best_state, wait, hist = -np.inf, None, 0, []
    for epoch in range(max_epochs):
        t0 = time.time()
        extra = (before_epoch(epoch) or {}) if before_epoch is not None else {}
        beta = min(1.0, epoch / warmup) if warmup > 0 else 1.0
        model.train()
        tot = {"loss": 0.0, "rec": 0.0, "kl": 0.0, "own": 0.0, "n": 0}
        for b in batches(train_idx, batch_size, rng):
            u, a, ell, pool = data.get(b)
            obj, parts = model.objective(u, a, ell, pool, beta, hybrid, sample=data.samples(b) if model.n_samples else None)
            loss = -obj.mean()
            if model.n_samples:
                loss = loss - model.gamma_log_prior() / len(train_idx)
            if lambda_own > 0 and own_pairs:
                pick = rng.choice(len(own_pairs), min(own_k, len(own_pairs)), replace=False)
                slopes = model.own_slopes(u, [own_pairs[j] for j in pick])
                pen = F.relu(-slopes).sum(1).mean() * len(own_pairs) / len(pick)
                loss = loss + lambda_own * pen
                tot["own"] += float(pen) * len(b)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            tot["loss"] += float(loss) * len(b)
            tot["rec"] += float(parts["rec"].mean()) * len(b)
            tot["kl"] += float(parts["kl"].mean()) * len(b)
            tot["n"] += len(b)
        model.eval()
        ev = {"pred_ll": [], "elbo": [], "iw_ll": []}
        for s in range(0, len(val_idx), 2048):
            sl = slice(s, s + 2048)
            u, a, ell, pool = data.get(val_idx[sl])
            r = model.evaluate(u, a, ell, pool, val_eps[:, sl].to(dev), val_eps_q[sl].to(dev),
                               eps_iw=None if val_eps_iw is None else val_eps_iw[:, sl].to(dev))
            for k, v in r.items():
                ev[k].append(v.cpu())
        row = {"epoch": epoch, "beta": beta, "train_loss": tot["loss"] / tot["n"], "train_rec": tot["rec"] / tot["n"],
               "train_kl": tot["kl"] / tot["n"], "train_own": tot["own"] / tot["n"],
               "val_pred_ll": float(torch.cat(ev["pred_ll"]).mean()), "val_elbo": float(torch.cat(ev["elbo"]).mean()),
               "seconds": time.time() - t0}
        if ev["iw_ll"]:
            row["val_iw_ll"] = float(torch.cat(ev["iw_ll"]).mean())
        if model.n_samples:
            row["tau"] = float(model.tau())
            if model.center_gamma:                    # the raw g: its mean is free, its SD is the centered values'
                row["g_mean"] = float(model.log_gamma.mean())
                row["g_sd"] = float(model.log_gamma.std(unbiased=False))
        row.update(extra)
        hist.append(row)
        log(f"epoch {epoch:3d} beta {beta:.2f} train loss {row['train_loss']:.2f} kl {row['train_kl']:.2f}"
            f" | inner val iw {row.get('val_iw_ll', float('nan')):.2f} prior draws {row['val_pred_ll']:.2f}"
            f" elbo {row['val_elbo']:.2f}" + (f" | tau {row['tau']:.3f}" if model.n_samples else "")
            + (f" (g mean {row['g_mean']:+.3f}, SD {row['g_sd']:.3f})" if "g_mean" in row else "")
            + f" | {row['seconds']:.0f}s")
        if epoch + 1 < warmup:                                   # the prior learns only once beta > 0
            continue
        crit = row[f"val_{stop_on}"]
        if crit > best + 1e-4:
            best, best_state, wait = crit, copy.deepcopy(model.state_dict()), 0
        else:
            wait += 1
            if wait >= patience:
                break
    if best_state is None:
        best_state = copy.deepcopy(model.state_dict())
    return best_state, hist


def crps_samples(draws, obs):
    """Sample CRPS per (cell, protein): mean |X - y| - (1 / 2S^2) sum |X_i - X_j|, by sorting.
    draws: S x n x p, obs: n x p."""
    S = draws.shape[0]
    t1 = np.abs(draws - obs[None]).mean(0)
    srt = np.sort(draws, axis=0)
    w = (2 * np.arange(1, S + 1) - S - 1)[:, None, None]
    t2 = (w * srt).sum(0) / S ** 2
    return t1 - t2


def cdf_threads():
    """Threads for mixture_cdf: the CPUs this process may use (its affinity, so a Slurm allocation), at most 8."""
    import os
    n = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
    return max(1, min(8, n))


def mixture_cdf(mean, theta, y, threads=None):
    """The predictive mixture's CDF at counts y (cells x proteins): the mean over the draws (mean: draws x cells x
    proteins) of NB(y | mean_s, theta), numpy's NB with p = theta / (theta + mean), whose CDF is I_p(theta, y + 1);
    0 below 0. In float64; the draws are split over threads, which leaves every value as one thread computes it."""
    from concurrent.futures import ThreadPoolExecutor
    from scipy.special import betainc
    mean = np.asarray(mean, dtype=np.float64)
    th = np.broadcast_to(np.asarray(theta, dtype=np.float64), mean.shape)
    y = np.broadcast_to(np.asarray(y, dtype=np.float64), mean.shape[1:])
    b, p = np.maximum(y, 0.0)[None] + 1.0, th / (th + mean)
    n = min(threads or cdf_threads(), mean.shape[0])
    if n > 1:
        cuts = [(c[0], c[-1] + 1) for c in np.array_split(np.arange(mean.shape[0]), n)]
        with ThreadPoolExecutor(n) as ex:
            cdf = np.concatenate(list(ex.map(lambda c: betainc(th[c[0]:c[1]], b, p[c[0]:c[1]]), cuts)))
    else:
        cdf = betainc(th, b, p)
    return np.where(y < 0, 0.0, cdf.mean(0))


def randomized_pit(mean, theta, obs, v):
    """The randomized PIT of the counts obs under the predictive mixture, F(obs - 1) + v (F(obs) - F(obs - 1)), with v
    uniform on [0, 1) per cell and protein: exact for the mixture, with no count draws, so it reaches beyond them."""
    lo = mixture_cdf(mean, theta, obs - 1.0)
    return lo + v * (mixture_cdf(mean, theta, obs) - lo)


def mixture_quantile(mean, theta, q, max_doublings=40):
    """The predictive mixture's q quantile per cell and protein, the smallest count y with F(y) >= q (q < 1, broadcast
    to cells x proteins), by bisection over counts."""
    q = np.broadcast_to(np.asarray(q, dtype=np.float64), np.shape(mean)[1:])
    assert (q < 1).all(), "a quantile level of 1 has no finite count"
    lo = np.full(q.shape, -1.0)                                    # F(lo) < q throughout
    hi = np.ceil(4 * np.asarray(mean, dtype=np.float64).max(0) + 50)
    for _ in range(max_doublings):
        short = mixture_cdf(mean, theta, hi) < q
        if not short.any():
            break
        hi = np.where(short, 2 * hi, hi)
    while (hi - lo > 1).any():
        mid = np.floor((lo + hi) / 2)
        ok = mixture_cdf(mean, theta, mid) >= q
        open_ = hi - lo > 1
        hi, lo = np.where(open_ & ok, mid, hi), np.where(open_ & ~ok, mid, lo)
    return hi


@torch.no_grad()
def predict(model, data, idx, S=100, seed=0, batch=1024, calibrate=True, n_iw=32, null=None, exact_pit=False,
            tau_scales=(), parts_rows=None):
    """Prediction from RNA alone for the cells idx: S draws of z from the prior, decoded. Returns the
    median and the 5th and 95th percentiles of x per protein; with calibrate, also the count level
    checks against the cells' measured ADT (predictive counts NB(ell (bg + x_s), theta), one per
    draw): randomized PIT, inside the 90% interval, its width and the sample CRPS; and per cell the
    prior predictive log likelihood, the ELBO and the importance weighted log likelihood. With the per
    sample term the cells' samples are new to the model: for the predictive counts each prior draw also
    draws one log gamma from N(0, tau^2), shared by the cell's proteins (NB(ell bg + ell^beta gamma_s x_s,
    theta)), on a generator of its own, while the two log likelihood estimates integrate gamma inside each
    draw (CVAE.evaluate); the median and percentiles stay those of x itself. null: counts in place of the measured ones
    (idx's cells by proteins, from simulate), whose randomized PITs against the same predictive counts are
    returned as pit_null, on a generator of their own, so no other output changes.
    For conformal calibration (2026-11-04), none of which changes another output either: exact_pit adds pit_exact, the
    randomized PIT under the predictive mixture of the same draws' NB means (randomized_pit, its tie breaks on a
    generator of their own); tau_scales adds pit_exact_c<c> for each factor c, the same with every new sample's log
    gamma scaled by c (the same z, gamma and tie break draws); parts_rows, a mask over idx, returns those cells' readout
    parts, parts_bg (ell bg, cells x proteins), parts_spec (the protein part at gamma = 1, cells x draws x proteins)
    and parts_g (each draw's log gamma over tau, cells x draws), from which the mean at any tau scale is rebuilt as
    parts_bg + parts_spec exp(c tau parts_g)."""
    model.eval()
    dev = data.device
    gen = torch.Generator().manual_seed(seed)
    gen_iw = torch.Generator().manual_seed(seed + 7)
    gen_g = torch.Generator().manual_seed(seed + 11)
    rng = np.random.default_rng(seed)
    rng_null = np.random.default_rng([seed, 31])
    rng_exact = np.random.default_rng([seed, 41])
    assert not tau_scales or model.n_samples, "tau scales need the per sample term"
    extra = ((["pit_exact"] + [f"pit_exact_c{c:g}" for c in tau_scales]) if exact_pit else []) + \
        (["parts_bg", "parts_spec", "parts_g"] if parts_rows is not None else [])
    out = {k: [] for k in ["median", "q05", "q95", "pit", "in90", "width90", "crps", "pred_ll", "elbo", "iw_ll", "pit_null"]
           + extra}
    theta = model.theta().cpu().numpy()
    start = 0
    for b in batches(idx, batch):
        u, a, ell, pool = data.get(b)
        mu_p, ls_p = model.prior(model.summary(u))
        eps = torch.randn((S,) + tuple(mu_p.shape), generator=gen).to(dev)
        x = model.decode(mu_p + torch.exp(ls_p) * eps)                      # S x n x p
        xs = x.cpu().numpy()
        q = np.quantile(xs, [0.05, 0.5, 0.95], axis=0)
        out["q05"].append(q[0]), out["median"].append(q[1]), out["q95"].append(q[2])
        rows, start = slice(start, start + len(b)), start + len(b)
        if not calibrate:
            continue
        eps_iw = torch.randn((n_iw,) + tuple(mu_p.shape), generator=gen_iw).to(dev) if n_iw else None
        g = torch.randn((S, len(b)), generator=gen_g).to(dev) if model.n_samples else None
        r = model.evaluate(u, a, ell, pool, eps, None, eps_iw=eps_iw)
        for k in ["pred_ll", "elbo", "iw_ll"]:
            if k in r:
                out[k].append(r[k].cpu().numpy())
        mean = model.mean(x, ell, pool, None if g is None else model.tau() * g).cpu().numpy()
        p = theta[None, None] / (theta[None, None] + mean)                  # numpy's NB: n successes, prob p
        cnt = rng.negative_binomial(theta[None, None] * np.ones_like(mean), p).astype(np.float64)
        obs = a.cpu().numpy().astype(np.float64)
        below, equal = (cnt < obs[None]).sum(0), (cnt == obs[None]).sum(0)
        out["pit"].append((below + rng.random(obs.shape) * equal) / S)
        lo, hi = np.quantile(cnt, [0.05, 0.95], axis=0, method="inverted_cdf")
        out["in90"].append((obs >= lo) & (obs <= hi))
        out["width90"].append(hi - lo)
        out["crps"].append(crps_samples(cnt, obs))
        if exact_pit:
            v = rng_exact.random(obs.shape)
            out["pit_exact"].append(randomized_pit(mean, theta, obs, v))
            for c in tau_scales:
                mc = model.mean(x, ell, pool, c * model.tau() * g).cpu().numpy()
                out[f"pit_exact_c{c:g}"].append(randomized_pit(mc, theta, obs, v))
        if parts_rows is not None and np.asarray(parts_rows)[rows].any():
            keep = torch.from_numpy(np.flatnonzero(np.asarray(parts_rows)[rows])).to(dev)
            bgp = model.mean(torch.zeros_like(x[0]), ell, pool, None)              # ell bg
            out["parts_bg"].append(bgp[keep].cpu().numpy())
            out["parts_spec"].append((model.mean(x, ell, pool, None) - bgp)[:, keep].transpose(0, 1).cpu().numpy())
            out["parts_g"].append((g[:, keep].T if g is not None else torch.zeros((len(keep), S))).cpu().numpy())
        if null is not None:
            a0 = np.asarray(null[rows], dtype=np.float64)
            below, equal = (cnt < a0[None]).sum(0), (cnt == a0[None]).sum(0)
            out["pit_null"].append((below + rng_null.random(a0.shape) * equal) / S)
    return {k: np.concatenate(v) for k, v in out.items() if v}


def draw_log_gamma(model, groups, seed=0):
    """One log gamma per group from N(0, tau^2), shared by all the group's cells (groups: a label per cell, its sample), as a
    sample's gamma is under the per sample term; zeros without it. A generator of its own, seeded with seed."""
    labels, which = np.unique(np.asarray(groups).astype(str), return_inverse=True)
    if not model.n_samples:
        return np.zeros(len(which), dtype=np.float32)
    with torch.no_grad():
        return (float(model.tau()) * torch.randn(len(labels), generator=torch.Generator().manual_seed(seed))).numpy()[which]


@torch.no_grad()
def simulate(model, data, idx, groups, seed=0, batch=1024):
    """The model's own counts for the cells idx, the null for checks on a donor's or sample's cells: one draw of z
    from the prior given each cell's RNA, and with the per sample term one log gamma from N(0, tau^2) per group
    (groups: a label per cell of idx, its sample), shared by all the group's cells and proteins, as a real sample's
    gamma would be (a draw per cell could not make a sample's cells agree); then NB(ell bg + ell^beta gamma x, theta),
    or NB(ell (bg + x), theta) without the term. Returns the counts (cells by proteins) and each cell's log gamma."""
    model.eval()
    dev = data.device
    gen = torch.Generator().manual_seed(seed)
    rng = np.random.default_rng(seed)
    lg = draw_log_gamma(model, groups, seed + 1)
    theta = model.theta().cpu().numpy()
    out, start = [], 0
    for b in batches(idx, batch):
        u, _, ell, pool = data.get(b)
        mu_p, ls_p = model.prior(model.summary(u))
        z = mu_p + torch.exp(ls_p) * torch.randn(tuple(mu_p.shape), generator=gen).to(dev)
        g = torch.from_numpy(lg[start:start + len(b)]).to(dev) if model.n_samples else None
        mean = model.mean(model.decode(z), ell, pool, g).cpu().numpy()
        out.append(rng.negative_binomial(theta[None] * np.ones_like(mean), theta[None] / (theta[None] + mean)).astype(np.float64))
        start += len(b)
    return np.concatenate(out), lg


def own_slope_share(model, data, rows, pairs, seed=0, max_cells=20000, batch=2048):
    """Share of negative own gene slopes (own_slopes, cells by pairs) over up to max_cells of rows, drawn
    without replacement by a generator of its own, so a model gives the same share wherever it is computed."""
    rows = np.asarray(rows)
    if len(rows) > max_cells:
        rows = np.sort(np.random.default_rng(seed).choice(rows, max_cells, replace=False))
    s = np.concatenate([model.own_slopes(data.get(b)[0], pairs).detach().cpu().numpy() for b in batches(rows, batch)])
    return float((s < 0).mean())


def save(model, path, extra=None):
    torch.save({"config": model.config, "state": model.state_dict(), **(extra or {})}, path)


def load(path, map_location="cpu"):
    ck = torch.load(path, map_location=map_location, weights_only=False)
    cfg = dict(ck["config"])
    model = CVAE(**cfg)
    model.load_state_dict(ck["state"])
    return model, ck
