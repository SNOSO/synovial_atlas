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


def nb_logpmf(a, mean, theta, eps=1e-8):
    """log NB(a | mean, theta), dispersion theta (variance mean + mean^2 / theta)."""
    return (torch.lgamma(a + theta) - torch.lgamma(theta) - torch.lgamma(a + 1)
            + theta * (torch.log(theta + eps) - torch.log(theta + mean + eps))
            + a * (torch.log(mean + eps) - torch.log(theta + mean + eps)))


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
                 bg_init=None, theta_init=10.0, x_scale=None, fixed_bg=False):
        super().__init__()
        self.config = dict(n_genes=n_genes, n_prot=n_prot, n_pools=n_pools, d=d, width=width,
                           dec_width=dec_width, dropout=dropout, theta_init=theta_init, fixed_bg=fixed_bg)
        self.fixed_bg = fixed_bg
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

    def loglik(self, a, x, ell, pool):
        """Per cell log p(a | x), summed over proteins; x may carry leading draw dimensions."""
        mean = ell[..., None] * (self.bg(pool) + x)
        return nb_logpmf(a, mean, self.theta()).sum(-1)

    # objectives
    def objective(self, u, a, ell, pool, beta=1.0, hybrid=None, n_hybrid=8):
        """Per cell training objective and its parts (to maximize)."""
        h = self.summary(u)
        mu_p, ls_p = self.prior(h)
        mu_q, ls_q = self.posterior(u, torch.log1p(a / ell[:, None]))
        z = mu_q + torch.exp(ls_q) * torch.randn_like(mu_q)
        rec = self.loglik(a, self.decode(z), ell, pool)
        kl = kl_normal(mu_q, ls_q, mu_p, ls_p)
        obj = rec - beta * kl
        parts = {"rec": rec, "kl": kl, "elbo": rec - kl}
        if hybrid is not None:
            eps = torch.randn((n_hybrid,) + mu_p.shape, device=u.device)
            ll = self.loglik(a, self.decode(mu_p + torch.exp(ls_p) * eps), ell, pool)
            gsnn = torch.logsumexp(ll, 0) - math.log(n_hybrid)
            obj = hybrid * obj + (1 - hybrid) * gsnn
            parts["gsnn"] = gsnn
        return obj, parts

    @torch.no_grad()
    def evaluate(self, u, a, ell, pool, eps_prior, eps_q=None, n_iw=0, eps_iw=None):
        """Per cell: the prior predictive log likelihood log mean_s p(a | z_s), z_s from the prior on
        the given draws eps_prior (S x cells x d); the ELBO on the draw eps_q (helper sees ADT); and the
        importance weighted log likelihood with the helper as proposal, on the draws eps_iw (K x cells
        x d), or on n_iw fresh draws."""
        h = self.summary(u)
        mu_p, ls_p = self.prior(h)
        S = eps_prior.shape[0]
        ll = self.loglik(a, self.decode(mu_p + torch.exp(ls_p) * eps_prior), ell, pool)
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
            w = self.loglik(a, self.decode(zk), ell, pool) + lp - lq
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
    value differs the device copy is dropped for the host path (check_differences counts the differing values)."""

    def __init__(self, X, A, ell, pool, device, on_device=True, check=3):
        self.X, self.A = X.tocsr(), np.asarray(A, dtype=np.float32)
        self.pool, self.device, self._dev = np.asarray(pool, dtype=np.int64), device, None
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
        own_k=8, seed=0, log=print):
    """Train on train_idx, stopping on the inner validation cells' importance weighted log likelihood
    (stop_on="iw_ll", n_iw helper draws) or prior predictive log likelihood ("pred_ll", s_stop prior
    draws), both on draws fixed for the whole run. Returns the best model's state and the history."""
    dev = data.device
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    gen = torch.Generator().manual_seed(seed + 1)
    val_eps = torch.randn((s_stop, len(val_idx), model.d), generator=gen)
    val_eps_q = torch.randn((len(val_idx), model.d), generator=gen)
    val_eps_iw = torch.randn((n_iw, len(val_idx), model.d), generator=gen) if n_iw else None
    own_pairs = list(own_pairs)
    best, best_state, wait, hist = -np.inf, None, 0, []
    for epoch in range(max_epochs):
        t0 = time.time()
        beta = min(1.0, epoch / warmup) if warmup > 0 else 1.0
        model.train()
        tot = {"loss": 0.0, "rec": 0.0, "kl": 0.0, "own": 0.0, "n": 0}
        for b in batches(train_idx, batch_size, rng):
            u, a, ell, pool = data.get(b)
            obj, parts = model.objective(u, a, ell, pool, beta, hybrid)
            loss = -obj.mean()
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
        hist.append(row)
        log(f"epoch {epoch:3d} beta {beta:.2f} train loss {row['train_loss']:.2f} kl {row['train_kl']:.2f}"
            f" | inner val iw {row.get('val_iw_ll', float('nan')):.2f} prior draws {row['val_pred_ll']:.2f}"
            f" elbo {row['val_elbo']:.2f} | {row['seconds']:.0f}s")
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


@torch.no_grad()
def predict(model, data, idx, S=100, seed=0, batch=1024, calibrate=True, n_iw=32):
    """Prediction from RNA alone for the cells idx: S draws of z from the prior, decoded. Returns the
    median and the 5th and 95th percentiles of x per protein; with calibrate, also the count level
    checks against the cells' measured ADT (predictive counts NB(ell (bg + x_s), theta), one per
    draw): randomized PIT, inside the 90% interval, its width and the sample CRPS; and per cell the
    prior predictive log likelihood, the ELBO and the importance weighted log likelihood."""
    model.eval()
    dev = data.device
    gen = torch.Generator().manual_seed(seed)
    gen_iw = torch.Generator().manual_seed(seed + 7)
    rng = np.random.default_rng(seed)
    out = {k: [] for k in ["median", "q05", "q95", "pit", "in90", "width90", "crps", "pred_ll", "elbo", "iw_ll"]}
    theta = model.theta().cpu().numpy()
    for b in batches(idx, batch):
        u, a, ell, pool = data.get(b)
        mu_p, ls_p = model.prior(model.summary(u))
        eps = torch.randn((S,) + tuple(mu_p.shape), generator=gen).to(dev)
        x = model.decode(mu_p + torch.exp(ls_p) * eps)                      # S x n x p
        xs = x.cpu().numpy()
        q = np.quantile(xs, [0.05, 0.5, 0.95], axis=0)
        out["q05"].append(q[0]), out["median"].append(q[1]), out["q95"].append(q[2])
        if not calibrate:
            continue
        eps_iw = torch.randn((n_iw,) + tuple(mu_p.shape), generator=gen_iw).to(dev) if n_iw else None
        r = model.evaluate(u, a, ell, pool, eps, None, eps_iw=eps_iw)
        for k in ["pred_ll", "elbo", "iw_ll"]:
            if k in r:
                out[k].append(r[k].cpu().numpy())
        mean = (ell[None, :, None] * (model.bg(pool)[None] + x)).cpu().numpy()
        p = theta[None, None] / (theta[None, None] + mean)                  # numpy's NB: n successes, prob p
        cnt = rng.negative_binomial(theta[None, None] * np.ones_like(mean), p).astype(np.float64)
        obs = a.cpu().numpy().astype(np.float64)
        below, equal = (cnt < obs[None]).sum(0), (cnt == obs[None]).sum(0)
        out["pit"].append((below + rng.random(obs.shape) * equal) / S)
        lo, hi = np.quantile(cnt, [0.05, 0.95], axis=0, method="inverted_cdf")
        out["in90"].append((obs >= lo) & (obs <= hi))
        out["width90"].append(hi - lo)
        out["crps"].append(crps_samples(cnt, obs))
    return {k: np.concatenate(v) for k, v in out.items() if v}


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
