"""Each CITE-seq cell's depth factor from its background antibodies, dsb style for data without
empty droplets (dsb's ModelNegativeADTnorm), kept on the count scale.

1. Per sequencing pool and antibody, a two component mixture of log1p counts across the pool's
   cells; the lower component is that antibody's negative population there. An antibody whose lower
   component holds under min_negative of the pool's cells has no clear negative population in that
   pool and is left out of its cells' fits.
2. Each cell's log1p counts are centered on those negative centers (not divided by their SD, so
   differences stay log count ratios), and a two component mixture across the cell's antibodies
   gives mu1, the mean of its lower component: how far the cell's background sits above its pool's.
   Whether a cell has two modes is decided by BIC (one Gaussian against two, fitted to its centered
   values): a two component fit always splits even a single mode's noise into two apparently
   separated parts, whose lower mean sits about 0.8 SD below the mode's center. Where one mode wins
   (or the fit fails, or the lower component holds under 10% of the cell's antibodies), mu1 is the
   mean of the densest half of the cell's centered values (the shortest interval holding half of
   them). Such cells are not all background: on AMP they still carry 9% to 36% of antibodies more
   than one log unit above background, spread out rather than in a second cluster, which pulls the
   median of all their values up (by 0.085 log units against the densest half); the background
   antibodies are the majority and the tightest cluster, so the densest half sits on them. On cells
   with two modes it agrees with the mixture's mu1 (median gap 0.01 on AMP).
3. The depth factor is exp(mu1), divided by its median over cells.

Centering per antibody first is what keeps mu1 a property of the cell: on raw counts the lower
component would collect whichever antibodies have low baseline counts, so it would follow the
cell type (which antibodies the cell lacks) rather than depth.
"""
import numpy as np
import pandas as pd


def em2(x, mask=None, n_iter=300, tol=1e-6, var_floor=1e-4):
    """Two component 1D Gaussian mixtures, one per row of x, fitted together. mask marks the values
    each row uses (all by default). Returns a DataFrame with, per row, mu1 <= mu2, sd1, sd2, w1 (the
    lower component's weight), n (values used), converged, and the log likelihoods of the two
    component fit (ll2) and of a single Gaussian (ll1), with two_modes when BIC prefers two."""
    x = np.asarray(x, dtype=np.float64)
    m = np.ones_like(x, dtype=bool) if mask is None else np.asarray(mask, dtype=bool)
    n = m.sum(1)
    xm = np.where(m, x, np.nan)
    with np.errstate(all="ignore"):
        mu1, mu2 = np.nanpercentile(xm, 25, axis=1), np.nanpercentile(xm, 75, axis=1)
        v = np.nanvar(xm, axis=1)
    same = ~(mu2 > mu1)
    spread = np.sqrt(np.maximum(v, var_floor))
    mu1 = np.where(same, mu1 - 0.5 * spread, mu1)
    mu2 = np.where(same, mu2 + 0.5 * spread, mu2)
    v1 = v2 = np.maximum(v / 4, var_floor)
    w1 = np.full(len(x), 0.5)
    converged = np.zeros(len(x), dtype=bool)
    xz = np.where(m, x, 0.0)
    for _ in range(n_iter):
        l1 = np.log(np.maximum(w1, 1e-12))[:, None] - 0.5 * np.log(2 * np.pi * v1)[:, None] - (xz - mu1[:, None]) ** 2 / (2 * v1[:, None])
        l2 = np.log(np.maximum(1 - w1, 1e-12))[:, None] - 0.5 * np.log(2 * np.pi * v2)[:, None] - (xz - mu2[:, None]) ** 2 / (2 * v2[:, None])
        r1 = np.where(m, 1 / (1 + np.exp(np.clip(l2 - l1, -50, 50))), 0.0)
        r2 = np.where(m, 1 - r1, 0.0)
        s1, s2 = r1.sum(1), r2.sum(1)
        new1 = (r1 * xz).sum(1) / np.maximum(s1, 1e-12)
        new2 = (r2 * xz).sum(1) / np.maximum(s2, 1e-12)
        v1 = np.maximum((r1 * (xz - new1[:, None]) ** 2).sum(1) / np.maximum(s1, 1e-12), var_floor)
        v2 = np.maximum((r2 * (xz - new2[:, None]) ** 2).sum(1) / np.maximum(s2, 1e-12), var_floor)
        w1 = s1 / np.maximum(n, 1)
        delta = np.maximum(np.abs(new1 - mu1), np.abs(new2 - mu2))
        mu1, mu2 = new1, new2
        converged = delta < tol
        if converged.all():
            break
    swap = mu1 > mu2
    lo, hi = np.where(swap, mu2, mu1), np.where(swap, mu1, mu2)
    sdlo, sdhi = np.sqrt(np.where(swap, v2, v1)), np.sqrt(np.where(swap, v1, v2))
    wlo = np.where(swap, 1 - w1, w1)
    # log likelihoods: the two component fit, and one Gaussian with the row's mean and variance
    l1 = np.log(np.maximum(w1, 1e-300))[:, None] - 0.5 * np.log(2 * np.pi * v1)[:, None] - (xz - mu1[:, None]) ** 2 / (2 * v1[:, None])
    l2 = np.log(np.maximum(1 - w1, 1e-300))[:, None] - 0.5 * np.log(2 * np.pi * v2)[:, None] - (xz - mu2[:, None]) ** 2 / (2 * v2[:, None])
    ll2 = np.where(m, np.logaddexp(l1, l2), 0.0).sum(1)
    with np.errstate(all="ignore"):
        mean, var = np.nanmean(xm, axis=1), np.maximum(np.nanvar(xm, axis=1), var_floor)
    ll1 = np.where(m, -0.5 * np.log(2 * np.pi * var)[:, None] - (xz - mean[:, None]) ** 2 / (2 * var[:, None]), 0.0).sum(1)
    logn = np.log(np.maximum(n, 1))
    two = (-2 * ll2 + 5 * logn) < (-2 * ll1 + 2 * logn)
    return pd.DataFrame({"mu1": lo, "mu2": hi, "sd1": sdlo, "sd2": sdhi, "w1": wlo, "n": n,
                         "converged": converged, "ll1": ll1, "ll2": ll2, "two_modes": two})


def negative_centers(logc, pools, min_negative=0.10, max_cells=20000, seed=0):
    """Per pool and antibody: the lower component's mean of log1p counts across the pool's cells
    (center) and the share of cells it holds (w1); usable says whether w1 reaches min_negative.
    logc: cells x antibodies DataFrame of log1p counts; pools: each cell's pool."""
    rng = np.random.default_rng(seed)
    rows = []
    pools = pd.Series(np.asarray(pools), index=logc.index)
    for p in sorted(pools.unique()):
        idx = np.flatnonzero((pools == p).to_numpy())
        if len(idx) > max_cells:
            idx = np.sort(rng.choice(idx, max_cells, replace=False))
        fit = em2(logc.iloc[idx].to_numpy().T)
        fit.insert(0, "antibody", logc.columns)
        fit.insert(0, "pool", p)
        rows.append(fit)
    out = pd.concat(rows, ignore_index=True)
    out["usable"] = out["w1"] >= min_negative
    return out


def densest_half_mean(values, mask):
    """Per row, the mean of the shortest window of sorted values holding half of the values the mask
    keeps (a robust estimate of the row's main mode)."""
    srt = np.sort(np.where(mask, values, np.inf), axis=1)
    n = mask.sum(1)
    out = np.full(len(n), np.nan)
    for k in np.unique(n):
        if k == 0:
            continue
        r = np.flatnonzero(n == k)
        h = (k + 1) // 2
        x = srt[r, :k]
        i = (x[:, h - 1:] - x[:, :k - h + 1]).argmin(1)
        out[r] = np.mean([x[np.arange(len(r)), i + j] for j in range(h)], axis=0)
    return out


def cell_background(logc, pools, centers, min_lower=0.1, var_floor=0.01):
    """Each cell's mu1 from its centered values on the antibodies usable in its pool. Returns a
    DataFrame with mu1, n_antibodies, fallback (empty when the mixture was used, else why), and for
    the checks the mixture's mu1, its lower component's share w1, the separation, the median of all
    the cell's centered values and the densest half's mean. var_floor (an SD of 0.1 in log counts)
    keeps a component from collapsing onto tied values, such as several antibodies at zero counts."""
    piv = centers.pivot(index="pool", columns="antibody", values="mu1")[logc.columns]
    use = centers.pivot(index="pool", columns="antibody", values="usable")[logc.columns].astype(bool)
    piv.index, use.index = piv.index.astype(str), use.index.astype(str)
    p = np.asarray(pools).astype(str)
    centered = logc.to_numpy() - piv.loc[p].to_numpy()
    mask = use.loc[p].to_numpy()
    fit = em2(centered, mask, var_floor=var_floor)
    sep = (fit.mu2 - fit.mu1) / np.sqrt((fit.sd1 ** 2 + fit.sd2 ** 2) / 2)
    why = np.select([~np.isfinite(fit.mu1) | ~np.isfinite(sep), ~fit.two_modes.to_numpy(), fit.w1 < min_lower],
                    ["failed", "one mode", "lower component under 10%"], "")
    with np.errstate(all="ignore"):
        med = np.nanmedian(np.where(mask, centered, np.nan), axis=1)
    dense = densest_half_mean(centered, mask)
    ok = why == ""
    mu1 = np.where(ok, fit.mu1.to_numpy(), dense)
    return pd.DataFrame({"mu1": mu1, "n_antibodies": mask.sum(1), "fallback": why, "mixture_mu1": fit.mu1.to_numpy(),
                         "w1": fit.w1.to_numpy(), "separation": sep.to_numpy(), "median_all": med,
                         "densest_half": dense}, index=logc.index)


def depth_factor(counts, pools, min_negative=0.10, seed=0, fit=None, max_cells=20000):
    """Depth factor l_c = exp(mu1) / median over cells, with the per pool centers and the per cell
    fits. counts: cells x antibodies DataFrame of raw counts (all antibodies, the unused ones included).
    fit (a boolean mask, all cells by default) picks the cells that set the negative centers and the
    median: every cell's factor still comes from its own counts against those centers. A pool without
    fit cells takes, per antibody, the median center of the other pools. max_cells: the most cells per
    pool the centers' mixtures are fitted on (a random sample above it)."""
    logc = np.log1p(counts.astype(np.float64))
    pools = np.asarray(pools).astype(str)
    fit = np.ones(len(logc), dtype=bool) if fit is None else np.asarray(fit, dtype=bool)
    centers = negative_centers(logc[fit], pools[fit], min_negative, max_cells=max_cells, seed=seed)
    missing = sorted(set(pools) - set(centers["pool"].astype(str)))
    if missing:
        med = centers.groupby("antibody", sort=False).agg(mu1=("mu1", "median"), usable=("usable", "mean"))
        rows = [pd.DataFrame({"pool": p, "antibody": med.index, "mu1": med["mu1"].to_numpy(),
                              "usable": med["usable"].to_numpy() >= 0.5, "filled": True}) for p in missing]
        centers = pd.concat([centers.assign(filled=False)] + rows, ignore_index=True)
    cells = cell_background(logc, pools, centers)
    ell = np.exp(cells["mu1"].to_numpy())
    cells.insert(0, "ell", ell / np.median(ell[fit]))
    return cells, centers


def pool_order(pools):
    """Pool names in order: numeric names by value, then any others alphabetically."""
    return sorted({str(p) for p in pools}, key=lambda s: (not s.isdigit(), int(s) if s.isdigit() else 0, s))


def floor_types(clr, cell_types, fit, min_share=None):
    """Per antibody, its floor types: the cell types in which most fit cells sit at the CLR floor (median
    CLR 0), or, with min_share, those with at least that share of their fit cells at CLR 0. clr: cells x
    antibodies DataFrame."""
    ct = np.asarray(cell_types).astype(str)
    fit = np.asarray(fit, dtype=bool)
    x = pd.DataFrame(clr.to_numpy(dtype=np.float64)[fit], columns=clr.columns)
    if min_share is None:
        med = x.groupby(ct[fit]).median()
        return {ab: sorted(med.index[med[ab] == 0]) for ab in clr.columns}
    share = (x == 0).groupby(ct[fit]).mean()
    return {ab: sorted(share.index[share[ab] >= min_share]) for ab in clr.columns}


def floor_centers(logc, pools, cell_types, types, fit, min_cells=20):
    """Negative centers from the floor cells: per pool and antibody, the mean log1p count over the fit cells
    of the antibody's floor types in that pool (n_floor of them); the antibody is used in the pool's cell
    fits when n_floor reaches min_cells. Unlike a mixture's lower component, the mean cannot jump between
    solutions when the cells change. logc: cells x antibodies DataFrame of log1p counts."""
    pools = np.asarray(pools).astype(str)
    ct = np.asarray(cell_types).astype(str)
    fit = np.asarray(fit, dtype=bool)
    x = logc.to_numpy(dtype=np.float64)
    rows = []
    for p in pool_order(pools[fit]):
        in_pool = fit & (pools == p)
        for j, ab in enumerate(logc.columns):
            m = in_pool & np.isin(ct, types[ab])
            n = int(m.sum())
            rows.append({"pool": p, "antibody": ab, "mu1": float(x[m, j].mean()) if n else np.nan, "n_floor": n,
                         "usable": n >= min_cells})
    return pd.DataFrame(rows)


def depth_factor_floor(counts, clr, cell_types, pools, fit=None, min_cells=20, min_share=None):
    """Depth factor l_c with the negative centers taken from the floor cells (floor_centers) instead of a
    mixture; the per cell step is the same as depth_factor's (cell_background), and l_c = exp(mu1) divided
    by its median over the fit cells. The floor types come from the fit cells' CLR (floor_types, with
    min_share as there). counts and clr: cells x
    antibodies DataFrames (all antibodies, the unused ones included). A pool without fit cells takes, per
    antibody, the median center of the other pools. Returns the cells, the centers and the floor types."""
    logc = np.log1p(counts.astype(np.float64))
    pools = np.asarray(pools).astype(str)
    fit = np.ones(len(logc), dtype=bool) if fit is None else np.asarray(fit, dtype=bool)
    types = floor_types(clr, cell_types, fit, min_share)
    centers = floor_centers(logc, pools, cell_types, types, fit, min_cells)
    missing = sorted(set(pools) - set(centers["pool"]))
    if missing:
        med = centers.groupby("antibody", sort=False).agg(mu1=("mu1", "median"), usable=("usable", "mean"))
        rows = [pd.DataFrame({"pool": p, "antibody": med.index, "mu1": med["mu1"].to_numpy(), "n_floor": 0,
                              "usable": med["usable"].to_numpy() >= 0.5, "filled": True}) for p in missing]
        centers = pd.concat([centers.assign(filled=False)] + rows, ignore_index=True)
    cells = cell_background(logc, pools, centers)
    ell = np.exp(cells["mu1"].to_numpy())
    cells.insert(0, "ell", ell / np.median(ell[fit]))
    return cells, centers, types


def depth_factor_floor_adjusted(counts, clr, cell_types, pools, start_ell, fit=None, min_cells=20, min_share=None,
                                tol=0.01, max_rounds=10):
    """Depth factor with floor centers taken net of the floor cells' own depth: each center is the mean of
    log1p(count) - log(l_c) over the antibody's floor cells, so it no longer carries the average depth of
    whichever types are its floor types (deeper myeloid cells, shallower lymphocytes). Starting from start_ell,
    the centers and then the per cell step (cell_background) are recomputed until the depth settles: the 99th
    percentile of the change in log depth between rounds falls under tol, or stops falling (by less than 10% from
    the round before; a few cells whose per cell step switches keep it near 0.02), at most max_rounds rounds.
    Returns the cells
    (ell divided by its median over the fit cells), the centers, the floor types and the rounds."""
    logc = np.log1p(counts.astype(np.float64))
    pools = np.asarray(pools).astype(str)
    fit = np.ones(len(logc), dtype=bool) if fit is None else np.asarray(fit, dtype=bool)
    types = floor_types(clr, cell_types, fit, min_share)
    ell = np.asarray(start_ell, dtype=np.float64)
    ell = ell / np.median(ell[fit])
    rounds = []
    for r in range(1, max_rounds + 1):
        centers = floor_centers(logc.sub(np.log(ell), axis=0), pools, cell_types, types, fit, min_cells)
        missing = sorted(set(pools) - set(centers["pool"]))
        if missing:
            med = centers.groupby("antibody", sort=False).agg(mu1=("mu1", "median"), usable=("usable", "mean"))
            centers = pd.concat([centers.assign(filled=False)] + [pd.DataFrame(
                {"pool": p, "antibody": med.index, "mu1": med["mu1"].to_numpy(), "n_floor": 0,
                 "usable": med["usable"].to_numpy() >= 0.5, "filled": True}) for p in missing], ignore_index=True)
        cells = cell_background(logc, pools, centers)
        new = np.exp(cells["mu1"].to_numpy())
        new = new / np.median(new[fit])
        change = np.abs(np.log(new / ell))
        rounds.append({"round": r, "median_change": float(np.median(change)), "q99_change": float(np.quantile(change, 0.99)),
                       "max_change": float(change.max())})
        ell = new
        q = rounds[-1]["q99_change"]
        if q < tol or (len(rounds) > 1 and q > 0.9 * rounds[-2]["q99_change"]):
            break
    cells.insert(0, "ell", ell)
    return cells, centers, types, rounds


def floor_background(counts, clr, cell_types, pools, ell, fit, trim=0.05, min_cells=20, lowest=1e-3, types=None):
    """Fixed background per pool and antibody, from the fit cells only. An antibody's floor types are
    the cell types in which most fit cells sit at the CLR floor (median CLR 0); its background in a pool
    is the mean of count / l_c over the pool's fit cells of those types with the top `trim` share left
    out (a trimmed mean: a few cells with very high counts make the plain mean an overestimate, and an
    overestimate cannot be undone by the protein value, which only adds). A pool with fewer than
    min_cells such cells takes the antibody's median over the other pools; every value is at least
    `lowest`. counts and clr: cells x antibodies DataFrames with the same columns. Returns the
    background (pools x antibodies), the floor types per antibody (given as types, or found from clr), the
    cells used (pools x antibodies) and which values were filled from other pools."""
    pools = np.asarray(pools).astype(str)
    ct = np.asarray(cell_types).astype(str)
    fit = np.asarray(fit, dtype=bool)
    y = counts.to_numpy(dtype=np.float64) / np.asarray(ell, dtype=np.float64)[:, None]
    found = types if types is not None else floor_types(clr, ct, fit)
    found = {ab: found[ab] for ab in counts.columns}
    empty = [ab for ab, t in found.items() if not t]
    assert not empty, f"no cell type at the CLR floor for {empty}"
    order = pool_order(pools)
    bg = np.full((len(order), counts.shape[1]), np.nan)
    n = np.zeros(bg.shape, dtype=int)
    for j, ab in enumerate(counts.columns):
        m = fit & np.isin(ct, found[ab])
        for k, p in enumerate(order):
            v = np.sort(y[m & (pools == p), j])
            n[k, j] = len(v)
            if len(v) >= min_cells:
                bg[k, j] = v[: max(1, int(len(v) * (1 - trim)))].mean()
    filled = np.isnan(bg)
    if filled.any():
        bg = np.where(filled, np.nanmedian(bg, axis=0)[None, :], bg)
    bg = np.maximum(bg, lowest)
    frame = lambda v: pd.DataFrame(v, index=pd.Index(order, name="pool"), columns=counts.columns)
    return frame(bg), found, frame(n), frame(filled)


def pool_background(counts, pools, ell, seed=0, max_cells=20000):
    """Starting background per pool and antibody: the mean of counts / l_c over the cells in the
    lower component of a two component mixture of log1p(counts / l_c), weighted by membership."""
    rng = np.random.default_rng(seed)
    x = counts.to_numpy(dtype=np.float64) / np.asarray(ell, dtype=np.float64)[:, None]
    pools = np.asarray(pools)
    out = {}
    for p in sorted(pd.unique(pools)):
        idx = np.flatnonzero(pools == p)
        if len(idx) > max_cells:
            idx = np.sort(rng.choice(idx, max_cells, replace=False))
        xs = x[idx].T                                       # antibodies x cells
        fit = em2(np.log1p(xs))
        lx = np.log1p(xs)
        d1 = -0.5 * ((lx - fit.mu1.to_numpy()[:, None]) / fit.sd1.to_numpy()[:, None]) ** 2 - np.log(fit.sd1.to_numpy())[:, None]
        d2 = -0.5 * ((lx - fit.mu2.to_numpy()[:, None]) / fit.sd2.to_numpy()[:, None]) ** 2 - np.log(fit.sd2.to_numpy())[:, None]
        w = fit.w1.to_numpy()[:, None]
        r1 = 1 / (1 + np.exp(np.clip(np.log(np.maximum(1 - w, 1e-12)) + d2 - np.log(np.maximum(w, 1e-12)) - d1, -50, 50)))
        out[p] = (r1 * xs).sum(1) / np.maximum(r1.sum(1), 1e-12)
    return pd.DataFrame(out, index=counts.columns).T
