"""Thin CITE-seq RNA counts to look like a Xenium slide.

A profile (built by phase1/xenium_profile.py) holds, for one slide:
    genes        reference gene names covered by the slide's panel
    efficiency   relative detection efficiency per gene, Xenium versus the reference
                 (median 1; only ratios between genes matter)
    totals       sorted transcripts per cell on the slide, over those genes
    median_genes median genes detected per cell on the slide

Each held out cell keeps its rank in depth: a cell at the 30th percentile of
efficiency weighted reference depth gets the slide's 30th percentile transcript count.
Each count is then kept with probability min(1, s_c * e_g), with s_c solved per cell so
the expected total, counting genes whose probability is capped at 1, matches the
target. Cells already shallower than their target keep all their counts (reported as
capped). Segmentation mixing between neighboring cells is not
modeled.
"""
import numpy as np
import scipy.sparse as sp


def load_profile(path):
    z = np.load(path, allow_pickle=False)
    return {"name": str(z["name"]), "genes": [str(g) for g in z["genes"]], "efficiency": z["efficiency"],
            "totals": np.sort(z["totals"]), "median_genes": float(z["median_genes"])}


def solve_scale(x, eg, rows, n_cells, target, iters=40):
    """Per cell scale s with sum_g x_g * min(1, s * e_g) = target, by bisection in log space.
    Genes whose keep probability reaches 1 stop contributing more, so ignoring that cap
    would leave cells short of their target. Cells that cannot reach it get the scale
    that keeps every count with nonzero efficiency."""
    pos = eg > 0
    reach = np.bincount(rows, weights=x * pos, minlength=n_cells)          # most a cell can keep
    smax = np.ones(n_cells)
    np.maximum.at(smax, rows[pos], 1.0 / eg[pos])                           # every count kept
    lo = np.full(n_cells, 1e-12)
    hi = smax.copy()
    goal = np.minimum(target, reach)
    for _ in range(iters):
        mid = np.sqrt(lo * hi)
        got = np.bincount(rows, weights=x * np.minimum(1.0, mid[rows] * eg), minlength=n_cells)
        low = got < goal
        lo = np.where(low, mid, lo)
        hi = np.where(low, hi, mid)
    return np.where(target >= reach, smax, np.sqrt(lo * hi))


def thin_to_profile(X, var_names, prof, rng):
    """Return (thinned CSR matrix, report dict). X is cells x genes raw counts."""
    X = sp.csr_matrix(X, dtype=np.float32)
    pos = {g: i for i, g in enumerate(prof["genes"])}
    e = np.array([prof["efficiency"][pos[g]] if g in pos else 0.0 for g in var_names], dtype=np.float64)
    before_counts = np.asarray(X.sum(1)).ravel()
    before_genes = np.diff(X.indptr)

    depth = np.asarray(X @ e).ravel()  # efficiency weighted depth
    q = (np.argsort(np.argsort(depth, kind="stable"), kind="stable") + 0.5) / len(depth)
    target = np.quantile(prof["totals"], q)

    rows = np.repeat(np.arange(X.shape[0]), np.diff(X.indptr))
    s = solve_scale(X.data, e[X.indices], rows, X.shape[0], target)
    p = np.minimum(1.0, s[rows] * e[X.indices])
    kept = rng.binomial(np.round(X.data).astype(np.int64), p).astype(np.float32)
    Y = sp.csr_matrix((kept, X.indices.copy(), X.indptr.copy()), shape=X.shape)
    Y.eliminate_zeros()

    expected = np.bincount(rows, weights=X.data * p, minlength=X.shape[0])
    after_counts = np.asarray(Y.sum(1)).ravel()
    after_genes = np.diff(Y.indptr)
    report = {
        "profile": prof["name"],
        "median_counts_before": float(np.median(before_counts)),
        "median_counts_after": float(np.median(after_counts)),
        "target_median_counts": float(np.median(prof["totals"])),
        "median_genes_before": float(np.median(before_genes)),
        "median_genes_after": float(np.median(after_genes)),
        "target_median_genes": prof["median_genes"],
        "frac_cells_capped": float(np.mean(expected < 0.95 * target)),
        "frac_genes_without_efficiency": float(np.mean(e == 0)),
    }
    return Y, report
