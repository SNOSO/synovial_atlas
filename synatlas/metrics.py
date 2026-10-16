"""Evaluation metrics: within cell type Spearman and calibration of per cell error.

Spearman is computed per protein inside a group of cells (a cell type, or a cell type
within a CTAP), so it measures whether a method orders cells correctly beyond what
cell identity alone gives. A prediction that is constant within the group (the cell
type mean) has undefined Spearman and is reported as NaN.
"""
import numpy as np
import pandas as pd
from scipy.stats import rankdata


def _rank_cols(M):
    return rankdata(M, axis=0)


def spearman_cols(truth, pred):
    """Spearman per column between two (cells x proteins) arrays. NaN where either is
    constant. Rows that are NaN in a column (a state unseen in training, a gene absent
    from the panel) are dropped for that column only."""
    bad = np.isnan(truth) | np.isnan(pred)
    if bad.any():
        r = np.full(truth.shape[1], np.nan)
        for j in range(truth.shape[1]):
            ok = ~bad[:, j]
            if ok.sum() >= 3:
                r[j] = spearman_cols(truth[ok, j:j + 1], pred[ok, j:j + 1])[0]
        return r
    rt, rp = _rank_cols(truth), _rank_cols(pred)
    rt = rt - rt.mean(0)
    rp = rp - rp.mean(0)
    den = np.sqrt((rt ** 2).sum(0) * (rp ** 2).sum(0))
    with np.errstate(invalid="ignore", divide="ignore"):
        r = (rt * rp).sum(0) / den
    r[den == 0] = np.nan
    return r


def grouped_spearman(truth, preds, groups, proteins, min_cells=50):
    """Long table of Spearman per (group, method, protein).

    truth: (n, p) array. preds: dict method -> (n, p) array. groups: DataFrame of
    grouping columns aligned with the rows.
    """
    rows = []
    keys = list(groups.columns)
    for gval, idx in groups.groupby(keys, observed=True).indices.items():
        if len(idx) < min_cells:
            continue
        gval = gval if isinstance(gval, tuple) else (gval,)
        for m, P in preds.items():
            r = spearman_cols(truth[idx], P[idx])
            for j, prot in enumerate(proteins):
                rows.append((*gval, m, prot, len(idx), r[j]))
    return pd.DataFrame(rows, columns=keys + ["method", "protein", "n_cells", "spearman"])


def donor_bootstrap(truth, preds, cell_type, donor, proteins, methods, n_boot=200, seed=0, min_cells=50,
                    pairs=None):
    """Percentile CI of within cell type Spearman by resampling held out donors.

    Returns rows (cell_type, method, protein, lo, hi, kind). kind "value" is the CI of a
    method's Spearman; kind "difference" is the CI of a minus b for each (a, b) in pairs,
    with both scored on the same resampled donors. pairs defaults to the first method
    against each of the others."""
    pairs = pairs or [(methods[0], m) for m in methods[1:]]
    need = list(dict.fromkeys(list(methods) + [x for p in pairs for x in p]))
    rng = np.random.default_rng(seed)
    cell_type = np.asarray(cell_type)
    donor = np.asarray(donor)
    out = []
    for ct in np.unique(cell_type):
        sel = np.flatnonzero(cell_type == ct)
        d_sel = donor[sel]
        uniq = np.unique(d_sel)
        by_d = {d: sel[d_sel == d] for d in uniq}
        draws = {m: [] for m in need}
        for _ in range(n_boot):
            pick = rng.choice(uniq, size=len(uniq), replace=True)
            idx = np.concatenate([by_d[d] for d in pick])
            if len(idx) < min_cells:
                continue
            for m in need:
                draws[m].append(spearman_cols(truth[idx], preds[m][idx]))
        if not draws[need[0]]:
            continue
        D = {m: np.vstack(v) for m, v in draws.items()}
        for m in methods:
            lo, hi = np.nanpercentile(D[m], [2.5, 97.5], axis=0)
            for j, p in enumerate(proteins):
                out.append((ct, m, p, lo[j], hi[j], "value"))
        for x, y in pairs:
            lo, hi = np.nanpercentile(D[x] - D[y], [2.5, 97.5], axis=0)
            for j, p in enumerate(proteins):
                out.append((ct, f"{x}-minus-{y}", p, lo[j], hi[j], "difference"))
    return pd.DataFrame(out, columns=["cell_type", "method", "protein", "ci_lo", "ci_hi", "kind"])


def pooled_median_difference_bootstrap(truth, preds, cell_type, donor, proteins, expressed, a, b, n_boot=1000,
                                       level=0.9, seed=0, min_cells=50):
    """The stage A pass test pooled over cell types: per cell type, a minus b in median within cell type
    Spearman over the proteins expressed in the type; the statistic is the median of those differences
    over the cell types. Each draw resamples the held out donors once, across all cell types. Returns
    (pooled, by_type): pooled holds the point, the bootstrap SD, the percentile interval at level and
    the draws (D); by_type holds each cell type's point difference and its interval from the same draws."""
    rng = np.random.default_rng(seed)
    cell_type, donor = np.asarray(cell_type), np.asarray(donor)
    types = []
    for ct in np.unique(cell_type):
        cols = [j for j, p in enumerate(proteins) if (ct, p) in expressed]
        sel = np.flatnonzero(cell_type == ct)
        if len(sel) >= min_cells and cols:
            d_sel = donor[sel]
            types.append((ct, cols, sel, {d: sel[d_sel == d] for d in np.unique(d_sel)}))

    def diffs(pick):
        out = []
        for ct, cols, sel, by_d in types:
            idx = sel if pick is None else np.concatenate([by_d[d] for d in pick if d in by_d] or [np.array([], int)])
            if len(idx) < min_cells:
                out.append(np.nan)
                continue
            T = truth[np.ix_(idx, cols)]
            out.append(np.nanmedian(spearman_cols(T, preds[a][np.ix_(idx, cols)]))
                       - np.nanmedian(spearman_cols(T, preds[b][np.ix_(idx, cols)])))
        return np.array(out)

    point = diffs(None)
    uniq = np.unique(donor)
    draws = np.vstack([diffs(rng.choice(uniq, size=len(uniq), replace=True)) for _ in range(n_boot)])
    pooled_draws = np.nanmedian(draws, axis=1)
    q = (1 - level) / 2 * 100
    lo, hi = np.nanpercentile(pooled_draws, [q, 100 - q])
    pooled = {"point": float(np.nanmedian(point)), "sd": float(np.nanstd(pooled_draws)), "ci_lo": float(lo),
              "ci_hi": float(hi), "level": level, "n_boot": n_boot, "draws": pooled_draws}
    tlo, thi = np.nanpercentile(draws, [q, 100 - q], axis=0)
    by_type = pd.DataFrame({"cell_type": [t[0] for t in types], "n_proteins": [len(t[1]) for t in types],
                            "difference": point, "ci_lo": tlo, "ci_hi": thi, "sd": np.nanstd(draws, axis=0)})
    return pooled, by_type


def tied_pass_rate(draws, margin):
    """The chance that a pair tied in truth passes the test (the lower end of the 90% percentile interval
    at least margin), taking the bootstrap distribution, centered at 0, as the statistic's sampling
    distribution: an observed d passes when d + q05 >= margin."""
    d0 = np.asarray(draws) - np.nanmean(draws)
    q05 = np.nanpercentile(d0, 5)
    return float(np.mean(d0 >= margin - q05))


def margin_for_power(draws, power=0.8):
    """The margin a tied pair needs to pass with the given chance: q05 + q(1 - power) of the centered
    bootstrap distribution (about -2.49 SD at 80% for a normal one)."""
    d0 = np.asarray(draws) - np.nanmean(draws)
    return float(np.nanpercentile(d0, 5) + np.nanpercentile(d0, 100 * (1 - power)))


def lineage_spearman(truth, preds, cell_type, lineage, proteins, expressed, methods, idx=None,
                     min_cells=50):
    """Per (lineage, protein): within cell type Spearman averaged over the lineage's cell
    types that express the protein, weighted by cell count. expressed is a set of
    (cell_type, protein) pairs. Returns {method: DataFrame lineage x protein}."""
    idx = np.arange(len(truth)) if idx is None else idx
    ct, lin = np.asarray(cell_type)[idx], np.asarray(lineage)[idx]
    acc = {m: {} for m in methods}
    for c in np.unique(ct):
        rows = idx[ct == c]
        if len(rows) < min_cells:
            continue
        L = lin[ct == c][0]
        w = np.array([(c, p) in expressed for p in proteins], dtype=float) * len(rows)
        for m in methods:
            r = spearman_cols(truth[rows], preds[m][rows])
            num, den = acc[m].get(L, (np.zeros(len(proteins)), np.zeros(len(proteins))))
            ok = np.isfinite(r) & (w > 0)
            acc[m][L] = (num + np.where(ok, r * w, 0), den + np.where(ok, w, 0))
    res = {}
    for m in methods:
        with np.errstate(invalid="ignore"):
            res[m] = pd.DataFrame({L: num / np.where(den > 0, den, np.nan) for L, (num, den) in acc[m].items()},
                                  index=proteins).T
    return res


def lineage_bootstrap(truth, preds, cell_type, lineage, donor, proteins, expressed, methods,
                      n_boot=200, seed=0, min_cells=50):
    """Point estimates and donor bootstrap draws of lineage_spearman. Donors are resampled
    once per draw for all cell types, so differences between methods are paired."""
    point = lineage_spearman(truth, preds, cell_type, lineage, proteins, expressed, methods,
                             min_cells=min_cells)
    rng = np.random.default_rng(seed)
    donor = np.asarray(donor)
    uniq = np.unique(donor)
    by_d = {d: np.flatnonzero(donor == d) for d in uniq}
    draws = {m: [] for m in methods}
    for _ in range(n_boot):
        idx = np.concatenate([by_d[d] for d in rng.choice(uniq, size=len(uniq), replace=True)])
        r = lineage_spearman(truth, preds, cell_type, lineage, proteins, expressed, methods, idx,
                             min_cells=min_cells)
        for m in methods:
            draws[m].append(r[m].reindex(index=point[m].index, columns=point[m].columns).to_numpy())
    return point, {m: np.stack(v) for m, v in draws.items()}


def rank_normalize_within(M, groups):
    """Percentile ranks (0 to 1) per column inside each group, so errors are comparable
    across proteins and cell types."""
    out = np.full(M.shape, np.nan, dtype=np.float32)
    for idx in pd.Series(np.arange(len(groups))).groupby(np.asarray(groups)).indices.values():
        if len(idx) < 2:
            continue
        r = _rank_cols(M[idx])
        out[idx] = (r - 1) / (len(idx) - 1)
    return out


def per_cell_error(truth, pred, groups):
    """Mean squared difference of within group percentile ranks across proteins."""
    return np.nanmean((rank_normalize_within(truth, groups) - rank_normalize_within(pred, groups)) ** 2, axis=1)


def calibration_table(error, confidence, n_bins=10):
    """Mean error per confidence decile (decile 1 = least confident)."""
    q = pd.qcut(pd.Series(confidence).rank(method="first"), n_bins, labels=False) + 1
    t = pd.DataFrame({"decile": q, "error": error, "confidence": confidence})
    return t.groupby("decile").agg(mean_error=("error", "mean"), mean_conf=("confidence", "mean"),
                                   n=("error", "size")).reset_index()


def error_retention(error, confidence, fractions=np.linspace(0, 0.5, 51)):
    """Mean error of the cells kept after masking the least confident fraction, with
    the oracle (mask the worst cells first) for reference."""
    order = np.argsort(confidence)
    worst = np.argsort(-error)
    n = len(error)
    rows = []
    for f in fractions:
        k = int(round(f * n))
        rows.append((f, error[order[k:]].mean(), error[worst[k:]].mean()))
    return pd.DataFrame(rows, columns=["masked_fraction", "mean_error_kept", "oracle_mean_error_kept"])


def share_of_error(error, confidence, bottom=(0.1, 0.2)):
    """Share of total error carried by the least confident fraction of cells."""
    order = np.argsort(confidence)
    tot = error.sum()
    return {f"share_err_bottom{int(b*100)}": error[order[:int(round(b * len(error)))]].sum() / tot
            for b in bottom}
