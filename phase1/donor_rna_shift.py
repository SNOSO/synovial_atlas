"""Mac debugging: check 2 of notes/per_sample_protein_term.md's "Two donor effect checks" (written 2026-11-16, before
it ran): whether a donor's RNA pooled over its cells predicts its measured shift, on donors left out of the fit,
against shuffled donors. Nothing is trained or predicted here.

The shift, as phase1/inner_checks.py defines it for donors_inner.csv (its own donor_pairs and expressed_in_type): for
each cell type with at least 20 of the donor's cells, per protein, the median PIT minus 0.5; the donor's shift is the
mean over its expressed pairs. For the 70 held out donors it comes from Alpine's held out predictions (each cell's PIT,
copied into the work folder), each donor from the fold that never trained on it; first, the same code on Alpine's
inner predictions must reproduce donors_inner.csv. Beside them, the 31 inner donors' shifts from donors_inner.csv.

The pooled RNA comes from the reference's panel counts (ref_panel.h5ad), over each donor's held out cells, as log
counts per million, in two versions:
    within  (primary) summed within each qualifying cell type (the plan's endothelial, fibroblast, myeloid and T cell:
            at least 50 cells in at least 80% of the 70 donors), each type centered over the training donors that
            reach the floor within each training set, the four placed side by side, a missing type entered as 0
    all     (beside it) summed over all of the donor's held out cells
Each is fitted by leaving one donor out: the top 5 principal components of the training donors' profiles (unscaled)
and a least squares fit of the shift on them. The score is the Spearman between predicted and measured shifts over
the left out donors, against 1,000 shuffles of the shifts across donors (seed 0); p is the share of shuffles at or
above the observed. Baselines the same way: RNA depth (log median panel counts per cell), cell type composition (the
shares of the six types) and sequencing pool (the shares of the pools), each alone; and the RNA beyond them, the
shift's residual after all three, fitted within each training set, predicted from the components.

    python phase1/donor_rna_shift.py --out work/phase1/debug_donor_rna_cvae_fixbg_combc_d24_w256_own0.1
"""
import argparse
import glob
import os
import sys
import time

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
import inner_checks as I  # noqa: E402

RUN = "cvae_fixbg_combc_d24_w256_own0.1"
TYPES = ["B cell", "Endothelial", "Fibroblast", "Myeloid", "NK", "T cell"]
WITHIN = ["Endothelial", "Fibroblast", "Myeloid", "T cell"]        # the plan's qualifying types
FLOOR, SHARE, MIN_SHIFT_CELLS, K, N_SHUFFLE, SEED = 50, 0.8, 20, 5, 1000, 0


def log(msg, fh, t0=[time.time()]):
    line = f"[{time.time() - t0[0]:6.0f}s] {msg}"
    print(line, flush=True)
    try:
        fh.write(line + "\n")
        fh.flush()
    except OSError as e:          # a synced folder can stall a write; stdout keeps the line
        print(f"(log.txt write failed: {e})", flush=True)


def read_folds(run_dir, name):
    import anndata as ad
    parts = [ad.read_h5ad(f) for f in sorted(glob.glob(os.path.join(run_dir, "fold*", name)))]
    assert len(parts) == 5, f"{name}: {len(parts)} folds"
    return parts


def donor_shift(pit, cell_type, donor, prots, expressed):
    dp = I.donor_pairs(pit, cell_type, donor, prots, expressed, MIN_SHIFT_CELLS)
    return dp[dp.expressed].groupby("donor")["shift"].agg(pairs="size", shift="mean")


def log_cpm(v):
    return np.log1p(1e6 * v / v.sum())


def ols_predict(Xtr, ytr, Xte):
    A = np.column_stack([np.ones(len(Xtr)), Xtr])
    beta = np.linalg.lstsq(A, ytr, rcond=None)[0]
    return np.concatenate([[1.0], Xte]) @ beta, A @ beta


def components(train, test, k=K):
    """The top k principal components of the training rows (centered on their mean, unscaled); scores for both."""
    mu = train.mean(0)
    u, s, vt = np.linalg.svd(train - mu, full_matrices=False)
    v = vt[:k].T
    return (train - mu) @ v, (test - mu) @ v


def loo_scores(feats_fn, n):
    """For each left out donor: (training indices, training component scores, the left out donor's scores)."""
    out = []
    for i in range(n):
        tr = np.setdiff1d(np.arange(n), [i])
        Ftr, Fte = feats_fn(tr, i)
        out.append((tr, *components(Ftr, Fte)))
    return out


def within_features(L, has):
    """L: per qualifying type, donors x genes log counts per million; has: donors x types, the type reaches the floor.
    Each type centered over the training donors that reach the floor, a missing type 0, the types side by side."""
    def f(tr, i):
        blocks_tr, blocks_te = [], []
        for t in range(len(L)):
            ok = tr[has[tr, t]]
            c = L[t][ok].mean(0)
            Z = np.where(has[:, t:t + 1], L[t] - c, 0.0)
            blocks_tr.append(Z[tr]), blocks_te.append(Z[i])
        return np.hstack(blocks_tr), np.concatenate(blocks_te)
    return f


def run_models(y, comps, base):
    """Left out predictions for each model; base: the three baselines' features, donors x columns."""
    n = len(y)
    pred = {m: np.zeros(n) for m in ("rna", "depth", "composition", "pool")}
    resid_pred, resid_meas = np.zeros(n), np.zeros(n)
    for (tr, Str, Ste), i in zip(comps, range(n)):
        pred["rna"][i] = ols_predict(Str, y[tr], Ste)[0]
        for m, cols in base["alone"].items():
            pred[m][i] = ols_predict(cols[tr], y[tr], cols[i])[0]
        allb = base["all"]
        b_te, b_fit = ols_predict(allb[tr], y[tr], allb[i])
        r_tr = y[tr] - b_fit
        resid_pred[i] = ols_predict(Str, r_tr, Ste)[0]
        resid_meas[i] = y[i] - b_te
    sc = {m: spearmanr(p, y)[0] for m, p in pred.items()}
    sc["rna_beyond_baselines"] = spearmanr(resid_pred, resid_meas)[0]
    return sc, pred


def test_set(name, donors, y, versions, base_df, fh, rows, preds):
    """versions: {version: (donor mask, features function)}; every model scored against N_SHUFFLE shuffles."""
    for version, (mask, feats_fn) in versions.items():
        d = np.asarray(donors)[mask]
        yy = np.asarray(y)[mask]
        b = base_df.loc[d]
        base = {"alone": {"depth": b[["log_depth"]].to_numpy(),
                          "composition": b[[c for c in b.columns if c.startswith("share_")][:-1]].to_numpy(),
                          "pool": b[[c for c in b.columns if c.startswith("pool_")][:-1]].to_numpy()}}
        base["all"] = np.hstack(list(base["alone"].values()))
        comps = loo_scores(lambda tr, i: feats_fn(np.flatnonzero(mask)[tr], np.flatnonzero(mask)[i]), len(d))
        obs, pred = run_models(yy, comps, base)
        rng = np.random.default_rng(SEED)
        null = {m: [] for m in obs}
        for _ in range(N_SHUFFLE):
            s, _ = run_models(rng.permutation(yy), comps, base)
            for m in s:
                null[m].append(s[m])
        for m in obs:
            nm = np.asarray(null[m])
            rows.append({"donors": name, "version": version, "model": m, "n_donors": len(d), "spearman": obs[m],
                         "null_q95": float(np.quantile(nm, 0.95)), "p": float(np.mean(nm >= obs[m]))})
            log(f"{name}, {version}: {m:21s} n={len(d)} Spearman {obs[m]:+.3f}, shuffles' 95th percentile "
                f"{np.quantile(nm, 0.95):+.3f}, p {np.mean(nm >= obs[m]):.3f}", fh)
        preds.append(pd.DataFrame({"donor": d, "set": name, "version": version, "shift": yy,
                                   **{f"pred_{m}": p for m, p in pred.items()}}))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", default="work/phase1")
    ap.add_argument("--results", default="results/phase1_cvae")
    ap.add_argument("--run", default=RUN)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    fh = open(os.path.join(args.out, "log.txt"), "w")
    fh.write("Mac debugging: computed on the Mac from Alpine's outputs (held out and inner predictions copied into the "
             "work folder, results/phase1_cvae/inner_<run>/donors_inner.csv) and the reference's panel RNA; nothing "
             "trained or predicted here. Check 2 of notes/per_sample_protein_term.md, \"Two donor effect checks\" "
             "(2026-11-16).\n")
    import anndata as ad
    run_dir = os.path.join(args.work, f"donor_k5_{args.run}")

    # the shift's code against Alpine's donors_inner.csv, on Alpine's inner predictions
    inner = ad.concat(read_folds(run_dir, "inner_predictions.h5ad"), merge="first", index_unique="-")
    prots = list(inner.var_names)
    ct_i = inner.obs["cell_type"].astype(str).to_numpy()
    sh_i = donor_shift(np.asarray(inner.obsm["cvae_pit"], dtype=np.float64), ct_i,
                       inner.obs["donor"].astype(str).to_numpy(), prots,
                       I.expressed_in_type(np.asarray(inner.X, dtype=np.float64), ct_i, prots))
    di = pd.read_csv(os.path.join(args.results, f"inner_{args.run}", "donors_inner.csv"), index_col=0)
    di.index = di.index.astype(str)
    gap = float((sh_i["shift"].reindex(di.index) - di.mean_shift).abs().max())
    same_pairs = bool((sh_i["pairs"].reindex(di.index) == di.pairs).all())
    log(f"inner donors: {len(di)} in donors_inner.csv; recomputed shifts differ by at most {gap:.1e}, pairs the same: "
        f"{same_pairs}", fh)
    assert gap < 1e-9 and same_pairs, "the shift's code doesn't reproduce donors_inner.csv"

    # the 70 held out donors' shifts, from the held out predictions
    held = ad.concat(read_folds(run_dir, "predictions.h5ad"), merge="first")
    assert held.obs_names.is_unique
    ct = held.obs["cell_type"].astype(str).to_numpy()
    donor = held.obs["donor"].astype(str).to_numpy()
    sh = donor_shift(np.asarray(held.obsm["cvae_pit"], dtype=np.float64), ct, donor, prots,
                     I.expressed_in_type(np.asarray(held.X, dtype=np.float64), ct, prots))
    log(f"held out: {held.n_obs:,} cells, {len(np.unique(donor))} donors, {len(sh)} with a shift; shift mean "
        f"{sh['shift'].mean():+.4f}, SD {sh['shift'].std():.4f}", fh)

    # each donor's pooled RNA, depth, composition and pools, from all its cells in the reference's panel counts
    ref = ad.read_h5ad(os.path.join(args.work, "ref_panel.h5ad"))
    rdon = ref.obs["donor"].astype(str).to_numpy()
    rct = ref.obs["cell_type"].astype(str).to_numpy()
    rpool = ref.obs["sequencing_pool"].astype(str).to_numpy()
    X = ref.X.tocsr()
    tot = np.asarray(X.sum(1)).ravel()
    held_n = pd.Series(donor).value_counts()
    ref_n = pd.Series(rdon).value_counts()
    assert (ref_n.reindex(held_n.index) == held_n).all(), "a held out donor has cells outside the held out set"
    log("every held out donor's cells in the reference are exactly its held out cells", fh)
    held_donors = sorted(sh.index)
    di_donors = list(di.index)
    need = sorted(set(held_donors) | set(di_donors))
    counts = pd.crosstab(rdon, rct).reindex(index=need, columns=TYPES, fill_value=0)
    qual = [t for t in TYPES if (counts.loc[held_donors, t] >= FLOOR).mean() >= SHARE]
    assert qual == WITHIN, f"the qualifying types are {qual}, not the plan's {WITHIN}"
    has = (counts[WITHIN] >= FLOOR).to_numpy()
    allcells = np.vstack([log_cpm(np.asarray(X[rdon == d].sum(0)).ravel()) for d in need])
    L = [np.vstack([log_cpm(np.asarray(X[(rdon == d) & (rct == t)].sum(0)).ravel()) if h else np.zeros(X.shape[1])
                    for d, h in zip(need, has[:, k])]) for k, t in enumerate(WITHIN)]
    pools = sorted(np.unique(rpool))
    base = pd.DataFrame({"log_depth": [np.log(np.median(tot[rdon == d])) for d in need]}, index=need)
    for t in TYPES:
        base[f"share_{t}"] = (counts[t] / counts.sum(1)).to_numpy()
    for p in pools:
        base[f"pool_{p}"] = [np.mean(rpool[rdon == d] == p) for d in need]
    pd.concat([sh, base.loc[held_donors], counts.loc[held_donors].add_prefix("cells_")], axis=1).to_csv(
        os.path.join(args.out, "shifts_heldout.csv"))

    rows, preds = [], []
    pos = {d: k for k, d in enumerate(need)}
    for name, dl, y in [("held out (70)", held_donors, sh.loc[held_donors, "shift"].to_numpy()),
                        ("inner (31)", di_donors, di.mean_shift.to_numpy())]:
        idx = np.array([pos[d] for d in dl])
        h, Ls, A = has[idx], [m[idx] for m in L], allcells[idx]
        log(f"{name}: qualifying types per donor {pd.Series(h.sum(1)).value_counts().sort_index().to_dict()}", fh)
        versions = {"within cell types": (h.any(1), within_features(Ls, h)),
                    "all cells": (np.ones(len(idx), bool), lambda tr, i, A=A: (A[tr], A[i]))}
        test_set(name, dl, y, versions, base, fh, rows, preds)

    pd.DataFrame(rows).to_csv(os.path.join(args.out, "check2_scores.csv"), index=False)
    pd.concat(preds, ignore_index=True).to_csv(os.path.join(args.out, "check2_predictions.csv"), index=False)
    log(f"wrote {args.out}", fh)


if __name__ == "__main__":
    main()
