"""Mac debugging (2026-11-05), not a reported number: step 1 of notes/per_sample_protein_term.md, choice 1's data
check, what the tail cells are. Read only, on the inner donors' cells only: each fold's inner predictions from Alpine's
inner checks, a cell inner in two folds counted once per fold, as phase1/tail_cells_check.py counts them. Nothing
changes. The tail cells are tail_cells_check.py's: 3 or more of the type's expressed proteins with a randomized PIT
above 0.999. The panel has no isotype controls, so each readout is indirect, and each compares a donor's tail cells
with its other cells of the same type.

    python phase1/tail_cells_origin.py --work work/phase1 --run cvae_fixbg_combc_d24_w256_own0.1 --out <folder> \\
        --amp <the AMP file ref_panel.h5ad was built from>

1. Own gene RNA (own_gene_rna.csv). Per donor, type and protein that comes out in the donor's tail cells with its own
   gene on the panel: the gene's RNA (log1p of counts per 10,000 of the cell's panel RNA) and the protein (log1p of
   count over the depth factor) in those tail cells, against the donor's other cells of the type below their 90th
   percentile of the protein (the rest). The same contrast on the donor's cells at or above that percentile whose PIT
   is inside 0.05 to 0.95 is the reference for a biological rise; they were chosen inside their range, so it is an
   upper reference. Each group's RNA rise per unit of protein rise, where each group has at least 5 cells and the rest
   at least 20.
2. RNA state beyond depth (rna_state.csv). Per donor and type with at least 10 tail cells and 10 others: the cross
   validated AUC (5 folds, a cell's entries in one fold) of a logistic regression telling tail cells from the rest.
   It is fitted from log RNA depth; from depth and the top 20 principal components of the type's inner cells' RNA
   (log1p counts per 10,000, the 1,000 most variable genes); and from those components after removing what depth
   explains within the donor and type. The last is beside its AUC with the labels shuffled 20 times.
   2b (rna_state_vs_reference.csv, added after reading 2, at the user's request): the same, telling the tail cells from
   the reference cells rather than from all others, since those are mostly low protein. A reference cell here is not a
   tail cell and has 3 or more of its type's expressed proteins at or above the donor and type's 90th percentile (over
   its other cells) with a PIT inside 0.05 to 0.95, as the tail cells have 3 or more out; at least 10 of each. Beside
   it, the tail cells' median panel RNA over the reference cells'.
3. Specific against background (depth_factor.csv, unexpressed.csv). The depth factor's median in tail and other cells
   per donor and type with at least 5 tail cells; per type, the share of tail and of other cells with a protein the
   type does not express above all draws.
4. Pools and dates (donors.csv, by_pool.csv, by_date.csv). Each inner donor's sequencing pools, processing dates and
   tissue types, and its share of tail cells; the shares by pool and by date.
5. Batch columns (obs_columns.csv). ref_panel.h5ad's obs columns, and the AMP file's when given, with how many values
   each takes over all cells and over the inner donors' cells; with the AMP file, the shares of tail cells by its
   columns that group samples by handling, site and single_cell_tech (by_amp_columns.csv), and each inner donor's
   site, single_cell_tech and cells loaded (cell_count_to_10x; donors_amp.csv).
Writes those and summary.json to <out>, and prints the readouts.
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
from synatlas import io  # noqa: E402
import inner_checks as I  # noqa: E402
import train_cvae as T  # noqa: E402

TOP, MIN_OUT = 0.999, 3                                # tail_cells_check.py's tail cells
THREE = ["301-1468", "300-0221", "300-2660"]           # its tail heavy donors (2026-10-31)
AMP_GROUPS = ["site", "single_cell_tech"]              # the AMP file's columns that group samples by handling
N_PC, N_GENES, N_SHUFFLE = 20, 1000, 20


def log_norm(X, total):
    """log1p of counts per 10,000 of each row's total, for a sparse matrix of rows."""
    L = X.multiply(1e4 / np.maximum(total, 1)[:, None]).tocsr()
    L.data = np.log1p(L.data)
    return L


def cv_auc(F, y, groups, seed=0):
    """Out of fold AUC of a logistic regression from F, 5 folds (fewer for few cells), a group's rows in one fold."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedGroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    k = int(min(5, y.sum(), (~y).sum()))
    score = np.zeros(len(y))
    for tr, te in StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=seed).split(F, y, groups):
        model = make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=2000))
        model.fit(F[tr], y[tr])
        score[te] = model.decision_function(F[te])
    return float(roc_auc_score(y, score))


def obs_columns(obs, inner_mask, name):
    """Each obs column: its type and how many values it takes over all cells and over the inner donors' cells."""
    return [{"file": name, "column": c, "dtype": str(obs[c].dtype), "values_all_cells": int(obs[c].nunique()),
             "values_inner_cells": int(obs[c][inner_mask].nunique()),
             "examples": "; ".join(map(str, pd.unique(obs[c].astype(str))[:5]))} for c in obs.columns]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", required=True)
    ap.add_argument("--scheme", default="donor_k5")
    ap.add_argument("--run", required=True)
    ap.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--amp", default="", help="the AMP file ref_panel.h5ad was built from (readout 5)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    import anndata as ad
    from synatlas import cvae
    run_dir = os.path.join(args.work, f"{args.scheme}_{args.run}")
    os.makedirs(args.out, exist_ok=True)
    _, ck0 = cvae.load(os.path.join(run_dir, f"fold{args.folds[0]}", "model.pt"))
    split = ck0["args"].get("inner_split") or ""
    if split and not os.path.exists(split):
        split = io.in_work(os.path.basename(split), args.work)
    a, proteins, genes, inner, _, _, _, _ = T.load_inputs(args.work, args.scheme, split, args.folds[0], "fixed")
    row = pd.Series(np.arange(a.n_obs), index=a.obs_names.astype(str))
    parts = []
    for k in args.folds:
        q = ad.read_h5ad(os.path.join(run_dir, f"fold{k}", "inner_predictions.h5ad"))
        q.obs["fold"], q.obs["cell"] = k, q.obs_names.astype(str)
        parts.append(q)
    allc = ad.concat(parts, merge="first", index_unique="-")
    obs = allc.obs
    ct, donor = obs["cell_type"].astype(str).to_numpy(), obs["donor"].astype(str).to_numpy()
    cell = obs["cell"].to_numpy()
    rows = row[cell].to_numpy()
    types = sorted(set(ct))
    expr = I.expressed_in_type(np.asarray(allc.X, dtype=np.float64), ct, proteins)
    E = expr.loc[ct, proteins].to_numpy(dtype=bool)                    # entries by proteins: expressed in the type
    pit = np.asarray(allc.obsm["cvae_pit"], dtype=np.float64)
    out_all = pit > TOP
    tail = (out_all & E).sum(1) >= MIN_OUT
    ell = obs["cvae_ell"].to_numpy(dtype=np.float64)                   # each fold's depth factor for the cell
    prot = np.log1p(a.obsm["protein_counts"][proteins].to_numpy(dtype=np.float64)[rows] / ell[:, None])
    total = np.asarray(a.X.sum(1)).ravel().astype(np.float64)[rows]    # panel RNA counts
    groups = pd.DataFrame({"donor": donor, "ct": ct}).groupby(["donor", "ct"]).indices
    summary = {"run": args.run, "folds": args.folds, "entries": int(len(ct)), "tail_entries": int(tail.sum()),
               "tail_cells_unique": int(len(set(cell[tail])))}
    print(f"{len(ct):,} inner entries, {int(tail.sum()):,} tail entries ({summary['tail_cells_unique']:,} cells), "
          f"{len(types)} types")

    # 1. own gene RNA: tail cells against the rest, beside the in range high protein cells
    pairs = T.own_pairs(proteins, genes, dict(a.uns["encoding_gene"]))
    gidx = sorted({g for _, g in pairs})
    Xg = a.X[:, gidx].tocsr()[rows].toarray().astype(np.float64)
    rna = np.log1p(1e4 * Xg / np.maximum(total, 1)[:, None])
    gcol = {g: j for j, g in enumerate(gidx)}
    own_rows = []
    for (d, t), idx in groups.items():
        idx = np.asarray(idx)
        tl = tail[idx]
        if tl.sum() < 5:
            continue
        others = idx[~tl]
        for p, g in pairs:
            if not expr.loc[t, proteins[p]]:
                continue
            out_p = idx[tl & out_all[idx, p]]
            if len(out_p) < 5:
                continue
            q90 = np.quantile(prot[others, p], 0.9)
            rest = others[prot[others, p] < q90]
            ref = others[(prot[others, p] >= q90) & (pit[others, p] >= 0.05) & (pit[others, p] <= 0.95)]
            if len(ref) < 5 or len(rest) < 20:
                continue
            j = gcol[g]
            rec = {"donor": d, "cell_type": t, "protein": proteins[p], "gene": genes[g], "tail_heavy": d in THREE,
                   "tail_cells": len(out_p), "reference_cells": len(ref), "rest_cells": len(rest)}
            for name, grp in (("tail", out_p), ("reference", ref)):
                dr, dp = rna[grp, j].mean() - rna[rest, j].mean(), prot[grp, p].mean() - prot[rest, p].mean()
                rec[f"{name}_rna_rise"], rec[f"{name}_protein_rise"] = dr, dp
                rec[f"{name}_rna_per_protein"] = dr / dp if dp > 0 else np.nan
                rec[f"{name}_detected_rise"] = float((Xg[grp, j] > 0).mean() - (Xg[rest, j] > 0).mean())
            own_rows.append(rec)
    own = pd.DataFrame(own_rows)
    own.to_csv(os.path.join(args.out, "own_gene_rna.csv"), index=False)
    if len(own):
        both = own.dropna(subset=["tail_rna_per_protein", "reference_rna_per_protein"])
        ratio = both.tail_rna_per_protein / both.reference_rna_per_protein
        summary["own_gene_rna"] = {
            "triples": len(own), "donors": int(own.donor.nunique()),
            "median_rna_rise": {g: float(own[f"{g}_rna_rise"].median()) for g in ("tail", "reference")},
            "median_protein_rise": {g: float(own[f"{g}_protein_rise"].median()) for g in ("tail", "reference")},
            "median_rna_per_protein": {g: float(own[f"{g}_rna_per_protein"].median()) for g in ("tail", "reference")},
            "share_tail_rna_rise_above_0": float((own.tail_rna_rise > 0).mean()),
            "share_tail_below_reference_per_protein": float((both.tail_rna_per_protein
                                                             < both.reference_rna_per_protein).mean()),
            "median_tail_over_reference_per_protein": float(ratio[both.reference_rna_per_protein > 0].median())}
        print("\n1. own gene RNA, per donor, type and protein (tail: the tail cells where the protein comes out; "
              "reference: in range cells at or above the 90th percentile; both against the rest)")
        print(json.dumps(summary["own_gene_rna"], indent=1))
        by_type = own.groupby("cell_type")[["tail_rna_rise", "reference_rna_rise", "tail_protein_rise",
                                            "reference_protein_rise", "tail_rna_per_protein",
                                            "reference_rna_per_protein"]].median()
        print(by_type.assign(triples=own.groupby("cell_type").size()).round(3).to_string())

    # 2. RNA state beyond depth: principal components of each type's inner cells' RNA, then per donor and type
    from sklearn.decomposition import PCA
    pcs = np.zeros((len(ct), N_PC))
    for t in types:
        m = np.flatnonzero(ct == t)
        L = log_norm(a.X.tocsr()[rows[m]], total[m])
        _, first = np.unique(cell[m], return_index=True)              # each cell once in the fit
        mean = np.asarray(L[first].mean(0)).ravel()
        var = np.asarray(L[first].multiply(L[first]).mean(0)).ravel() - mean ** 2
        top = np.argsort(var)[-N_GENES:]
        D = L[:, top].toarray().astype(np.float32)
        pcs[m] = PCA(N_PC, random_state=0).fit(D[first]).transform(D)
    depth = np.log(np.maximum(total, 1))

    def state_row(sel, y, rng):
        """AUCs telling the entries y marks among sel from the others: from depth, from depth and the components, and
        from the components after removing what depth explains, the last beside its AUC with the labels shuffled."""
        g, dep, P = cell[sel], depth[sel][:, None], pcs[sel]
        X1 = np.column_stack([np.ones(len(sel)), dep])
        resid = P - X1 @ np.linalg.lstsq(X1, P, rcond=None)[0]           # what depth explains, removed
        rec = {"tail_entries": int(y.sum()), "other_entries": int((~y).sum()), "auc_depth": cv_auc(dep, y, g),
               "auc_depth_and_rna": cv_auc(np.column_stack([dep, P]), y, g),
               "auc_rna_beyond_depth": cv_auc(resid, y, g)}
        null = [cv_auc(resid, rng.permutation(y), g, seed=s + 1) for s in range(N_SHUFFLE)]
        rec["shuffled_median"], rec["shuffled_95th"] = float(np.median(null)), float(np.quantile(null, 0.95))
        rec["beyond_depth_above_shuffled_95th"] = rec["auc_rna_beyond_depth"] > rec["shuffled_95th"]
        return rec

    rng = np.random.default_rng(0)
    state = []
    for (d, t), idx in groups.items():
        idx = np.asarray(idx)
        y = tail[idx]
        if y.sum() < 10 or (~y).sum() < 10:
            continue
        state.append({"donor": d, "cell_type": t, "tail_heavy": d in THREE, **state_row(idx, y, rng)})
    state = pd.DataFrame(state)
    state.to_csv(os.path.join(args.out, "rna_state.csv"), index=False)
    if len(state):
        summary["rna_state"] = {"donor_types": len(state),
                                "median_auc": {c: float(state[c].median()) for c in ("auc_depth", "auc_depth_and_rna",
                                                                                     "auc_rna_beyond_depth",
                                                                                     "shuffled_median")},
                                "above_shuffled_95th": int(state.beyond_depth_above_shuffled_95th.sum())}
        print("\n2. RNA state, per donor and type: cross validated AUC telling tail cells from the rest")
        print(state.round(3).to_string(index=False))

    # 2b. the same against the reference cells: high protein in 3 or more expressed proteins, inside their range
    rng_ref, ref_state = np.random.default_rng(1), []
    for (d, t), idx in groups.items():
        idx = np.asarray(idx)
        tl = tail[idx]
        others = idx[~tl]
        if tl.sum() < 10 or len(others) < 10:
            continue
        ex = [j for j, p in enumerate(proteins) if expr.loc[t, p]]
        hi = prot[np.ix_(others, ex)] >= np.quantile(prot[np.ix_(others, ex)], 0.9, axis=0)
        inside = (pit[np.ix_(others, ex)] >= 0.05) & (pit[np.ix_(others, ex)] <= 0.95)
        ref = others[(hi & inside).sum(1) >= MIN_OUT]
        if len(ref) < 10:
            continue
        y = np.r_[np.ones(int(tl.sum()), dtype=bool), np.zeros(len(ref), dtype=bool)]
        rec = state_row(np.concatenate([idx[tl], ref]), y, rng_ref)
        rec["reference_entries"] = rec.pop("other_entries")
        rec["rna_tail_over_reference"] = float(np.median(total[idx[tl]]) / np.median(total[ref]))
        ref_state.append({"donor": d, "cell_type": t, "tail_heavy": d in THREE, **rec})
    ref_state = pd.DataFrame(ref_state)
    ref_state.to_csv(os.path.join(args.out, "rna_state_vs_reference.csv"), index=False)
    if len(ref_state):
        summary["rna_state_vs_reference"] = {
            "donor_types": len(ref_state),
            "median_auc": {c: float(ref_state[c].median()) for c in ("auc_depth", "auc_depth_and_rna",
                                                                     "auc_rna_beyond_depth", "shuffled_median")},
            "above_shuffled_95th": int(ref_state.beyond_depth_above_shuffled_95th.sum()),
            "rna_tail_over_reference": {"median": float(ref_state.rna_tail_over_reference.median()),
                                        "min": float(ref_state.rna_tail_over_reference.min()),
                                        "max": float(ref_state.rna_tail_over_reference.max()),
                                        "below_1": int((ref_state.rna_tail_over_reference < 1).sum())}}
        print("\n2b. RNA state against the reference cells (not tail, 3 or more expressed proteins at or above the "
              "90th percentile and inside their range)")
        print(ref_state.round(3).to_string(index=False))
        side = state.merge(ref_state, on=["donor", "cell_type"], suffixes=("_all_others", "_reference"))
        print("\n   beyond depth, the same donors and types: against all others and against the reference cells")
        print(side[["donor", "cell_type", "auc_rna_beyond_depth_all_others",
                    "beyond_depth_above_shuffled_95th_all_others", "auc_rna_beyond_depth_reference",
                    "beyond_depth_above_shuffled_95th_reference"]]
              .round(3).to_string(index=False))

    # 3. specific against background
    dep_rows = []
    for (d, t), idx in groups.items():
        idx = np.asarray(idx)
        tl = tail[idx]
        if tl.sum() < 5:
            continue
        et, eo = np.median(ell[idx[tl]]), np.median(ell[idx[~tl]])
        dep_rows.append({"donor": d, "cell_type": t, "tail_heavy": d in THREE, "tail_entries": int(tl.sum()),
                         "ell_tail_median": et, "ell_other_median": eo, "tail_over_other": et / eo})
    dep_t = pd.DataFrame(dep_rows)
    dep_t.to_csv(os.path.join(args.out, "depth_factor.csv"), index=False)
    un = (out_all & ~E).any(1)
    unexp = pd.DataFrame([{"cell_type": t, "tail_share_unexpressed_out": float(un[(ct == t) & tail].mean()),
                           "other_share_unexpressed_out": float(un[(ct == t) & ~tail].mean())} for t in types])
    unexp.to_csv(os.path.join(args.out, "unexpressed.csv"), index=False)
    if len(dep_t):
        summary["depth_factor"] = {k: {"donor_types": int(len(g)), "median": float(g.tail_over_other.median()),
                                       "min": float(g.tail_over_other.min()), "max": float(g.tail_over_other.max())}
                                   for k, g in (("tail_heavy", dep_t[dep_t.tail_heavy]),
                                                ("others", dep_t[~dep_t.tail_heavy])) if len(g)}
        print("\n3. depth factor, tail over other cells' median, per donor and type with 5 or more tail cells")
        print(dep_t.round(3).to_string(index=False))
        print(json.dumps(summary["depth_factor"], indent=1))
    print("   share with a protein the type does not express above all draws, tail against other cells")
    print(unexp.round(3).to_string(index=False))

    # 4. pools and dates
    col = lambda c: a.obs[c].astype(str).to_numpy()[rows] if c in a.obs else ""   # noqa: E731
    meta = pd.DataFrame({"donor": donor, "tail": tail, "pool": col("sequencing_pool"), "date": col("pipeline_date"),
                         "tissue_type": col("tissue_type")})
    donors = meta.groupby("donor").agg(pools=("pool", lambda v: " ".join(sorted(set(v)))),
                                       dates=("date", lambda v: " ".join(sorted(set(v)))),
                                       tissue_type=("tissue_type", lambda v: " ".join(sorted(set(v)))),
                                       entries=("tail", "size"), tail_entries=("tail", "sum"))
    donors["share"] = donors.tail_entries / donors.entries
    donors = donors.sort_values("share", ascending=False)
    donors.to_csv(os.path.join(args.out, "donors.csv"))
    print("\n4. inner donors: sequencing pools, processing dates, tissue type and share of tail cells")
    print(donors.round(4).to_string())
    for key, name in (("pool", "by_pool"), ("date", "by_date")):
        per = []
        for v, g in meta.groupby(key):
            sh = g.groupby("donor")["tail"].mean().sort_values(ascending=False)     # ["tail"]: .tail is a method
            per.append({key: v, "donors": len(sh), "entries": len(g), "tail_share": float(g["tail"].mean()),
                        "donor_shares": " ".join(f"{dn} {s:.3f}" for dn, s in sh.items()),
                        "tail_heavy_donors": " ".join(dn for dn in sh.index if dn in THREE)})
        per = pd.DataFrame(per)
        per.to_csv(os.path.join(args.out, f"{name}.csv"), index=False)
        print(f"\n   {name.replace('_', ' ')}: donors (a donor in two counts in both), entries, pooled tail share")
        print(per.drop(columns="donor_shares").round(4).to_string(index=False))
    rest7 = donors[(donors.pools.str.split().map(lambda v: "7" in v)) & ~donors.index.isin(THREE)]
    other = donors[~donors.pools.str.split().map(lambda v: "7" in v)]
    summary["pools"] = {"pool7_other_donors_median_share": float(rest7.share.median()) if len(rest7) else None,
                        "other_pools_donors_median_share": float(other.share.median()) if len(other) else None,
                        "tail_heavy_pools": {dn: donors.loc[dn, "pools"] for dn in THREE if dn in donors.index},
                        "tail_heavy_dates": {dn: donors.loc[dn, "dates"] for dn in THREE if dn in donors.index}}
    print(json.dumps(summary["pools"], indent=1))

    # 5. batch columns
    inner_donors = set(donor)
    cols = obs_columns(a.obs, a.obs["donor"].astype(str).isin(inner_donors).to_numpy(), "ref_panel.h5ad")
    if args.amp:
        b = ad.read_h5ad(args.amp, backed="r")
        dcol = "donor" if "donor" in b.obs else "subject_id"
        cols += obs_columns(b.obs, b.obs[dcol].astype(str).isin(inner_donors).to_numpy(), os.path.basename(args.amp))
        summary["amp_columns_not_in_ref_panel"] = [c for c in b.obs.columns if c not in a.obs.columns]
        per_sample = (b.obs[["sample"] + AMP_GROUPS + ["cell_count_to_10x"]].astype(str).drop_duplicates()
                      .set_index("sample"))
        assert per_sample.index.is_unique, "an AMP sample with two values of a handling column"
        smp = per_sample.reindex(obs["sample"].astype(str).to_numpy())
        amp = pd.DataFrame({"donor": donor, "tail": tail, **{c: smp[c].to_numpy() for c in per_sample.columns}})
        by_amp = []
        for c in AMP_GROUPS:
            for v, g in amp.groupby(c):
                sh = g.groupby("donor")["tail"].mean().sort_values(ascending=False)
                by_amp.append({"column": c, "value": v, "donors": len(sh), "entries": len(g),
                               "tail_share": float(g["tail"].mean()),
                               "tail_heavy_donors": " ".join(dn for dn in sh.index if dn in THREE)})
        by_amp = pd.DataFrame(by_amp)
        by_amp.to_csv(os.path.join(args.out, "by_amp_columns.csv"), index=False)
        damp = amp.groupby("donor").agg(**{c: (c, lambda v: " ".join(sorted(set(v)))) for c in per_sample.columns})
        damp = damp.join(donors[["share"]]).sort_values("share", ascending=False)
        damp.to_csv(os.path.join(args.out, "donors_amp.csv"))
    cols = pd.DataFrame(cols)
    cols.to_csv(os.path.join(args.out, "obs_columns.csv"), index=False)
    print("\n5. obs columns, with how many values each takes over all cells and over the inner donors' cells")
    print(cols.drop(columns="examples").to_string(index=False))
    if args.amp:
        print("in the AMP file and not in ref_panel.h5ad:", summary["amp_columns_not_in_ref_panel"])
        print("\n   tail shares by the AMP file's handling columns (a donor's samples may differ)")
        print(by_amp.round(4).to_string(index=False))
        print("\n   inner donors: site, single_cell_tech, cells loaded, share of tail cells")
        print(damp.round(4).to_string())
    with open(os.path.join(args.out, "summary.json"), "w") as f:
        json.dump(summary, f, indent=1, default=str)
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
