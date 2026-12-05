"""Split half reliability of the measured protein for every cell type and protein pair, and own gene RNA from AMP's
full transcriptome for the five model proteins whose genes the Xenium panel lacks: the rule recorded in
results/phase1_cvae/README.md on 2026-12-02 (cd68a10), before any table or figure that groups pairs by it.

    python phase1/protein_reliability.py --work $WORK --amp $REF \
        --check-table results/phase1_cvae/compare_cvae_fixbg_combc_d24_w256_own0.1/spearman_by_type.csv

Cells: the held out cells of the scheme (each test_fold sample of <work>/splits_<scheme>.csv, in its fold), pooled
across folds in fold order as phase1/evaluate.py pools them; the six cell types and the 46 model proteins, 276 pairs.
The truth is ref_panel.h5ad's obsm protein_clr (AMP's values, as phase1/train_fold.py stores them for evaluate.py).

Per pair:
  - expressed_in_type: evaluate.py's expressed_mask on the truth;
  - the split: each held out cell's ADT counts for all 58 antibodies (AMP's obsm protein_counts) split in two,
    binomial with p = 0.5, one generator per seed (--seeds, 0 then 1) drawing the whole held out matrix at once;
  - the stand in: the older per cell CLR of each half, log1p(x) minus the cell's mean of log1p(x) over the 58;
  - plain reliability: the within type Spearman r between the halves (metrics.spearman_cols, as evaluate.py ranks),
    corrected to full counts with 2r / (1 + r);
  - floored reliability: the same after each half's floor (floor_to_share): its zero counts first, then its lowest
    remaining values, until as many of the type's cells as the truth holds at 0 for the protein; ties at the cut
    broken at random by a generator seeded [seed, half, type, protein]; the floored cells share one value below all
    the others in the type;
  - ceilings: the square root of each reliability, 0 at or below 0 or where a half is constant (no reliability);
  - stable: the first seed's floored reliability at least --min-stable (0.5); the group from expressed and stable;
  - each stand in's distance from the truth: the within type Spearman between the truth and the stand in at full
    counts, and its floored version (ties broken by [first seed, 2, type, protein]).
The second seed is reported beside the first, to show that the split doesn't matter.

Own gene RNA, as phase1/train_fold.py's baseline: log1p(count / the cell's panel library * 1e4) in float32, the
library being the sum of the cell's panel gene counts (ref_panel.h5ad's X). For the proteins whose gene is on the panel
it must reproduce --check-table's "rna" rows exactly; the same then runs for IL7R, CD24, PTPRC, CD69 and HLA-DRA, read
from AMP's full transcriptome, for CD127, CD24, CD45(2D1), CD69 and HLA-DR (not on the Xenium panel). CD45RA and
CD45RO have none, since gene counts can't separate PTPRC's isoforms.

Checks, each stopping the script before anything is written when it fails: AMP's file and ref_panel.h5ad hold the same
cells in the same order; the held out cells per type equal --check-table's n_cells; the expressed flags equal its
expressed_in_type for all 276 pairs; the own gene RNA reproduces its "rna" Spearman exactly; the five genes are absent
from the panel and present in AMP's transcriptome; the counts are whole and the halves add up to them.

Writes to --out (results/phase1_cvae/protein_reliability/): reliability.csv (one row per pair), own_gene_full.csv (the
five proteins in each type), checks.json, summary.json and log.txt (labelled Alpine inside a Slurm job, Mac debugging
otherwise).
"""
import argparse
import hashlib
import json
import os
import sys
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
from synatlas import io  # noqa: E402
from synatlas import metrics as M  # noqa: E402
from synatlas.proteins import short_name  # noqa: E402
from synatlas.splits import train_test_masks  # noqa: E402
from evaluate import expressed_mask  # noqa: E402

# the model proteins whose encoding gene is not on the Xenium panel, with that gene, read from AMP's transcriptome
OFF_PANEL = {"CD127": "IL7R", "CD24": "CD24", "CD45(2D1)": "PTPRC", "CD69": "CD69", "HLA-DR": "HLA-DRA"}
NO_GENE = {"CD45RA", "CD45RO"}           # PTPRC's isoforms: gene counts can't separate them
GROUPS = {(True, True): "meaningful and stable", (True, False): "expressed, not stable",
          (False, True): "stable, not expressed", (False, False): "neither"}
lines = []


def log(s):
    print(s, flush=True)
    lines.append(s)


def older_clr(x):
    """The stand in: log1p(x) minus the cell's mean of log1p(x) over its antibodies (rows are cells)."""
    lx = np.log1p(np.asarray(x, dtype=np.float64))
    return lx - lx.mean(axis=1, keepdims=True)


def spearman_brown(r):
    """A split half correlation corrected to full counts: 2r / (1 + r)."""
    r = np.asarray(r, dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        return 2 * r / (1 + r)


def ceiling(rel):
    """The square root of a reliability; 0 at or below 0 and where there is none (a constant half)."""
    rel = np.asarray(rel, dtype=np.float64)
    out = np.zeros_like(rel)
    ok = np.isfinite(rel) & (rel > 0)
    out[ok] = np.sqrt(rel[ok])
    return out


def split_counts(counts, seed):
    """Each count split in two, binomial with p = 0.5, the whole matrix from one generator seeded with seed."""
    counts = np.asarray(counts, dtype=np.int64)
    a = np.random.default_rng(seed).binomial(counts, 0.5)
    return a, counts - a


def floor_to_share(values, zero, k, rng):
    """One column within one type: every zero count goes to the floor first, then the lowest remaining values, until k
    cells are floored (a half whose zero counts reach k gets nothing more); ties at the cut are broken at random by rng.
    The floored cells share one value below all the others."""
    values = np.asarray(values, dtype=np.float64)
    zero = np.asarray(zero, dtype=bool)
    floored = zero.copy()
    need = int(k) - int(zero.sum())
    if need > 0:
        rest = np.flatnonzero(~zero)
        order = np.lexsort((rng.random(len(rest)), values[rest]))      # by value, ties in random order
        floored[rest[order[:need]]] = True
    out = values.copy()
    if floored.any():
        out[floored] = out[~floored].min() - 1.0 if (~floored).any() else 0.0
    return out


def split_reliability(counts, cols, cell_type, types, k, seed):
    """One split: per type (rows) and protein (cols), the halves' Spearman r and its reliability, plain and floored.
    counts: held out cells x all antibodies (whole numbers); cols: the proteins' columns in counts; k: per type and
    protein, the cells the truth holds at 0."""
    a, b = split_counts(counts, seed)
    assert (a + b == counts).all() and a.min() >= 0 and b.min() >= 0, "the halves don't add up to the counts"
    ta, tb = older_clr(a)[:, cols], older_clr(b)[:, cols]
    r = np.full((len(types), len(cols)), np.nan)
    rf = np.full_like(r, np.nan)
    for ti, t in enumerate(types):
        idx = np.flatnonzero(cell_type == t)
        r[ti] = M.spearman_cols(ta[idx], tb[idx])
        fa = np.column_stack([floor_to_share(ta[idx, j], a[idx, c] == 0, k[ti, j], np.random.default_rng([seed, 0, ti, j]))
                              for j, c in enumerate(cols)])
        fb = np.column_stack([floor_to_share(tb[idx, j], b[idx, c] == 0, k[ti, j], np.random.default_rng([seed, 1, ti, j]))
                              for j, c in enumerate(cols)])
        rf[ti] = M.spearman_cols(fa, fb)
    return {"r_plain": r, "reliability_plain": spearman_brown(r), "r_floored": rf, "reliability_floored": spearman_brown(rf)}


def own_gene_rna(c, lib):
    """phase1/train_fold.py's own gene baseline for one gene: log1p(count / panel library * 1e4), in float32."""
    return np.log1p(np.asarray(c, dtype=np.float32) / np.maximum(lib, 1) * 1e4).astype(np.float32)


def sha256(path, chunk=1 << 22):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", required=True, help="the folder holding ref_panel.h5ad and splits_<scheme>.csv")
    ap.add_argument("--amp", required=True, help="AMP's h5ad: all 58 antibodies' counts and the full transcriptome")
    ap.add_argument("--scheme", default="donor_k5")
    ap.add_argument("--check-table", required=True,
                    help="a committed spearman_by_type.csv scored on the same held out cells (evaluate.py)")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    ap.add_argument("--min-stable", type=float, default=0.5)
    ap.add_argument("--min-cells", type=int, default=50, help="as evaluate.py")
    ap.add_argument("--out", default="")
    args = ap.parse_args(argv)
    t0 = time.time()
    lines.clear()
    alpine = bool(os.environ.get("SLURM_JOB_ID"))
    lines.append(("Alpine" if alpine else "Mac debugging") + ": phase1/protein_reliability.py (the rule of "
                 "results/phase1_cvae/README.md, 2026-12-02); held out cells, no model")
    out = args.out or os.path.join(os.path.dirname(HERE), "results", "phase1_cvae", "protein_reliability")
    if not os.path.exists(args.check_table):
        raise SystemExit(f"no check table at {args.check_table}")
    import anndata as ad
    panel_path = os.path.join(args.work, "ref_panel.h5ad")
    a = ad.read_h5ad(panel_path)
    prots = list(a.obsm["protein_clr"].columns)
    assert prots == list(a.obsm["protein_counts"].columns), "ref_panel.h5ad's protein tables differ in order"
    splits = pd.read_csv(os.path.join(args.work, f"splits_{args.scheme}.csv"))
    folds = sorted(int(f) for f in splits["fold"].unique() if f >= 0)
    samples = a.obs["sample"].astype(str).to_numpy()
    held = np.concatenate([np.flatnonzero(train_test_masks(samples, splits, k)[1]) for k in folds])
    assert len(np.unique(held)) == len(held), "a cell is held out in two folds"
    ct = a.obs["cell_type"].astype(str).to_numpy()[held]
    types = sorted(np.unique(ct))
    truth = a.obsm["protein_clr"][prots].to_numpy(dtype=np.float32)[held].astype(np.float64)
    log(f"{len(held):,} held out cells in {len(folds)} folds, {len(types)} cell types, {len(prots)} proteins")

    checks, problems = {}, []
    chk = pd.read_csv(args.check_table, float_precision="round_trip")
    first = chk.drop_duplicates(["cell_type", "protein"]).set_index(["cell_type", "protein"])
    n_here = {t: int(n) for t, n in pd.Series(ct).value_counts().sort_index().items()}
    n_check = {t: int(n) for t, n in chk.groupby("cell_type")["n_cells"].first().sort_index().items()}
    checks["cells_per_type"] = {"here": n_here, "check_table": n_check}
    if n_here != n_check:
        problems.append(f"held out cells per type differ from the check table: {n_here} against {n_check}")
    expr = expressed_mask(truth, ct, prots)
    expr.index.names = ["cell_type", "protein"]
    committed = first["expressed_in_type"].map(lambda v: str(v) == "True")
    differ = int((expr.reindex(committed.index) != committed).sum()) if set(expr.index) == set(committed.index) else -1
    checks["expressed_flags"] = {"pairs": int(len(expr)), "differ_from_check_table": differ}
    if differ != 0:
        problems.append(f"expressed flags differ from the check table in {differ} pairs (-1: other pairs)")

    # own gene RNA: the baseline's panel library, then the panel genes against the check table
    xh = a.X.tocsr()[held]                                # the held out cells' panel counts, as train_fold.py's query
    lib = np.asarray(xh.sum(1)).ravel()
    enc = dict(a.uns["encoding_gene"])
    rna = np.full((len(held), len(prots)), np.nan, dtype=np.float32)
    with_gene = [(j, a.var_names.get_loc(enc[p])) for j, p in enumerate(prots)
                 if enc.get(p, "") and enc[p] in a.var_names]
    gene_counts = np.asarray(xh[:, [g for _, g in with_gene]].todense())
    for i, (j, _) in enumerate(with_gene):
        rna[:, j] = own_gene_rna(gene_counts[:, i], lib)
    groups = pd.DataFrame({"cell_type": ct})
    mine = M.grouped_spearman(truth, {"rna": rna.astype(np.float64)}, groups, prots, args.min_cells)
    mine = mine.set_index(["cell_type", "protein"])["spearman"]
    theirs = chk[chk.method == "rna"].set_index(["cell_type", "protein"])["spearman"].reindex(mine.index)
    both = mine.notna() & theirs.notna()
    rna_check = {"pairs_with_panel_gene": int(both.sum()), "nan_pattern_equal": bool((mine.isna() == theirs.isna()).all()),
                 "identical": int((mine[both] == theirs[both]).sum()),
                 "max_abs_diff": float((mine[both] - theirs[both]).abs().max()) if both.any() else 0.0}
    checks["own_gene_rna_panel"] = rna_check
    if not rna_check["nan_pattern_equal"] or rna_check["identical"] != rna_check["pairs_with_panel_gene"]:
        problems.append(f"own gene RNA doesn't reproduce the check table's rna rows: {rna_check}")
    off = {p: g for p, g in OFF_PANEL.items() if p in prots}
    on_panel = [g for g in off.values() if g in a.var_names]
    wrong_gene = [p for p, g in off.items() if enc.get(p, "") not in ("", g)]
    if on_panel or wrong_gene:
        problems.append(f"genes on the panel {on_panel}, or other encoding genes for {wrong_gene}")
    if problems:
        raise SystemExit("checks failed, nothing written: " + "; ".join(problems))
    log(f"checks passed: cells per type as the check table; expressed flags equal in all {len(expr)} pairs; own gene "
        f"RNA identical in all {rna_check['pairs_with_panel_gene']} pairs with a panel gene")

    # AMP's counts for all 58 antibodies, the five genes from its transcriptome
    counts_df = io.read_obsm_frame(args.amp, "protein_counts")
    if list(counts_df.index.astype(str)) != list(a.obs_names.astype(str)):
        raise SystemExit("AMP's file and ref_panel.h5ad hold different cells or order; nothing written")
    full = {short_name(c): i for i, c in enumerate(counts_df.columns)}
    cols = [full[p] for p in prots]
    counts = counts_df.to_numpy()[held]
    if not (np.all(counts == np.round(counts)) and counts.min() >= 0):
        raise SystemExit("AMP's protein counts are not whole numbers; nothing written")
    counts = counts.astype(np.int64)
    import h5py
    with h5py.File(args.amp, "r") as f:
        amp_genes = pd.Index(ad.io.read_elem(f["var"]).index.astype(str))
    missing = [g for g in off.values() if g not in amp_genes]
    if missing:
        raise SystemExit(f"genes missing from AMP's transcriptome: {missing}; nothing written")
    gcols = io.read_csr_columns(args.amp, [amp_genes.get_loc(g) for g in off.values()], verbose=False)
    gx = np.asarray(gcols[held].todense())
    rna_full = np.column_stack([own_gene_rna(gx[:, i], lib) for i in range(len(off))]).astype(np.float64)
    pcols = [prots.index(p) for p in off]
    og = M.grouped_spearman(truth[:, pcols], {"rna": rna_full}, groups, list(off), args.min_cells)
    og = og.drop(columns="method").assign(gene=lambda d: d.protein.map(off), on_xenium_panel=False,
                                          source="AMP's full transcriptome, X")
    og["expressed_in_type"] = [bool(expr.loc[(t, p)]) for t, p in zip(og.cell_type, og.protein)]
    log("own gene RNA from AMP's transcriptome (not on the Xenium panel): "
        + "; ".join(f"{p} ({g}) median over types {og[og.protein == p].spearman.median():+.3f}" for p, g in off.items()))

    # the split, per seed
    zero_truth = truth == 0
    k = np.stack([zero_truth[ct == t].sum(0) for t in types])
    res = {}
    for s in args.seeds:
        t1 = time.time()
        res[s] = split_reliability(counts, cols, ct, types, k, s)
        log(f"seed {s}: plain reliability median {np.nanmedian(res[s]['reliability_plain']):.3f}, floored median "
            f"{np.nanmedian(res[s]['reliability_floored']):.3f}; {time.time() - t1:.0f}s")
    # each stand in's distance from the truth, at full counts
    tf = older_clr(counts)[:, cols]
    dist, dist_f = np.full(k.shape, np.nan), np.full(k.shape, np.nan)
    s0 = args.seeds[0]
    for ti, t in enumerate(types):
        idx = np.flatnonzero(ct == t)
        dist[ti] = M.spearman_cols(truth[idx], tf[idx])
        ff = np.column_stack([floor_to_share(tf[idx, j], counts[idx, c] == 0, k[ti, j], np.random.default_rng([s0, 2, ti, j]))
                              for j, c in enumerate(cols)])
        dist_f[ti] = M.spearman_cols(truth[idx], ff)

    rows = []
    for ti, t in enumerate(types):
        n = int((ct == t).sum())
        for j, p in enumerate(prots):
            row = {"cell_type": t, "protein": p, "n_cells": n, "expressed_in_type": bool(expr.loc[(t, p)]),
                   "truth_share_at_0": k[ti, j] / n,
                   "zero_count_share": float((counts[ct == t, cols[j]] == 0).mean())}
            for s in args.seeds:
                for key in ("r_plain", "reliability_plain", "r_floored", "reliability_floored"):
                    row[f"{key}_seed{s}"] = float(res[s][key][ti, j])
            rel_f, rel_p = row[f"reliability_floored_seed{s0}"], row[f"reliability_plain_seed{s0}"]
            row["ceiling"] = float(ceiling(rel_f))
            row["ceiling_plain"] = float(ceiling(rel_p))
            row["stable"] = bool(np.isfinite(rel_f) and rel_f >= args.min_stable)
            row["group"] = GROUPS[(row["expressed_in_type"], row["stable"])]
            row["standin_vs_truth"] = float(dist[ti, j])
            row["floored_standin_vs_truth"] = float(dist_f[ti, j])
            row["own_gene_off_panel"] = p in off
            rows.append(row)
    rel = pd.DataFrame(rows)
    seeds_note = {}
    if len(args.seeds) > 1:
        s1 = args.seeds[1]
        for key in ("reliability_plain", "reliability_floored"):
            d = (rel[f"{key}_seed{s0}"] - rel[f"{key}_seed{s1}"]).abs()
            seeds_note[key] = {"max_abs_diff": float(d.max()), "median_abs_diff": float(d.median())}
        stable1 = rel[f"reliability_floored_seed{s1}"] >= args.min_stable
        seeds_note["stable_differs"] = int((stable1 != rel["stable"]).sum())
    no_rel = int(rel[f"reliability_floored_seed{s0}"].isna().sum())
    counts_by_group = rel.group.value_counts().to_dict()
    log(f"groups: " + "; ".join(f"{g} {counts_by_group.get(g, 0)}" for g in GROUPS.values())
        + f"; pairs without a floored reliability (a constant half) {no_rel}")
    if seeds_note:
        log(f"seed {s0} against seed {args.seeds[1]}: floored reliability differs by at most "
            f"{seeds_note['reliability_floored']['max_abs_diff']:.4f} (median {seeds_note['reliability_floored']['median_abs_diff']:.4f}); "
            f"plain at most {seeds_note['reliability_plain']['max_abs_diff']:.4f}; stable differs in {seeds_note['stable_differs']} pairs")
    log(f"the stand in against the truth within type: median {rel.standin_vs_truth.median():.3f}, floored "
        f"{rel.floored_standin_vs_truth.median():.3f}")

    os.makedirs(out, exist_ok=True)
    rel.to_csv(os.path.join(out, "reliability.csv"), index=False)
    og.to_csv(os.path.join(out, "own_gene_full.csv"), index=False)
    checks["seeds"] = seeds_note
    with open(os.path.join(out, "checks.json"), "w") as f:
        json.dump(checks, f, indent=1, default=str)
    import scipy
    summary = {"label": "Alpine" if alpine else "Mac debugging", "scheme": args.scheme, "seeds": args.seeds,
               "min_stable": args.min_stable, "held_out_cells": int(len(held)), "cell_types": types,
               "proteins": prots, "groups": counts_by_group, "pairs_without_floored_reliability": no_rel,
               "inputs": {"ref_panel": {"path": panel_path, "sha256": sha256(panel_path)},
                          "amp": {"path": args.amp, "sha256": sha256(args.amp)},
                          "check_table": {"path": args.check_table, "sha256": sha256(args.check_table)}},
               "off_panel_genes": off, "no_gene": sorted(NO_GENE & set(prots)),
               "versions": {"numpy": np.__version__, "pandas": pd.__version__, "scipy": scipy.__version__},
               "seconds": round(time.time() - t0, 1)}
    with open(os.path.join(out, "summary.json"), "w") as f:
        json.dump(summary, f, indent=1)
    with open(os.path.join(out, "log.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")
    log(f"wrote {out} in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
