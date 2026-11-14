"""Mac debugging: the stress test's difference by depth bin, from Alpine's thinned predictions.

Stage A's stress test (compare_thin_<slide>/ and compare_inner_thin_<slide>/) scores the whole thinned held out
set. This splits it by each cell's panel transcripts after thinning, in the depth bins the main README's goal 5
proposal defines for stage B (under 100, 100 to 250, 250 to 500, over 500), to see where the gap sits. Nothing is
trained or predicted here: the predictions are Alpine's, copied into the work folder.

Each cell's depth after thinning is not stored in the predictions, so it is rebuilt: each fold's held out RNA is
thinned again exactly as phase1/train_cvae.py thinned it on Alpine (synatlas/thin.py, seed 0 + 1000 * fold), and
the rebuilt thinning report must equal the one the model's thinned predictions carry (uns["thinning"]).

Per bin, the statistic is the stress test's: per cell type, the model minus totalVI in median within cell type
Spearman over the proteins expressed in the type (expressed as the pooled test defines it, on all held out cells),
its median over the cell types and the 90% donor bootstrap interval (1,000 draws, synatlas.metrics as
phase1/evaluate.py calls it). A bin counts as tested when it holds at least 2,000 cells from at least 10 donors
(the proposal's rule); the others are reported only. As a check of the copies, the same statistic on all cells
must reproduce the pooled row of each comparison's noninferiority.csv.

    python phase1/stress_depth_bins.py --work work/phase1 --run cvae_fixbg_combc_d24_w256_own0.1 \
        --out work/phase1/debug_depth_bins_cvae_fixbg_combc_d24_w256_own0.1
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
from synatlas import metrics as M  # noqa: E402
from synatlas.splits import inner_masks  # noqa: E402
from synatlas.thin import load_profile, thin_to_profile  # noqa: E402
import evaluate as E  # noqa: E402

EDGES = [0, 100, 250, 500, np.inf]
LABELS = ["under 100", "100 to 249", "250 to 499", "500 and over"]
BASELINES = {"thin": "phase 1's totalVI", "inner_e1000_thin": "inner_e1000"}


def log(msg, fh, t0=[time.time()]):
    line = f"[{time.time() - t0[0]:7.0f}s] {msg}"
    print(line, flush=True)
    try:
        fh.write(line + "\n")
        fh.flush()
    except OSError as e:          # a synced folder can stall a write; stdout keeps the line
        print(f"(log.txt write failed: {e})", flush=True)


def rebuild_depth(args, slide, b_folds, fh):
    """Each held out cell's thinned depth for one slide, over all folds, and the per fold report check."""
    import anndata as ad
    ref = ad.read_h5ad(os.path.join(args.work, "ref_panel.h5ad"))
    X = ref.X.tocsr().astype(np.float32)
    genes = list(ref.var_names)
    inner = pd.read_csv(os.path.join(args.work, f"splits_{args.scheme}_inner.csv"))
    prof = load_profile(os.path.join(args.work, f"profile_{slide}.npz"))
    log(f"reference: {ref.n_obs:,} cells, {len(genes)} genes; profile {prof['name']}", fh)
    depth, checks = [], []
    for f in b_folds:
        k = int(os.path.basename(f["dir"])[4:])
        d, rep, diff = thinned_depth(ref, X, genes, inner, prof, k, args.seed, dict(f["thinning"]))
        assert len(d) == f["n_test_cells"], f"fold {k}: {len(d):,} rebuilt cells, {f['n_test_cells']:,} predicted"
        log(f"{slide} fold {k}: thinning rebuilt, {len(d):,} cells, median {rep['median_counts_before']:.0f} -> "
            f"{rep['median_counts_after']:.0f}; report "
            + ("the same as the stored one in every entry" if not diff else f"DIFFERENT: {diff}"), fh)
        depth.append(d)
        checks.append({"slide": slide, "fold": k, "report_same": not diff, "differences": json.dumps(diff)})
    return pd.concat(depth), checks


def thinned_depth(ref, X, genes, inner, prof, fold, seed, uns_thinning):
    """Each held out cell's panel transcripts after thinning, rebuilt as train_cvae.py thinned them."""
    te_idx = np.flatnonzero(inner_masks(ref.obs["sample"], inner, fold)[2])
    Xt, rep = thin_to_profile(X[te_idx], genes, prof, np.random.default_rng(seed + 1000 * fold))
    diff = {}
    for key, v in rep.items():
        s = uns_thinning.get(key)
        same = (str(s) == v) if isinstance(v, str) else (s is not None and float(s) == float(v))
        if not same:
            diff[key] = (v, None if s is None else (str(s) if isinstance(v, str) else float(s)))
    return pd.Series(np.asarray(Xt.sum(1)).ravel(), index=ref.obs_names[te_idx].astype(str)), rep, diff


def method_level(truth, pred, cell_type, proteins, expressed, idx, min_cells):
    """One method's pooled level in a set of cells: per cell type the median within type Spearman over the
    expressed proteins, then the median over the cell types."""
    out = []
    for ct in np.unique(cell_type[idx]):
        cols = [j for j, p in enumerate(proteins) if (ct, p) in expressed]
        sel = idx[cell_type[idx] == ct]
        if len(sel) >= min_cells and cols:
            out.append(np.nanmedian(M.spearman_cols(truth[np.ix_(sel, cols)], pred[np.ix_(sel, cols)])))
    return float(np.nanmedian(out)) if out else np.nan


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", default="work/phase1")
    ap.add_argument("--scheme", default="donor_k5")
    ap.add_argument("--run", default="cvae_fixbg_combc_d24_w256_own0.1", help="the model's run; its thinned "
                    "runs are <run>_thin_<slide>")
    ap.add_argument("--slides", nargs="+", default=["100153F1S", "PSRGEN_051_023PA4"])
    ap.add_argument("--baselines", nargs="+", default=list(BASELINES), help="totalVI runs <baseline>_<slide>")
    ap.add_argument("--results", default="results/phase1_cvae", help="where the compare_*/ folders are")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--min-cells", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0, help="the thinning seed the runs used (seed + 1000 * fold)")
    ap.add_argument("--min-bin-cells", type=int, default=2000)
    ap.add_argument("--min-bin-donors", type=int, default=10)
    ap.add_argument("--check", choices=["point", "full"], default="point",
                    help="the all cells check against noninferiority.csv: the pooled point and each cell type's "
                         "difference (point), or also the 1,000 draw interval (full, about 20 minutes on a Mac)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    fh = open(os.path.join(args.out, "log.txt"), "w")
    fh.write("Mac debugging: computed on the Mac from Alpine's thinned predictions (the stress test's runs, copied "
             "into the work folder); nothing trained or predicted here. Not a reported number.\n")
    log(f"arguments: {vars(args)}", fh)

    import gc
    rows, by_type_rows, checks = [], [], []
    for slide in args.slides:
        model_tag = f"{args.scheme}_{args.run}_thin_{slide}"
        b, b_folds = E.load(args.work, model_tag)
        depth, slide_checks = rebuild_depth(args, slide, b_folds, fh)
        gc.collect()                                  # the reference is only needed for the thinning
        checks += slide_checks
        all_same = all(c["report_same"] for c in slide_checks)
        if not all_same:
            log(f"{slide}: the rebuilt thinning differs from Alpine's; the bins below are approximate", fh)
        for base in args.baselines:
            a, _ = E.load(args.work, f"{args.scheme}_{base}_{slide}")
            common = a.obs_names.intersection(b.obs_names)
            a = a[common].copy()
            assert (b.obs["donor"].astype(str).reindex(a.obs_names) == a.obs["donor"].astype(str)).all()
            prots = list(a.var_names)
            truth = np.asarray(a.X, dtype=np.float64)
            preds = {"totalvi": a.obsm["totalvi"].to_numpy(dtype=np.float64),
                     "cvae": pd.DataFrame(b.obsm["cvae"], index=b.obs_names).loc[a.obs_names].to_numpy(np.float64)}
            cell_type = a.obs["cell_type"].astype(str).to_numpy()
            donor = a.obs["donor"].astype(str).to_numpy()
            expr = E.expressed_mask(truth, cell_type, prots)
            expressed = set(expr[expr].index)
            dep = depth.reindex(a.obs_names.astype(str)).to_numpy()
            assert np.isfinite(dep).all(), "a scored cell without a rebuilt depth"
            label = BASELINES.get(base, base)

            # check: all cells, as compare_<...>/noninferiority.csv; "point" compares the pooled point and each
            # cell type's difference (one draw), "full" also redoes the 1,000 draw interval
            full = args.check == "full"
            pooled, types_all = M.pooled_median_difference_bootstrap(
                truth, preds, cell_type, donor, prots, expressed, "cvae", "totalvi",
                n_boot=args.n_boot if full else 1, level=0.9, min_cells=args.min_cells)
            folder = f"compare_{'inner_' if base.startswith('inner') else ''}thin_{slide}"
            ni = pd.read_csv(os.path.join(args.results, folder, "noninferiority.csv"))
            ref_row = ni[ni.test == "pooled"].iloc[0]
            ref_types = ni[ni.test == "cell type"].set_index("cell_type").difference
            type_gap = float((types_all.set_index("cell_type").difference - ref_types).abs().max())
            gap = max(abs(pooled["point"] - ref_row.difference), type_gap,
                      *([abs(pooled["ci_lo"] - ref_row.ci_lo), abs(pooled["ci_hi"] - ref_row.ci_hi)] if full else []))
            log(f"{slide} against {label}: all {len(common):,} cells {pooled['point']:+.4f}"
                + (f" ({pooled['ci_lo']:+.4f} to {pooled['ci_hi']:+.4f})" if full else "")
                + f"; {folder}/noninferiority.csv {ref_row.difference:+.4f} ({ref_row.ci_lo:+.4f} to "
                f"{ref_row.ci_hi:+.4f}); largest difference, {'point, interval' if full else 'pooled point'} and "
                f"cell types: {gap:.2e}", fh)
            if not full:
                pooled["ci_lo"], pooled["ci_hi"] = ref_row.ci_lo, ref_row.ci_hi   # the interval is Alpine's
            rows.append({"slide": slide, "baseline": label, "bin": "all cells", "n_cells": len(common),
                         "n_donors": len(set(donor)), "tested": True, "difference": pooled["point"],
                         "ci_lo": pooled["ci_lo"], "ci_hi": pooled["ci_hi"],
                         "model": method_level(truth, preds["cvae"], cell_type, prots, expressed,
                                               np.arange(len(common)), args.min_cells),
                         "totalvi": method_level(truth, preds["totalvi"], cell_type, prots, expressed,
                                                 np.arange(len(common)), args.min_cells),
                         "check_against_alpine": gap,
                         "interval": "recomputed on the Mac" if full else "Alpine's (noninferiority.csv)"})

            bins = pd.cut(dep, EDGES, right=False, labels=LABELS)
            for lab in LABELS:
                idx = np.flatnonzero(np.asarray(bins == lab))
                n_d = len(set(donor[idx]))
                tested = len(idx) >= args.min_bin_cells and n_d >= args.min_bin_donors
                if len(idx) == 0:
                    rows.append({"slide": slide, "baseline": label, "bin": lab, "n_cells": 0, "n_donors": 0,
                                 "tested": False})
                    continue
                p, bt = M.pooled_median_difference_bootstrap(truth[idx], {m: v[idx] for m, v in preds.items()},
                                                             cell_type[idx], donor[idx], prots, expressed, "cvae",
                                                             "totalvi", n_boot=args.n_boot, level=0.9,
                                                             min_cells=args.min_cells)
                lev = {m: method_level(truth, preds[m], cell_type, prots, expressed, idx, args.min_cells)
                       for m in ("cvae", "totalvi")}
                rows.append({"slide": slide, "baseline": label, "bin": lab, "n_cells": len(idx), "n_donors": n_d,
                             "tested": tested, "difference": p["point"], "ci_lo": p["ci_lo"], "ci_hi": p["ci_hi"],
                             "model": lev["cvae"], "totalvi": lev["totalvi"]})
                by_type_rows.append(bt.drop(columns="sd").assign(slide=slide, baseline=label, bin=lab,
                                                                  n_cells_bin=len(idx)))
                log(f"{slide} against {label}, {lab}: {len(idx):,} cells, {n_d} donors{'' if tested else ' (reported only)'}; "
                    f"{p['point']:+.4f} ({p['ci_lo']:+.4f} to {p['ci_hi']:+.4f}); model {lev['cvae']:.3f}, "
                    f"totalVI {lev['totalvi']:.3f}", fh)

    pd.DataFrame(rows).to_csv(os.path.join(args.out, "depth_bins.csv"), index=False)
    pd.concat(by_type_rows, ignore_index=True).to_csv(os.path.join(args.out, "depth_bins_by_type.csv"), index=False)
    pd.DataFrame(checks).to_csv(os.path.join(args.out, "thinning_check.csv"), index=False)
    log(f"wrote {args.out}", fh)


if __name__ == "__main__":
    main()
