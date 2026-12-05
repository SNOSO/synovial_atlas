"""Split half reliability of the measured protein for the 12 antibodies left out of the model, as information for a
possible next model version: the rule recorded in results/phase1_cvae/README.md on 2026-12-02 (cd68a10), as
phase1/protein_reliability.py ran it for the 46 (job 36734622), by the plan of 2026-12-03 in the same README. Nothing
about the 46 changes: this script uses protein_reliability.py's functions and leaves that script as it is.

    python phase1/protein_reliability_left_out.py --work $WORK --amp $REF \
        --check-reliability results/phase1_cvae/protein_reliability/reliability.csv

The 12: the 58 antibodies of AMP's h5ad less the 46 of ref_panel.h5ad. The truth for all 58: AMP's obsm protein_clr
(AMP's values, from which phase1/prepare.py copied the 46's into ref_panel.h5ad), cast to float32 as prepare.py casts
the 46's. Cells: the held out cells of the scheme (each test_fold sample of <work>/splits_<scheme>.csv, in its fold),
pooled across folds in fold order as phase1/evaluate.py pools them; the six cell types.

All 58 go through one pass, the 46 first in ref_panel.h5ad's order (numbered 0 to 45) and the 12 after them in AMP's
order (46 to 57), so the 46's columns and generators are job 36734622's:
  - expressed_in_type: evaluate.py's expressed_mask over all 58 (each antibody's type means against its own overall
    mean, so the 12 can't change the 46's flags);
  - the split, the stand in, the plain and floored reliability: protein_reliability.split_reliability over the held
    out cells' counts of all 58 antibodies, one generator per seed (--seeds, 0 then 1) drawing the whole matrix as job
    36734622 drew it; ties at the floor's cut broken by generators seeded [seed, half, type, antibody's number];
  - the ceilings, stable (the first seed's floored reliability at least --min-stable), the group, and each stand in's
    distance from the truth (ties by [first seed, 2, type, antibody's number]), as protein_reliability.py computes them.

Checks, each stopping the script before anything is written when it fails: AMP's protein_counts and protein_clr name
the same 58 antibodies in the same order, the 46 among them; AMP's file and ref_panel.h5ad hold the same cells in the
same order; AMP's values for the 46, cast to float32, equal ref_panel.h5ad's protein_clr in every entry; the counts are
whole and each split's halves add up to them; the 46's rows from this pass, the expressed flags included, equal
--check-reliability (job 36734622's reliability.csv) in every row and column.

Writes to --out (results/phase1_cvae/protein_reliability_left_out/): reliability.csv (one row per cell type and left
out antibody, with protein_reliability.py's columns apart from own_gene_off_panel, and the antibody's full name in
AMP's file), checks.json, summary.json and log.txt (labelled Alpine inside a Slurm job, Mac debugging otherwise).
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
from synatlas import io  # noqa: E402
from synatlas import metrics as M  # noqa: E402
from synatlas.proteins import short_name  # noqa: E402
from synatlas.splits import train_test_masks  # noqa: E402
from evaluate import expressed_mask  # noqa: E402
import protein_reliability as R  # noqa: E402

lines = []


def log(s):
    print(s, flush=True)
    lines.append(s)


def differing(mine, theirs):
    """Per column, the number of rows in which two tables differ (NaN equal to NaN); -1 for a column missing from
    either, or for every column when the row counts differ. Columns that agree are left out."""
    out = {}
    for c in dict.fromkeys(list(theirs.columns) + list(mine.columns)):
        if c not in mine.columns or c not in theirs.columns or len(mine) != len(theirs):
            out[c] = -1
            continue
        a, b = mine[c].reset_index(drop=True), theirs[c].reset_index(drop=True)
        same = (a == b) | (a.isna() & b.isna())
        if not same.all():
            out[c] = int((~same).sum())
    if list(mine.columns) != list(theirs.columns) and not out:
        out["column order"] = -1
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", required=True, help="the folder holding ref_panel.h5ad and splits_<scheme>.csv")
    ap.add_argument("--amp", required=True, help="AMP's h5ad: all 58 antibodies' counts and values")
    ap.add_argument("--scheme", default="donor_k5")
    ap.add_argument("--check-reliability", default=os.path.join(os.path.dirname(HERE), "results", "phase1_cvae",
                                                                 "protein_reliability", "reliability.csv"),
                    help="job 36734622's reliability.csv for the 46, which this pass's rows for the 46 must equal")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    ap.add_argument("--min-stable", type=float, default=0.5)
    ap.add_argument("--out", default="")
    args = ap.parse_args(argv)
    t0 = time.time()
    lines.clear()
    alpine = bool(os.environ.get("SLURM_JOB_ID"))
    lines.append(("Alpine" if alpine else "Mac debugging") + ": phase1/protein_reliability_left_out.py (the rule of "
                 "results/phase1_cvae/README.md, 2026-12-02, for the 12 antibodies left out of the model, by the plan "
                 "of 2026-12-03); held out cells, no model")
    out = args.out or os.path.join(os.path.dirname(HERE), "results", "phase1_cvae", "protein_reliability_left_out")
    if not os.path.exists(args.check_reliability):
        raise SystemExit(f"no reliability table at {args.check_reliability}")
    import anndata as ad
    import h5py
    panel_path = os.path.join(args.work, "ref_panel.h5ad")
    with h5py.File(panel_path, "r") as f:
        obs = ad.io.read_elem(f["obs"])
    panel_clr = io.read_obsm_frame(panel_path, "protein_clr")
    prots = [str(p) for p in panel_clr.columns]              # the model's proteins, in ref_panel.h5ad's order
    splits = pd.read_csv(os.path.join(args.work, f"splits_{args.scheme}.csv"))
    folds = sorted(int(f) for f in splits["fold"].unique() if f >= 0)
    samples = obs["sample"].astype(str).to_numpy()
    held = np.concatenate([np.flatnonzero(train_test_masks(samples, splits, k)[1]) for k in folds])
    assert len(np.unique(held)) == len(held), "a cell is held out in two folds"
    ct = obs["cell_type"].astype(str).to_numpy()[held]
    types = sorted(np.unique(ct))

    # AMP's antibodies and cells
    checks = {}
    counts_df = io.read_obsm_frame(args.amp, "protein_counts")
    amp_clr = io.read_obsm_frame(args.amp, "protein_clr")
    full = [str(c) for c in counts_df.columns]
    short = [short_name(c) for c in full]
    tables_same = full == [str(c) for c in amp_clr.columns]
    absent = [p for p in prots if p not in short]
    checks["antibodies"] = {"amp_tables_same_antibodies_and_order": tables_same, "antibodies": len(full),
                            "short_names_unique": len(set(short)) == len(short), "model_proteins_absent": absent}
    if not tables_same or absent or len(set(short)) != len(short):
        raise SystemExit(f"AMP's protein tables don't name the same antibodies in the same order, or lack model "
                         f"proteins: {checks['antibodies']}; nothing written")
    cells = list(obs.index.astype(str))
    same_cells = list(counts_df.index.astype(str)) == cells and list(amp_clr.index.astype(str)) == cells
    checks["cells"] = {"same_cells_and_order": same_cells, "cells": len(cells)}
    if not same_cells:
        raise SystemExit("AMP's file and ref_panel.h5ad hold different cells or order; nothing written")
    left = [i for i, s in enumerate(short) if s not in prots]  # the left out antibodies, in AMP's order
    cols = [short.index(p) for p in prots] + left              # the 46 numbered 0 to 45, the 12 46 to 57
    names = prots + [short[i] for i in left]
    left_names = [short[i] for i in left]
    full_name = {short[i]: full[i] for i in left}
    log(f"{len(held):,} held out cells in {len(folds)} folds, {len(types)} cell types; {len(prots)} model proteins and "
        f"{len(left)} left out: " + ", ".join(full[i] for i in left))

    # the truth for all 58: AMP's values cast to float32, as prepare.py casts the 46's for ref_panel.h5ad
    clr32 = amp_clr.to_numpy(dtype=np.float32)[:, cols]
    theirs = panel_clr[prots].to_numpy(dtype=np.float32)
    n_diff = int((clr32[:, :len(prots)] != theirs).sum())
    checks["amp_values_of_model_proteins"] = {"entries": int(theirs.size), "differ_from_ref_panel": n_diff}
    if n_diff:
        raise SystemExit(f"AMP's values for the model proteins differ from ref_panel.h5ad's in {n_diff} entries; "
                         "nothing written")
    truth = clr32[held].astype(np.float64)
    expr = expressed_mask(truth, ct, names)
    expr.index.names = ["cell_type", "protein"]

    counts = counts_df.to_numpy()[held]
    if not (np.all(counts == np.round(counts)) and counts.min() >= 0):
        raise SystemExit("AMP's protein counts are not whole numbers; nothing written")
    counts = counts.astype(np.int64)
    log(f"checks passed: AMP's two protein tables name the same {len(full)} antibodies in the same order; the same "
        f"{len(cells):,} cells in AMP's file and ref_panel.h5ad; AMP's values for the {len(prots)} model proteins "
        f"equal ref_panel.h5ad's in all {theirs.size:,} entries")

    # the split, per seed, over all 58 at once (protein_reliability.py's functions)
    zero_truth = truth == 0
    k = np.stack([zero_truth[ct == t].sum(0) for t in types])
    is_left = np.array([p in full_name for p in names])
    res = {}
    for s in args.seeds:
        t1 = time.time()
        res[s] = R.split_reliability(counts, cols, ct, types, k, s)
        log(f"seed {s}: the left out antibodies' plain reliability median "
            f"{np.nanmedian(res[s]['reliability_plain'][:, is_left]):.3f}, floored median "
            f"{np.nanmedian(res[s]['reliability_floored'][:, is_left]):.3f}; {time.time() - t1:.0f}s")
    # each stand in's distance from the truth, at full counts, as protein_reliability.py
    tf = R.older_clr(counts)[:, cols]
    dist, dist_f = np.full(k.shape, np.nan), np.full(k.shape, np.nan)
    s0 = args.seeds[0]
    for ti, t in enumerate(types):
        idx = np.flatnonzero(ct == t)
        dist[ti] = M.spearman_cols(truth[idx], tf[idx])
        ff = np.column_stack([R.floor_to_share(tf[idx, j], counts[idx, c] == 0, k[ti, j],
                                               np.random.default_rng([s0, 2, ti, j]))
                              for j, c in enumerate(cols)])
        dist_f[ti] = M.spearman_cols(truth[idx], ff)

    # the rows, as protein_reliability.py writes them, for all 58
    rows = []
    for ti, t in enumerate(types):
        n = int((ct == t).sum())
        for j, p in enumerate(names):
            row = {"cell_type": t, "protein": p, "n_cells": n, "expressed_in_type": bool(expr.loc[(t, p)]),
                   "truth_share_at_0": k[ti, j] / n,
                   "zero_count_share": float((counts[ct == t, cols[j]] == 0).mean())}
            for s in args.seeds:
                for key in ("r_plain", "reliability_plain", "r_floored", "reliability_floored"):
                    row[f"{key}_seed{s}"] = float(res[s][key][ti, j])
            rel_f, rel_p = row[f"reliability_floored_seed{s0}"], row[f"reliability_plain_seed{s0}"]
            row["ceiling"] = float(R.ceiling(rel_f))
            row["ceiling_plain"] = float(R.ceiling(rel_p))
            row["stable"] = bool(np.isfinite(rel_f) and rel_f >= args.min_stable)
            row["group"] = R.GROUPS[(row["expressed_in_type"], row["stable"])]
            row["standin_vs_truth"] = float(dist[ti, j])
            row["floored_standin_vs_truth"] = float(dist_f[ti, j])
            row["own_gene_off_panel"] = p in R.OFF_PANEL
            rows.append(row)
    rel = pd.DataFrame(rows)

    # the 46's rows against job 36734622's table
    mine = rel[~rel.protein.isin(left_names)].reset_index(drop=True)
    committed = pd.read_csv(args.check_reliability, float_precision="round_trip")
    diff = differing(mine, committed)
    with open(args.check_reliability) as f:
        same_text = mine.to_csv(index=False) == f.read()
    flags = int(diff.get("expressed_in_type", 0))
    checks["expressed_flags_of_model_proteins"] = {"pairs": int(len(mine)), "differ_from_check_reliability": flags}
    checks["rows_of_model_proteins"] = {"rows": int(len(mine)), "columns": int(mine.shape[1]),
                                        "columns_that_differ": diff, "identical_byte_for_byte": same_text}
    if diff:
        raise SystemExit(f"the model proteins' rows from this pass differ from {args.check_reliability}: rows that "
                         f"differ per column {diff}; nothing written")
    log(f"checks passed: the {len(prots)} model proteins' rows from this pass, the expressed flags included, equal "
        f"{args.check_reliability} in all {len(mine)} rows and {mine.shape[1]} columns "
        f"({'identical byte for byte' if same_text else 'equal in value, not byte for byte'})")

    # the left out antibodies' table
    lo = rel[rel.protein.isin(left_names)].drop(columns="own_gene_off_panel").reset_index(drop=True)
    lo.insert(2, "antibody", lo.protein.map(full_name))
    seeds_note = {}
    if len(args.seeds) > 1:
        s1 = args.seeds[1]
        for key in ("reliability_plain", "reliability_floored"):
            d = (lo[f"{key}_seed{s0}"] - lo[f"{key}_seed{s1}"]).abs()
            seeds_note[key] = {"max_abs_diff": float(d.max()), "median_abs_diff": float(d.median())}
        stable1 = lo[f"reliability_floored_seed{s1}"] >= args.min_stable
        seeds_note["stable_differs"] = int((stable1 != lo["stable"]).sum())
    no_rel = int(lo[f"reliability_floored_seed{s0}"].isna().sum())
    counts_by_group = lo.group.value_counts().to_dict()
    log(f"groups over the {len(lo)} left out pairs: "
        + "; ".join(f"{g} {counts_by_group.get(g, 0)}" for g in R.GROUPS.values())
        + f"; pairs without a floored reliability (a constant half) {no_rel}")
    if seeds_note:
        log(f"seed {s0} against seed {args.seeds[1]}: floored reliability differs by at most "
            f"{seeds_note['reliability_floored']['max_abs_diff']:.4f} (median "
            f"{seeds_note['reliability_floored']['median_abs_diff']:.4f}); plain at most "
            f"{seeds_note['reliability_plain']['max_abs_diff']:.4f}; stable differs in {seeds_note['stable_differs']} "
            "pairs")
    log(f"the stand in against the truth within type, over the left out pairs: median "
        f"{lo.standin_vs_truth.median():.3f}, floored {lo.floored_standin_vs_truth.median():.3f}")

    os.makedirs(out, exist_ok=True)
    lo.to_csv(os.path.join(out, "reliability.csv"), index=False)
    checks["seeds"] = seeds_note
    with open(os.path.join(out, "checks.json"), "w") as f:
        json.dump(checks, f, indent=1, default=str)
    import scipy
    summary = {"label": "Alpine" if alpine else "Mac debugging", "scheme": args.scheme, "seeds": args.seeds,
               "min_stable": args.min_stable, "held_out_cells": int(len(held)), "cell_types": types,
               "left_out": left_names, "left_out_full_names": [full_name[p] for p in left_names],
               "numbering": {"model_proteins": "0 to %d, ref_panel.h5ad's order" % (len(prots) - 1),
                             "left_out": "%d to %d, AMP's order" % (len(prots), len(names) - 1)},
               "groups": counts_by_group, "pairs_without_floored_reliability": no_rel,
               "inputs": {"ref_panel": {"path": panel_path, "sha256": R.sha256(panel_path)},
                          "amp": {"path": args.amp, "sha256": R.sha256(args.amp)},
                          "check_reliability": {"path": args.check_reliability,
                                                "sha256": R.sha256(args.check_reliability)}},
               "versions": {"numpy": np.__version__, "pandas": pd.__version__, "scipy": scipy.__version__},
               "seconds": round(time.time() - t0, 1)}
    with open(os.path.join(out, "summary.json"), "w") as f:
        json.dump(summary, f, indent=1)
    with open(os.path.join(out, "log.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")
    log(f"wrote {out} in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
