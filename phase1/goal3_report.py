"""Goal 3 (calibration) on the held out donors, reported as written, for one run.

    python phase1/goal3_report.py --work work/phase1 --run cvae_fixbg_d20_w256

The criterion, written before any run: the 90% predictive intervals for held out ADT counts cover 85% to 95% of
the counts, overall and in most (protein, cell type) pairs, and the randomized PIT is close to flat within each cell
type. This reads each fold's predictions.h5ad (held out donors) and reports, with inner_checks.py's definitions:
  - coverage of the 90% count intervals, overall and per fold, and per (cell type, protein) pair, counted inside,
    above and below 85% to 95%, split into pairs whose protein the type expresses and pairs whose it does not
    (expressed: the type's mean measured CLR at or above the protein's overall mean, as evaluate.py);
  - PIT flatness within each cell type: the 10 bin histogram of the randomized PIT pooled over the type's proteins,
    its total variation distance from flat (half the summed gaps to 0.1 per bin) and the share in the two outer bins
    (0.2 when flat), for all proteins and for expressed and unexpressed ones apart;
  - beside it, as information and not the criterion: coverage by randomized PIT per pair (the share of PITs in 0.05
    to 0.95, which treats discrete counts at an interval's edge the way a continuous variable would).
Writes results/phase1_cvae/goal3_<run>/: calibration_heldout.csv (per pair), pit_flatness_by_type.csv and
summary.json.
"""
import argparse
import glob
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
import inner_checks as I  # noqa: E402


def flatness(pit, groups):
    """Per group: the 10 bin PIT histogram shares, the distance from flat and the outer bins' share."""
    rows = []
    for name, x in groups:
        h = np.histogram(x, I.BINS)[0].astype(float)
        share = h / max(h.sum(), 1)
        rows.append({"group": name, "values": int(h.sum()), "tv_from_flat": float(0.5 * np.abs(share - 0.1).sum()),
                     "outer_share": float(share[0] + share[-1]), **{f"bin{k}": float(v) for k, v in enumerate(share)}})
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", required=True)
    ap.add_argument("--scheme", default="donor_k5")
    ap.add_argument("--run", required=True)
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    import anndata as ad
    out = args.out or os.path.join(os.path.dirname(HERE), "results", "phase1_cvae", f"goal3_{args.run}")
    os.makedirs(out, exist_ok=True)
    paths = sorted(glob.glob(os.path.join(args.work, f"{args.scheme}_{args.run}", "fold*", "predictions.h5ad")))
    assert paths, f"no predictions for {args.run}"
    parts = [ad.read_h5ad(p) for p in paths]
    prots = list(parts[0].var_names)
    arr = lambda k: np.concatenate([np.asarray(p.obsm[k], dtype=np.float64) for p in parts])
    truth = np.concatenate([np.asarray(p.X, dtype=np.float64) for p in parts])
    ct = np.concatenate([p.obs["cell_type"].astype(str).to_numpy() for p in parts])
    pit, in90 = arr("cvae_pit"), arr("cvae_in90")
    expr = I.expressed_in_type(truth, ct, prots)
    cal = I.calibration_table(pit, in90, arr("cvae_width90"), arr("cvae_crps"), ct, prots, expr)
    cal["by_interval"] = np.select([cal.coverage90 < 0.85, cal.coverage90 > 0.95], ["below", "above"], "inside")
    cal["by_pit"] = np.select([cal.pit_inside < 0.85, cal.pit_inside > 0.95], ["below", "above"], "inside")
    cal.to_csv(os.path.join(out, "calibration_heldout.csv"), index=False)

    count = lambda col, sub: {k: int((sub[col] == k).sum()) for k in ("inside", "above", "below")}
    e, u = cal[cal.expressed_in_type], cal[~cal.expressed_in_type]
    fold_cov = [round(float(np.asarray(p.obsm["cvae_in90"], dtype=np.float64).mean()), 4) for p in parts]
    groups = []
    for t in np.unique(ct):
        m = ct == t
        ex = expr.loc[t, prots].to_numpy(dtype=bool)
        groups += [(f"{t}: all", pit[m].ravel()), (f"{t}: expressed", pit[m][:, ex].ravel()),
                   (f"{t}: not expressed", pit[m][:, ~ex].ravel())]
    flat = flatness(pit, groups)
    flat.to_csv(os.path.join(out, "pit_flatness_by_type.csv"), index=False)
    summary = {
        "run": args.run, "folds": len(parts), "held_out_cells": int(len(ct)), "pairs": int(len(cal)),
        "overall_coverage90": round(float(in90.mean()), 4), "coverage90_by_fold": fold_cov,
        "by_interval": {"all": count("by_interval", cal), "expressed": count("by_interval", e),
                        "not_expressed": count("by_interval", u)},
        "by_pit_information_only": {"all": count("by_pit", cal), "expressed": count("by_pit", e),
                                    "not_expressed": count("by_pit", u)},
        "pairs_expressed": int(len(e)),
        "pit_flatness_all_proteins": {r.group.split(":")[0]: {"tv_from_flat": round(r.tv_from_flat, 4),
                                                              "outer_share": round(r.outer_share, 4)}
                                      for r in flat[flat.group.str.endswith(": all")].itertuples()}}
    with open(os.path.join(out, "summary.json"), "w") as f:
        json.dump(summary, f, indent=1)
    print(json.dumps(summary, indent=1))
    below = cal[cal.by_interval == "below"].sort_values("coverage90")
    print("pairs below 85% by interval:", "; ".join(f"{r.protein} in {r.cell_type} {r.coverage90:.3f} "
                                                     f"(PIT inside {r.pit_inside:.3f}, low {r.pit_low:.3f}, high "
                                                     f"{r.pit_high:.3f})" for r in below.itertuples()))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
