"""Mac debugging (2026-11-02), not a reported number: the donor effect's reading on a run's Alpine files, for the
record's donor effect entry. Nothing is trained or predicted here.

    python phase1/donor_effect_check.py --work work/phase1 --run cvae_fixbg_combc_d24_w256_own0.1 \
        --results results/phase1_cvae --out <folder>

From the run's inner checks (<results>/inner_<run>/donors_inner.csv, Alpine): each inner donor's mean PIT shift over
its expressed pairs and over its unexpressed ones, measured and on the model's own counts. From each fold's
inner_predictions.h5ad (Alpine): each inner cell once (a cell inner in two folds with its first fold's ell, since ell
is the fold's), and each donor's depth factor, the median over its inner cells of ell_c over the median ell of the
cell's type over the inner cells, and its median natural log ell. From the reference (ref_panel.h5ad): each inner
cell's sequencing pool. From each fold's sample_scale.csv (Alpine): the training samples' log gamma.

Reported: Spearman of each shift with the donor's depth factor; how many unexpressed shifts are below 0; a least
squares line of the expressed shift on the log depth factor (one point per donor), its residual SD against the shifts'
SD, and at the three largest upward shifts its share of each donor's departure from the donors' mean shift; λ = 0.1's
line of 2026-10-30 redone on this run (the expressed shift on the median log ell, the line's value as a share of the
shift); the sign test and the shifts' SD, measured and on the model's own counts; the inner donors per pool, the chance
that three inner donors drawn at random share a pool (all triples counted), and the shifts of a pool's inner donors;
the three donors with two samples (repeat biopsies), each sample's log gamma in the folds where both train and its
pool, against the median gap between two training samples of the same fold. Writes <out>/donors.csv,
repeat_samples.csv and summary.json, and prints the summary.
"""
import argparse
import itertools
import json
import os

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

UPWARD = ["300-2660", "300-0221", "301-1468"]           # the three largest upward shifts under λ = 0.1 (2026-10-30)


def line_fit(x, y):
    """Least squares y = a + b x, one point per donor; returns a, b and the residuals."""
    b, a = np.polyfit(x, y, 1)
    return a, b, y - (a + b * x)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", required=True)
    ap.add_argument("--scheme", default="donor_k5")
    ap.add_argument("--run", required=True)
    ap.add_argument("--results", required=True)
    ap.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    import anndata as ad
    os.makedirs(args.out, exist_ok=True)
    run_dir = os.path.join(args.work, f"{args.scheme}_{args.run}")
    dn = pd.read_csv(os.path.join(args.results, f"inner_{args.run}", "donors_inner.csv")).set_index("donor")

    # each donor's depth factor from the inner cells, as the tail check measures it
    obs = pd.concat([ad.read_h5ad(os.path.join(run_dir, f"fold{k}", "inner_predictions.h5ad"), backed="r").obs
                     .assign(fold=k, cell=lambda o: o.index.astype(str)) for k in args.folds], ignore_index=True)
    obs = obs.drop_duplicates("cell", keep="first").reset_index(drop=True)      # each inner cell once
    obs["cell_type"], obs["donor"] = obs.cell_type.astype(str), obs.donor.astype(str)
    ell = obs.cvae_ell.to_numpy(dtype=np.float64)
    rel = ell / obs.groupby("cell_type").cvae_ell.transform("median").to_numpy(dtype=np.float64)
    depth = pd.DataFrame({"donor": obs.donor, "rel": rel, "log_ell": np.log(ell)}).groupby("donor").agg(
        depth_factor=("rel", "median"), median_log_ell=("log_ell", "median"), inner_entries=("rel", "size"))
    ref = ad.read_h5ad(os.path.join(args.work, "ref_panel.h5ad"), backed="r").obs
    pool_of = ref["sequencing_pool"].astype(str)
    pool_of.index = ref.index.astype(str)
    obs["pool"] = pool_of.reindex(obs.cell).to_numpy()
    assert obs.pool.notna().all(), "inner cells missing from the reference"
    pools = obs.groupby("donor").pool.agg(lambda p: " ".join(sorted(set(p))))
    stratum = obs.groupby("donor").stratum.first().astype(str)
    t = dn.join(depth).join(pools).join(stratum)
    assert len(t) == 31 and t.depth_factor.notna().all()
    t.to_csv(os.path.join(args.out, "donors.csv"))

    out = {"run": args.run, "donors": int(len(t))}
    for col in ("unexpressed_mean_shift", "mean_shift"):
        out[f"spearman_{col}_vs_depth_factor"] = float(spearmanr(t[col], t.depth_factor)[0])
        out[f"spearman_{col}_vs_median_log_ell"] = float(spearmanr(t[col], t.median_log_ell)[0])
    out["unexpressed_below_0"] = int((t.unexpressed_mean_shift < 0).sum())
    pick = UPWARD + ["300-0469", "300-0413"]
    out["shifts"] = {d: {"expressed": float(t.loc[d, "mean_shift"]), "unexpressed": float(t.loc[d, "unexpressed_mean_shift"]),
                         "depth_factor": float(t.loc[d, "depth_factor"]), "pools": t.loc[d, "pool"],
                         "stratum": t.loc[d, "stratum"]} for d in pick}

    # the depth line on the log depth factor: its share of each donor's departure from the donors' mean shift; and
    # λ = 0.1's line of 2026-10-30 redone here (on the median log ell, the line's value as a share of the shift)
    y = t.mean_shift.to_numpy(dtype=np.float64)
    out["sd_expressed_shift"], out["mean_expressed_shift"] = float(np.std(y, ddof=1)), float(y.mean())
    for name, x in (("log_depth_factor", np.log(t.depth_factor.to_numpy(dtype=np.float64))),
                    ("median_log_ell", t.median_log_ell.to_numpy(dtype=np.float64))):
        a, b, res = line_fit(x, y)
        fit = pd.Series(a + b * x, index=t.index)
        out[f"line_{name}"] = {"intercept": float(a), "slope": float(b), "residual_sd": float(np.std(res, ddof=1)),
                               "fitted": {d: float(fit[d]) for d in UPWARD},
                               "share_of_departure_from_mean": {d: float((fit[d] - y.mean()) / (t.loc[d, "mean_shift"] - y.mean()))
                                                                for d in UPWARD},
                               "share_of_shift": {d: float(fit[d] / t.loc[d, "mean_shift"]) for d in UPWARD}}

    # the sign test and the shifts' spread, measured and on the model's own counts
    for s in ("", "_null"):
        out[f"one_side_p01{s}"] = int((t[f"p_sign{s}"] < 0.01).sum())
        out[f"sd_expressed{s}"] = float(t[f"mean_shift{s}"].std())
        out[f"sd_unexpressed{s}"] = float(t[f"unexpressed_mean_shift{s}"].std())

    # pools: inner donors per pool, the chance that three random inner donors share one, and each pool's shifts
    sets = {d: set(p.split()) for d, p in t.pool.items()}
    all_pools = sorted({p for s in sets.values() for p in s})
    out["inner_donors_per_pool"] = {p: int(sum(p in s for s in sets.values())) for p in all_pools}
    out["donors_in_two_pools"] = {d: sorted(s) for d, s in sets.items() if len(s) > 1}
    triples = list(itertools.combinations(sets, 3))
    share = sum(bool(sets[a] & sets[b] & sets[c]) for a, b, c in triples)
    out["chance_three_share_a_pool"] = {"triples": len(triples), "sharing": int(share), "share": share / len(triples)}
    out["pool_shifts"] = {p: {d: round(float(t.loc[d, "mean_shift"]), 3) for d in t.index if p in sets[d]} for p in all_pools}

    # the repeat biopsies: each sample's log gamma where both of a donor's samples train, against random pairs
    rows, gaps = [], {}
    for k in args.folds:
        ss = pd.read_csv(os.path.join(run_dir, f"fold{k}", "sample_scale.csv"))
        lg = ss.log_gamma.to_numpy(dtype=np.float64)
        gaps[k] = float(np.median([abs(u - v) for u, v in itertools.combinations(lg, 2)]))
        two = ss.groupby("donor")["sample"].transform("size") == 2
        rows += [dict(fold=k, **r) for r in ss[two].to_dict("records")]
    rep = pd.DataFrame(rows).sort_values(["donor", "sample", "fold"])
    sample_pools = ref.assign(s=ref["sample"].astype(str)).groupby("s")["sequencing_pool"].agg(
        lambda p: " ".join(sorted(set(p.astype(str)))))
    rep["pool"] = rep["sample"].map(sample_pools)
    rep.to_csv(os.path.join(args.out, "repeat_samples.csv"), index=False)
    out["median_gap_two_training_samples_by_fold"] = gaps
    out["repeat_samples"] = {s: {"donor": g.donor.iloc[0], "pool": g["pool"].iloc[0], "folds": g.fold.tolist(),
                                 "log_gamma_min": float(g.log_gamma.min()), "log_gamma_max": float(g.log_gamma.max()),
                                 "training_cells": sorted(set(g.training_cells.tolist()))}
                             for s, g in rep.groupby("sample")}
    with open(os.path.join(args.out, "summary.json"), "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
