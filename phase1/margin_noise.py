"""How noisy the stage A pass test is, measured on phase 1's own predictions before any run of the
model, so the margin is fixed without seeing a single number of it.

    python phase1/margin_noise.py --work $WORK

Runs the pooled test (synatlas/metrics.py, pooled_median_difference_bootstrap: per cell type, a minus b
in median within cell type Spearman over the expressed proteins, then the median over cell types; held
out donors resampled once per draw) on work/<scheme>/fold*/predictions.h5ad for two pairs of existing
methods: totalVI against knn_mean, which is computed in totalVI's own latent space and so shares its
errors (its paired differences understate the noise a separate model will show), and totalVI against
state_mean_pred. Only the spread matters, not the pairs' mean differences. For each pair: the bootstrap
SD and 90% half width of the pooled statistic, the chance that a pair tied in truth passes at -0.02, and
the smallest margin that a tied pair passes with 80% chance (metrics.tied_pass_rate, margin_for_power).

The rule (agreed before any run): the margin is -0.02, unless a tied pair would pass less than 80% of
the time at -0.02 for either pair; then it is the smallest margin reaching 80% for the noisier pair,
rounded away from zero to the next 0.005. Writes results/phase1_cvae/margin/margin_noise.csv and .json.
"""
import argparse
import glob
import json
import math
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from synatlas import metrics as M  # noqa: E402

PAIRS = [("totalvi", "knn_mean"), ("totalvi", "state_mean_pred")]


def choose_margin(results, default=-0.02, power=0.8, step=0.005):
    """The rule: default unless a tied pair passes under power at default (either pair); then the
    noisier pair's margin for that power, rounded away from zero to the next step."""
    if all(r["tied_pass_at_default"] >= power for r in results):
        return default
    need = min(r["margin_for_80"] for r in results)                 # the most negative
    return -math.ceil(round(-need / step, 6)) * step


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", required=True)
    ap.add_argument("--scheme", default="donor_k5")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--min-cells", type=int, default=50)
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    import anndata as ad
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    out = args.out or os.path.join(repo, "results", "phase1_cvae", "margin")
    os.makedirs(out, exist_ok=True)

    files = sorted(glob.glob(os.path.join(args.work, args.scheme, "fold*", "predictions.h5ad")))
    if not files:
        raise SystemExit(f"no predictions under {args.work}/{args.scheme}")
    a = ad.concat([ad.read_h5ad(f) for f in files], merge="first")
    prots = list(a.var_names)
    truth = np.asarray(a.X, dtype=np.float64)
    cell_type = a.obs["cell_type"].astype(str).to_numpy()
    donor = a.obs["donor"].astype(str).to_numpy()
    preds = {m: a.obsm[m].to_numpy(dtype=np.float64) for m in {x for p in PAIRS for x in p}}
    overall = truth.mean(0)
    expr = pd.DataFrame(truth, columns=prots).groupby(cell_type).mean() >= overall
    expressed = {(ct, p) for ct in expr.index for p in prots if expr.loc[ct, p]}
    print(f"{len(files)} folds, {a.n_obs:,} held out cells, {len(np.unique(donor))} donors")

    rows, types = [], []
    for x, y in PAIRS:
        pooled, by_type = M.pooled_median_difference_bootstrap(truth, preds, cell_type, donor, prots, expressed, x, y,
                                                               n_boot=args.n_boot, level=0.9, min_cells=args.min_cells)
        r = {"pair": f"{x} - {y}", "point (not used)": pooled["point"], "sd": pooled["sd"],
             "half_width_90": (pooled["ci_hi"] - pooled["ci_lo"]) / 2,
             "tied_pass_at_default": M.tied_pass_rate(pooled["draws"], -0.02),
             "margin_for_80": M.margin_for_power(pooled["draws"], 0.8), "n_boot": args.n_boot}
        rows.append(r)
        types.append(by_type.assign(pair=r["pair"]))
        print(f"{r['pair']}: SD {r['sd']:.4f}, 90% half width {r['half_width_90']:.4f}, a tied pair passes at -0.02 "
              f"{r['tied_pass_at_default']:.0%} of the time, needs {r['margin_for_80']:+.4f} for 80%")
    margin = choose_margin(rows)
    pd.DataFrame(rows).to_csv(os.path.join(out, "margin_noise.csv"), index=False)
    pd.concat(types, ignore_index=True).to_csv(os.path.join(out, "margin_noise_by_type.csv"), index=False)
    with open(os.path.join(out, "margin_noise.json"), "w") as f:
        json.dump({"margin": margin, "pairs": rows, "rule": "-0.02 unless a tied pair passes under 80% at -0.02; "
                   "then the noisier pair's 80% margin, rounded away from zero to 0.005"}, f, indent=1)
    print(f"margin by the rule: {margin:+.3f}")


if __name__ == "__main__":
    main()
