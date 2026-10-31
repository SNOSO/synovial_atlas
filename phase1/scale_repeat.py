"""Mac debugging, not reported: calibration option E (the prior's SD times a factor per cell type, at prediction) on a
run's inner validation donors, repeated on fresh draw sets, to see how often one set of factors passes the pass line.

    python phase1/scale_repeat.py --work work/phase1 --run cvae_fixbg_d24_w256_own0.1 --sets 5 --folds 0 --out <folder> \\
        --scales "B cell=1.1" "Endothelial=1.3" "Fibroblast=1.1" "Myeloid=1.1" "NK=1.2" "T cell=1.0"
    python phase1/scale_repeat.py --work work/phase1 --run cvae_fixbg_d24_w256_own0.1 --combine --out <folder>

Each draw set has its own prior draws and NB counts (not cvae.predict's), and is scored with the factors given and
with 1 for every type, from each fold's model.pt as phase1/calibration_probe.py does. The pass line (inner donors, all
folds): at most 10 expressed pairs under 85% by interval, at most 5 over 95%, at least 194 of the 198 unexpressed pairs
inside by randomized PIT, and 90% coverage within 85% to 95% in every fold; "expressed" is the inner checks' flag.
With the per sample term (the combined term, 2026-10-30) each set also draws one log gamma per prior draw, its own,
shared by the cell's proteins and by the two factors.
"""
import argparse
import glob
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
from synatlas import cvae, io  # noqa: E402
from synatlas.splits import inner_masks  # noqa: E402
import train_cvae as T  # noqa: E402
import inner_checks as I  # noqa: E402
from calibration_probe import checks, nb_counts  # noqa: E402


def run_fold(args, k, scales):
    import torch
    torch.set_float32_matmul_precision("high")
    model, ck = cvae.load(os.path.join(args.work, f"{args.scheme}_{args.run}", f"fold{k}", "model.pt"))
    model.eval()
    split = ck["args"].get("inner_split") or ""
    if split and not os.path.exists(split):
        split = io.in_work(os.path.basename(split), args.work)
    a, proteins, genes, inner, ell, _, pools, pool = T.load_inputs(args.work, args.scheme, split, k, "fixed")
    data = cvae.Data(a.X.tocsr().astype(np.float32), a.obsm["protein_counts"][proteins].to_numpy(dtype=np.float32),
                     ell, pool, torch.device("cpu"), on_device=False)
    data.ell = T.fold_depth(args.work, args.scheme, k, a.obs_names.astype(str), split).astype(np.float32)
    ct = a.obs["cell_type"].astype(str).to_numpy()
    va_idx = np.flatnonzero(inner_masks(a.obs["sample"], inner, k)[1])
    seed = int(ck["args"].get("seed", 0))
    theta = model.theta().detach().numpy()
    rows = []
    for d in range(args.sets):
        gen = torch.Generator().manual_seed(seed + 100 + d)
        gen_g = torch.Generator().manual_seed(seed + 200 + d)                    # the set's gamma draws (per sample term)
        rng = {name: np.random.default_rng([seed, 5000 + 10 * d + i]) for i, name in enumerate(("given", "one"))}
        with torch.no_grad():
            for b in cvae.batches(va_idx, 1024):
                u, ab, el, pl = data.get(b)
                mu_p, ls_p = model.prior(model.summary(u))
                eps = torch.randn((args.s_pred,) + tuple(mu_p.shape), generator=gen)
                lg = model.tau() * torch.randn((args.s_pred, len(b)), generator=gen_g) if model.n_samples else None
                obs = ab.numpy().astype(np.float64)
                f = torch.as_tensor([scales.get(t, 1.0) for t in ct[b]], dtype=mu_p.dtype)[:, None]
                for name, factor in (("given", f), ("one", torch.ones_like(f))):
                    x = model.decode(mu_p + factor * torch.exp(ls_p) * eps)
                    i90, pit = checks(nb_counts(model.mean(x, el, pl, lg).numpy(), theta, rng[name]), obs, rng[name])
                    for t in np.unique(ct[b]):
                        m = ct[b] == t
                        rows.append(pd.DataFrame({"fold": k, "set": d, "factors": name, "cell_type": t, "protein": proteins,
                                                  "cells": int(m.sum()), "in90": i90[m].sum(0),
                                                  "pit_inside": ((pit[m] >= I.LO) & (pit[m] <= I.HI)).sum(0)}))
    os.makedirs(args.out, exist_ok=True)
    pd.concat(rows).groupby(["fold", "set", "factors", "cell_type", "protein"], as_index=False).sum().to_csv(
        os.path.join(args.out, f"fold{k}_sets.csv"), index=False)
    print(f"fold {k}: {len(va_idx):,} inner validation cells, {args.sets} draw sets", flush=True)


def combine(args):
    calib = pd.read_csv(os.path.join(os.path.dirname(HERE), "results", "phase1_cvae", f"inner_{args.run}", "calibration_inner.csv"))
    expr = calib.set_index(["cell_type", "protein"]).expressed_in_type
    f = pd.concat([pd.read_csv(p) for p in sorted(glob.glob(os.path.join(args.out, "fold*_sets.csv")))])
    rows = []
    for (d, name), g in f.groupby(["set", "factors"]):
        pair = g.groupby(["cell_type", "protein"])[["cells", "in90", "pit_inside"]].sum()
        cov, pit = pair.in90 / pair.cells, pair.pit_inside / pair.cells
        e = expr.reindex(pair.index).to_numpy(dtype=bool)
        fold = g.groupby("fold").apply(lambda h: h.in90.sum() / h.cells.sum(), include_groups=False)
        r = {"set": d, "factors": name, "expressed_under_85": int((cov[e] < 0.85).sum()), "expressed_over_95": int((cov[e] > 0.95).sum()),
             "unexpressed_inside_by_pit": int(pit[~e].between(0.85, 0.95).sum()),
             "coverage_min": round(float(fold.min()), 4), "coverage_max": round(float(fold.max()), 4)}
        r["passes"] = (r["expressed_under_85"] <= 10 and r["expressed_over_95"] <= 5 and r["unexpressed_inside_by_pit"] >= 194
                       and 0.85 <= r["coverage_min"] and r["coverage_max"] <= 0.95)
        rows.append(r)
    t = pd.DataFrame(rows)
    print(t.to_string(index=False))
    for name in t.factors.unique():
        s = t[t.factors == name]
        print(f"{name}: passes in {int(s.passes.sum())} of {len(s)} draw sets")
    t.to_csv(os.path.join(args.out, "sets.csv"), index=False)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", required=True)
    ap.add_argument("--scheme", default="donor_k5")
    ap.add_argument("--run", required=True)
    ap.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--scales", nargs="*", default=[], help='"<cell type>=<factor>", 1 for a type not named')
    ap.add_argument("--sets", type=int, default=5)
    ap.add_argument("--s-pred", type=int, default=100)
    ap.add_argument("--combine", action="store_true")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    if args.combine:
        combine(args)
        return
    scales = {s.rsplit("=", 1)[0]: float(s.rsplit("=", 1)[1]) for s in args.scales}
    for k in args.folds:
        run_fold(args, k, scales)


if __name__ == "__main__":
    main()
