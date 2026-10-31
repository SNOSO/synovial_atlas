"""Mac debugging (2026-10-30), not a reported number: a combined term run's inner checks rescored with a new sample's
log gamma drawn around the training samples' own center, to separate the center of the new sample prior from its width.

    python phase1/gamma_center_check.py --work work/phase1 --run cvae_fixbg_comb_d20_w256_own0.1 --out <folder>

In the combined term run of 2026-10-30 (train_cvae.py --sample-term), the training samples' fitted log gamma sit above 0
while a new sample's log gamma is drawn from N(0, tau^2), and tau is their root mean square, not their spread. For each
fold k, with m_k and s_k the mean and SD (ddof 0) of the fold's fitted log gamma over its training samples and tau_k
its fitted tau, the inner validation donors are predicted three ways:
    as_trained   N(0, tau_k^2), the run's own new sample prior (as phase1/inner_checks.py)
    center_sd    N(m_k, s_k^2)
    center_tau   N(m_k, tau_k^2)
and, with --tau-scales c, N(0, (c tau_k)^2) (variants tau_x<c>, the width alone, for a centered run); everything else
as the inner checks do it: the run's seed, its prior draws, gamma draws, counts and PIT tie breaks, and
the null of the donor checks (the model's own counts, one log gamma per sample) drawn from the same prior. A shifted
prior is applied to a copy of the model whose decoder unit is scaled by e^(m_k) and whose tau is set to the new SD: the
protein part of the mean is l^beta gamma x, so gamma = e^(m_k) e^h with h ~ N(0, sd^2) is that copy's gamma, in the
predictive counts, the null and the scores alike. No code of synatlas/ or of the inner checks changes, and nothing is
written into the run's fold folders. The copy's x (the median) is e^(m_k) times the model's, so no x check is read from it.

Writes <out>: per variant calibration_<variant>.csv and donors_<variant>.csv (the inner checks' tables), and
summary.csv (per variant: items 1 to 4 with their counts, the failing expressed pairs by side and cell type, the donor
checks with how many one sided donors sit above the predictions and the donors' mean shift, measured and on the
model's own counts, and the folds' inner scores) with summary.json; prints the same. A failing pair's sides, the one
rule for every run from 2026-10-31: a tail counts when more than 5% of the pair's cells fall in it (PIT over 0.95,
PIT under 0.05), so a pair is two sided, high only, low only or neither (the run of 2026-10-30 counted high when its
PITs over 0.95 were more than twice those under 0.05, low the other way, else both).
"""
import argparse
import copy
import json
import math
import os
import sys
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
from synatlas import cvae, io  # noqa: E402
from synatlas.splits import inner_masks  # noqa: E402
import inner_checks as I  # noqa: E402
import train_cvae as T  # noqa: E402

VARIANTS = {"as_trained": "N(0, tau_k^2), the run's own", "center_sd": "N(m_k, s_k^2)", "center_tau": "N(m_k, tau_k^2)"}
KEYS = ("pit", "in90", "width90", "crps", "pit_null")


def shifted(model, center, sd):
    """A copy of model whose new samples' log gamma is N(center, sd^2): the decoder unit scaled by e^center and tau set
    to sd."""
    import torch
    m = copy.deepcopy(model)
    with torch.no_grad():
        m.x_scale.mul_(math.exp(center))
        m.log_tau.fill_(math.log(sd))
    return m


def side(r, tail=0.05):
    """A pair's sides: a tail counts when more than 5% of its cells fall in it."""
    hi, lo = r.pit_high > tail, r.pit_low > tail
    return "two sided" if hi and lo else "high only" if hi else "low only" if lo else "neither"


def failing(cal):
    """The expressed pairs outside 85% to 95% by interval, with their side."""
    f = cal[cal.expressed_in_type.astype(bool) & ((cal.coverage90 < 0.85) | (cal.coverage90 > 0.95))].copy()
    f["fails"] = np.where(f.coverage90 < 0.85, "below 85%", "above 95%")
    f["side"] = [side(r) for r in f.itertuples()]
    return f


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", required=True)
    ap.add_argument("--scheme", default="donor_k5")
    ap.add_argument("--run", required=True, help="a combined term run (train_cvae.py --sample-term)")
    ap.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--variants", nargs="+", default=list(VARIANTS), choices=list(VARIANTS))
    ap.add_argument("--tau-scales", type=float, nargs="*", default=[], metavar="C",
                    help="also a new sample's log gamma ~ N(0, (c tau_k)^2) for each c (variants tau_x<c>)")
    ap.add_argument("--s-pred", type=int, default=100)
    ap.add_argument("--n-iw", type=int, default=32)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--max-cells", type=int, default=0, help="debugging: at most this many inner cells per fold")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    import torch
    torch.set_float32_matmul_precision("high")
    dev = T.pick_device(args.device)
    run_dir = os.path.join(args.work, f"{args.scheme}_{args.run}")
    paths = {k: os.path.join(run_dir, f"fold{k}", "model.pt") for k in args.folds}
    os.makedirs(args.out, exist_ok=True)
    _, ck0 = cvae.load(paths[args.folds[0]])
    if not ck0["config"].get("n_samples"):
        raise SystemExit(f"{args.run} has no per sample term")
    split = ck0["args"].get("inner_split") or ""
    if split and not os.path.exists(split):
        split = io.in_work(os.path.basename(split), args.work)
    a, proteins, genes, inner, ell, _, pools, pool = T.load_inputs(args.work, args.scheme, split, args.folds[0], "fixed")
    cell_type, donor = a.obs["cell_type"].astype(str).to_numpy(), a.obs["donor"].astype(str).to_numpy()
    sample = a.obs["sample"].astype(str).to_numpy()
    X = a.X.tocsr().astype(np.float32)
    A = a.obsm["protein_counts"][proteins].to_numpy(dtype=np.float32)
    data = cvae.Data(X, A, ell, pool, dev)
    clr = a.obsm["protein_clr"][proteins].to_numpy().astype(np.float32)
    names = list(args.variants) + [f"tau_x{c:g}" for c in args.tau_scales]
    labels = {**VARIANTS, **{f"tau_x{c:g}": f"N(0, ({c:g} tau_k)^2)" for c in args.tau_scales}}
    T.log(f"{args.run}: folds {args.folds}, variants {names}, device {dev}; batches: {data.path()}")

    got = {v: {key: [] for key in KEYS} for v in names}
    cov = {v: [] for v in names}
    scores = {v: [] for v in names}
    priors, truth, cts, dons = [], [], [], []
    for k in args.folds:
        t0 = time.time()
        model, ck = cvae.load(paths[k])
        model = model.to(dev)
        seed = int(ck["args"].get("seed", 0))
        data.ell = T.fold_depth(args.work, args.scheme, k, a.obs_names.astype(str), split).astype(np.float32)
        va = np.flatnonzero(inner_masks(a.obs["sample"], inner, k)[1])
        if args.max_cells and len(va) > args.max_cells:
            va = np.sort(np.random.default_rng(seed).choice(va, args.max_cells, replace=False))
        lg = model.sample_log_gamma().detach().cpu().numpy().astype(np.float64)      # centered with --center-gamma
        m_k, s_k, tau_k = float(lg.mean()), float(lg.std()), float(model.tau())
        priors.append({"fold": k, "training_samples": len(lg), "m": m_k, "s": s_k, "tau": tau_k,
                       "root_mean_square": float(np.sqrt((lg ** 2).mean()))})
        truth.append(clr[va]), cts.append(cell_type[va]), dons.append(donor[va])
        for v in names:
            if v == "as_trained":
                mv = model
            elif v.startswith("tau_x"):
                mv = shifted(model, 0.0, float(v[5:]) * tau_k)
            else:
                mv = shifted(model, m_k, s_k if v == "center_sd" else tau_k)
            null, _ = cvae.simulate(mv, data, va, sample[va], seed=seed + 31)          # as the inner checks
            p = cvae.predict(mv, data, va, S=args.s_pred, seed=seed, n_iw=args.n_iw, null=null)
            for key in KEYS:                                                         # stored as the inner checks store them
                got[v][key].append(np.asarray(p[key], dtype=np.float32))
            cov[v].append(float(np.mean(p["in90"])))
            scores[v].append({"pred_ll": float(np.mean(p["pred_ll"])),
                              **({"iw_ll": float(np.mean(p["iw_ll"]))} if "iw_ll" in p else {})})
        T.log(f"fold {k}: {len(va):,} inner cells; m {m_k:+.3f}, s {s_k:.3f}, tau {tau_k:.3f}; 90% coverage "
              + ", ".join(f"{v} {cov[v][-1]:.3f}" for v in names) + f" ({time.time() - t0:.0f}s)")

    ct, dn = np.concatenate(cts), np.concatenate(dons)
    expr = I.expressed_in_type(np.concatenate(truth).astype(np.float64), ct, proteins)
    rows, out = [], {"run": args.run, "folds": args.folds, "max_cells": args.max_cells, "priors": priors, "variants": {}}
    for v in names:
        arr = {key: np.concatenate(got[v][key]).astype(np.float64) for key in KEYS}
        cal = I.calibration_table(arr["pit"], arr["in90"], arr["width90"], arr["crps"], ct, proteins, expr)
        cal.to_csv(os.path.join(args.out, f"calibration_{v}.csv"), index=False)
        don = I.donor_checks(arr["pit"], arr["pit_null"], ct, dn, proteins, expr)
        don.to_csv(os.path.join(args.out, f"donors_{v}.csv"))
        items = I.pass_items(cal, cov[v])
        fl = failing(cal)
        e = cal[cal.expressed_in_type.astype(bool)]
        by_type = {t: {"expressed": int((e.cell_type == t).sum()),
                       "below_85": int(((fl.cell_type == t) & (fl.fails == "below 85%")).sum()),
                       "above_95": int(((fl.cell_type == t) & (fl.fails == "above 95%")).sum())}
                   for t in sorted(e.cell_type.unique())}
        dirs = {}
        for s in ("", "_null"):
            one = don[don[f"p_sign{s}"] < 0.01]
            dirs.update({f"one_side_p01{s}": int(len(one)), f"one_side_above{s}": int((one[f"mean_shift{s}"] > 0).sum()),
                         f"mean_of_donor_mean_shift{s}": float(don[f"mean_shift{s}"].mean())})
        res = {"prior": labels[v], "items": items,
               "failing_by_side": {f"{f} {sd}": int(((fl.fails == f) & (fl.side == sd)).sum())
                                   for f in ("below 85%", "above 95%")
                                   for sd in ("two sided", "high only", "low only", "neither")},
               "failing_by_type": by_type,
               "failing_pairs": [f"{r.cell_type} {r.protein} {r.coverage90:.3f} {r.fails} {r.side}" for r in
                                 fl.sort_values(["cell_type", "coverage90"]).itertuples()],
               "median_pit_high_expressed": float(e.pit_high.median()), "median_pit_low_expressed": float(e.pit_low.median()),
               "median_width90_expressed": float(e.median_width90.median()),
               "donor_checks": {**I.donor_summary(don), **dirs}, "scores_per_fold": scores[v]}
        out["variants"][v] = res
        rows.append({"variant": v, "prior": labels[v], **{k2: items[k2] for k2 in items},
                     "below85_two_sided": res["failing_by_side"]["below 85% two sided"],
                     "below85_high_only": res["failing_by_side"]["below 85% high only"],
                     "below85_low_only": res["failing_by_side"]["below 85% low only"],
                     "endothelial_below85": by_type.get("Endothelial", {}).get("below_85"),
                     "endothelial_expressed": by_type.get("Endothelial", {}).get("expressed"),
                     "median_pit_high_expressed": res["median_pit_high_expressed"],
                     "median_pit_low_expressed": res["median_pit_low_expressed"],
                     "median_width90_expressed": res["median_width90_expressed"], **res["donor_checks"],
                     "pred_ll_mean": float(np.mean([s["pred_ll"] for s in scores[v]])),
                     **({"iw_ll_mean": float(np.mean([s["iw_ll"] for s in scores[v]]))} if scores[v] and "iw_ll" in scores[v][0] else {})})
    t = pd.DataFrame(rows)
    t.to_csv(os.path.join(args.out, "summary.csv"), index=False)
    with open(os.path.join(args.out, "summary.json"), "w") as f:
        json.dump(out, f, indent=1)
    print(pd.DataFrame(priors).round(3).to_string(index=False))
    print(t.drop(columns=["prior"]).T.to_string())
    for v in names:
        print(f"{v}: failing expressed pairs by type {out['variants'][v]['failing_by_type']}")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
