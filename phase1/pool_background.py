"""Why the model needs each cell's sequencing pool: antibody counts carry a background (free antibody in the droplet,
counted whether or not the cell has the protein), and that background differs between pools, so the CITE-seq
likelihood learns one background per pool and antibody (synatlas/cvae.py: mean = depth x (bg[pool] + value)).

    python phase1/pool_background.py --work work/phase1 --run cvae_d16_w256

The background is read in the cells of the types that lack an antibody's protein: the types in which most cells sit
at AMP's CLR floor for it (median CLR 0, AMP's "not above this antibody's background"); every one of the 46 has at
least one such type. Per pool and antibody, in those cells: the median raw count and the mean count per unit depth
(count / l_c, the scale of the model's background). Within each antibody, pools are compared through each pool's
deviation from the antibody's average over pools (log2), so the comparison is about pools, not about which
antibodies have high backgrounds. Taking the deviations within each type first and then averaging over types
(weighted by cells) gives nearly the same deviations (Spearman 0.97 on AMP), so the pools' different cell type
mixes do not make them. A few cells with very high counts can drive a mean (CD68 in pool 4: one sample's mean 61, its
median 4); with the top 5% of cells left out the pool deviations stay alike (Spearman 0.76 on AMP).

Samples within a pool differ too. Per antibody, each sample with at least 50 floor cells gets its trimmed mean count
per unit depth (top 5% of cells left out, log2); the share between pools is the variance over pools of the pools'
average sample value, against that plus the variance of samples around their pool's average.

The model check uses the held out donors of each fold of --run: for every cell, the model's expected count per unit
depth is its fold's learned background for the cell's pool plus the protein value it reads from the cell's RNA (the
median of the prior draws, obsm cvae of predictions.h5ad), averaged over the same cells as the data. With the per
sample term (the combined term, 2026-10-30) the protein part of a held out cell's expected count per unit depth is
l_c^(beta_i - 1) E[gamma] x, where E[gamma] = exp(tau^2 / 2) for a sample the model did not train on; x itself, and with
it the x check, is unchanged. The starting backgrounds (cvae_bg_init.csv) and the learned ones (softplus(bg_raw), averaged
over folds on the log scale) are written too, with the split of the expected value in the held out floor cells into
background and protein part.

The x check (recorded on 2026-10-22, before the rerun with the fixed background): per pool and antibody, the median
over the held out floor cells of x / c_i, each cell with its fold's c_i (model.pt's x_scale), is at most 5%, in at
least 90% of the pairs. x's median against the background is printed beside it as a description, not a rule. The
rule is inner_checks.py's x_check, which computes the pass line's version on the inner donors' floor cells; here it
is reported on the held out donors, with the floor types from all cells, as recorded.

The decoder's start: an untrained model with the run's settings (from fold 0's model.pt) and fold 0's inputs, built
as train_cvae.py builds it (the protein units c_i from fold 0's training cells and the starting backgrounds), decodes
prior draws for 2,048 of fold 0's training cells in eval mode; x / c_i = softplus of the decoder's raw output. Seeds
0, 1 and 2 (train_cvae.py does not seed the initial weights, so each run starts from its own).

How far a background can move: Adam moves bg_raw by at most about lr per step, and softplus is linear at large
values, so a background above about 5 moves at most lr x (optimizer steps up to the kept epoch) in a run. The steps
per fold are (kept epoch + 1) x ceil(training cells / batch size), from each fold's gap.json and model.pt.

Writes results/phase1_cvae/pool_background_<run>/: pool_background.csv (per pool and antibody: the floor types and
cells, the data's median count and mean count per unit depth, the starting, learned and expected backgrounds against
the held out donors' data, in those held out floor cells the background's mean and the protein value's median
and mean, the pool's median depth factor over all its cells and the antibody's share of the variance between samples
that lies between pools), steps_by_fold.csv (per fold: the optimizer steps, the most a background could move and the largest
moves), background_by_fold.csv (per fold, pool and antibody: start, learned and change), decoder_start.csv (per
seed and protein: c_i, the median and spread of x / c_i at the start, and the start's median x), coverage_by_pool.csv (per
pool, cell type and antibody, in the held out donors: the share of counts inside the 90% interval and of PITs under
0.05 and over 0.95, from predictions.h5ad) and fig_pool_background.png and .pdf. Every number it prints comes from the run's trained
models and predictions (Alpine's); it trains and predicts nothing.

    sbatch slurm/pool_background.sbatch --run cvae_d20_w256
"""
import argparse
import glob
import json
import math
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from synatlas import cvae  # noqa: E402
import inner_checks as I  # noqa: E402
import train_cvae as T  # noqa: E402

EXAMPLES = ["CD3", "CD19", "CD14", "CD144"]
INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#8a8984", "#e4e3df"
BLUE, ORANGE, RED, MID = "#2a78d6", "#eb6834", "#e34948", "#f0efec"
WORD = {"T cell": "T cells", "B cell": "B cells", "NK": "NK cells", "Myeloid": "myeloid cells",
        "Fibroblast": "fibroblasts", "Endothelial": "endothelial cells"}


def where(types, every):
    """The cell types in words: "all but T cells" when only one type is left out, else the list."""
    out = [t for t in every if t not in types]
    if len(out) == 1:
        return f"all but {WORD[out[0]]}"
    names = [WORD[t].replace(" cells", "") for t in types]
    return ", ".join(names[:-1]) + f" and {names[-1]} cells"


def clusters(x, y, r):
    """Groups of points within r of a group's first point (both axes), for one label per group."""
    groups = []
    for i in np.argsort(-y):
        for g in groups:
            if abs(x[g[0]] - x[i]) < r and abs(y[g[0]] - y[i]) < r:
                g.append(i)
                break
        else:
            groups.append([i])
    return groups


def axes_style(ax, grid="y"):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=8, length=0)
    if grid:
        ax.grid(axis=grid, color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def heading(fig, x, letter, title, sub, y=0.905):
    """A panel's title and subtitle at a fixed height in the figure, so every panel's heading lines up."""
    fig.text(x, y, f"{letter}  {title}", fontsize=12, fontweight="bold", color=INK, va="top")
    fig.text(x, y - 0.03, sub, fontsize=9, color=INK2, va="top", linespacing=1.4)


def protein_part(model, x, ell):
    """The protein part of held out cells' expected count per unit depth (x: cells by proteins, ell: the cells' depth
    factors): x itself, or with the per sample term l^(beta_i - 1) E[gamma] x, where E[gamma] = exp(tau^2 / 2) for a
    sample the model did not train on."""
    if not model.n_samples:
        return x
    import torch
    with torch.no_grad():
        beta, tau = model.ell_exponent.numpy().astype(np.float64), float(model.tau())
    return np.exp((beta[None, :] - 1) * np.log(np.asarray(ell, dtype=np.float64))[:, None] + tau ** 2 / 2) * x


def deviation(m):
    """log2 of each pool's value against the antibody's average over pools (the mean of the log2 values)."""
    lg = np.log2(m)
    return lg - lg.mean(0)


def decoder_start(a, prots, pools, pi, ell, start, work, scheme, ck, fold=0, n_cells=2048, draws=8, seeds=(0, 1, 2)):
    """x / c_i of an untrained model with the run's settings, decoded from prior draws for n_cells of the fold's
    training cells, as train_cvae.py builds the model (units from the fold's training cells, the starting
    backgrounds). One row per seed and protein."""
    import torch
    from synatlas.splits import inner_masks
    inner = pd.read_csv(os.path.join(work, f"splits_{scheme}_inner.csv"))
    tr_idx = np.flatnonzero(inner_masks(a.obs["sample"], inner, fold)[0])
    A = a.obsm["protein_counts"][prots].to_numpy(np.float64)
    unit = cvae.protein_unit(A[tr_idx], ell[tr_idx], start[pi[tr_idx]])
    s = ck["args"]
    cells = np.sort(np.random.default_rng(fold).choice(tr_idx, n_cells, replace=False))
    u = torch.from_numpy(np.log1p(a.X[cells].toarray().astype(np.float32)))
    rows = []
    for seed in seeds:
        torch.manual_seed(seed)
        model = cvae.CVAE(a.n_vars, len(prots), len(pools), d=s["d"], width=s["width"], dec_width=s["dec_width"],
                          dropout=s["dropout"], bg_init=start.astype(np.float32), x_scale=unit).eval()
        with torch.no_grad():
            mu, logsd = model.prior(model.summary(u))
            eps = torch.randn((draws,) + tuple(mu.shape), generator=torch.Generator().manual_seed(seed))
            x = model.decode(mu + torch.exp(logsd) * eps).numpy().reshape(-1, len(prots))
        r = x / unit
        rows.append(pd.DataFrame({"seed": seed, "protein": prots, "unit": unit, "x_over_unit_median": np.median(r, 0),
                                  "x_over_unit_q05": np.quantile(r, 0.05, 0), "x_over_unit_q95": np.quantile(r, 0.95, 0),
                                  "x_over_unit_min": r.min(0), "x_over_unit_max": r.max(0),
                                  "x_median": np.median(x, 0)}))
    return pd.concat(rows, ignore_index=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", required=True)
    ap.add_argument("--scheme", default="donor_k5")
    ap.add_argument("--run", default="cvae_d16_w256", help="a train_cvae.py run whose model.pt and predictions to read")
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    import anndata as ad
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import torch
    from matplotlib import patheffects
    from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    out = args.out or os.path.join(repo, "results", "phase1_cvae", f"pool_background_{args.run}")
    os.makedirs(out, exist_ok=True)

    a = ad.read_h5ad(os.path.join(args.work, "ref_panel.h5ad"))
    prots = list(a.obsm["protein_counts"].columns)
    A = a.obsm["protein_counts"][prots].to_numpy(np.float64)
    clr = a.obsm["protein_clr"][prots].to_numpy(np.float64)
    ct = a.obs["cell_type"].astype(str).to_numpy()
    pool = a.obs["sequencing_pool"].astype(str).to_numpy()
    names = a.obs_names.astype(str)
    sample = a.obs["sample"].astype(str).to_numpy()
    ell = pd.read_csv(os.path.join(args.work, "cvae_depth.csv.gz"), index_col=0)["ell"].reindex(names).to_numpy()
    pools = sorted(set(pool), key=int)
    pi = np.array([pools.index(k) for k in pool])
    medians = pd.DataFrame(clr, columns=prots).groupby(ct).median()
    floor_types = {p: list(medians.index[medians[p] == 0]) for p in prots}
    assert all(floor_types.values()), "an antibody without a type at the floor"
    floor = np.column_stack([np.isin(ct, floor_types[p]) for p in prots])
    y = A / ell[:, None]

    # the model: per fold, the background and, for its held out cells, background plus protein value. A learned
    # background starts from cvae_bg_init.csv; a fixed one (from 2026-10-22) is its own start, and the fold's held
    # out cells carry the fold's depth factors, so the model check uses those (y_model)
    start = pd.read_csv(os.path.join(args.work, "cvae_bg_init.csv"), index_col=0)
    start.index = start.index.astype(str)
    start = start.loc[pools, prots].to_numpy()
    y_model, ell0, bg0 = y.copy(), ell, start
    pos = pd.Series(np.arange(len(names)), index=names)
    expected, bg_cell, x_cell, part_cell, xu_cell, in90, pit = (np.full(A.shape, np.nan) for _ in range(7))
    held = np.zeros(len(names), dtype=bool)
    logs, steps, by_fold, units = [], [], [], []
    models = sorted(glob.glob(os.path.join(args.work, f"{args.scheme}_{args.run}", "fold*", "model.pt")))
    for f in models:
        model, ck = cvae.load(f)
        assert list(map(str, ck["pools"])) == pools and list(ck["proteins"]) == prots
        with torch.no_grad():
            bg = model.background().numpy().astype(np.float64)
        logs.append(np.log(bg))
        p = ad.read_h5ad(f.replace("model.pt", "predictions.h5ad"))
        i = pos[p.obs_names.astype(str)].to_numpy()
        fold_start = bg if model.fixed_bg else start
        if model.fixed_bg:
            ell_k = T.fold_depth(args.work, args.scheme, int(ck["args"]["fold"]), names, ck["args"].get("inner_split", ""))
            y_model[i] = A[i] / ell_k[i, None]
            if f == models[0]:
                ell0, bg0 = ell_k, bg
        bg_cell[i], x_cell[i] = bg[pi[i]], p.obsm["cvae"][prots].to_numpy(np.float64)
        part_cell[i] = protein_part(model, x_cell[i], (ell_k if model.fixed_bg else ell)[i])
        expected[i] = bg_cell[i] + part_cell[i]
        units.append(model.x_scale.numpy().astype(np.float64))         # the fold's c_i
        xu_cell[i] = x_cell[i] / units[-1][None, :]
        in90[i], pit[i] = p.obsm["cvae_in90"][prots].to_numpy(np.float64), p.obsm["cvae_pit"][prots].to_numpy(np.float64)
        held[i] = True
        g = json.load(open(os.path.join(os.path.dirname(f), "gap.json")))
        size, lr = ck["args"]["batch_size"], ck["args"]["lr"]
        per_epoch = math.ceil(g["train_cells"] / size)
        change = bg - fold_start
        steps.append({"fold": g["fold"], "train_cells": g["train_cells"], "batch_size": size, "lr": lr,
                      "batches_per_epoch": per_epoch, "epochs_run": g["epochs"], "kept_epoch": g["best_epoch"],
                      "steps_to_kept_state": (g["best_epoch"] + 1) * per_epoch, "steps_run": g["epochs"] * per_epoch,
                      "largest_fall": -change.min(), "largest_rise": change.max()})
        steps[-1]["step_limit"] = lr * steps[-1]["steps_to_kept_state"]
        by_fold.append(pd.DataFrame({"fold": g["fold"], "pool": np.repeat(pools, len(prots)),
                                     "antibody": prots * len(pools), "start_background": fold_start.ravel(),
                                     "learned_background": bg.ravel(), "change": change.ravel()}))
    learned = np.exp(np.mean(logs, axis=0))
    if model.fixed_bg:
        start = learned
    steps, by_fold = pd.DataFrame(steps), pd.concat(by_fold, ignore_index=True)

    def table(cells, values):
        """Per pool and antibody over the floor cells among cells: count, median raw count, mean of values."""
        n, medc, mean = (np.full((len(pools), len(prots)), np.nan) for _ in range(3))
        for k in range(len(pools)):
            for j in range(len(prots)):
                m = cells & floor[:, j] & (pi == k)
                n[k, j], medc[k, j], mean[k, j] = m.sum(), np.median(A[m, j]), values[m, j].mean()
        return n, medc, mean

    def per_pair(values, stat):
        """stat of values over the held out floor cells, per pool and antibody."""
        return np.array([[stat(values[held & floor[:, j] & (pi == k), j]) for j in range(len(prots))]
                         for k in range(len(pools))])

    n_all, med_all, data = table(np.ones(len(names), dtype=bool), y)
    data_held = table(held, y_model)[2]
    model_mean = table(held, expected)[2]
    bg_held, x_median, x_mean = per_pair(bg_cell, np.mean), per_pair(x_cell, np.median), per_pair(x_cell, np.mean)
    part_mean = per_pair(part_cell, np.mean)                            # x_mean itself without the per sample term
    donor = a.obs["donor"].astype(str).to_numpy()                       # the x check's rule, shared with inner_checks.py
    xu_median = I.x_check(xu_cell[held], floor[held], pool[held], donor[held], pools, prots).median_x_over_unit.to_numpy()
    xu_median = xu_median.reshape(len(pools), len(prots))
    dev_data, dev_held, dev_model = deviation(data), deviation(data_held), deviation(model_mean)
    ratio = model_mean / data_held
    rho = spearmanr(dev_held.ravel(), dev_model.ravel()).statistic
    j44 = prots.index("CD44")
    keep = np.arange(len(prots)) != j44
    rho_no44 = spearmanr(dev_held[:, keep].ravel(), dev_model[:, keep].ravel()).statistic
    within = np.mean(np.abs(np.log2(ratio)) < np.log2(1.5))
    fold_range = np.exp2(dev_data.max(0) - dev_data.min(0))
    pool_med = np.exp2(np.median(dev_data, axis=1))
    ell_med = [np.median(ell[pool == k]) for k in pools]
    share = []
    for j in range(len(prots)):
        d = pd.DataFrame({"pool": pool, "sample": sample, "v": y[:, j]})[floor[:, j]]
        g = d.groupby(["pool", "sample"]).v
        v = g.apply(lambda s: np.log2(np.sort(s.to_numpy())[: max(1, int(len(s) * 0.95))].mean()))[g.size() >= 50]
        by_pool = v.groupby(level=0).mean()
        around = v - by_pool.reindex(v.index.get_level_values(0)).to_numpy()
        share.append(by_pool.var() / (by_pool.var() + around.var()))
    share = np.array(share)

    t = pd.DataFrame({"pool": np.repeat(pools, len(prots)), "antibody": prots * len(pools),
                      "floor_types": ["; ".join(floor_types[p]) for p in prots] * len(pools),
                      "cells": n_all.ravel().astype(int), "median_count": med_all.ravel(),
                      "mean_count_per_depth": data.ravel(), "deviation_log2": dev_data.ravel(),
                      "start_background": start.ravel(), "learned_background": learned.ravel(),
                      "held_out_mean_count_per_depth": data_held.ravel(),
                      "model_expected_per_depth": model_mean.ravel(), "model_over_data": ratio.ravel(),
                      "held_out_deviation_log2": dev_held.ravel(), "model_deviation_log2": dev_model.ravel(),
                      "held_out_background": bg_held.ravel(), "held_out_x_median": x_median.ravel(),
                      "held_out_x_mean": x_mean.ravel(), "held_out_x_over_unit_median": xu_median.ravel(),
                      "pool_depth_median": np.repeat(ell_med, len(prots)),
                      "sample_share_between_pools": np.tile(share, len(pools))})
    t.to_csv(os.path.join(out, "pool_background.csv"), index=False)
    steps.to_csv(os.path.join(out, "steps_by_fold.csv"), index=False)
    dec = decoder_start(a, prots, pools, pi, ell0, bg0, args.work, args.scheme, cvae.load(models[0])[1])
    dec.to_csv(os.path.join(out, "decoder_start.csv"), index=False)
    cov = []
    for (k, c), d in pd.DataFrame({"pool": pool[held], "cell_type": ct[held]}).groupby(["pool", "cell_type"]):
        r = held.nonzero()[0][d.index.to_numpy()]
        cov.append(pd.DataFrame({"pool": k, "cell_type": c, "antibody": prots, "cells": len(r),
                                 "coverage90": in90[r].mean(0), "pit_under_005": (pit[r] < 0.05).mean(0),
                                 "pit_over_095": (pit[r] > 0.95).mean(0)}))
    cov = pd.concat(cov, ignore_index=True)
    cov.to_csv(os.path.join(out, "coverage_by_pool.csv"), index=False)
    by_fold.to_csv(os.path.join(out, "background_by_fold.csv"), index=False)
    print(f"floor cells: the types with median CLR 0 for each antibody; held out cells with a prediction: {held.sum()}")
    print(f"highest over lowest pool, mean count per unit depth: median {np.median(fold_range):.2f}x "
          f"(range {fold_range.min():.2f}x to {fold_range.max():.2f}x); each pool's median over antibodies: "
          + ", ".join(f"{k} {v:.2f}x" for k, v in zip(pools, pool_med)))
    print("depth factor, median by pool: " + ", ".join(f"{k} {v:.2f}" for k, v in zip(pools, ell_med)))
    print(f"share of the variance between samples that lies between pools: median {np.median(share):.2f} over "
          f"antibodies (IQR {np.quantile(share, 0.25):.2f} to {np.quantile(share, 0.75):.2f})")
    print(f"{len(models)} folds of {args.run}, held out donors: model over data within 1.5x in {within:.1%} of the "
          f"{ratio.size} (pool, antibody) pairs, median ratio {np.median(ratio):.2f}; pool deviations, model against "
          f"data: Spearman {rho:.3f} ({rho_no44:.3f} without CD44)")
    print("CD44, model over data by pool: " + ", ".join(f"{k} {v:.1f}x" for k, v in zip(pools, ratio[:, j44]))
          + "; starting background: " + ", ".join(f"{k} {v:.0f}" for k, v in zip(pools, start[:, j44])))
    weighted = lambda d: pd.Series({"coverage90": np.average(d.coverage90, weights=d.cells),
                                    "pit_under_005": np.average(d.pit_under_005, weights=d.cells)})
    c44 = cov[cov.antibody == "CD44"]
    bad = np.array(pools)[ratio[:, j44] > 3]
    if len(bad):
        c44 = c44.assign(bad=c44.pool.isin(bad)).groupby(["cell_type", "bad"])[["coverage90", "pit_under_005",
                                                                                 "cells"]].apply(weighted)
        parts = [f"{c} {c44.loc[(c, True)].coverage90:.2f} ({c44.loc[(c, True)].pit_under_005:.2f}) against "
                 f"{c44.loc[(c, False)].coverage90:.2f}" for c in sorted(set(ct))]
        print("CD44 in the held out donors, pools where the model expects over 3x the data against the others: "
              "coverage (PIT under 0.05) " + "; ".join(parts))
    else:
        c44 = c44.groupby("cell_type")[["coverage90", "pit_under_005", "cells"]].apply(weighted)
        print("CD44 in the held out donors, no pool over 3x the data; coverage (PIT under 0.05) by type: "
              + "; ".join(f"{c} {r.coverage90:.2f} ({r.pit_under_005:.2f})" for c, r in c44.iterrows()))
    per = dec.groupby("protein", sort=False)
    above = (per.x_median.min().reindex(prots).to_numpy() > data.max(0)).sum()
    print(f"untrained decoder ({dec.seed.nunique()} seeds, 2,048 fold 0 training cells x 8 prior draws): x / c_i "
          f"per protein medians {per.x_over_unit_median.min().min():.2f} to {per.x_over_unit_median.max().max():.2f} "
          f"(median {dec.x_over_unit_median.median():.2f}), 5th to 95th percentiles {dec.x_over_unit_q05.min():.2f} to "
          f"{dec.x_over_unit_q95.max():.2f}, all values {dec.x_over_unit_min.min():.2f} to "
          f"{dec.x_over_unit_max.max():.2f}; the start's median x is above every pool's floor mean for {above} of "
          f"{len(prots)} proteins")
    # the x check, recorded on 2026-10-22 before the rerun: per pool and antibody, the median over the held out
    # floor cells of x / c_i (each cell's fold's c_i) is at most 5%, in at least 90% of the pairs
    ok = xu_median <= I.X_LIMIT
    worst = pd.Series(np.median(xu_median, 0), index=prots).sort_values(ascending=False).head(5)
    rb = x_median / bg_held
    print(f"x check: in held out floor cells, x's median over c_i at most 5% in {ok.mean():.1%} of the {ok.size} "
          f"(pool, antibody) pairs (pass: at least 90%); over pairs, median {np.median(xu_median):.1%}, 90th "
          f"percentile {np.quantile(xu_median, 0.9):.1%}; with fold 0's c_i for every fold "
          f"{np.mean(x_median / units[0][None, :] <= 0.05):.1%}; highest antibodies (median over pools): "
          + ", ".join(f"{k} {v:.0%}" for k, v in worst.items())
          + f". Described, not a rule: x's median at most 10% of the background in {np.mean(rb <= 0.1):.1%} of pairs, "
          f"median ratio {np.median(rb):.2f}")
    zero = start <= 1e-3                                       # the model clamps starts to at least 1e-3
    low = learned < 0.1 * data
    print(f"(pool, antibody) pairs that started at or below 1e-3: {int(zero.sum())} ("
          + ", ".join(sorted({prots[j] for _, j in zip(*np.nonzero(zero))})) + f"); learned under a tenth of the "
          f"data's: {int(low.sum())}, {int((low & zero).sum())} of them near zero starts, the rest from higher starts: "
          + ", ".join(f"{prots[j]} pool {pools[k]} ({start[k, j]:.1f} to {learned[k, j]:.1f}, data {data[k, j]:.1f}, "
                      f"median count {med_all[k, j]:.0f})" for k, j in zip(*np.nonzero(low & ~zero))))
    far = start > 3 * data
    for r in ([] if model.fixed_bg else steps.itertuples()):        # a fixed background does not move
        f = by_fold[by_fold.fold == r.fold].change.to_numpy().reshape(len(pools), len(prots))
        fell = (f"starts over 3x the data ({int(far.sum())}) fell {-f[far].max():.1f} to {-f[far].min():.1f}; "
                if far.any() else "no start over 3x the data; ")
        print(f"fold {r.fold}: {r.steps_to_kept_state} steps to the kept epoch {r.kept_epoch} ({r.batches_per_epoch} "
              f"per epoch), so a background moves at most {r.step_limit:.1f}; {fell}largest fall anywhere "
              f"{r.largest_fall:.1f}")
    rest = ~zero
    if zero.any():
        print(f"near zero starts: model over data {ratio[zero].min():.2f} to {ratio[zero].max():.2f}; learned background "
              f"{learned[zero].min():.3f} to {learned[zero].max():.2f}; in the held out floor cells the protein "
              f"value's median is {np.median(x_median[zero] / data_held[zero]):.2f} of the floor mean (median over "
              f"pairs; {x_median[zero].min():.2f} to {x_median[zero].max():.2f} per unit depth, against floor means "
              f"{data_held[zero].min():.2f} to {data_held[zero].max():.2f}) and carries "
              f"{np.median(part_mean[zero] / model_mean[zero]):.0%} of the expected value; in the other pairs "
              f"{np.median(x_median[rest] / data_held[rest]):.2f} and {np.median(part_mean[rest] / model_mean[rest]):.0%}")
    print(f"all pairs: in the held out floor cells the protein value's median is "
          f"{np.median(x_median / data_held):.2f} of the floor mean (median over pairs) and carries "
          f"{np.median(part_mean / model_mean):.0%} of the expected value")

    # the figure
    fig = plt.figure(figsize=(15.5, 11), facecolor="white")
    top, bottom = 0.785, 0.055
    gs_a = fig.add_gridspec(2, 2, left=0.045, right=0.475, top=top, bottom=bottom, wspace=0.28, hspace=0.36)
    gs_b = fig.add_gridspec(1, 1, left=0.565, right=0.705, top=top - 0.018, bottom=bottom)
    gs_cd = fig.add_gridspec(2, 1, left=0.775, right=0.985, top=top, bottom=bottom, hspace=0.66)
    label = dict(fontsize=7.5, color=INK2, zorder=6, path_effects=[patheffects.withStroke(linewidth=2.5,
                                                                                          foreground="white")])
    fig.text(0.012, 0.98, "Why the model needs each cell's sequencing pool", fontsize=15, fontweight="bold",
             color=INK, va="top")
    fig.text(0.012, 0.952, "Antibody counts include background: free antibody counted whether or not the cell has "
             "the protein. It differs between sequencing pools, so the model learns one background per pool and\n"
             "antibody, and expects each count to be depth × (pool background + the cell's protein value).",
             fontsize=10, color=INK2, va="top", linespacing=1.4)

    ticks = np.array([0, 1, 3, 10, 30, 100])
    for i, p in enumerate(EXAMPLES):
        ax = fig.add_subplot(gs_a[i // 2, i % 2])
        j = prots.index(p)
        vals = [np.log1p(A[floor[:, j] & (pool == k), j]) for k in pools]
        ax.boxplot(vals, widths=0.55, showfliers=False, patch_artist=True, whis=(10, 90),
                   boxprops=dict(facecolor="#d7e6f8", edgecolor=BLUE, lw=1.2), medianprops=dict(color=BLUE, lw=2),
                   whiskerprops=dict(color=BLUE, lw=1), capprops=dict(color=BLUE, lw=1))
        top = np.expm1(max(np.quantile(v, 0.9) for v in vals))
        tk = ticks[: np.searchsorted(ticks, top) + 1]
        ax.set_xticks(range(1, len(pools) + 1), pools)
        ax.set_yticks(np.log1p(tk), [str(v) for v in tk])
        ax.set_ylim(0, np.log1p(tk[-1]) * 1.04)
        ax.set_xlabel("sequencing pool", fontsize=8.5, color=INK2)
        if i % 2 == 0:
            ax.set_ylabel("antibody count", fontsize=8.5, color=INK2)
        axes_style(ax)
        ax.set_title(f"{p} in {where(floor_types[p], sorted(set(ct)))}", fontsize=9.5, color=INK, loc="left", pad=7)
    heading(fig, fig.axes[0].get_position().x0 - 0.03, "A", "Cells that lack the protein still give counts",
            "Raw counts in the cell types where most cells sit at AMP's\nCLR floor for the antibody (median CLR 0). "
            f"Depth is alike\nacross pools (median {min(ell_med):.2f} to {max(ell_med):.2f}), so the pools differ in "
            "background.\nBoxes: middle half; line: median; whiskers: 10th to 90th percentile")

    ax = fig.add_subplot(gs_b[0, 0])
    order = np.argsort(-(dev_data.max(0) - dev_data.min(0)))
    cmap = LinearSegmentedColormap.from_list("div", [BLUE, MID, RED])
    lim = 1.5
    im = ax.imshow(dev_data[:, order].T, aspect="auto", cmap=cmap, norm=TwoSlopeNorm(0, -lim, lim))
    ax.set_xticks(range(len(pools)), pools)
    ax.set_yticks(range(len(prots)), [prots[i] for i in order], fontsize=7)
    ax.tick_params(colors=INK2, length=0, labelsize=8)
    ax.set_xticks(np.arange(-0.5, len(pools)), minor=True)
    ax.set_yticks(np.arange(-0.5, len(prots)), minor=True)
    ax.grid(which="minor", color="white", lw=1.2)
    ax.tick_params(which="minor", length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xlabel("sequencing pool", fontsize=8.5, color=INK2)
    cb = fig.colorbar(im, ax=ax, orientation="horizontal", fraction=0.025, pad=0.045, ticks=[-1, 0, 1])
    cb.ax.set_xticklabels(["½×", "1×", "2×"], fontsize=8, color=INK2)
    cb.ax.tick_params(length=0)
    cb.outline.set_visible(False)
    cb.set_label("against the antibody's average over pools", fontsize=8, color=INK2)
    heading(fig, ax.get_position().x0 - 0.05, "B", "It differs between pools",
            f"Mean count per unit depth in the same kind\nof cells, all {len(prots)} antibodies, most variable "
            f"first.\nThe highest pool is {np.median(fold_range):.1f}× the lowest (median\nover antibodies); "
            f"pool {pools[int(np.argmax(pool_med))]} runs {pool_med.max():.1f}× the average.\nSamples in a pool "
            f"also differ; pools explain\n{np.median(share):.0%} of the variance between samples (median)")

    # C: pool differences, model against data; D: the level itself
    ax = fig.add_subplot(gs_cd[0, 0])
    lo = min(dev_held.min(), dev_model.min()) - 0.3
    hi = max(dev_held.max(), dev_model.max()) + 0.3
    ax.plot([lo, hi], [lo, hi], color=MUTED, lw=1, ls=(0, (3, 2)), zorder=1)
    ax.axhline(0, color=GRID, lw=1, zorder=0)
    ax.axvline(0, color=GRID, lw=1, zorder=0)
    ax.scatter(dev_held[:, keep].ravel(), dev_model[:, keep].ravel(), s=20, c=BLUE, alpha=0.75, edgecolors="white",
               linewidths=0.7, zorder=3)
    ax.scatter(dev_held[:, j44], dev_model[:, j44], s=30, c=ORANGE, edgecolors="white", linewidths=0.8, zorder=4)
    for members in clusters(dev_held[:, j44], dev_model[:, j44], 0.35):
        k = max(members, key=lambda m: dev_held[m, j44])
        ax.annotate(", ".join(sorted((pools[m] for m in members), key=int)),
                    (dev_held[k, j44], dev_model[members, j44].mean()), xytext=(6, -3), textcoords="offset points",
                    **label)
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_aspect("equal", adjustable="box", anchor="NW")
    tk = [v for v in [-3, -2, -1, 0, 1, 2] if lo <= v <= hi]
    lab = {-3: "⅛×", -2: "¼×", -1: "½×", 0: "1×", 1: "2×", 2: "4×"}
    ax.set_xticks(tk, [lab[v] for v in tk])
    ax.set_yticks(tk, [lab[v] for v in tk])
    ax.set_xlabel("in the data", fontsize=8.5, color=INK2)
    ax.set_ylabel("expected by the model", fontsize=8.5, color=INK2)
    axes_style(ax, grid=None)
    ax.text(0.97, 0.03, f"Spearman {rho:.2f}\n{rho_no44:.2f} without CD44", transform=ax.transAxes, fontsize=8.5,
            color=INK2, ha="right", va="bottom", linespacing=1.4)
    ax.text(hi - 0.15, hi - 0.45, "same", fontsize=8, color=MUTED, ha="right", rotation=45)
    heading(fig, ax.get_position().x0 - 0.035, "C", "The model follows it",
            "In held out donors, each pool against the antibody's\naverage, as in B. The model's value: its pool "
            "background\nplus the protein value it reads from RNA, for the same\ncells "
            f"({args.run.replace('cvae_', '')}, {len(models)} folds). Orange: CD44, by pool")

    ax = fig.add_subplot(gs_cd[1, 0])
    lx, ly = np.log10(data_held), np.log10(model_mean)
    lo, hi = min(lx.min(), ly.min()) - 0.15, max(lx.max(), ly.max()) + 0.15
    b = np.log10(1.5)
    ax.fill_between([lo, hi], [lo - b, hi - b], [lo + b, hi + b], color=MID, lw=0, zorder=0)
    ax.plot([lo, hi], [lo, hi], color=MUTED, lw=1, ls=(0, (3, 2)), zorder=1)
    ax.scatter(lx[:, keep].ravel(), ly[:, keep].ravel(), s=20, c=BLUE, alpha=0.75, edgecolors="white",
               linewidths=0.7, zorder=3)
    ax.scatter(lx[:, j44], ly[:, j44], s=30, c=ORANGE, edgecolors="white", linewidths=0.8, zorder=4)
    for members in clusters(lx[:, j44], ly[:, j44], 0.2):
        k = max(members, key=lambda m: lx[m, j44])
        ax.annotate(", ".join(sorted((pools[m] for m in members), key=int)), (lx[k, j44], ly[members, j44].mean()),
                    xytext=(6, -3), textcoords="offset points", **label)
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_aspect("equal", adjustable="box", anchor="NW")
    tk = [v for v in [0.3, 1, 3, 10, 30, 100, 300] if lo <= np.log10(v) <= hi]
    ax.set_xticks(np.log10(tk), [f"{v:g}" for v in tk])
    ax.set_yticks(np.log10(tk), [f"{v:g}" for v in tk])
    ax.set_xlabel("in the data", fontsize=8.5, color=INK2)
    ax.set_ylabel("expected by the model", fontsize=8.5, color=INK2)
    axes_style(ax, grid=None)
    ax.text(0.97, 0.03, f"within 1.5× (band): {within:.0%}", transform=ax.transAxes, fontsize=8.5, color=INK2,
            ha="right", va="bottom")
    up = ratio[:, j44] > 3
    ups = sorted((pools[m] for m in np.flatnonzero(up)), key=int)
    names = "" if not ups else ups[0] if len(ups) == 1 else ", ".join(ups[:-1]) + f" and {ups[-1]}"
    cd44 = (f"{ratio[up, j44].min():.0f} to {ratio[up, j44].max():.0f}× the data in pool{'s' if len(ups) > 1 else ''} "
            f"{names}: it started too\nhigh there, and training could not move it far enough" if up.any() else
            f"{ratio[:, j44].min():.2f} to {ratio[:, j44].max():.2f}× the data across the pools")
    heading(fig, ax.get_position().x0 - 0.035, "D", "Mostly at the right level",
            f"Mean count per unit depth itself, same cells and model;\neach dot one antibody in one pool "
            f"({ratio.size}). Orange: CD44,\n{cd44}", y=ax.get_position().y1 + 0.107)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(out, f"fig_pool_background.{ext}"), dpi=170 if ext == "png" else None,
                    facecolor="white")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
