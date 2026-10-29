"""Mac debugging, not reported: how far the inner validation donors' importance weighted log likelihood of a
trained train_cvae.py run moves with its random draws alone.

    python phase1/iw_draws.py --work work/phase1 --run cvae_fixbg_d24_w256

Training scores every epoch on one set of draws kept for the whole run (cvae.fit: a generator seeded with
seed + 1, drawn after the prior and ELBO draws, scored in chunks of 2,048 cells), and phase1/inner_checks.py
on its own (cvae.predict: a generator seeded with seed + 7, drawn batch by batch, 1,024 cells each). Per fold,
from the fold's model.pt, this recomputes the estimate on both, beside Alpine's values (history.csv at the
epoch in gap.json; results/phase1_cvae/inner_<run>/inner_summary.json when the inner checks have run), and
on --fresh fresh sets of draws (generators seeded 100, 101, ...), with the cells that move most between the
training and inner check draws. Then the 5 fold mean on each set. The helper's draws are the proposals, as
many per cell as the run's --n-iw. Nothing is written: every reported number comes from Alpine, and this
only explains differences between Alpine's estimates.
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
from synatlas import cvae, io  # noqa: E402
from synatlas.splits import inner_masks  # noqa: E402
import train_cvae as T  # noqa: E402

FRESH_SEED = 100


def training_draws(seed, n, d, s_stop, n_iw):
    """cvae.fit's importance weighted draws for n inner validation cells: after the prior's and the ELBO's."""
    import torch
    gen = torch.Generator().manual_seed(seed + 1)
    torch.randn((s_stop, n, d), generator=gen)
    torch.randn((n, d), generator=gen)
    return torch.randn((n_iw, n, d), generator=gen)


def inner_check_draws(seed, n, d, n_iw, batch=1024):
    """cvae.predict's importance weighted draws for n cells, drawn batch by batch from their own generator."""
    import torch
    gen = torch.Generator().manual_seed(seed + 7)
    return torch.cat([torch.randn((n_iw, min(batch, n - s), d), generator=gen) for s in range(0, n, batch)], 1)


def iw_cells(model, data, rows, eps, chunk):
    """Per cell importance weighted log likelihood of rows on the helper draws eps (K x cells x d)."""
    import torch
    out = []
    with torch.no_grad():
        for s in range(0, len(rows), chunk):
            u, a, ell, pool = data.get(rows[s:s + chunk])
            no_prior = torch.zeros((1, len(u), model.d), device=u.device)     # the prior draw estimate is not used
            r = model.evaluate(u, a, ell, pool, no_prior, None, eps_iw=eps[:, s:s + chunk].to(u.device))
            out.append(r["iw_ll"].cpu().numpy())
    return np.concatenate(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", required=True)
    ap.add_argument("--scheme", default="donor_k5")
    ap.add_argument("--run", required=True, help="a finished train_cvae.py run (work/<scheme>_<run>/)")
    ap.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--fresh", type=int, default=8, help="fresh sets of draws")
    ap.add_argument("--top", type=int, default=10, help="cells listed for moving most between the two runs' draws")
    ap.add_argument("--device", default="cpu", help="cpu or mps (Mac runs are for debugging)")
    args = ap.parse_args()
    import torch
    torch.set_float32_matmul_precision("high")
    dev = T.pick_device(args.device)
    run_dir = os.path.join(args.work, f"{args.scheme}_{args.run}")
    _, ck0 = cvae.load(os.path.join(run_dir, f"fold{args.folds[0]}", "model.pt"))
    split = ck0["args"].get("inner_split") or ""
    if split and not os.path.exists(split):
        split = io.in_work(os.path.basename(split), args.work)
    fixed = bool(ck0["config"].get("fixed_bg"))       # a fixed background run has each fold's own depth factors
    a, proteins, genes, inner, ell, _, pools, pool = T.load_inputs(args.work, args.scheme, split, args.folds[0],
                                                                    "fixed" if fixed else "learned")
    data = cvae.Data(a.X.tocsr().astype(np.float32), a.obsm["protein_counts"][proteins].to_numpy(dtype=np.float32),
                     ell, pool, dev, on_device=False)
    inner_file = os.path.join(os.path.dirname(HERE), "results", "phase1_cvae", f"inner_{args.run}", "inner_summary.json")
    alpine_inner = ({f["fold"]: f["iw_ll"] for f in json.load(open(inner_file))["per_fold"]}
                    if os.path.exists(inner_file) else {})
    names = ["training", "inner checks"] + [f"fresh {s}" for s in range(FRESH_SEED, FRESH_SEED + args.fresh)]
    means = {name: [] for name in names}

    for k in args.folds:
        t0 = time.time()
        model, ck = cvae.load(os.path.join(run_dir, f"fold{k}", "model.pt"))
        model = model.to(dev).eval()
        seed, s_stop, n_iw = (int(ck["args"].get(x, v)) for x, v in (("seed", 0), ("s_stop", 32), ("n_iw", 32)))
        if fixed:
            data.ell = T.fold_depth(args.work, args.scheme, k, a.obs_names.astype(str), split).astype(np.float32)
        va = np.flatnonzero(inner_masks(a.obs["sample"], inner, k)[1])
        n, d = len(va), model.d
        cells = {"training": iw_cells(model, data, va, training_draws(seed, n, d, s_stop, n_iw), 2048),
                 "inner checks": iw_cells(model, data, va, inner_check_draws(seed, n, d, n_iw), 1024)}
        for s in range(FRESH_SEED, FRESH_SEED + args.fresh):
            eps = torch.randn((n_iw, n, d), generator=torch.Generator().manual_seed(s))
            cells[f"fresh {s}"] = iw_cells(model, data, va, eps, 2048)
        for name in names:
            means[name].append(float(cells[name].mean()))
        g = json.load(open(os.path.join(run_dir, f"fold{k}", "gap.json")))
        h = pd.read_csv(os.path.join(run_dir, f"fold{k}", "history.csv"))
        trained = float(h.loc[h.epoch == g["best_epoch"], "val_iw_ll"].iloc[0])
        fresh = np.array([means[name][-1] for name in names[2:]])
        sd = np.vstack([cells[name] for name in names]).std(0, ddof=1)
        diff = cells["inner checks"] - cells["training"]
        top = np.argsort(-np.abs(diff))[:args.top]
        print(f"fold {k}: {n:,} inner validation cells, d {d}, {n_iw} draws per cell, {time.time() - t0:.0f} s")
        print(f"  training draws:     {cells['training'].mean():.6f} (Alpine, history.csv at epoch {g['best_epoch']}: "
              f"{trained:.6f})")
        print(f"  inner check draws:  {cells['inner checks'].mean():.6f} (Alpine, inner_summary.json: "
              + (f"{alpine_inner[k]:.6f})" if k in alpine_inner else "not run)"))
        if len(fresh):
            print(f"  {len(fresh)} fresh sets: {fresh.min():.6f} to {fresh.max():.6f} (SD {fresh.std(ddof=1):.4f})")
        print(f"  per cell SD over the {len(names)} sets: median {np.median(sd):.3f}, 99th percentile "
              f"{np.quantile(sd, 0.99):.3f}, largest {sd.max():.1f}")
        print(f"  inner check minus training draws: {diff.mean():.6f}, of which the {args.top} cells that move most "
              f"give {diff[top].sum() / n:.6f} (their moves {', '.join(f'{x:.1f}' for x in diff[top])})")

    m = {name: float(np.mean(v)) for name, v in means.items()}
    fresh = np.array([m[name] for name in names[2:]])
    print(f"5 fold means ({len(args.folds)} folds): training draws {m['training']:.6f}, inner check draws "
          f"{m['inner checks']:.6f}")
    if len(fresh):
        print(f"  fresh sets: {', '.join(f'{x:.6f}' for x in fresh)}")
        print(f"  range {fresh.min():.6f} to {fresh.max():.6f}; training draws below "
              f"{int((fresh > m['training']).sum())} of {len(fresh)}, inner check draws below "
              f"{int((fresh > m['inner checks']).sum())} of {len(fresh)}")


if __name__ == "__main__":
    main()
