"""Mac debugging (2026-10-31), not a reported number: whether the pass line's coverage is attainable for a run's model as
fitted, on more draws of the model's own counts than the inner checks' one.

    python phase1/null_draws_check.py --work work/phase1 --run cvae_fixbg_combc_d24_w256_own0.1 --draws 10 --out <folder>

For each fold, the inner validation donors are predicted as phase1/inner_checks.py predicts them (the run's seed, its
prior draws, gamma draws, counts and PIT tie breaks), and the model's own counts (cvae.simulate: one prior draw per
cell and, with the per sample term, one log gamma per sample) are drawn --draws times, on seeds the run's plus 31 plus
1000 j: draw 0 replays the inner checks' own null on this machine, and draws 1 on are new; each is scored against the
same predictive counts (cvae.predict's pit_null). The scores are skipped (this script's loaded model takes a no op
evaluate; predict draws nothing for them, so its PITs are the inner checks'). Per set of PITs, over the expressed pairs
(cell type and protein, the inner checks' definition): how many fall below 85% inside 0.05 to 0.95 by randomized PIT,
and the lowest share inside. The measured side is read from the PITs stored in the run's inner_predictions.h5ad (the
inner checks' job), with this machine's replay of them beside it, and the replay of draw 0 is compared with the
stored null: pairs below 85%, lowest share and the largest difference in a pair's share (a GPU's arithmetic differs
from another's, so a replay is close, not exact). Writes <out>/null_draws.csv and <out>/null_pairs.csv (per expressed
pair and set, the share inside); nothing is written into the run's fold folders.
"""
import argparse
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


def inside_by_pair(pit, cell_type, prots):
    """Per cell type and protein, the share of randomized PITs inside 0.05 to 0.95."""
    ok = (pit >= I.LO) & (pit <= I.HI)
    return pd.DataFrame(ok, columns=prots).groupby(np.asarray(cell_type)).mean()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", required=True)
    ap.add_argument("--scheme", default="donor_k5")
    ap.add_argument("--run", required=True)
    ap.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--draws", type=int, default=10)
    ap.add_argument("--s-pred", type=int, default=100)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    import anndata as ad
    import torch
    torch.set_float32_matmul_precision("high")
    dev = T.pick_device(args.device)
    run_dir = os.path.join(args.work, f"{args.scheme}_{args.run}")
    os.makedirs(args.out, exist_ok=True)
    _, ck0 = cvae.load(os.path.join(run_dir, f"fold{args.folds[0]}", "model.pt"))
    split = ck0["args"].get("inner_split") or ""
    if split and not os.path.exists(split):
        split = io.in_work(os.path.basename(split), args.work)
    fixed = bool(ck0["config"].get("fixed_bg"))
    a, proteins, genes, inner, ell, _, pools, pool = T.load_inputs(args.work, args.scheme, split, args.folds[0],
                                                                    "fixed" if fixed else "learned")
    cell_type, sample = a.obs["cell_type"].astype(str).to_numpy(), a.obs["sample"].astype(str).to_numpy()
    data = cvae.Data(a.X.tocsr().astype(np.float32), a.obsm["protein_counts"][proteins].to_numpy(dtype=np.float32),
                     ell, pool, dev)
    clr = a.obsm["protein_clr"][proteins].to_numpy().astype(np.float32)
    T.log(f"{args.run}: folds {args.folds}, {args.draws} null draws, device {dev}; batches: {data.path()}")
    pits = {j: [] for j in range(args.draws)}
    measured, stored, stored_measured, truth, cts = [], [], [], [], []
    for k in args.folds:
        t0 = time.time()
        model, ck = cvae.load(os.path.join(run_dir, f"fold{k}", "model.pt"))
        model = model.to(dev)
        model.evaluate = lambda *a_, **k_: {}                     # the scores are not needed here
        seed = int(ck["args"].get("seed", 0))
        if fixed:
            data.ell = T.fold_depth(args.work, args.scheme, k, a.obs_names.astype(str), split).astype(np.float32)
        va = np.flatnonzero(inner_masks(a.obs["sample"], inner, k)[1])
        for j in range(args.draws):
            null, _ = cvae.simulate(model, data, va, sample[va], seed=seed + 31 + 1000 * j)
            p = cvae.predict(model, data, va, S=args.s_pred, seed=seed, n_iw=0, null=null)
            pits[j].append(np.asarray(p["pit_null"], dtype=np.float32))
            if j == 0:
                measured.append(np.asarray(p["pit"], dtype=np.float32))
        q = ad.read_h5ad(os.path.join(run_dir, f"fold{k}", "inner_predictions.h5ad"))
        assert (q.obs_names.astype(str) == a.obs_names[va].astype(str)).all(), f"fold {k}: other inner cells"
        stored.append(np.asarray(q.obsm["cvae_pit_null"], dtype=np.float32))
        stored_measured.append(np.asarray(q.obsm["cvae_pit"], dtype=np.float32))
        truth.append(clr[va]), cts.append(cell_type[va])
        T.log(f"fold {k}: {len(va):,} inner cells, {args.draws} null draws ({time.time() - t0:.0f}s)")
    ct = np.concatenate(cts)
    expr = I.expressed_in_type(np.concatenate(truth).astype(np.float64), ct, proteins)
    e = expr.stack()
    e = e[e].index                                               # the expressed (cell type, protein) pairs
    rows, pairs = [], {}
    sets = [("measured, stored (the inner checks' job)", np.concatenate(stored_measured)),
            ("measured, this machine's replay", np.concatenate(measured)),
            ("null draw 0, stored (the inner checks' job)", np.concatenate(stored)),
            ("null draw 0, this machine's replay", np.concatenate(pits[0]))]
    sets += [(f"null draw {j}, new", np.concatenate(pits[j])) for j in range(1, args.draws)]
    for name, pit in sets:
        s = inside_by_pair(pit.astype(np.float64), ct, proteins).stack().loc[e]
        rows.append({"pits": name, "expressed_pairs": len(s), "below_85_by_pit": int((s < 0.85).sum()),
                     "lowest_inside": float(s.min()), "lowest_pair": " ".join(s.idxmin()), "median_inside": float(s.median())})
        pairs[name] = s
    t = pd.DataFrame(rows)
    t.to_csv(os.path.join(args.out, "null_draws.csv"), index=False)
    pd.DataFrame(pairs).to_csv(os.path.join(args.out, "null_pairs.csv"))
    print(t.round(4).to_string(index=False))
    for what in ("measured", "null draw 0"):
        a_, b_ = pairs[f"{what}, stored (the inner checks' job)"], pairs[f"{what}, this machine's replay"]
        d = (b_ - a_).abs()
        print(f"{what}: this machine's replay against the stored PITs, largest difference in a pair's share inside "
              f"{d.max():.4f} ({' '.join(d.idxmax())}), median {d.median():.4f}")
    new = t[t.pits.str.endswith(", new")]
    if len(new):
        print(f"{len(new)} new null draws: expressed pairs below 85% by PIT {new.below_85_by_pit.min()} to "
              f"{new.below_85_by_pit.max()}, lowest share inside {new.lowest_inside.min():.3f} to {new.lowest_inside.max():.3f}; "
              f"measured (stored) {int(t.below_85_by_pit[0])}, lowest {t.lowest_inside[0]:.3f} ({t.lowest_pair[0]})")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
