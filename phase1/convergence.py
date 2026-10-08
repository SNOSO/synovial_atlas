"""Phase 1 convergence check: did training stop because it converged or because it hit
the epoch cap?

    python phase1/convergence.py --work work/ --scheme donor_k5 [--run e300]

Reads work/<scheme>[_<run>]/fold*/history.csv (written by train_fold.py) and writes to
results/phase1_convergence[_<run>]/ (or --out):
    convergence.csv        per fold and phase (reference, query): epochs run, final
                           validation ELBO, and how much it was still falling at the end
    fig_convergence.png    validation (solid) and training (dashed) ELBO per fold

A curve counts as still falling when the last 10% of epochs improved the validation
ELBO by more than --tol (default 1%) of the total improvement since epoch 1. This is
light enough to run on a login node: it only reads small CSVs.
"""
import argparse
import glob
import os
import re

import numpy as np
import pandas as pd

INK2, GRID = "#52514e", "#e4e3df"
FOLD_COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#4a3aa7"]


def load_history(path):
    h = pd.read_csv(path, index_col=[0, 1])
    h.index.names = ["phase", "epoch"]
    return h


def tail_drop(v, tail_frac=0.1):
    """Improvement over the last tail_frac of epochs as a share of the total improvement."""
    v = np.asarray(v, dtype=float)
    v = v[np.isfinite(v)]
    if len(v) < 5:
        return np.nan, np.nan
    k = max(2, int(round(len(v) * tail_frac)))
    total = v[0] - v[-1]
    late = v[-k] - v[-1]
    return late, (late / total if total > 0 else np.nan)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True)
    ap.add_argument("--scheme", default="donor_k5")
    ap.add_argument("--run", default="", help="run name suffix used with train_fold.py --run-name")
    ap.add_argument("--tol", type=float, default=0.01)
    ap.add_argument("--out")
    args = ap.parse_args()
    run_dir = os.path.join(args.work, args.scheme + (f"_{args.run}" if args.run else ""))
    files = sorted(glob.glob(os.path.join(run_dir, "fold*", "history.csv")),
                   key=lambda f: int(re.search(r"fold(\d+)", f).group(1)))
    if not files:
        raise SystemExit(f"no history.csv under {run_dir}")
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    out = args.out or os.path.join(repo, "results", "phase1_convergence" + (f"_{args.run}" if args.run else ""))
    os.makedirs(out, exist_ok=True)

    rows, curves = [], {}
    for f in files:
        fold = int(re.search(r"fold(\d+)", f).group(1))
        h = load_history(f)
        for phase in ["reference", "query"]:
            if phase not in h.index.get_level_values(0):
                continue
            p = h.loc[phase]
            val = p["elbo_validation"].dropna() if "elbo_validation" in p else pd.Series(dtype=float)
            trn = p["elbo_train"].dropna() if "elbo_train" in p else pd.Series(dtype=float)
            curves[(fold, phase)] = (val, trn)
            late, share = tail_drop(val.to_numpy())
            best = int(val.idxmin()) if len(val) else -1
            rows.append(dict(fold=fold, phase=phase, epochs=len(trn), final_val_elbo=val.iloc[-1] if len(val) else np.nan,
                             best_epoch=best, last10pct_drop=late, last10pct_share_of_total=share,
                             still_falling=bool(share > args.tol) if np.isfinite(share) else None))
    t = pd.DataFrame(rows)
    t.to_csv(os.path.join(out, "convergence.csv"), index=False)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, phase in zip(axes, ["reference", "query"]):
        for (fold, ph), (val, trn) in curves.items():
            if ph != phase:
                continue
            c = FOLD_COLORS[fold % len(FOLD_COLORS)]
            ax.plot(val.index, val.values, color=c, lw=2, label=f"fold {fold}")
            ax.plot(trn.index, trn.values, color=c, lw=1, ls="--")
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.grid(color=GRID, lw=0.6)
        ax.tick_params(colors=INK2, labelsize=8)
        ax.set_xlabel("Epoch")
        ax.set_ylabel("ELBO (lower is better)")
        ax.set_title(f"{'Reference training' if phase == 'reference' else 'Query mapping'}: "
                     "validation solid, training dashed", loc="left", fontsize=10)
        ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig_convergence.png"), dpi=160)

    print(t.to_string(index=False))
    falling = t[t.still_falling == True]  # noqa: E712
    print(f"\n{len(falling)} of {len(t)} curves still falling at the end (last 10% of epochs improved the "
          f"validation ELBO by more than {args.tol:.0%} of the total improvement).")
    print(f"wrote {out}/convergence.csv and fig_convergence.png")


if __name__ == "__main__":
    main()
