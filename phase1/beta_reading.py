"""A combined term run's fitted depth exponents beta_i (train_cvae.py --sample-term) read against step 0's within donor
reliability of log l_c (phase1/depth_reliability.py), as the reading was recorded on 2026-10-30, before the retrain. Data
only: it reads the run's files and trains or predicts nothing.

    python phase1/beta_reading.py --work $WORK --run cvae_fixbg_comb_d24_w256_own0.1 \\
        --reliability results/phase1_cvae/depth_reliability

For protein i and each fold, the reliability is that of the cell types that express the protein (the run's inner checks'
flag, expressed_in_type in results/phase1_cvae/inner_<run>/calibration_inner.csv), weighted by their training cells:
reliability_by_type.csv's r_full_within_donors, and with the same weights its smallest and largest value over the splits,
which give the range over folds and splits. beta_i's range is over the five folds (each fold's ell_exponent.csv). If log
l_c were the true depth plus noise and the protein term followed true depth fully, the fit would put beta_i near that
reliability (the regression dilution), so beta_i's range against the reliability's reads as:
  - overlapping it: noise in l_c;
  - entirely below it: the protein term scaling less than fully with depth;
  - entirely above it, not entirely above 1: still noise in l_c, with part of it taken up by z (the helper sees a / l_c,
    which moves beta_i toward 1), or a depth factor more reliable for that protein than step 0's within donor figure;
  - entirely above 1: the protein term rising faster than depth, which noise alone does not produce.
The reading is approximate (main README, the combined term's readouts). Writes <out> (default
results/phase1_cvae/beta_<run>/): beta_reading.csv, per protein the expressing types, each fold's beta_i and
reliability, both ranges and the reading, and prints how many proteins read each way.
"""
import argparse
import glob
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))

READINGS = ("noise in l_c (overlaps the reliability)", "scales less than fully with depth (below)",
            "noise partly in z, or a more reliable depth (above, up to 1)", "rises faster than depth (above 1)")


def protein_reliability(rel, expressed, prots):
    """Per fold and protein, the within donor reliability of the cell types that express it, weighted by their training
    cells, with the same weights on its smallest and largest value over the splits. rel: reliability_by_type.csv's rows;
    expressed: cell types by proteins (bool)."""
    rows = []
    for k, r in rel.groupby("fold"):
        r = r.set_index("cell_type")
        for p in prots:
            types = [t for t in expressed.index if bool(expressed.loc[t, p]) and t in r.index]
            w = r.loc[types, "training_cells"].to_numpy(dtype=np.float64)
            avg = lambda col: float(np.sum(w * r.loc[types, col].to_numpy(dtype=np.float64)) / w.sum()) if w.sum() > 0 else np.nan
            rows.append({"fold": int(k), "protein": p, "types": "; ".join(types), "reliability": avg("r_full_within_donors"),
                         "reliability_min": avg("r_full_within_donors_min_over_splits"),
                         "reliability_max": avg("r_full_within_donors_max_over_splits")})
    return pd.DataFrame(rows)


def reading(beta_lo, beta_hi, r_lo, r_hi):
    """The recorded reading of beta_i's range over folds against the reliability's range over folds and splits."""
    if not np.isfinite([beta_lo, beta_hi, r_lo, r_hi]).all():
        return "not read"
    if beta_hi < r_lo:
        return READINGS[1]
    if beta_lo > r_hi:
        return READINGS[3] if beta_lo > 1 else READINGS[2]
    return READINGS[0]


def beta_table(betas, rel_p):
    """Per protein: each fold's beta_i (betas: folds by proteins) and reliability (protein_reliability's table), the two
    ranges and the reading."""
    rows = []
    for p in betas.columns:
        r = rel_p[rel_p.protein == p].set_index("fold")
        b = betas[p]
        row = {"protein": p, "expressing_types": r["types"].iloc[0] if len(r) else ""}
        row.update({f"beta_fold{k}": float(v) for k, v in b.items()})
        row.update({f"reliability_fold{k}": float(r.loc[k, "reliability"]) if k in r.index else np.nan for k in b.index})
        row.update({"beta_min": float(b.min()), "beta_max": float(b.max()),
                    "reliability_lo": float(r.reliability_min.min()) if len(r) else np.nan,
                    "reliability_hi": float(r.reliability_max.max()) if len(r) else np.nan})
        row["reading"] = reading(row["beta_min"], row["beta_max"], row["reliability_lo"], row["reliability_hi"])
        rows.append(row)
    return pd.DataFrame(rows)


def load_reliability(folder, folds):
    """Step 0's reliability_by_type.csv: one file for all folds (the Alpine job), or one per fold<k>/ folder."""
    f = os.path.join(folder, "reliability_by_type.csv")
    if os.path.exists(f):
        rel = pd.read_csv(f)
    else:
        rel = pd.concat([pd.read_csv(os.path.join(folder, f"fold{k}", "reliability_by_type.csv")) for k in folds], ignore_index=True)
    return rel[rel.fold.isin(folds)]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", required=True)
    ap.add_argument("--scheme", default="donor_k5")
    ap.add_argument("--run", required=True, help="a combined term run (train_cvae.py --sample-term)")
    ap.add_argument("--reliability", required=True, help="phase1/depth_reliability.py's output folder")
    ap.add_argument("--expressed", default="", help="calibration_inner.csv (default: the run's inner checks')")
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    run_dir = os.path.join(args.work, f"{args.scheme}_{args.run}")
    files = sorted(glob.glob(os.path.join(run_dir, "fold*", "ell_exponent.csv")))
    if not files:
        raise SystemExit(f"no ell_exponent.csv under {run_dir}: not a combined term run")
    betas = pd.DataFrame({int(os.path.basename(os.path.dirname(f))[4:]): pd.read_csv(f).set_index("protein").ell_exponent
                          for f in files}).T.sort_index()
    calib = pd.read_csv(args.expressed or os.path.join(os.path.dirname(HERE), "results", "phase1_cvae", f"inner_{args.run}",
                                                       "calibration_inner.csv"))
    expressed = calib.pivot(index="cell_type", columns="protein", values="expressed_in_type").astype(bool)
    rel_p = protein_reliability(load_reliability(args.reliability, list(betas.index)), expressed, list(betas.columns))
    t = beta_table(betas, rel_p)
    out = args.out or os.path.join(os.path.dirname(HERE), "results", "phase1_cvae", f"beta_{args.run}")
    os.makedirs(out, exist_ok=True)
    t.to_csv(os.path.join(out, "beta_reading.csv"), index=False)
    print(f"{args.run}: beta_i over folds {list(betas.index)}, median {np.median(betas.to_numpy()):.3f} (range "
          f"{betas.to_numpy().min():.3f} to {betas.to_numpy().max():.3f}); reliability of the expressing types, median "
          f"{rel_p.reliability.median():.3f}")
    for r in list(READINGS) + ["not read"]:
        ps = t.protein[t.reading == r].tolist()
        if ps:
            print(f"  {r}: {len(ps)} ({', '.join(ps)})")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
