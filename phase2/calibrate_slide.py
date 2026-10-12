"""Phase 2, step 3: calibrate one slide's imputed protein to the COMET scale.

    python phase2/calibrate_slide.py \
        --imputed work/phase2/100153F1S/imputed_totalvi.parquet \
        --comet 100153F1S_comet_registered.csv --markers phase2/comet_markers.json \
        --out work/phase2/100153F1S/calibration_totalvi

Inputs
  --imputed  one row per cell from phase2/map_xenium.py: cell_id, x, y (um), pred_cell_type,
             and one column per protein (fit totalVI and knn_mean separately; their scales differ)
  --comet    one row per cell: cell_id plus one intensity column per marker, measured on the
             SAME cells after registration to Xenium (raw intensities; logged here)
  --markers  JSON mapping each shared protein to its COMET column and, optionally, the
             transferred cell types expected to be negative for it, e.g.
             {"CD3": {"column": "CD3_mean", "negative": ["Myeloid", "B cell", "Fibroblast"]}}

Scale. COMET is used as log1p(intensity). On a log scale an antibody's arbitrary gain
(dilution, exposure) is an additive offset, removed by anchoring each marker at its
negative population; the scale ratio is unaffected by gain. Imputed values are anchored
the same way, so the standardized shift is comparable across proteins. Proteins without a
negative set are anchored at their 20th percentile. With both sides anchored, the negative
population sits at 0 on both platforms, so most of the correction is carried by the scale
ratio; the shift then only captures how the bulk of cells sits relative to the negatives.

Steps
  1. join on cell_id; keep cells with both measurements
  2. per shared protein: shift d and log ratio with a spatial block bootstrap; all proteins
     share the resampling weights, so the bootstrap also gives their error covariance
  3. leave one protein out check, and a cell type heterogeneity test of each protein's
     scale ratio (is one ratio per protein enough, or does it differ by cell type?)
  4. pooled model over the shared proteins for d and log ratio
  5. corrected values for every protein: measured ones from their own bootstrap draws,
     unmeasured ones from the pooled predictive

The pooled model always uses the full error covariance across markers from the shared
bootstrap. In simulation, treating the markers' errors as independent made intervals for
unmeasured proteins cover 74 to 80% instead of 90% whenever the spread between proteins
was comparable to the standard errors, and the leave one protein out check could not see it.

Writes to --out: shift_ratio.csv, lopo.csv, heterogeneity.csv, pooled.json,
corrected.parquet (cell_id, then <protein>_lo / _median / _hi), calibration_report.json
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from synatlas.calibrate import (anchor, apply_correction, boot_weights, fit_pooled,  # noqa: E402
                                heterogeneity, joint_covariance, leave_one_protein_out,
                                shift_ratio, spatial_blocks)


def read_table(path):
    return pd.read_parquet(path) if str(path).endswith(".parquet") else pd.read_csv(path)


def write_table(df, path_no_ext):
    """Parquet when pyarrow is available, else gzipped CSV. Returns the path written."""
    try:
        import pyarrow  # noqa: F401
        path = path_no_ext + ".parquet"
        df.to_parquet(path, index=False)
    except ImportError:
        path = path_no_ext + ".csv.gz"
        df.to_csv(path, index=False)
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--imputed", required=True)
    ap.add_argument("--comet", required=True)
    ap.add_argument("--markers", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--block-um", type=float, default=1000.0)
    ap.add_argument("--n-boot", type=int, default=500)
    ap.add_argument("--tau-prior", default="halfnormal")
    ap.add_argument("--tau-scale", type=float, default=1.0)
    ap.add_argument("--exclude-from-pool", default="",
                    help="comma separated shared proteins kept out of the pooled model (e.g. CD68, "
                         "mostly intracellular); they are still corrected from their own estimates")
    ap.add_argument("--min-cells-per-type", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    imp = read_table(args.imputed)
    comet = pd.read_csv(args.comet)
    markers = {k: v for k, v in json.load(open(args.markers)).items() if not k.startswith("_")}
    meta_cols = {"cell_id", "x", "y", "pred_cell_type", "pred_state", "agree_state", "knn_dist_pct"}
    proteins = [c for c in imp.columns if c not in meta_cols]
    shared = [p for p in markers if p in proteins]
    missing = [p for p in markers if p not in proteins]
    if missing:
        raise SystemExit(f"markers not among imputed proteins: {missing}")
    imp["cell_id"] = imp["cell_id"].astype(str)
    comet["cell_id"] = comet["cell_id"].astype(str)
    cols = [markers[p]["column"] for p in shared]
    absent = [c for c in cols if c not in comet.columns]
    if absent:
        raise SystemExit(f"COMET table lacks columns {absent}; set them in {args.markers}. "
                         f"Columns present: {list(comet.columns)}")
    df = imp.merge(comet[["cell_id"] + cols], on="cell_id", how="inner")
    df = df.dropna(subset=cols)
    print(f"{len(imp):,} imputed cells, {len(comet):,} COMET cells, {len(df):,} with both; "
          f"{len(shared)} shared proteins: {shared}")
    if len(df) < 1000:
        raise SystemExit("fewer than 1,000 cells with both measurements; check the cell_id join")

    ctype = df["pred_cell_type"].astype(str).to_numpy()
    blocks = spatial_blocks(df[["x", "y"]].to_numpy(float), args.block_um)
    nb = int(blocks.max() + 1)
    w = boot_weights(nb, args.n_boot, rng)
    print(f"{nb} spatial blocks of {args.block_um:.0f} um")

    def anchored(values, negatives):
        mask = np.isin(ctype, negatives) if negatives else None
        if mask is not None and mask.sum() < 100:
            mask = None
        return anchor(values, mask)

    # one anchor offset per protein for the imputed values, from ALL imputed cells, used both
    # for the fit (joined cells) and for the correction (all cells)
    ctype_all = imp["pred_cell_type"].astype(str).to_numpy()
    x_offset = {}
    for p in proteins:
        neg = markers.get(p, {}).get("negative", [])
        v = imp[p].to_numpy(float)
        x_offset[p] = float(v.mean() - anchor(v, np.isin(ctype_all, neg) if neg and
                                               np.isin(ctype_all, neg).sum() >= 100 else None).mean())

    # ---- 2. per protein shift and ratio, plus 3b. heterogeneity across cell types
    ests, rows, het_rows = {}, [], []
    for p in shared:
        neg = markers[p].get("negative", [])
        x = df[p].to_numpy(float) - x_offset[p]
        y = anchored(np.log1p(np.clip(df[markers[p]["column"]].to_numpy(float), 0, None)), neg)
        e = shift_ratio(x, y, blocks, weights=w)
        ests[p] = e
        rows.append({"protein": p, "d": e.d, "se_d": e.se_d, "logr": e.logr, "se_logr": e.se_logr,
                     "ratio": float(np.exp(e.logr)), "n_cells": e.n_cells, "n_blocks": e.n_blocks,
                     "anchor": "negative cells" if neg else "20th percentile"})
        # heterogeneity is tested on the log ratio only: after anchoring at the negative
        # population, a within type shift mostly reflects (ratio - 1) times that type's mean,
        # so it differs between types whenever the ratio is not 1
        for par in ("logr",):
            vals, ses, types = [], [], []
            for t in pd.unique(ctype):
                m = ctype == t
                if m.sum() < args.min_cells_per_type:
                    continue
                _, bt = np.unique(blocks[m], return_inverse=True)
                et = shift_ratio(x[m], y[m], bt, n_boot=200, rng=rng)
                vals.append(getattr(et, par))
                ses.append(getattr(et, "se_" + par))
                types.append(t)
            if len(vals) >= 2:
                h = heterogeneity(vals, ses)
                het_rows.append({"protein": p, "param": par, "cell_types": ";".join(types),
                                 "values": ";".join(f"{v:.3f}" for v in vals), **h})
    sr = pd.DataFrame(rows)
    sr.to_csv(os.path.join(args.out, "shift_ratio.csv"), index=False)
    pd.DataFrame(het_rows).to_csv(os.path.join(args.out, "heterogeneity.csv"), index=False)

    # ---- 3a. leave one protein out, 4. pooled model
    excl = {s.strip() for s in args.exclude_from_pool.split(",") if s.strip()}
    pool = [p for p in shared if p not in excl]
    fit_kw = dict(tau_prior=args.tau_prior, tau_scale=args.tau_scale)
    pooled, lopo = {}, []
    for par in ("d", "logr"):
        est = np.array([getattr(ests[p], par) for p in pool])
        C = joint_covariance([ests[p] for p in pool], par)
        lo = leave_one_protein_out(pool, est, cov=C, rng=rng, **fit_kw)
        lo.insert(0, "param", par)
        lopo.append(lo)
        f = fit_pooled(est, cov=C, **fit_kw)
        pooled[par] = f
    lopo = pd.concat(lopo)
    lopo.to_csv(os.path.join(args.out, "lopo.csv"), index=False)
    pooled_summary = {}
    for par, f in pooled.items():
        lo90, hi90 = f.predictive_interval(0.9, rng=rng)
        pooled_summary[par] = {"group_mean_at_tau_median": float(f.m_hat[np.searchsorted(np.cumsum(f.post), 0.5)]),
                               **{k: float(v) for k, v in f.tau_summary().items()},
                               "new_protein_90": [float(lo90), float(hi90)]}
    json.dump(pooled_summary, open(os.path.join(args.out, "pooled.json"), "w"), indent=1)

    # ---- 5. corrected values for every protein, on all imputed cells
    n_draw = 2000
    pred_d = pooled["d"].predictive_samples(n_draw, rng)
    pred_r = pooled["logr"].predictive_samples(n_draw, rng)
    out = {"cell_id": imp["cell_id"].to_numpy()}
    source = {}
    for p in proteins:
        xa = imp[p].to_numpy(float) - x_offset[p]
        if p in ests:
            e = ests[p]
            # bootstrap draws are paired with the resampled mean and sd of x on the joined cells
            q = apply_correction(xa, e.boot_mu_c, e.boot_sd_c, e.boot_d, e.boot_logr)
            source[p] = "measured"
        else:
            q = apply_correction(xa, float(np.mean(xa)), float(np.std(xa)), pred_d, pred_r)
            source[p] = "pooled prediction"
        out[f"{p}_lo"], out[f"{p}_median"], out[f"{p}_hi"] = q[:, 0], q[:, 1], q[:, 2]
    corrected_path = write_table(pd.DataFrame(out), os.path.join(args.out, "corrected"))

    report = {"imputed": os.path.abspath(args.imputed), "comet": os.path.abspath(args.comet),
              "cells_joined": int(len(df)), "cells_corrected": int(len(imp)), "shared": shared,
              "pooled_over": pool, "block_um": args.block_um, "n_blocks": nb,
              "lopo_covered": {par: f"{int(g.covered.sum())} of {len(g)}" for par, g in lopo.groupby("param")},
              "corrected": corrected_path, "source": source, "scale": "anchored log1p COMET; anchored imputed",
              "note": ("Unmeasured proteins carry the spread between the shared proteins; with about 10 "
                       "shared proteins and one slide their intervals are wide by design.")}
    json.dump(report, open(os.path.join(args.out, "calibration_report.json"), "w"), indent=1)
    print(sr.round(3).to_string(index=False))
    print(f"leave one protein out covered: {report['lopo_covered']}")
    print(f"pooled: {json.dumps(pooled_summary)}")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
