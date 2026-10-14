"""Phase 2, step 3: calibrate one slide's imputed protein to the COMET scale.

    python phase2/calibrate_slide.py \
        --imputed work/phase2/100153F1S/imputed_totalvi.parquet \
        --comet 100153F1S_comet_registered.parquet --markers phase2/comet_markers.json \
        --exclude-from-pool CD68 --comet-background asinh --fit-min-transcripts 100 \
        --fit-min-agreement 0.8 --out work/phase2/100153F1S/calibration_asinh_totalvi

    (the primary calibration, asinh being the default background; --comet-background
    negative-median and none, the floor kept, are its sensitivity analyses)

Inputs
  --imputed  one row per cell from phase2/map_xenium.py: cell_id, x, y (um), pred_cell_type,
             and one column per protein (fit totalVI and knn_mean separately; their scales differ)
  --comet    one row per cell: cell_id plus one intensity column per marker, measured on the
             SAME cells after registration to Xenium (raw intensities; logged here)
  --markers  JSON mapping each shared protein to its COMET column, e.g.
             {"CD3": {"column": "CD3_mean"}}; a "negative" list there overrides the default, and
             "negative_column" names the label it is matched against (default pred_cell_type; e.g.
             pred_state for AMP's fine states, as in comet_markers_hladr_plasma.json)
  --negatives  JSON of negative cell types for every protein (default
             phase2/negative_lineages.json, derived from the AMP protein QC: lineages whose mean
             protein is in the bottom quarter of that protein's range across lineages)

Scale. COMET is used as log1p(intensity). On a log scale an antibody's arbitrary gain
(dilution, exposure) is an additive offset, removed by anchoring each marker at its
negative population; the scale ratio is unaffected by gain. Imputed values are anchored
the same way, with the same negative sets for shared and unmeasured proteins, so the
pooled shift is applied from the same reference point it was estimated at. Negative cells
are those with at least --min-anchor-transcripts transcripts (near empty cells are labeled
T cell by default) and a confident transferred label (agree_cell_type at or above
--min-label-agreement), so mislabeled positive cells do not pull the anchor up. With under
100 such cells the confidence filter is relaxed first, then the depth floor, and with under
100 labeled negative cells the protein falls back to its 20th percentile. anchors.csv and
calibration_report.json record how many cells each filter removed. With both sides anchored, the negative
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

Reading the output
  * <protein>_cal_lo / _cal_hi are CALIBRATION uncertainty: the spread of the corrected value
    over plausible shifts and ratios. They do not include imputation error, so a cell's
    measured COMET value falls outside them far more than 10% of the time. They are not
    prediction intervals for the cell.
  * Matching COMET's spread is not predicting COMET. Imputed values are compressed toward
    the mean, so matching the spread stretches them by roughly 1 / (their correlation with
    COMET), noise included. Use the corrected values for distribution level comparisons on
    the COMET scale (positive fractions, thresholds, niche means), not as each cell's best
    estimate of its COMET intensity.

Background (--comet-background negative-median). Anchoring on the log scale removes gain only
if COMET reads gain x signal. COMET also has a floor (after autofluorescence subtraction, cells
that do not express a marker still read about 75 on 100153F1S), so it reads log(floor + gain x
signal), compressed by an amount that depends on each marker's signal relative to its floor. This
option subtracts each marker's floor first: the median raw COMET intensity of the same negative
cells its anchor uses, then floors at 0 and takes log1p. The COMET anchor is then 0 (to
within half the gap between the two middle negative cells), and the shift compares imputed values with the signal above each marker's floor
rather than with log intensity relative to the negative cells.

Unclipped COMET (--comet-unclipped). comet_table.py floors each marker at 0 after subtracting the
background (the background images, start and after final elution); this option reads <column>_raw
minus <column>_af instead, so cells below their background keep their negative values until the background step (negative-median) or the
log (floored there).

asinh background (--comet-background asinh, the default; the primary calibration). The negative-median background floors at 0 before
the log, so half of every marker's negative cells sit at that floor in every run, and that point
mass weighs on the shift and the ratio. This option reads COMET unclipped (<column>_raw minus
<column>_af, as --comet-unclipped) and takes asinh((COMET - b) / c) instead, b and c the median and
robust SD (MAD x 1.4826) of the same negative cells its anchor uses: linear within the negative
cells' noise, logarithmic above it and never floored, so the negative cells spread around 0.

Fit cells (--fit-min-transcripts, --fit-min-agreement). Shift and ratio are fitted on joined cells
passing these (the atlas filter is 100 and 0.8); anchors always use their own filters above, and
corrected values cover every imputed cell.

Writes to --out: shift_ratio.csv, lopo.csv, heterogeneity.csv, pooled.json, anchors.csv,
corrected.parquet (cell_id, then <protein>_cal_lo / _median / _cal_hi), fit_values.parquet
(the fitted cells: cell_id, pred_cell_type, and per shared protein x_<p> anchored imputed and
y_<p> anchored COMET, the exact values compared), calibration_report.json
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
from synatlas.scoring import asinh_cofactor  # noqa: E402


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
    ap.add_argument("--negatives", default=os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                        "negative_lineages.json"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--block-um", type=float, default=1000.0)
    ap.add_argument("--n-boot", type=int, default=500)
    ap.add_argument("--tau-prior", default="halfnormal")
    ap.add_argument("--tau-scale", type=float, default=1.0)
    ap.add_argument("--exclude-from-pool", default="",
                    help="comma separated shared proteins kept out of the pooled model (e.g. CD68, "
                         "mostly intracellular); they are still corrected from their own estimates")
    ap.add_argument("--min-cells-per-type", type=int, default=500)
    ap.add_argument("--min-anchor-transcripts", type=int, default=100,
                    help="anchor only on negative cells with at least this many transcripts "
                         "(xenium_transcript_counts): near empty cells map confidently but wrongly, "
                         "mostly to the T cell label")
    ap.add_argument("--min-label-agreement", type=float, default=0.8,
                    help="anchor only on negative cells whose transferred cell type is confident: at "
                         "least this share of their reference neighbors agree (agree_cell_type); "
                         "falls back to all negative cells when fewer than 100 are confident")
    ap.add_argument("--comet-background", choices=["none", "negative-median", "asinh"], default="asinh",
                    help="asinh (default): asinh((COMET - b) / c), b and c the median and robust SD of each "
                         "marker's anchor negative cells, read unclipped and never floored (see asinh background "
                         "above); negative-median: subtract that median, floor at 0, then log1p (see Background "
                         "above); none: log1p of COMET, the floor kept")
    ap.add_argument("--comet-unclipped", action="store_true",
                    help="use <column>_raw minus <column>_af (not floored at 0) as COMET")
    ap.add_argument("--fit-min-transcripts", type=int, default=0,
                    help="fit shift and ratio only on joined cells with at least this many transcripts")
    ap.add_argument("--fit-min-agreement", type=float, default=0.0,
                    help="fit shift and ratio only on joined cells with agree_cell_type at least this")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    imp = read_table(args.imputed)
    comet = read_table(args.comet)
    markers = {k: v for k, v in json.load(open(args.markers)).items() if not k.startswith("_")}
    # columns that describe cells rather than proteins; any other numeric column is a protein
    meta_cols = {"cell_id", "x", "y", "pred_cell_type", "pred_state", "agree_state", "agree_cell_type",
                 "knn_dist", "knn_dist_pct"}
    proteins = [c for c in imp.columns if c not in meta_cols and not c.startswith("xenium_")
                and pd.api.types.is_numeric_dtype(imp[c])]
    negs = {k: v for k, v in json.load(open(args.negatives)).items() if not k.startswith("_")}

    def negative_set(p):
        if "negative" in markers.get(p, {}):
            return list(markers[p]["negative"]), "markers file"
        if p in negs:
            return list(negs[p]["negative"]), "negative_lineages"
        return [], "none"

    def label_column(p):
        """The label a protein's negative set names: pred_cell_type, or the markers file's
        negative_column (e.g. pred_state, AMP's fine states)."""
        return markers.get(p, {}).get("negative_column", "pred_cell_type")
    shared = [p for p in markers if p in proteins]
    missing = [p for p in markers if p not in proteins]
    if missing:
        raise SystemExit(f"markers not among imputed proteins: {missing}")
    no_label = sorted({label_column(p) for p in shared} - set(imp.columns))
    if no_label:
        raise SystemExit(f"negative_column {no_label} not in --imputed")
    imp["cell_id"] = imp["cell_id"].astype(str)
    comet["cell_id"] = comet["cell_id"].astype(str)
    cols = [markers[p]["column"] for p in shared]
    if args.comet_background == "asinh" and not args.comet_unclipped:
        args.comet_unclipped = True                    # asinh keeps the values the table floors at 0
        print("--comet-background asinh reads COMET unclipped (<column>_raw minus <column>_af)")
    if args.comet_unclipped:
        need = [f"{c}{x}" for c in cols for x in ("_raw", "_af") if f"{c}{x}" not in comet.columns]
        if need:
            raise SystemExit(f"--comet-unclipped and --comet-background asinh (the default) need columns {need} "
                             "(comet_table.py writes them); for a table without them pass --comet-background "
                             "negative-median or none")
        for c in cols:
            comet[c] = comet[f"{c}_raw"].to_numpy(float) - comet[f"{c}_af"].to_numpy(float)
    absent = [c for c in cols if c not in comet.columns]
    if absent:
        raise SystemExit(f"COMET table lacks columns {absent}; set them in {args.markers}. "
                         f"Columns present: {list(comet.columns)}")
    df = imp.merge(comet[["cell_id"] + cols], on="cell_id", how="inner")
    df = df.dropna(subset=cols)
    print(f"{len(imp):,} imputed cells, {len(comet):,} COMET cells, {len(df):,} with both; "
          f"{len(shared)} shared proteins: {shared}")
    n_joined = len(df)
    if args.fit_min_transcripts or args.fit_min_agreement:
        need = [c for c, v in (("xenium_transcript_counts", args.fit_min_transcripts),
                               ("agree_cell_type", args.fit_min_agreement)) if v and c not in df]
        if need:
            raise SystemExit(f"fit filters need columns {need} in --imputed")
        keep = np.ones(len(df), bool)
        if args.fit_min_transcripts:
            keep &= df["xenium_transcript_counts"].to_numpy(float) >= args.fit_min_transcripts
        if args.fit_min_agreement:
            keep &= df["agree_cell_type"].to_numpy(float) >= args.fit_min_agreement
        df = df[keep].reset_index(drop=True)
        print(f"fit on {len(df):,} of {n_joined:,} joined cells (at least {args.fit_min_transcripts} "
              f"transcripts, label agreement at least {args.fit_min_agreement})")
    if len(df) < 1000:
        raise SystemExit("fewer than 1,000 cells with both measurements; check the cell_id join")

    ctype = df["pred_cell_type"].astype(str).to_numpy()
    blocks = spatial_blocks(df[["x", "y"]].to_numpy(float), args.block_um)
    nb = int(blocks.max() + 1)
    w = boot_weights(nb, args.n_boot, rng)
    print(f"{nb} spatial blocks of {args.block_um:.0f} um")

    # Negative cells are chosen by transferred label. A mislabeled positive cell (e.g. a
    # myeloid cell labeled T, which is HLA-DR, CD14 and CD68 positive) pulls the anchor up,
    # so anchor on cells whose label is confident when there are enough of them.
    def confident(frame):
        if "agree_cell_type" not in frame:
            return np.ones(len(frame), bool)
        return frame["agree_cell_type"].to_numpy(float) >= args.min_label_agreement
    if "agree_cell_type" not in imp:
        print("WARNING: no agree_cell_type column (older map_xenium.py output); anchoring on all "
              "labeled negative cells")
    conf_all, conf_df = confident(imp), confident(df)

    # Near empty cells are labeled T cell by default, confidently, whatever they are, so the
    # anchor cells also need enough transcripts (on both slides, label agreement with the
    # slide's own annotation is about 41% under 50 transcripts and 86% above 500).
    depth_on = "xenium_transcript_counts" in imp
    if not depth_on:
        print("WARNING: no xenium_transcript_counts column; add it with phase2/attach_labels.py "
              "--mapping <folder>. Anchoring without a depth floor.")

    def deep(frame):
        if not depth_on:
            return np.ones(len(frame), bool)
        return frame["xenium_transcript_counts"].to_numpy(float) >= args.min_anchor_transcripts
    deep_all, deep_df = deep(imp), deep(df)
    d_tag = "deep " if depth_on else ""

    def anchor_cells(labels, negatives, conf, deep_mask):
        """The cells an anchor uses, how they were chosen, and the number of cells at each filter
        (labeled negative, then the depth floor, then confidence). With under 100 cells left,
        confidence is relaxed first, then the depth floor; None means too few negative cells."""
        neg = np.isin(labels, negatives) if negatives else np.zeros(len(labels), bool)
        n = {"labeled_negative": int(neg.sum()), "after_depth_floor": int((neg & deep_mask).sum()),
             "after_confidence": int((neg & deep_mask & conf).sum())}
        n["removed_by_depth_floor"] = n["labeled_negative"] - n["after_depth_floor"]
        n["removed_by_confidence"] = n["after_depth_floor"] - n["after_confidence"]
        for mask, how in ((neg & deep_mask & conf, f"{d_tag}confident negative cells"),
                          (neg & deep_mask, f"{d_tag}negative cells (under 100 also confident)"),
                          (neg, "all labeled negative cells (under 100 deep)")):
            if mask.sum() >= 100:
                n["used"] = int(mask.sum())
                return mask, how, n
        n["used"] = int(len(labels))
        return None, "20th percentile (too few negative cells)", n

    def anchor_offset(values, labels, negatives, conf, deep_mask):
        """Value subtracted to put the negative cells at 0 (their median, or the 20th percentile
        of all cells when there are too few), how it was chosen, and the cell counts."""
        mask, how, n = anchor_cells(labels, negatives, conf, deep_mask)
        return (float(np.median(values[mask])) if mask is not None else float(np.quantile(values, 0.2))), how, n

    # one anchor offset per protein for the imputed values, from ALL imputed cells, used both
    # for the fit (joined cells) and for the correction (all cells)
    labels_all = {c: imp[c].astype(str).to_numpy() for c in {label_column(p) for p in proteins}}
    x_offset, anchor_info = {}, {}
    for p in proteins:
        neg, src = negative_set(p)
        x_offset[p], how, n_anchor = anchor_offset(imp[p].to_numpy(float), labels_all[label_column(p)], neg,
                                                   conf_all, deep_all)
        anchor_info[p] = {"negative": neg, "from": src, "imputed_anchor": how,
                          "imputed_offset": x_offset[p], "imputed_anchor_cells": n_anchor,
                          "range": negs.get(p, {}).get("range")}
        if label_column(p) != "pred_cell_type":
            anchor_info[p]["negative_column"] = label_column(p)

    # ---- 2. per protein shift and ratio, plus 3b. heterogeneity across cell types
    ests, rows, het_rows = {}, [], []
    fit_values = {"cell_id": df["cell_id"].to_numpy(), "pred_cell_type": ctype}
    labels_df = {c: df[c].astype(str).to_numpy() for c in {label_column(p) for p in shared}}
    for c in sorted(labels_df):
        if c != "pred_cell_type":
            fit_values[c] = labels_df[c]                # so the figures split cells by the anchor's labels
    for p in shared:
        neg, _ = negative_set(p)
        lab = labels_df[label_column(p)]
        x = df[p].to_numpy(float) - x_offset[p]
        raw = df[markers[p]["column"]].to_numpy(float)
        if args.comet_background == "negative-median":
            mask, how, n_bg = anchor_cells(lab, neg, conf_df, deep_df)
            bg = float(np.median(raw[mask])) if mask is not None else float(np.quantile(raw, 0.2))
            raw = raw - bg
            anchor_info[p].update(comet_background=bg, comet_background_cells=how)
        if args.comet_background == "asinh":           # centered and scaled on the negative cells, no floor
            mask, how, n_bg = anchor_cells(lab, neg, conf_df, deep_df)
            if mask is None:
                ref, how = np.sort(raw)[:max(int(0.4 * len(raw)), 2)], "lowest 40% of cells (too few negative cells)"
            else:
                ref = raw[mask]
            bg, cof = float(np.median(ref)), asinh_cofactor(ref, np.ones(len(ref), bool))
            if not cof > 0:
                raise SystemExit(f"{p}: the negative cells' robust SD is {cof}; asinh needs it above 0")
            ylog = np.arcsinh((raw - bg) / cof)
            anchor_info[p].update(comet_background=bg, comet_asinh_cofactor=cof, comet_background_cells=how)
        else:
            ylog = np.log1p(np.clip(raw, 0, None))
        y_off, y_how, y_n = anchor_offset(ylog, lab, neg, conf_df, deep_df)
        y = ylog - y_off
        anchor_info[p].update(comet_anchor=y_how, comet_offset=y_off, comet_anchor_cells=y_n)
        fit_values[f"x_{p}"], fit_values[f"y_{p}"] = x, y
        e = shift_ratio(x, y, blocks, weights=w)
        ests[p] = e
        rows.append({"protein": p, "d": e.d, "se_d": e.se_d, "logr": e.logr, "se_logr": e.se_logr,
                     "ratio": float(np.exp(e.logr)), "n_cells": e.n_cells, "n_blocks": e.n_blocks,
                     "negative": ";".join(neg), "comet_anchor": y_how,
                     "imputed_anchor": anchor_info[p]["imputed_anchor"]})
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
    write_table(pd.DataFrame(fit_values), os.path.join(args.out, "fit_values"))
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
        out[f"{p}_cal_lo"], out[f"{p}_median"], out[f"{p}_cal_hi"] = q[:, 0], q[:, 1], q[:, 2]
    corrected_path = write_table(pd.DataFrame(out), os.path.join(args.out, "corrected"))

    report = {"imputed": os.path.abspath(args.imputed), "comet": os.path.abspath(args.comet),
              "cells_joined": int(n_joined), "cells_fit": int(len(df)),
              "fit_filter": {"min_transcripts": args.fit_min_transcripts, "min_agreement": args.fit_min_agreement},
              "cells_corrected": int(len(imp)), "shared": shared,
              "pooled_over": pool, "block_um": args.block_um, "n_blocks": nb,
              "lopo_covered": {par: f"{int(g.covered.sum())} of {len(g)}" for par, g in lopo.groupby("param")},
              "corrected": corrected_path, "source": source, "anchors": anchor_info,
              "weak_anchor": [p for p, a in anchor_info.items() if (a.get("range") or 1) < 0.5
                              or a["imputed_anchor"].startswith("20th")],
              "comet_background": args.comet_background, "comet_unclipped": bool(args.comet_unclipped),
              "scale": ("anchored log1p COMET; anchored imputed" if args.comet_background == "none" else
                        "log1p(COMET minus each marker's negative cell median, floored at 0), whose anchor "
                        "is then about 0; anchored imputed. The shift compares imputed values with "
                        "COMET signal above each marker's floor, not log intensity relative to the "
                        "negative cells as in the version without background subtraction"
                        if args.comet_background == "negative-median" else
                        "asinh((COMET minus each marker's negative cell median) / their robust SD, MAD x "
                        "1.4826), unclipped and never floored, whose anchor is then 0; anchored imputed"),
              "interval_meaning": "calibration uncertainty only; excludes imputation error",
              "anchor_label_agreement": args.min_label_agreement,
              "anchor_min_transcripts": args.min_anchor_transcripts if depth_on else None,
              "note": ("Unmeasured proteins carry the spread between the shared proteins; with about 10 "
                       "shared proteins and one slide their intervals are wide by design.")}
    json.dump(report, open(os.path.join(args.out, "calibration_report.json"), "w"), indent=1)
    arows = []
    for p, a in anchor_info.items():
        for side in ("imputed", "comet"):
            if f"{side}_anchor" in a:
                arows.append({"protein": p, "side": side, "negative": ";".join(a["negative"]),
                              "rule": a[f"{side}_anchor"], "offset": a[f"{side}_offset"], **a[f"{side}_anchor_cells"]})
    pd.DataFrame(arows).to_csv(os.path.join(args.out, "anchors.csv"), index=False)
    print(sr.round(3).to_string(index=False))
    print(f"leave one protein out covered: {report['lopo_covered']}")
    print(f"pooled: {json.dumps(pooled_summary)}")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
