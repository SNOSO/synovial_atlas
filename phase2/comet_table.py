"""Phase 2: measure COMET protein in every Xenium cell of one slide (the table the calibration
joins on cell_id).

    python phase2/comet_table.py --name 100153F1S \
        --xenium <xenium output folder> --jobfile <comet folder>/jobfile.xml \
        --tiff <comet folder>/<run>.tiff --level 1 \
        --matches nuc_0086328_matches.csv --matches-level 2 --out <slide>/comet

    (or --raw-dir <folder from phase2/comet_fetch.py> in place of --tiff, when the image
    sits on a slow share and its channels were copied first; for a sensitivity version of the
    background correction add --af-correction fitted, weighted, end, start or elution, the first two
    with --labels <slide>/imputed_totalvi.parquet)

Registration starts from matched nucleus centroids (register_nuclei.py: fixedX/fixedY in
Xenium pixels, alignmentX/alignmentY in COMET pixels at --matches-level). An affine plus a
smoothed displacement field are fitted and cross validated by spatial blocks.

Each cell's mean intensity is measured in its Xenium cell polygon, its nucleus, and an inner
zone (cell pixels within --inner-um of the nucleus); ring = inner minus nucleus, outer = cell
minus inner. Background: COMET images each filter's background twice, before the first cycle and
after the final elution (the *_AF and *_End_AF images, start and end): the tissue's autofluorescence
and whatever the cycles add or change. The end image is 1.33 to 1.49 times the start on both
slides, in every lineage, so the background rises over the run. By default it is interpolated
linearly to each marker's cycle and subtracted (same exposure and LED current as the markers, so
no rescaling).

Sensitivity versions (the default stays interpolated):
  fitted    a robust line a + b x the interpolated background, fitted per marker on the whole cell
            values of its anchor cells: the calibration's confident negatives (a negative cell type
            by the AMP transfer in --labels, label agreement at least 0.8, at least 100
            transcripts; negative types from comet_markers.json, else negative_lineages.json). A
            checkerboard of --fit-block-um blocks splits the tissue into two halves, and each half
            is corrected with the line fitted on the other (comet_diagnostics.py affit scores the
            same correction). The COMET values then depend on the AMP transfer.
  weighted  start + w x (end - start) per marker, w fitted robustly in the same anchor cells and
            cross fitted the same way, free to fall outside 0 to 1 (above 1 when the background
            at that cycle exceeds the end image). The fit's intercept, a constant offset, is
            reported and left in, so the subtraction stays a mix of the two images.
  end       the end image for markers imaged at --end-from-cycle (8) or later, the interpolation
            before that. Uses no cell labels; the cutoff comes from the anchor cells, which put
            most of the rise in the background before cycle 8 (comet_diagnostics.py endaf).
  start     the start image alone (the COMET paper's baseline).
  elution   the straight line by elutions instead of cycles: a marker imaged after e elutions gets
            start + e / E x (end - start), E the elutions before the end image, counted from the
            jobfile's cycle types. In these runs every staining cycle ends with an elution except
            the last, whose elution opens the end cycle, so the weight is (k - 1) / 17 at cycle k
            against the default's k / 18.
A cell's background corrects all four of its compartments. --af-columns also writes each cell's
mean in the four background images.

Writes to --out:
    <name>_comet_registered.parquet  cell_id, x, y (µm), area and pixel counts, coverage, and per
        marker: comet_<protein> (whole cell, autofluorescence subtracted, floored at 0; the
        column for comet_markers.json), _nucleus / _ring / _outer (same correction), _raw and
        _af (whole cell before correction, and the background subtracted); DAPI raw. Fitted and
        weighted: _af_interp, the interpolated background, too
    <name>_comet_cell_status.parquet  every Xenium cell: status (kept; outside: no pixel in the
        image; not_imaged: 5% or more of its pixels lie where some cycle was not imaged; edge: under
        --min-coverage of its area inside the image), coverage, frac_not_imaged
    registration.json  affine, displacement field and cross validated errors
    comet_report.json  channels used, level, pixel size, cells measured and kept, cells by status,
        the correction (af_correction) and, fitted or weighted, each marker's lines or weights and
        anchor cells
A sensitivity run adds its tag to every file name (_affit, _afweighted, _afend, _afstart, _afelution; e.g.
<name>_comet_registered_affit.parquet, comet_report_affit.json), so none overwrites the default
run's files. With --af-columns: comet_<image> (comet_TRITC_AF, comet_Cy5_AF, comet_TRITC_End_AF,
comet_Cy5_End_AF), each cell's mean in that background image.
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from synatlas import comet  # noqa: E402
from synatlas.scoring import ANCHOR_COLUMNS, anchor_negatives, huber_fit, negative_types  # noqa: E402

LABEL_COLUMNS = ["cell_id"] + ANCHOR_COLUMNS
MIN_ANCHORS_PER_HALF = 100


def log(msg, t0=[time.time()]):
    print(f"[{time.time() - t0[0]:7.0f}s] {msg}", flush=True)


def read_labels(path):
    """The AMP transfer columns the fitted correction needs, indexed by cell_id (parquet or csv)."""
    if path.endswith(".parquet"):
        import pyarrow.parquet as pq
        have = pq.read_schema(path).names
    else:
        have = pd.read_csv(path, nrows=0).columns.tolist()
    missing = [c for c in LABEL_COLUMNS if c not in have]
    if missing:
        raise SystemExit(f"--labels {path} lacks columns {missing}")
    df = (pd.read_parquet(path, columns=LABEL_COLUMNS) if path.endswith(".parquet")
          else pd.read_csv(path, usecols=LABEL_COLUMNS))
    df["cell_id"] = df["cell_id"].astype(str)
    return df.drop_duplicates("cell_id").set_index("cell_id")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--xenium", required=True, help="Xenium output folder (boundary parquets)")
    ap.add_argument("--jobfile", required=True)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--tiff")
    src.add_argument("--raw-dir")
    ap.add_argument("--level", type=int, default=1, help="pyramid level to measure (0 = full)")
    ap.add_argument("--full-um-per-px", type=float, default=None,
                    help="COMET full resolution pixel size (read from the tiff when given)")
    ap.add_argument("--matches", required=True)
    ap.add_argument("--matches-level", type=int, default=2)
    ap.add_argument("--xenium-um-per-px", type=float, default=None)
    ap.add_argument("--inner-um", type=float, default=1.0)
    ap.add_argument("--min-coverage", type=float, default=0.9,
                    help="keep cells with at least this share of their area inside the image")
    ap.add_argument("--all-markers", action="store_true", help="every marker, not only the shared 10")
    ap.add_argument("--only", default="", help="comma separated shared proteins to measure (default all)")
    ap.add_argument("--af-correction", choices=["interpolated", "fitted", "weighted", "end", "start", "elution"],
                    default="interpolated",
                    help="interpolated (default): subtract the background interpolated to each marker's cycle; "
                         "fitted: a robust line a + b x that, fitted per marker in its anchor cells and cross "
                         "fitted on two halves of the tissue (needs --labels; files get _affit); weighted: start + "
                         "w x (end - start), w fitted the same way (needs --labels; _afweighted); end: the end "
                         "image from --end-from-cycle on (_afend); start: the start image (_afstart); elution: the "
                         "interpolation by elutions before each image instead of cycles, (k - 1) / 17 here (_afelution)")
    ap.add_argument("--end-from-cycle", type=int, default=8,
                    help="end: the first cycle whose markers get the end image instead of the interpolation")
    ap.add_argument("--af-columns", action="store_true",
                    help="also write each cell's mean in the four background images (comet_<image>)")
    ap.add_argument("--labels", default=None,
                    help="fitted, weighted: cell_id, pred_cell_type, agree_cell_type and xenium_transcript_counts "
                         "per cell (the slide's imputed_totalvi.parquet)")
    ap.add_argument("--fit-block-um", type=float, default=1000.0,
                    help="fitted: block size of the checkerboard that splits the tissue into two halves")
    ap.add_argument("--fit-min-agreement", type=float, default=0.8, help="fitted: anchor label agreement")
    ap.add_argument("--fit-min-transcripts", type=float, default=100, help="fitted: anchor transcripts")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    chans = comet.jobfile_channels(args.jobfile)
    dapi, af, markers = comet.pick_channels(chans, args.all_markers)
    if args.only:
        markers = {p: markers[p] for p in args.only.split(",")}
    fitted, weighted = args.af_correction == "fitted", args.af_correction == "weighted"
    tag = {"interpolated": "", "fitted": "_affit", "weighted": "_afweighted", "end": "_afend",
           "start": "_afstart", "elution": "_afelution"}[args.af_correction]
    elutions = comet.jobfile_elutions(args.jobfile) if args.af_correction == "elution" else None
    if fitted or weighted:
        if not args.labels:
            raise SystemExit(f"--af-correction {args.af_correction} needs --labels (the slide's imputed_totalvi.parquet)")
        no_negative = [p for p in markers if not negative_types(p)]
        if no_negative:
            raise SystemExit(f"no negative cell types for {no_negative} in comet_markers.json or "
                             "negative_lineages.json; leave them out with --only")
        labels = read_labels(args.labels)
        log(f"{args.af_correction} background: AMP transfer for {len(labels):,} cells from {args.labels}")
    name_of = dict(zip(chans["channel"], chans["name"]))
    by_name = dict(zip(chans["name"], chans["channel"]))
    read = [dapi] + sorted(af["channel"]) + [by_name[n] for n in markers.values()]
    read = list(dict.fromkeys(read))
    log(f"{len(read)} channels: " + ", ".join(name_of[c] for c in read))

    # image: one memory map per channel at the chosen level
    if args.tiff:
        import tifffile
        maps, shape, tile = {}, None, None
        for c in read:
            off, shape, tile = comet.level_layout(args.tiff, c, args.level)
            maps[c] = comet.open_level(args.tiff, off, shape, tile)
        full_um = args.full_um_per_px
        if full_um is None:
            import xml.etree.ElementTree as ET
            with tifffile.TiffFile(args.tiff) as tf:
                root = ET.fromstring(tf.pages.first.description)
            px = next(e for e in root.iter() if e.tag.endswith("Pixels"))
            full_um = float(px.get("PhysicalSizeX"))
    else:
        manifest = json.load(open(os.path.join(args.raw_dir, "manifest.json")))
        maps = {}
        for c in read:
            e = manifest["channels"][str(c)][str(args.level)]
            shape, tile = tuple(e["shape"]), tuple(e["tile"])
            maps[c] = comet.open_level(os.path.join(args.raw_dir, e["file"]), 0, shape, tile)
        full_um = args.full_um_per_px or manifest["full_um_per_px"]
    um_px = full_um * 2 ** args.level
    H, W = shape
    log(f"COMET level {args.level}: {H} x {W} px at {um_px:.3f} µm")

    # Xenium cells and nuclei
    xp = args.xenium_um_per_px
    if xp is None:
        with open(os.path.join(args.xenium, "experiment.xenium")) as f:
            xp = float(json.load(f).get("pixel_size", 0.2125))
    cell_id, cell_um, cs, ce = comet.read_boundaries(os.path.join(args.xenium, "cell_boundaries.parquet"))
    nuc_id, nuc_um, ns, ne = comet.read_boundaries(os.path.join(args.xenium, "nucleus_boundaries.parquet"))
    pos = pd.Series(np.arange(len(cell_id)), index=cell_id)
    owner = pos.reindex(nuc_id).to_numpy()
    has_cell = ~np.isnan(owner)
    log(f"{len(cell_id):,} cells, {len(nuc_id):,} nuclei ({(~has_cell).sum()} without a cell dropped)")
    if (~has_cell).any():
        keep_v = np.repeat(has_cell, ne - ns)
        lens = (ne - ns)[has_cell]
        nuc_um = nuc_um[keep_v]
        ne = np.cumsum(lens)
        ns = ne - lens
        owner = owner[has_cell]
    owner = owner.astype(np.int64)

    # registration: Xenium µm -> COMET pixel index at --level
    m = pd.read_csv(args.matches)
    xen = m[["fixedX", "fixedY"]].to_numpy(float) * xp
    com = comet.convert_level(m[["alignmentX", "alignmentY"]].to_numpy(float), args.matches_level, args.level)
    reg, reg_report = comet.fit_registration(xen, com)
    err = reg_report["cv_error_px"]
    best = "affine" if not reg_report["field_used"] else f"field_sigma{reg_report['field_sigma_bins']}"
    log(f"registration on {len(m):,} matched nuclei, cross validated median error: affine "
        f"{err['affine']['median'] * um_px:.2f} µm, used ({best}) {err[best]['median'] * um_px:.2f} µm")
    reg_report["um_per_px"] = um_px
    comet.write_json({**reg.to_json(), "report": reg_report, "level": args.level},
                     os.path.join(args.out, f"registration{tag}.json"))

    cell_px, nuc_px = reg(cell_um), reg(nuc_um)

    def read_row(ty):
        return np.stack([comet.tile_row(maps[c], ty, W) for c in read])

    meas = comet.measure(cell_px, (cs, ce), nuc_px, (ns, ne), owner, len(cell_id), read_row, len(read),
                         H, W, tile[0], inner_px=args.inner_um / um_px, log=log)
    means = comet.compartment_means(meas)
    col = {c: i for i, c in enumerate(read)}

    area_um2 = comet.polygon_area(cell_um, cs, ce)
    out = pd.DataFrame({"cell_id": cell_id,
                        "x": np.add.reduceat(cell_um[:, 0], cs) / (ce - cs),
                        "y": np.add.reduceat(cell_um[:, 1], cs) / (ce - cs),
                        "area_um2": area_um2, "n_px_cell": meas["n_cell"].astype(int),
                        "n_px_nucleus": meas["n_nucleus"].astype(int),
                        "n_px_inner": meas["n_inner"].astype(int)})
    out["coverage"] = out["n_px_cell"] * um_px ** 2 / out["area_um2"]
    out["frac_not_imaged"] = np.where(meas["n_cell"] > 0, meas["n_zero"] / np.maximum(meas["n_cell"], 1), np.nan)
    out["comet_DAPI"] = means["cell"][:, col[dapi]]
    out["comet_DAPI_nucleus"] = means["nucleus"][:, col[dapi]]
    out["comet_DAPI_outer"] = means["outer"][:, col[dapi]]
    touched = out["n_px_cell"] > 0
    kept = touched & (out["coverage"] >= args.min_coverage) & (out["frac_not_imaged"] < 0.05)
    cycle_of = chans.set_index("channel")["cycle"]
    if fitted or weighted:
        lab = labels.reindex(out["cell_id"].astype(str))
        half = comet.checkerboard_half(out[["x", "y"]].to_numpy(float), args.fit_block_um)
        kept_by_half = [int((kept.to_numpy() & (half == h)).sum()) for h in (0, 1)]
        log(f"kept cells by half ({args.fit_block_um:.0f} µm checkerboard): {kept_by_half}")
    af_used = {}
    for prot, cname in markers.items():
        c = by_name[cname]
        a0, a1, w = comet.af_for(chans, af, c)
        af_used[prot] = {"channel": cname, "af_start": name_of[a0], "af_end": name_of[a1], "weight_end": w}
        interp = {part: (1 - w) * means[part][:, col[a0]] + w * means[part][:, col[a1]] for part in comet.PARTS}
        bg = interp
        if args.af_correction == "start":            # the image before the first cycle, not interpolated
            bg = {part: means[part][:, col[a0]] for part in comet.PARTS}
        if args.af_correction == "elution":          # the straight line by elutions, not cycles
            w_e = comet.af_for(chans, af, c, elutions=elutions)[2]
            af_used[prot]["weight_end_by_elutions"] = w_e
            log(f"{prot}: weight on the end image {w_e:.3f} by elutions ({w:.3f} by cycle)")
            bg = {part: (1 - w_e) * means[part][:, col[a0]] + w_e * means[part][:, col[a1]] for part in comet.PARTS}
        if args.af_correction == "end" and int(cycle_of[c]) >= args.end_from_cycle:
            bg = {part: means[part][:, col[a1]] for part in comet.PARTS}      # the image after the final elution
            af_used[prot]["background"] = "end image"
        if weighted:
            anchors, neg = anchor_negatives(lab, prot, args.fit_min_agreement, args.fit_min_transcripts)
            fit_on = anchors & kept.to_numpy()
            n_half = [int((fit_on & (half == h)).sum()) for h in (0, 1)]
            if min(n_half) < MIN_ANCHORS_PER_HALF:
                raise SystemExit(f"{prot}: {n_half} anchor cells in the two halves, under "
                                 f"{MIN_ANCHORS_PER_HALF} in one of them")
            s0, s1 = means["cell"][:, col[a0]], means["cell"][:, col[a1]]
            above_start = means["cell"][:, col[c]] - s0
            c_cell, w_cell, lines = comet.crossfit_line(s1 - s0, above_start, fit_on, half)
            c_all, w_all = huber_fit((s1 - s0)[fit_on], above_start[fit_on])
            af_used[prot]["weight"] = {
                "negative": neg, "n_anchor_cells": int(fit_on.sum()), "n_anchor_cells_by_half": n_half,
                "all_anchor_cells": {"w": w_all, "intercept": c_all},
                "applied_to_half_0": {"w": lines[0][1], "intercept": lines[0][0]},
                "applied_to_half_1": {"w": lines[1][1], "intercept": lines[1][0]}}
            log(f"{prot}: background = start + {w_all:.3f} x (end - start) in {fit_on.sum():,} anchor cells "
                f"(straight line {w:.3f}; intercept {c_all:.1f}, left in); applied to half 0: {lines[0][1]:.3f}, "
                f"to half 1: {lines[1][1]:.3f}")
            bg = {part: means[part][:, col[a0]] + w_cell * (means[part][:, col[a1]] - means[part][:, col[a0]])
                  for part in comet.PARTS}
        if fitted:
            anchors, neg = anchor_negatives(lab, prot, args.fit_min_agreement, args.fit_min_transcripts)
            fit_on = anchors & kept.to_numpy()
            n_half = [int((fit_on & (half == h)).sum()) for h in (0, 1)]
            if min(n_half) < MIN_ANCHORS_PER_HALF:
                raise SystemExit(f"{prot}: {n_half} anchor cells in the two halves, under "
                                 f"{MIN_ANCHORS_PER_HALF} in one of them")
            raw_cell = means["cell"][:, col[c]]
            a_cell, b_cell, lines = comet.crossfit_line(interp["cell"], raw_cell, fit_on, half)
            a_all, b_all = huber_fit(interp["cell"][fit_on], raw_cell[fit_on])
            af_used[prot]["fit"] = {
                "negative": neg, "n_anchor_cells": int(fit_on.sum()), "n_anchor_cells_by_half": n_half,
                "line_all_anchor_cells": {"intercept": a_all, "slope": b_all},
                "line_applied_to_half_0": {"intercept": lines[0][0], "slope": lines[0][1]},
                "line_applied_to_half_1": {"intercept": lines[1][0], "slope": lines[1][1]}}
            log(f"{prot}: raw = {a_all:.1f} + {b_all:.3f} x autofluorescence in {fit_on.sum():,} anchor cells; "
                f"applied to half 0: {lines[0][0]:.1f} + {lines[0][1]:.3f} x, to half 1: "
                f"{lines[1][0]:.1f} + {lines[1][1]:.3f} x")
            bg = {part: a_cell + b_cell * interp[part] for part in comet.PARTS}
        for part in comet.PARTS:
            raw = means[part][:, col[c]]
            key = f"comet_{prot}" + ("" if part == "cell" else f"_{part}")
            out[key] = np.maximum(raw - bg[part], 0)
            if part == "cell":
                out[f"comet_{prot}_raw"], out[f"comet_{prot}_af"] = raw, bg[part]
                if fitted or weighted:
                    out[f"comet_{prot}_af_interp"] = interp[part]

    if args.af_columns:
        for c in sorted(af["channel"]):
            out[f"comet_{name_of[c]}"] = means["cell"][:, col[c]]

    status = np.select([~touched, out["frac_not_imaged"] >= 0.05, out["coverage"] < args.min_coverage],
                       ["outside", "not_imaged", "edge"], "kept")
    out[["cell_id", "coverage", "frac_not_imaged"]].assign(status=status).to_parquet(
        os.path.join(args.out, f"{args.name}_comet_cell_status{tag}.parquet"), index=False)
    table = out[kept].reset_index(drop=True)
    path = os.path.join(args.out, f"{args.name}_comet_registered{tag}.parquet")
    table.to_parquet(path, index=False)
    report = {"name": args.name, "source": args.tiff or args.raw_dir, "level": args.level,
              "um_per_px": um_px, "inner_um": args.inner_um, "min_coverage": args.min_coverage,
              "n_cells_xenium": int(len(cell_id)), "n_cells_touching_image": int(touched.sum()),
              "n_cells_kept": int(kept.sum()),
              "cells_by_status": pd.Series(status).value_counts().to_dict(),
              "af_correction": args.af_correction, "autofluorescence": af_used,
              "dapi_nucleus_over_outer_median": float(np.nanmedian(
                  table["comet_DAPI_nucleus"] / table["comet_DAPI_outer"])),
              "registration": reg_report}
    if fitted or weighted:
        report["af_fit"] = {"labels": args.labels, "block_um": args.fit_block_um,
                            "min_agreement": args.fit_min_agreement, "min_transcripts": args.fit_min_transcripts,
                            "kept_cells_by_half": kept_by_half,
                            "applied": ("each half is corrected with the line fitted on the other half's anchor "
                                        "cells (whole cell values); a cell's line corrects all its compartments"
                                        if fitted else
                                        "background = start + w x (end - start), w fitted on the other half's "
                                        "anchor cells (whole cell values), the fit's intercept left in; a cell's "
                                        "w corrects all its compartments")}
    if args.af_correction == "end":
        report["af_end_from_cycle"] = args.end_from_cycle
    comet.write_json(report, os.path.join(args.out, f"comet_report{tag}.json"))
    log(f"kept {kept.sum():,} of {touched.sum():,} cells touching the image; wrote {path}")


if __name__ == "__main__":
    main()
