"""Phase 2: measure COMET protein in every Xenium cell of one slide (the table the calibration
joins on cell_id).

    python phase2/comet_table.py --name 100153F1S \
        --xenium <xenium output folder> --jobfile <comet folder>/jobfile.xml \
        --tiff <comet folder>/<run>.tiff --level 1 \
        --matches nuc_0086328_matches.csv --matches-level 2 --out <slide>/comet

    (or --raw-dir <folder from phase2/comet_fetch.py> in place of --tiff, when the image
    sits on a slow share and its channels were copied first)

Registration starts from matched nucleus centroids (register_nuclei.py: fixedX/fixedY in
Xenium pixels, alignmentX/alignmentY in COMET pixels at --matches-level). An affine plus a
smoothed displacement field are fitted and cross validated by spatial blocks.

Each cell's mean intensity is measured in its Xenium cell polygon, its nucleus, and an inner
zone (cell pixels within --inner-um of the nucleus); ring = inner minus nucleus, outer = cell
minus inner. Autofluorescence: COMET images it before the first and after the last cycle in each
filter; it is interpolated to each marker's cycle and subtracted (same exposure and LED current
as the markers, so no rescaling).

Writes to --out:
    <name>_comet_registered.parquet  cell_id, x, y (µm), area and pixel counts, coverage, and per
        marker: comet_<protein> (whole cell, autofluorescence subtracted, floored at 0; the
        column for comet_markers.json), _nucleus / _ring / _outer (same correction), _raw and
        _af (whole cell before correction, and the subtracted autofluorescence); DAPI raw
    <name>_comet_cell_status.parquet  every Xenium cell: status (kept; outside: no pixel in the
        image; not_imaged: 5% or more of its pixels lie where some cycle was not imaged; edge: under
        --min-coverage of its area inside the image), coverage, frac_not_imaged
    registration.json  affine, displacement field and cross validated errors
    comet_report.json  channels used, level, pixel size, cells measured and kept, cells by status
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


def log(msg, t0=[time.time()]):
    print(f"[{time.time() - t0[0]:7.0f}s] {msg}", flush=True)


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
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    chans = comet.jobfile_channels(args.jobfile)
    dapi, af, markers = comet.pick_channels(chans, args.all_markers)
    if args.only:
        markers = {p: markers[p] for p in args.only.split(",")}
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
                     os.path.join(args.out, "registration.json"))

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
    af_used = {}
    for prot, cname in markers.items():
        c = by_name[cname]
        a0, a1, w = comet.af_for(chans, af, c)
        af_used[prot] = {"channel": cname, "af_start": name_of[a0], "af_end": name_of[a1], "weight_end": w}
        for part in ("cell", "nucleus", "ring", "outer"):
            raw = means[part][:, col[c]]
            bg = (1 - w) * means[part][:, col[a0]] + w * means[part][:, col[a1]]
            key = f"comet_{prot}" + ("" if part == "cell" else f"_{part}")
            out[key] = np.maximum(raw - bg, 0)
            if part == "cell":
                out[f"comet_{prot}_raw"], out[f"comet_{prot}_af"] = raw, bg

    touched = out["n_px_cell"] > 0
    kept = touched & (out["coverage"] >= args.min_coverage) & (out["frac_not_imaged"] < 0.05)
    status = np.select([~touched, out["frac_not_imaged"] >= 0.05, out["coverage"] < args.min_coverage],
                       ["outside", "not_imaged", "edge"], "kept")
    out[["cell_id", "coverage", "frac_not_imaged"]].assign(status=status).to_parquet(
        os.path.join(args.out, f"{args.name}_comet_cell_status.parquet"), index=False)
    table = out[kept].reset_index(drop=True)
    path = os.path.join(args.out, f"{args.name}_comet_registered.parquet")
    table.to_parquet(path, index=False)
    report = {"name": args.name, "source": args.tiff or args.raw_dir, "level": args.level,
              "um_per_px": um_px, "inner_um": args.inner_um, "min_coverage": args.min_coverage,
              "n_cells_xenium": int(len(cell_id)), "n_cells_touching_image": int(touched.sum()),
              "n_cells_kept": int(kept.sum()),
              "cells_by_status": pd.Series(status).value_counts().to_dict(), "autofluorescence": af_used,
              "dapi_nucleus_over_outer_median": float(np.nanmedian(
                  table["comet_DAPI_nucleus"] / table["comet_DAPI_outer"])),
              "registration": reg_report}
    comet.write_json(report, os.path.join(args.out, "comet_report.json"))
    log(f"kept {kept.sum():,} of {touched.sum():,} cells touching the image; wrote {path}")


if __name__ == "__main__":
    main()
