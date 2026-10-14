"""Starting alignment of a COMET image to Xenium, for slides without a manual one.

    python phase2/comet_init_alignment.py --raw-dir <slide>/comet_level1 --xenium <xenium folder> \
        --out <slide>/registration --name 0086325

register_nuclei.py (nucleus matching) needs a starting transform within about 0.8 degrees and
400 um, which on 100153F1S came from Xenium Explorer keypoints. This finds one from the data:
COMET nuclei are detected in DAPI (register_nuclei.py's detector), both nucleus sets are binned
into density maps, and each of the 8 orientations (rotations by 90 degrees, with and without a
flip) is cross-correlated with the Xenium map; the best peak gives orientation and shift. Scale
comes from the pixel sizes.

Writes to --out:
    comet_<name>_dapi_L<level>.ome.tif  DAPI at --level (2x2 binned from the copied level), the
                                        image register_nuclei.py detects on
    init_<name>.csv                     3x3, COMET pixels at --level -> Xenium pixels, the
                                        convention register_nuclei.py --init expects
    init_<name>.json                    orientation scores and overlap check
    init_<name>.png                     both nucleus sets after the starting transform
and nucleus_boundaries.csv.gz into the Xenium folder when missing (register_nuclei.py reads it).
"""
import argparse
import importlib.util
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from synatlas import comet  # noqa: E402

ORIENTATIONS = {f"rot{k * 90}{'_flip' if f else ''}": (k, f) for f in (False, True) for k in range(4)}


def orientation_matrix(k, flip):
    """2x2 acting on (x, y) column vectors: optional mirror in x, then k quarter turns."""
    F = np.diag([-1.0, 1.0]) if flip else np.eye(2)
    c, s = [(1, 0), (0, 1), (-1, 0), (0, -1)][k]
    R = np.array([[c, -s], [s, c]], float)
    return R @ F


def best_shift(src, dst, bin_um):
    """Translation t maximizing the overlap of src + t with dst (both (n, 2) in um), by FFT
    cross-correlation of binned densities with zero padding (no wraparound). Returns
    (t, peak z-score)."""
    lo = np.minimum(src.min(0), dst.min(0)) - bin_um
    hi = np.maximum(src.max(0), dst.max(0)) + bin_um
    n = np.ceil((hi - lo) / bin_um).astype(int) + 1

    def grid(p):
        idx = np.floor((p - lo) / bin_um).astype(int)
        g = np.zeros((n[1], n[0]), np.float32)            # rows = y, cols = x
        np.add.at(g, (idx[:, 1], idx[:, 0]), 1.0)
        return g - g.mean()
    a, b = grid(src), grid(dst)
    shape = (2 * n[1], 2 * n[0])
    cc = np.fft.irfft2(np.fft.rfft2(b, shape) * np.conj(np.fft.rfft2(a, shape)), shape)
    pk = np.unravel_index(np.argmax(cc), cc.shape)
    sy, sx = [p - s if p > s // 2 else p for p, s in zip(pk, shape)]
    z = float((cc[pk] - cc.mean()) / cc.std())
    return np.array([sx, sy], float) * bin_um, z


def find_orientation(comet_um, xen_um, bin_um=20.0):
    """Best orientation and shift taking COMET nucleus positions (um, image axes) onto Xenium."""
    scores = {}
    for name, (k, f) in ORIENTATIONS.items():
        O = orientation_matrix(k, f)
        p = comet_um @ O.T
        t, z = best_shift(p, xen_um, bin_um)
        scores[name] = {"z": z, "shift_um": t.tolist()}
    best = max(scores, key=lambda n: scores[n]["z"])
    return best, scores


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", required=True, help="comet_fetch.py output (DAPI is channel 0)")
    ap.add_argument("--xenium", required=True)
    ap.add_argument("--name", required=True, help="tag for the output files, e.g. the COMET run number")
    ap.add_argument("--level", type=int, default=2, help="level to detect on and express --init at")
    ap.add_argument("--register-script", default=os.path.expanduser("~/register_nuclei.py"))
    ap.add_argument("--nucleus-um", type=float, default=8.0)
    ap.add_argument("--bin-um", type=float, default=20.0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    spec = importlib.util.spec_from_file_location("register_nuclei", args.register_script)
    rn = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rn)

    man = json.load(open(os.path.join(args.raw_dir, "manifest.json")))
    lv_have = min(int(k) for k in man["channels"]["0"] if os.path.exists(
        os.path.join(args.raw_dir, man["channels"]["0"][k]["file"])))
    e = man["channels"]["0"][str(lv_have)]
    H, W = e["shape"]
    mm = comet.open_level(os.path.join(args.raw_dir, e["file"]), 0, (H, W), tuple(e["tile"]))
    img = np.vstack([comet.tile_row(mm, ty, W) for ty in range(mm.shape[0])])[:H].astype(np.float32)
    for _ in range(args.level - lv_have):                 # exact 2x2 binning, as the pyramid does
        h, w = img.shape[0] // 2 * 2, img.shape[1] // 2 * 2
        img = img[:h, :w].reshape(h // 2, 2, w // 2, 2).mean((1, 3))
    um_px = man["full_um_per_px"] * 2 ** args.level
    print(f"DAPI at level {args.level}: {img.shape[0]} x {img.shape[1]} px, {um_px:.3f} um/px")
    import tifffile
    dapi_path = os.path.join(args.out, f"comet_{args.name}_dapi_L{args.level}.ome.tif")
    tifffile.imwrite(dapi_path, img.astype(np.uint16), ome=True,
                     metadata={"axes": "YX", "PhysicalSizeX": um_px, "PhysicalSizeY": um_px,
                               "Channel": {"Name": ["DAPI"]}})

    cpx = rn.detect_nuclei(img, um_px, nucleus_um=args.nucleus_um)
    print(f"{len(cpx):,} COMET nuclei detected")

    nb = os.path.join(args.xenium, "nucleus_boundaries.csv.gz")
    if not os.path.exists(nb):
        df = pd.read_parquet(os.path.join(args.xenium, "nucleus_boundaries.parquet"),
                             columns=["cell_id", "vertex_x", "vertex_y"])
        if df["cell_id"].dtype == object and len(df) and isinstance(df["cell_id"].iloc[0], bytes):
            df["cell_id"] = df["cell_id"].str.decode("ascii")
        df.to_csv(nb, index=False, compression="gzip")
        print(f"wrote {nb}")
    xen_um, src = rn.xenium_nuclei(args.xenium)
    xpx = rn.xenium_pixel_size(args.xenium)
    print(f"{len(xen_um):,} Xenium nuclei from {src}")

    best, scores = find_orientation(cpx * um_px, xen_um, args.bin_um)
    zs = sorted((s["z"] for s in scores.values()), reverse=True)
    k, f = ORIENTATIONS[best]
    O = orientation_matrix(k, f)
    t = np.array(scores[best]["shift_um"])
    for name, s in sorted(scores.items(), key=lambda kv: -kv[1]["z"]):
        print(f"  {name:12s} peak z {s['z']:7.1f}  shift {s['shift_um'][0]:9.0f}, {s['shift_um'][1]:9.0f} um")

    # COMET px at --level -> Xenium px
    A = np.eye(3)
    A[:2, :2] = O * (um_px / xpx)
    A[:2, 2] = t / xpx
    np.savetxt(os.path.join(args.out, f"init_{args.name}.csv"), A, delimiter=",")

    # overlap check: share of COMET nuclei with a Xenium nucleus within 6 um after the start
    from scipy.spatial import cKDTree
    moved = rn.apply(A, cpx) * xpx
    d, _ = cKDTree(xen_um).query(moved, k=1)
    in_field = d < 50
    report = {"orientation": best, "peak_z": scores, "margin_over_next": zs[0] - zs[1],
              "n_comet_nuclei": int(len(cpx)), "n_xenium_nuclei": int(len(xen_um)),
              "comet_nuclei_within_6um": float(np.mean(d[in_field] < 6)) if in_field.any() else 0.0,
              "comet_nuclei_over_tissue": float(np.mean(in_field)), "um_per_px": um_px, "level": args.level}
    with open(os.path.join(args.out, f"init_{args.name}.json"), "w") as fh:
        json.dump(report, fh, indent=1)
    print(f"orientation {best} (z margin over the next {report['margin_over_next']:.1f}); "
          f"{report['comet_nuclei_within_6um']:.0%} of COMET nuclei over tissue have a Xenium nucleus within 6 um")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rng = np.random.default_rng(0)
    fig, ax = plt.subplots(1, 2, figsize=(14, 7))
    for a, zoom in zip(ax, (False, True)):
        xs = xen_um[rng.choice(len(xen_um), min(60000, len(xen_um)), replace=False)]
        cs = moved[rng.choice(len(moved), min(60000, len(moved)), replace=False)]
        if zoom:
            c0 = np.median(moved, 0)
            sel = lambda p: p[(np.abs(p - c0) < 150).all(1)]   # noqa: E731
            xs, cs = sel(xen_um), sel(moved)
        a.scatter(xs[:, 0], xs[:, 1], s=2 if zoom else 0.3, c="0.6", label="Xenium nuclei")
        a.scatter(cs[:, 0], cs[:, 1], s=6 if zoom else 0.3, c="crimson", marker="+" if zoom else ".",
                  label="COMET nuclei, starting transform")
        a.set_aspect("equal")
        a.invert_yaxis()
        a.set_title("300 um window at the COMET field's center" if zoom else f"orientation {best}")
    ax[0].legend(markerscale=10, loc="upper right")
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, f"init_{args.name}.png"), dpi=110)


if __name__ == "__main__":
    main()
