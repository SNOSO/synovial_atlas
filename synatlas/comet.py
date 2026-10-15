"""COMET SeqIF on Xenium cells: read the image, register it, measure every cell.

Image. The COMET OME-TIFF is uncompressed and tiled, and each channel's tiles at one pyramid
level are stored back to back. So one level of one channel is a (tiles_y, tiles_x, tile, tile)
uint16 block at a fixed file offset, which is memory mapped here instead of decoded.

Coordinates. Xenium boundaries are in µm. COMET positions are pixel indices at the level read,
with pixel centers on integers. The pyramid halves by 2x2 binning, so a level-a index i is the
level-b index (i + 0.5) * 2**(a - b) - 0.5.

Registration. An affine from Xenium µm to COMET pixels is fitted to matched nucleus centroids.
A smooth displacement field is then fitted to what the affine leaves, in case the tissue deformed
between the two assays, and kept only if it cuts the spatially cross validated error by at least
5%. (On 100153F1S the coherent pattern in the similarity fit's residuals is absorbed by the
affine's anisotropic scale; the field gains under 1%, so the affine is used.)

Measurement. Each cell gets mean intensity in its Xenium cell polygon, its nucleus (inside the
cell), and an inner zone (cell pixels within inner_um of its own nucleus). Ring = inner minus
nucleus, outer = cell minus inner: the outer part of a nuclear expansion cell is where spill-over
from neighbors lands, so lining cells can be checked on the inner signal.

Background. COMET images each filter's background twice, before the first cycle and after the
final elution (the *_AF and *_End_AF background images; the end image is 1.33 to 1.49 times the
start), and comet_table.py interpolates between them to each marker's cycle. Its fitted and
weighted versions take a robust line or weight through the marker's anchor cells instead
(crossfit_line), fitted on one half of the tissue and applied to the other.
"""
import json
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd

from synatlas.scoring import huber_fit


# ----------------------------------------------------------------------------------- image

def jobfile_channels(path):
    """One row per image channel from a COMET jobfile.xml: index, name, filter, exposure, cycle."""
    root = ET.parse(path).getroot()
    rows = {}
    for cm in root.iter("CycleModels"):
        for meta in cm.findall("ChannelMeta"):
            ch, plane, priv = meta.find("Channel"), meta.find("Plane"), meta.find("ChannelPriv")
            c = int(plane.get("TheC"))
            if c == 0 and c in rows:
                continue                      # DAPI is reimaged every cycle; keep the first
            rows[c] = {"channel": c, "name": ch.get("Name"), "filter": priv.get("FluorescenceChannel"),
                       "exposure_ms": float(plane.get("ExposureTime")),
                       "led_ma": float(priv.get("LedCurrent")), "cycle": int(cm.get("Index"))}
    return pd.DataFrame([rows[c] for c in sorted(rows)])


# COMET channel name for each protein shared with the AMP CITE-seq panel (reference names)
SHARED = {"CD3": "huCD3-conc", "CD4": "CD4_50", "CD8a": "HuCD8_400", "CD14": "HuCD14",
          "CD20": "HuCD20_1000", "CD45(2D1)": "HuCD45_400 _CST", "CD56": "HuCD56 Carrier Free_1000",
          "CD68": "HuCD68(Johnson)", "HLA-DR": "HuHLADR", "CD31": "HuCD31_500"}


def pick_channels(chans, all_markers):
    """DAPI, the four autofluorescence images and the markers to measure, by jobfile name."""
    by_name = dict(zip(chans["name"], chans["channel"]))
    af = chans[chans["name"].str.contains("_AF")]
    if len(af) != 4:
        raise SystemExit(f"expected 4 autofluorescence channels, found {af['name'].tolist()}")
    if all_markers:
        markers = {n: n for n in chans["name"] if n != "DAPI" and "_AF" not in n}
    else:
        missing = [n for n in SHARED.values() if n not in by_name]
        if missing:
            raise SystemExit(f"channels {missing} not in the jobfile; it has {chans['name'].tolist()}")
        markers = dict(SHARED)
    return by_name["DAPI"], af, markers


def jobfile_elutions(path):
    """Elutions before each cycle's images, by cycle index, from a COMET jobfile's cycle types
    (CyclePriv): a staining and elution cycle elutes after its images, a single elution cycle (the
    end background) before them. In these runs a marker imaged at cycle k follows k - 1 elutions,
    and the end background 17."""
    cps = sorted(ET.parse(path).getroot().iter("CyclePriv"), key=lambda e: int(e.get("ID").split(":")[1]))
    if not cps:
        raise SystemExit(f"{path} lists no cycle types (CyclePriv), so its elutions cannot be counted")
    done, before = 0, []
    for cp in cps:
        before.append(done + (cp.get("Type") == "SingleElutionCycle"))
        done += cp.get("Type") in ("StainingElutionCycle", "SingleElutionCycle")
    return before


def af_for(chans, af, channel, elutions=None):
    """Weights (start AF channel, end AF channel, weight on end) for one marker channel: its cycle's
    place between the two background images, or with elutions (jobfile_elutions) its place by the
    elutions before each image."""
    row = chans.set_index("channel").loc[channel]
    f = af[af["filter"] == row["filter"]].sort_values("cycle")
    (c_start, k0), (c_end, k1) = f[["channel", "cycle"]].itertuples(index=False)
    k = int(row["cycle"])
    if elutions is not None:
        k0, k1, k = elutions[k0], elutions[k1], elutions[k]
    return int(c_start), int(c_end), float(np.clip((k - k0) / (k1 - k0), 0, 1))


def level_layout(tiff_path, channel, level):
    """(offset, shape, tile) of one channel's tiles at one level, read from the TIFF IFDs."""
    import tifffile
    with tifffile.TiffFile(tiff_path) as tf:
        page = tf.pages[channel]
        if level:
            tf.filehandle.seek(page.subifds[level - 1])
            page = tifffile.TiffPage(tf, index=(channel, level))
        off = np.asarray(page.dataoffsets, np.int64)
        cnt = np.asarray(page.databytecounts, np.int64)
        if page.compression != 1 or not np.all(off[1:] == off[:-1] + cnt[:-1]):
            raise ValueError(f"channel {channel} level {level}: tiles compressed or not contiguous")
        return int(off[0]), tuple(page.shape), (page.tilelength, page.tilewidth)


def open_level(path, offset, shape, tile):
    """Memory map one channel level as (tiles_y, tiles_x, tile_h, tile_w) uint16."""
    th, tw = tile
    ty, tx = -(-shape[0] // th), -(-shape[1] // tw)
    return np.memmap(path, dtype="<u2", mode="r", offset=offset, shape=(ty, tx, th, tw))


def tile_row(mm, ty, width):
    """Tile row ty of a mapped level as an (tile_h, width) array."""
    t = np.asarray(mm[ty])                                   # (tx, th, tw)
    return t.transpose(1, 0, 2).reshape(t.shape[1], -1)[:, :width]


def convert_level(idx, from_level, to_level):
    """Pixel index at one pyramid level to the same position at another."""
    return (np.asarray(idx, float) + 0.5) * 2.0 ** (from_level - to_level) - 0.5


# ---------------------------------------------------------------------------- registration

def fit_affine(src, dst):
    """Least squares 2x3 affine taking src (n, 2) to dst (n, 2)."""
    X = np.c_[src, np.ones(len(src))]
    sol, *_ = np.linalg.lstsq(X, dst, rcond=None)
    return sol.T


def apply_affine(M, pts):
    return pts @ M[:, :2].T + M[:, 2]


class Registration:
    """Xenium µm -> COMET pixel index: affine plus a smoothed residual displacement grid."""

    def __init__(self, M, origin=None, bin_um=None, field=None):
        self.M, self.origin, self.bin_um, self.field = M, origin, bin_um, field

    def __call__(self, xy_um):
        xy_um = np.asarray(xy_um, float)
        out = apply_affine(self.M, xy_um)
        if self.field is not None:
            from scipy.ndimage import map_coordinates
            g = ((xy_um - self.origin) / self.bin_um).T[::-1]          # (row=y, col=x) grid coords
            for k in range(2):
                out[:, k] += map_coordinates(self.field[k], g, order=1, mode="nearest")
        return out

    def to_json(self):
        d = {"affine": self.M.tolist()}
        if self.field is not None:
            d.update(origin=self.origin.tolist(), bin_um=self.bin_um, field=self.field.tolist())
        return d


def _smooth_field(xy, resid, origin, shape, bin_um, sigma):
    """Gaussian smoothed mean residual on a grid (normalized convolution, so sparse bins borrow
    from neighbors instead of reading as zero)."""
    from scipy.ndimage import gaussian_filter
    ij = np.rint((xy - origin) / bin_um).astype(int)
    ok = (ij[:, 0] >= 0) & (ij[:, 0] < shape[1]) & (ij[:, 1] >= 0) & (ij[:, 1] < shape[0])
    flat = ij[ok, 1] * shape[1] + ij[ok, 0]
    n = np.bincount(flat, minlength=shape[0] * shape[1]).reshape(shape).astype(float)
    wn = gaussian_filter(n, sigma, mode="constant")
    field = np.zeros((2,) + shape)
    for k in range(2):
        s = np.bincount(flat, resid[ok, k], minlength=n.size).reshape(shape)
        field[k] = gaussian_filter(s, sigma, mode="constant") / np.maximum(wn, 1e-9)
    return field


def fit_registration(xen_um, comet_px, bin_um=200.0, sigmas=(0.75, 1.5, 3.0), block_um=1000.0,
                     n_folds=5, trim=3.0, min_gain=0.05, seed=0):
    """Fit affine + displacement field to matched points and cross validate both by spatial
    blocks. Returns (Registration, report). comet_px is in the pixel units the field should use.
    """
    xen_um, comet_px = np.asarray(xen_um, float), np.asarray(comet_px, float)

    def robust_affine(a, b):
        keep = np.ones(len(a), bool)
        for _ in range(3):                      # drop gross mismatches, refit
            M = fit_affine(a[keep], b[keep])
            r = np.hypot(*(apply_affine(M, a) - b).T)
            keep = r <= trim * np.median(r[keep]) * 1.4826 + 1e-9
        return M, keep

    origin = xen_um.min(0)                      # grid point (0, 0); bins are centered on grid points
    shape = tuple((np.ceil((xen_um.max(0) - origin) / bin_um).astype(int) + 1)[::-1])  # (rows, cols)

    def predict(M, field, pts):
        return Registration(M, origin, bin_um, field)(pts) if field is not None else apply_affine(M, pts)

    blocks = np.floor((xen_um - origin) / block_um).astype(int)
    bid = blocks[:, 0] * 100003 + blocks[:, 1]
    ub = np.unique(bid)
    fold_of_block = np.random.default_rng(seed).permutation(len(ub)) % n_folds
    fold = fold_of_block[np.searchsorted(ub, bid)]

    cv = {"affine": []}
    cv.update({f"field_sigma{s}": [] for s in sigmas})
    for f in range(n_folds):
        tr, te = fold != f, fold == f
        M, keep = robust_affine(xen_um[tr], comet_px[tr])
        a_tr, b_tr = xen_um[tr][keep], comet_px[tr][keep]
        res_tr = b_tr - apply_affine(M, a_tr)
        cv["affine"].append(np.hypot(*(apply_affine(M, xen_um[te]) - comet_px[te]).T))
        for s in sigmas:
            fld = _smooth_field(a_tr, res_tr, origin, shape, bin_um, s)
            cv[f"field_sigma{s}"].append(np.hypot(*(predict(M, fld, xen_um[te]) - comet_px[te]).T))
    summary = {}
    for k, v in cv.items():
        r = np.concatenate(v)
        summary[k] = {"median": float(np.median(r)), "rms_trimmed": float(np.sqrt(np.mean(
            np.minimum(r, np.quantile(r, 0.99)) ** 2))), "p90": float(np.quantile(r, 0.9))}
    best = min(sigmas, key=lambda s: summary[f"field_sigma{s}"]["rms_trimmed"])
    use_field = summary[f"field_sigma{best}"]["rms_trimmed"] < (1 - min_gain) * summary["affine"]["rms_trimmed"]

    M, keep = robust_affine(xen_um, comet_px)
    field = None
    if use_field:
        res = comet_px[keep] - apply_affine(M, xen_um[keep])
        field = _smooth_field(xen_um[keep], res, origin, shape, bin_um, best)
    reg = Registration(M, origin, bin_um, field)
    report = {"n_matches": int(len(xen_um)), "n_kept_by_trim": int(keep.sum()), "bin_um": bin_um,
              "cv_block_um": block_um, "cv_folds": n_folds, "cv_error_px": summary,
              "field_used": bool(use_field), "field_sigma_bins": best if use_field else None}
    return reg, report


# ---------------------------------------------------------------------------- polygons

def read_boundaries(path):
    """Xenium boundary parquet -> (cell ids, vertex xy in µm, start, end per cell)."""
    df = pd.read_parquet(path, columns=["cell_id", "vertex_x", "vertex_y"])
    ids = df["cell_id"].to_numpy()
    if ids.dtype == object and len(ids) and isinstance(ids[0], bytes):
        ids = np.char.decode(ids.astype("S"), "ascii")
    ids = np.asarray(ids).astype(str)
    change = np.flatnonzero(ids[1:] != ids[:-1]) + 1
    starts = np.r_[0, change]
    ends = np.r_[change, len(ids)]
    uid = ids[starts]
    if len(np.unique(uid)) != len(uid):
        raise ValueError(f"{path}: vertices of a cell are not contiguous")
    return uid, df[["vertex_x", "vertex_y"]].to_numpy(float), starts, ends


def polygon_area(xy, starts, ends):
    """Shoelace area per polygon (units of xy squared)."""
    x, y = xy[:, 0], xy[:, 1]
    nxt = np.arange(1, len(xy) + 1)
    nxt[ends - 1] = starts                                  # wrap each polygon onto its start
    cross = x * y[nxt] - x[nxt] * y
    return np.abs(np.add.reduceat(cross, starts)) / 2.0


# ----------------------------------------------------------------------------- measuring

def measure(cell_xy, cell_se, nuc_xy, nuc_se, nuc_owner, n_cells, read_row, n_channels,
            height, width, tile_h, inner_px=0.0, log=print):
    """Sum intensities per cell over cell, nucleus and inner-zone pixels, one tile row at a time.

    cell_xy / nuc_xy: vertices in pixel indices of the level read (x = column, y = row);
    *_se: (starts, ends) per polygon; nuc_owner: the cell index each nucleus belongs to;
    read_row(ty) -> (n_channels, rows, width) array for tile row ty.
    Returns dict of counts (n_cells,) and sums (n_cells, n_channels) per compartment, plus
    the count of each cell's pixels where some channel reads 0 (not imaged in every cycle).
    """
    from scipy.ndimage import distance_transform_edt
    from skimage.draw import polygon as draw_polygon

    def bounds(xy, se):
        s, e = se
        y = xy[:, 1]
        return np.minimum.reduceat(y, s), np.maximum.reduceat(y, s)

    cy0, cy1 = bounds(cell_xy, cell_se)
    ny0, ny1 = bounds(nuc_xy, nuc_se)
    halo = int(np.ceil(inner_px)) + 2
    N = n_cells + 1
    out = {k: np.zeros(N) for k in ("n_cell", "n_nucleus", "n_inner", "n_zero")}
    out.update({k: np.zeros((N, n_channels)) for k in ("s_cell", "s_nucleus", "s_inner")})
    n_rows = -(-height // tile_h)
    for ty in range(n_rows):
        y0, y1 = ty * tile_h, min((ty + 1) * tile_h, height)
        e0, e1 = max(y0 - halo, 0), min(y1 + halo, height)
        Lc = np.zeros((e1 - e0, width), np.int32)
        Ln = np.zeros_like(Lc)
        for L, xy, se, lo, hi, lab in ((Lc, cell_xy, cell_se, cy0, cy1, np.arange(n_cells)),
                                       (Ln, nuc_xy, nuc_se, ny0, ny1, nuc_owner)):
            for i in np.flatnonzero((hi >= e0 - 1) & (lo <= e1)):
                p = xy[se[0][i]:se[1][i]]
                rr, cc = draw_polygon(p[:, 1] - e0, p[:, 0], shape=L.shape)
                L[rr, cc] = lab[i] + 1
        nuc = (Ln > 0) & (Ln == Lc)
        if inner_px > 0 and nuc.any():
            dist, (iy, ix) = distance_transform_edt(~nuc, return_indices=True)
            inner = (Lc > 0) & (dist <= inner_px) & (Ln[iy, ix] == Lc) & nuc[iy, ix]
            del dist, iy, ix
        else:
            inner = nuc.copy()
        c0, c1 = y0 - e0, y1 - e0
        lc = Lc[c0:c1].ravel()
        ln = np.where(nuc[c0:c1], Lc[c0:c1], 0).ravel()
        li = np.where(inner[c0:c1], Lc[c0:c1], 0).ravel()
        out["n_cell"] += np.bincount(lc, minlength=N)
        out["n_nucleus"] += np.bincount(ln, minlength=N)
        out["n_inner"] += np.bincount(li, minlength=N)
        img = read_row(ty)[:, : y1 - y0]
        zero = (img == 0).any(axis=0).ravel()
        out["n_zero"] += np.bincount(lc, zero, minlength=N)
        for k in range(n_channels):
            w = img[k].ravel().astype(np.float64)
            out["s_cell"][:, k] += np.bincount(lc, w, minlength=N)
            out["s_nucleus"][:, k] += np.bincount(ln, w, minlength=N)
            out["s_inner"][:, k] += np.bincount(li, w, minlength=N)
        if ty % 5 == 0 or ty == n_rows - 1:
            log(f"tile row {ty + 1} of {n_rows}")
    return {k: v[1:] for k, v in out.items()}


def compartment_means(m):
    """Mean per cell and channel for cell, nucleus, ring (inner minus nucleus), outer (cell minus
    inner) and inner, from measure()'s sums. NaN where a compartment has no pixels."""
    def mean(s, n):
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(n[:, None] > 0, s / n[:, None], np.nan)
    return {"cell": mean(m["s_cell"], m["n_cell"]),
            "nucleus": mean(m["s_nucleus"], m["n_nucleus"]),
            "inner": mean(m["s_inner"], m["n_inner"]),
            "ring": mean(m["s_inner"] - m["s_nucleus"], m["n_inner"] - m["n_nucleus"]),
            "outer": mean(m["s_cell"] - m["s_inner"], m["n_cell"] - m["n_inner"])}


# ------------------------------------------------------------------------ autofluorescence

PARTS = ("cell", "nucleus", "ring", "outer")


def checkerboard_half(xy_um, block_um=1000.0):
    """0 or 1 for each cell: square blocks of block_um alternate between the two halves of the
    tissue like the squares of a checkerboard."""
    b = np.floor(np.asarray(xy_um, float) / block_um).astype(np.int64)
    return (b[:, 0] + b[:, 1]) % 2


def crossfit_line(x, y, fit_on, half):
    """Robust line y = a + b x (scoring.huber_fit) fitted in the fit_on cells of each half and
    applied to the other: every cell's intercept and slope come from the half it is not in.
    Returns (a per cell, b per cell, {h: (a, b) applied to half h, fitted on half 1 - h})."""
    x, y, half = np.asarray(x, float), np.asarray(y, float), np.asarray(half)
    a, b, lines = np.full(len(x), np.nan), np.full(len(x), np.nan), {}
    for h in (0, 1):
        lines[h] = huber_fit(x[fit_on & (half != h)], y[fit_on & (half != h)])
        a[half == h], b[half == h] = lines[h]
    return a, b, lines


def write_json(obj, path):
    with open(path, "w") as f:
        json.dump(obj, f, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
