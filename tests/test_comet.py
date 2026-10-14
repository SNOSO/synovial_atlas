"""COMET measurement: compartments on a synthetic image, tile reassembly, registration, jobfile."""
import os
import sys
import textwrap

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from synatlas import comet  # noqa: E402


def square(x0, y0, x1, y1):
    """Closed square polygon on half-integer coordinates, so it holds pixel centers x0..x1."""
    return np.array([[x0 - .5, y0 - .5], [x1 + .5, y0 - .5], [x1 + .5, y1 + .5], [x0 - .5, y1 + .5],
                     [x0 - .5, y0 - .5]])


def concat(polys):
    lens = np.array([len(p) for p in polys])
    ends = np.cumsum(lens)
    return np.vstack(polys), (ends - lens, ends)


def brute_force(cells, nuclei, inner_px, img):
    """Expected sums from explicit pixel sets (cells and nuclei given as inclusive boxes)."""
    H, W = img.shape[1:]
    yy, xx = np.mgrid[:H, :W]
    out = []
    for (cx0, cy0, cx1, cy1), (nx0, ny0, nx1, ny1) in zip(cells, nuclei):
        cell = (xx >= cx0) & (xx <= cx1) & (yy >= cy0) & (yy <= cy1)
        nuc = cell & (xx >= nx0) & (xx <= nx1) & (yy >= ny0) & (yy <= ny1)
        ny, nx = np.nonzero(nuc)
        d = np.sqrt((yy[..., None] - ny) ** 2 + (xx[..., None] - nx) ** 2).min(-1)
        inner = cell & (d <= inner_px)
        out.append({k: (m.sum(), img[:, m].sum(1)) for k, m in
                    (("cell", cell), ("nucleus", nuc), ("inner", inner))})
    return out


@pytest.mark.parametrize("inner_px", [0.0, 2.0, 3.5])
def test_measure_matches_brute_force_across_tile_rows(inner_px):
    rng = np.random.default_rng(0)
    H, W, T = 70, 96, 32                                 # three tile rows, the last one partial
    img = rng.integers(0, 1000, size=(2, H, W)).astype(np.uint16)
    cells = [(10, 10, 40, 40), (50, 20, 80, 55), (5, 50, 30, 69)]   # the second straddles rows 31/32
    nuclei = [(20, 20, 30, 30), (60, 28, 70, 40), (12, 58, 20, 64)]
    cxy, cse = concat([square(*b) for b in cells])
    nxy, nse = concat([square(*b) for b in nuclei])
    pad = np.zeros((2, 3 * T, W), np.uint16)
    pad[:, :H] = img
    m = comet.measure(cxy, cse, nxy, nse, np.arange(3), 3,
                      lambda ty: pad[:, ty * T:(ty + 1) * T], 2, H, W, T, inner_px=inner_px, log=lambda s: None)
    for i, exp in enumerate(brute_force(cells, nuclei, inner_px, img.astype(float))):
        for part in ("cell", "nucleus", "inner"):
            assert m[f"n_{part}"][i] == exp[part][0], (i, part)
            np.testing.assert_allclose(m[f"s_{part}"][i], exp[part][1])
    means = comet.compartment_means(m)
    ring_n = m["n_inner"] - m["n_nucleus"]
    if inner_px == 0:
        assert (ring_n == 0).all() and np.isnan(means["ring"]).all()
    else:
        assert (ring_n > 0).all()
    np.testing.assert_allclose(means["outer"] * (m["n_cell"] - m["n_inner"])[:, None]
                               + means["inner"] * m["n_inner"][:, None], m["s_cell"])


def test_tile_row_reassembles_the_image(tmp_path):
    rng = np.random.default_rng(1)
    H, W, T = 70, 100, 32
    img = rng.integers(0, 65535, size=(H, W)).astype("<u2")
    ty, tx = -(-H // T), -(-W // T)
    padded = np.zeros((ty * T, tx * T), "<u2")
    padded[:H, :W] = img
    tiles = padded.reshape(ty, T, tx, T).transpose(0, 2, 1, 3)
    path = tmp_path / "level.raw"
    path.write_bytes(b"x" * 16 + tiles.tobytes())   # 16 bytes of header before the tiles
    mm = comet.open_level(str(path), 16, (H, W), (T, T))
    back = np.vstack([comet.tile_row(mm, r, W) for r in range(ty)])[:H]
    np.testing.assert_array_equal(back, img)


def test_convert_level_round_trip_and_binning():
    # level 2 pixel 3 covers full resolution pixels 12..15, centered at 13.5
    assert comet.convert_level([3.0], 2, 0)[0] == 13.5
    x = np.array([0.0, 7.25, 1000.5])
    np.testing.assert_allclose(comet.convert_level(comet.convert_level(x, 2, 1), 1, 2), x)


def test_registration_recovers_affine_and_deformation():
    rng = np.random.default_rng(2)
    xen = rng.uniform(0, 6000, size=(40000, 2))
    M = np.array([[1.79, -0.01, 120.0], [0.012, 1.785, -40.0]])

    def warp(p):                                          # smooth deformation, up to ~3 px
        return np.c_[3 * np.sin(p[:, 0] / 1800), 2.5 * np.cos(p[:, 1] / 1500)]

    true = comet.apply_affine(M, xen) + warp(xen)
    obs = true + rng.normal(0, 0.5, size=true.shape)
    obs[:200] += rng.uniform(-40, 40, size=(200, 2))      # a few mismatched nuclei
    reg, rep = comet.fit_registration(xen, obs)
    assert rep["field_used"]
    err = rep["cv_error_px"]
    best = f"field_sigma{rep['field_sigma_bins']}"
    assert err[best]["rms_trimmed"] < 0.6 * err["affine"]["rms_trimmed"]
    new = rng.uniform(500, 5500, size=(2000, 2))
    resid = reg(new) - (comet.apply_affine(M, new) + warp(new))
    assert np.sqrt((resid ** 2).sum(1).mean()) < 0.5


def test_jobfile_channels_and_autofluorescence_weights(tmp_path):
    def cycle(i, chans):
        metas = "".join(
            f'<ChannelMeta><Channel Name="{n}" /><Plane ExposureTime="{e}" TheC="{c}" />'
            f'<ChannelPriv FluorescenceChannel="{f}" LedCurrent="1" /></ChannelMeta>'
            for c, n, f, e in chans)
        return f'<CycleModels Index="{i}">{metas}</CycleModels>'
    xml = "<Job>" + cycle(0, [(0, "DAPI", "DAPI", 25), (1, "TRITC_AF", "TRITC", 250), (2, "Cy5_AF", "Cy5", 400)]) \
        + cycle(1, [(0, "DAPI", "DAPI", 25), (3, "HuHLADR", "TRITC", 250), (4, "huCD3-conc", "Cy5", 400)]) \
        + cycle(4, [(0, "DAPI", "DAPI", 25), (5, "TRITC_End_AF", "TRITC", 250), (6, "Cy5_End_AF", "Cy5", 400)]) \
        + "</Job>"
    path = tmp_path / "jobfile.xml"
    path.write_text(textwrap.dedent(xml))
    chans = comet.jobfile_channels(str(path))
    assert chans["channel"].tolist() == list(range(7))
    assert chans.set_index("name").loc["huCD3-conc", "filter"] == "Cy5"
    dapi, af, markers = comet.pick_channels(chans, all_markers=True)
    assert dapi == 0 and len(af) == 4 and set(markers) == {"HuHLADR", "huCD3-conc"}
    assert comet.af_for(chans, af, 4) == (2, 6, 0.25)       # Cy5 marker in cycle 1 of 4
    assert comet.af_for(chans, af, 3) == (1, 5, 0.25)
    with pytest.raises(SystemExit):
        comet.pick_channels(chans, all_markers=False)        # the shared 10 are not all here


def test_polygon_area():
    xy, (s, e) = concat([square(0, 0, 9, 9), square(5, 5, 6, 8)])
    np.testing.assert_allclose(comet.polygon_area(xy, s, e), [100.0, 8.0])


def test_gate_block_statistics_give_spearman():
    """The gate's Spearman from per block sums equals scipy's, and a block bootstrap draw that
    keeps every block once reproduces it."""
    import importlib.util
    from scipy.stats import rankdata, spearmanr
    spec = importlib.util.spec_from_file_location(
        "comet_gate", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "phase2", "comet_gate.py"))
    gate = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gate)
    rng = np.random.default_rng(4)
    x = rng.normal(size=3000)
    y = 0.4 * x + rng.normal(size=3000)
    y[:500] = 0.0                                          # ties, as COMET has at its floor
    blk = rng.integers(0, 37, 3000)
    s = gate.block_stats(rankdata(x), rankdata(y), blk, 37)
    assert gate.corr(s.sum(axis=1)) == pytest.approx(spearmanr(x, y).statistic)
    assert gate.corr(s @ np.ones(37)) == pytest.approx(spearmanr(x, y).statistic)


@pytest.mark.parametrize("k,flip", [(0, False), (1, False), (2, True), (3, True)])
def test_init_alignment_recovers_orientation_and_shift(k, flip):
    """A COMET-like point set in its own image axes, rotated, flipped and shifted onto a Xenium-like
    set that also covers tissue COMET did not image: the search finds the orientation and shift."""
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "comet_init_alignment",
        os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "phase2", "comet_init_alignment.py"))
    ia = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ia)
    rng = np.random.default_rng(5)
    xen = rng.uniform(0, 6000, size=(40000, 2))
    xen = xen[(xen[:, 0] - 3000) ** 2 / 2.5e6 + (xen[:, 1] - 3000) ** 2 / 6e6 < 1]    # an irregular tissue
    shift = np.array([1234.0, -567.0])
    O = ia.orientation_matrix(k, flip)
    covered = xen[xen[:, 1] < 3500]                                          # COMET sees part of it
    comet_um = (covered - shift) @ O                                         # O orthogonal: inverse = O.T
    comet_um += rng.normal(0, 1.0, comet_um.shape)
    best, scores = ia.find_orientation(comet_um, xen, bin_um=20.0)
    assert ia.ORIENTATIONS[best] == (k, flip)
    np.testing.assert_allclose(scores[best]["shift_um"], shift, atol=25)


def test_lineage_auc_is_rank_based_and_ignores_other_labels():
    from synatlas import scoring as cv
    lin = np.array(["T / NK"] * 4 + ["Stromal"] * 4 + ["Proliferating"] * 3)
    v = np.array([5, 6, 7, 1, 0, 0, 2, 3, 100, 100, 100], float)
    auc, n_pos, n_neg = cv.lineage_auc(np.repeat(v, 10), np.repeat(lin, 10), ["T / NK"])
    # pairs (T/NK > stromal) over 16: 5,6,7 beat all 4 (12), 1 beats the two zeros (2) -> 14/16
    assert (n_pos, n_neg) == (40, 40) and auc == pytest.approx(14 / 16)
    # a monotone transform plus a shared background leaves it unchanged
    auc2, _, _ = cv.lineage_auc(np.log1p(np.repeat(v, 10) + 75), np.repeat(lin, 10), ["T / NK"])
    assert auc2 == pytest.approx(auc)


def test_block_bootstrap_auc_is_exact():
    """Each draw equals the AUC of the data with every cell repeated as often as its block was drawn."""
    from synatlas import scoring as cv
    rng = np.random.default_rng(6)
    n = 3000
    v = np.round(rng.normal(size=n), 1)                 # rounded, so there are ties
    blocks = rng.integers(0, 9, n)
    pos = rng.random(n) < 0.3
    v[pos] += 0.7
    neg = ~pos
    W = np.vstack([np.ones(9, int), rng.integers(0, 3, 9), rng.integers(0, 4, 9)])
    W[1:, 0] = np.maximum(W[1:, 0], 1)                  # keep both groups present
    got = cv.block_bootstrap_auc(v, pos, neg, blocks, W)
    for d in range(len(W)):
        rep = np.repeat(np.arange(n), W[d][blocks])
        exp, _, _ = cv.mask_auc(v[rep], pos[rep], neg[rep])
        assert got[d] == pytest.approx(exp, rel=1e-5)


def test_huber_fit_ignores_positive_cells_among_negatives():
    """The autofluorescence fit: a straight line through negative cells, unmoved by the 8% of them
    that express the marker after all (OLS would lift the intercept)."""
    from synatlas.scoring import huber_fit
    rng = np.random.default_rng(7)
    af = rng.uniform(300, 900, 50000)
    raw = 40 + 0.85 * af + rng.normal(0, 15, af.size)
    raw[:4000] += rng.uniform(100, 800, 4000)
    a, b = huber_fit(af, raw)
    assert b == pytest.approx(0.85, abs=0.01) and a == pytest.approx(40, abs=6)
