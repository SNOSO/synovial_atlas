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
    types = ["AutoFluorescenceCycle", "StainingElutionCycle", "StainingElutionCycle", "StainingCycle", "SingleElutionCycle"]
    xml = "<Job>" + "".join(f'<CyclePriv ID="CyclePriv:{i}" Type="{t}" />' for i, t in enumerate(types)) \
        + cycle(0, [(0, "DAPI", "DAPI", 25), (1, "TRITC_AF", "TRITC", 250), (2, "Cy5_AF", "Cy5", 400)]) \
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
    elutions = comet.jobfile_elutions(str(path))
    assert elutions == [0, 0, 1, 2, 3]                       # the end cycle elutes before its images
    assert comet.af_for(chans, af, 4, elutions=elutions) == (2, 6, 0.0)   # no elution before cycle 1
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


def test_crossfit_line_corrects_each_half_with_the_line_of_the_other():
    blocks = np.array([[500.0, 500], [1500, 500], [1500, 1500], [-10, 0]])
    assert comet.checkerboard_half(blocks, 1000.0).tolist() == [0, 1, 0, 1]
    rng = np.random.default_rng(11)
    xy = rng.uniform(0, 4000, size=(40000, 2))
    half = comet.checkerboard_half(xy, 1000.0)
    af = rng.uniform(300, 900, len(xy))
    truth = {0: (30.0, 1.10), 1: (10.0, 1.25)}            # a different line in each half
    raw = np.empty(len(xy))
    for h, (a, b) in truth.items():
        raw[half == h] = a + b * af[half == h] + rng.normal(0, 10, (half == h).sum())
    fit_on = rng.random(len(xy)) < 0.5
    a_cell, b_cell, lines = comet.crossfit_line(af, raw, fit_on, half)
    for h in (0, 1):                                      # half h gets the line fitted on half 1 - h
        assert lines[h][1] == pytest.approx(truth[1 - h][1], abs=0.01)
        assert lines[h][0] == pytest.approx(truth[1 - h][0], abs=6)
        assert (a_cell[half == h] == lines[h][0]).all() and (b_cell[half == h] == lines[h][1]).all()


def test_anchor_negatives_are_the_calibrations():
    import pandas as pd
    from synatlas.scoring import anchor_negatives, negative_types
    assert negative_types("HLA-DR") == ["T cell", "NK"]                  # comet_markers.json's override
    assert "Fibroblast" in negative_types("CD3") and "T cell" not in negative_types("CD3")
    assert negative_types("not a protein") == []
    cells = pd.DataFrame({"pred_cell_type": ["T cell", "NK", "Myeloid", "T cell", "T cell", None],
                          "agree_cell_type": [0.9, 0.8, 0.95, 0.5, 0.9, np.nan],
                          "xenium_transcript_counts": [150, 100, 300, 200, 99, 500]})
    m, neg = anchor_negatives(cells, "HLA-DR")
    assert m.tolist() == [True, True, False, False, False, False] and neg == ["T cell", "NK"]


def _write_level(path, img, T):
    """One channel level as comet_fetch.py copies it: tiles back to back."""
    H, W = img.shape
    ty, tx = -(-H // T), -(-W // T)
    padded = np.zeros((ty * T, tx * T), "<u2")
    padded[:H, :W] = img
    path.write_bytes(padded.reshape(ty, T, tx, T).transpose(0, 2, 1, 3).tobytes())


def _write_boundaries(path, ids, boxes):
    import pandas as pd
    xy, _ = concat([square(*b) for b in boxes])
    pd.DataFrame({"cell_id": np.repeat(ids, 5), "vertex_x": xy[:, 0], "vertex_y": xy[:, 1]}).to_parquet(path)


def test_comet_table_autofluorescence_corrections(tmp_path):
    """comet_table.py on a synthetic slide where every marker reads a + b x its interpolated
    autofluorescence: the default run subtracts the interpolation; the fitted run (files with _affit)
    measures the same raw values, recovers each line in the anchor cells, corrects each half of the
    checkerboard with the other half's line, and removes the offset in the nucleus too; the start
    image run (_afstart) subtracts the start image, and --af-columns writes both images, from which
    the default run's interpolation is (1 - w) start + w end; the end run (_afend) subtracts the end
    image from cycle 8 on; the weighted run (_afweighted) subtracts start + w (end - start) with each
    half's w fitted on the other half; the elution run (_afelution) interpolates by elutions, (k - 1) / 17."""
    import json
    import subprocess
    import pandas as pd
    from synatlas.scoring import anchor_negatives
    rng = np.random.default_rng(5)
    H = W = 256
    T = 64
    markers = [("HuHLADR", "TRITC", 1), ("HuCD56 Carrier Free_1000", "TRITC", 3), ("CD4_50", "TRITC", 4),
               ("HuCD31_500", "TRITC", 8), ("HuCD20_1000", "Cy5", 11), ("HuCD14", "TRITC", 12),
               ("HuCD8_400", "Cy5", 12), ("huCD3-conc", "Cy5", 13), ("HuCD45_400 _CST", "TRITC", 14),
               ("HuCD68(Johnson)", "Cy5", 14)]
    chans = [("DAPI", "DAPI", 0), ("TRITC_AF", "TRITC", 0), ("Cy5_AF", "Cy5", 0)] + markers \
        + [("TRITC_End_AF", "TRITC", 18), ("Cy5_End_AF", "Cy5", 18)]
    cycles = {}
    for c, (n, f, k) in enumerate(chans):
        cycles.setdefault(k, []).append(
            f'<ChannelMeta><Channel Name="{n}" /><Plane ExposureTime="250" TheC="{c}" />'
            f'<ChannelPriv FluorescenceChannel="{f}" LedCurrent="1" /></ChannelMeta>')
    types = ["AutoFluorescenceCycle"] + ["StainingElutionCycle"] * 16 + ["StainingCycle", "SingleElutionCycle"]
    (tmp_path / "jobfile.xml").write_text("<Job>" + "".join(f'<CyclePriv ID="CyclePriv:{i}" Type="{t}" />'
                                                            for i, t in enumerate(types)) + "".join(
        f'<CycleModels Index="{k}">{"".join(v)}</CycleModels>' for k, v in sorted(cycles.items())) + "</Job>")

    yy, xx = np.mgrid[:H, :W].astype(float)
    start = {"TRITC": 300 + 300 * xx / W + 100 * yy / H, "Cy5": 250 + 150 * xx / W + 250 * yy / H}
    end = {f: 0.7 * s + 20 for f, s in start.items()}
    raw_dir = tmp_path / "comet_level1"
    raw_dir.mkdir()
    manifest, truth = {"full_um_per_px": 0.5, "channels": {}}, {}
    for c, (n, f, k) in enumerate(chans):
        if n == "DAPI":
            img = np.full((H, W), 200.0)
        elif n.endswith("_AF"):
            img = end[f] if "_End_" in n else start[f]
        else:
            truth[n] = (10.0 + 4 * c, 1.02 + 0.02 * c)
            img = truth[n][0] + truth[n][1] * ((1 - k / 18) * start[f] + k / 18 * end[f])
        _write_level(raw_dir / f"ch{c:02d}_L1.raw", np.clip(np.round(img + rng.normal(0, 4, (H, W))), 1, None)
                     .astype("<u2"), T)
        manifest["channels"][str(c)] = {"1": {"file": f"ch{c:02d}_L1.raw", "shape": [H, W], "tile": [T, T]}}
    (raw_dir / "manifest.json").write_text(json.dumps(manifest))

    ids = [f"c{gy:02d}{gx:02d}" for gy in range(32) for gx in range(32)]     # 7 x 7 px cells, 3 x 3 nuclei
    corners = [(8 * gx, 8 * gy) for gy in range(32) for gx in range(32)]
    xen = tmp_path / "xenium"
    xen.mkdir()
    _write_boundaries(xen / "cell_boundaries.parquet", ids, [(x, y, x + 6, y + 6) for x, y in corners])
    _write_boundaries(xen / "nucleus_boundaries.parquet", ids, [(x + 2, y + 2, x + 4, y + 4) for x, y in corners])
    pts = rng.uniform(0, 5000, size=(4000, 2))                                 # 1 µm = 1 px at level 1
    pd.DataFrame({"fixedX": pts[:, 0], "fixedY": pts[:, 1], "alignmentX": pts[:, 0] + rng.normal(0, 0.05, 4000),
                  "alignmentY": pts[:, 1] + rng.normal(0, 0.05, 4000)}).to_csv(tmp_path / "matches.csv", index=False)
    i = np.arange(len(ids))
    pd.DataFrame({"cell_id": ids, "pred_cell_type": np.where(i % 2 == 0, "Fibroblast", "NK"),
                  "agree_cell_type": np.where(i % 10 == 3, 0.5, 0.9),
                  "xenium_transcript_counts": 200}).to_parquet(tmp_path / "labels.parquet")

    script = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "phase2", "comet_table.py")
    out = tmp_path / "out"
    base = [sys.executable, script, "--name", "S", "--xenium", str(xen), "--jobfile", str(tmp_path / "jobfile.xml"),
            "--raw-dir", str(raw_dir), "--level", "1", "--matches", str(tmp_path / "matches.csv"),
            "--matches-level", "1", "--xenium-um-per-px", "1", "--out", str(out)]
    for extra in ([], ["--af-correction", "fitted", "--labels", str(tmp_path / "labels.parquet"), "--fit-block-um", "64"],
                  ["--af-correction", "start", "--af-columns"], ["--af-correction", "end"],
                  ["--af-correction", "weighted", "--labels", str(tmp_path / "labels.parquet"), "--fit-block-um", "64"],
                  ["--af-correction", "elution"]):
        r = subprocess.run(base + extra, capture_output=True, text=True)
        assert r.returncode == 0, r.stdout + r.stderr

    d0, d1 = pd.read_parquet(out / "S_comet_registered.parquet"), pd.read_parquet(out / "S_comet_registered_affit.parquet")
    r0, r1 = json.load(open(out / "comet_report.json")), json.load(open(out / "comet_report_affit.json"))
    assert (out / "registration_affit.json").exists() and (out / "S_comet_cell_status_affit.parquet").exists()
    assert r0["af_correction"] == "interpolated" and "af_fit" not in r0 and r1["af_correction"] == "fitted"
    assert not any(c.endswith("_af_interp") for c in d0.columns)               # default output as before
    assert len(d0) == len(d1) == 1024 and (d0["cell_id"] == d1["cell_id"]).all()
    half = comet.checkerboard_half(d1[["x", "y"]].to_numpy(float), 64.0)
    assert np.bincount(half).tolist() == [512, 512] and r1["af_fit"]["kept_cells_by_half"] == [512, 512]
    lab = pd.read_parquet(tmp_path / "labels.parquet").set_index("cell_id").loc[d1["cell_id"]]
    for prot, cname in comet.SHARED.items():
        col = f"comet_{prot}"
        np.testing.assert_array_equal(d1[f"{col}_raw"], d0[f"{col}_raw"])              # same measurement
        np.testing.assert_array_equal(d1[f"{col}_af_interp"], d0[f"{col}_af"])         # same interpolation
        np.testing.assert_array_equal(d0[col], np.maximum(d0[f"{col}_raw"] - d0[f"{col}_af"], 0))
        np.testing.assert_array_equal(d1[col], np.maximum(d1[f"{col}_raw"] - d1[f"{col}_af"], 0))
        fit = r1["autofluorescence"][prot]["fit"]
        anchors, _ = anchor_negatives(lab, prot)
        assert fit["n_anchor_cells"] == anchors.sum() == sum(fit["n_anchor_cells_by_half"])
        for h in (0, 1):
            line = fit[f"line_applied_to_half_{h}"]
            assert line["slope"] == pytest.approx(truth[cname][1], abs=0.01)
            assert line["intercept"] == pytest.approx(truth[cname][0], abs=5)
            np.testing.assert_allclose(d1[f"{col}_af"][half == h],
                                       line["intercept"] + line["slope"] * d1[f"{col}_af_interp"][half == h])
        # the interpolation leaves a + (b - 1) x autofluorescence in the anchors' nuclei; the line removes it
        assert np.median(d1[f"{col}_nucleus"][anchors]) < 2 and np.median(d0[f"{col}_nucleus"][anchors]) > 30

    d2 = pd.read_parquet(out / "S_comet_registered_afstart.parquet")
    assert json.load(open(out / "comet_report_afstart.json"))["af_correction"] == "start"
    assert not any(c.endswith("_AF") for c in d0.columns)                        # opt in only
    cycle = {n: (f, k) for n, f, k in chans}
    for prot, cname in comet.SHARED.items():
        col, (f, k) = f"comet_{prot}", cycle[cname]
        np.testing.assert_array_equal(d2[f"{col}_raw"], d0[f"{col}_raw"])
        np.testing.assert_array_equal(d2[f"{col}_af"], d2[f"comet_{f}_AF"])        # the start image itself
        np.testing.assert_array_equal(d2[col], np.maximum(d2[f"{col}_raw"] - d2[f"{col}_af"], 0))
        np.testing.assert_allclose(d0[f"{col}_af"], (1 - k / 18) * d2[f"comet_{f}_AF"] + k / 18 * d2[f"comet_{f}_End_AF"])

    d3, d4 = pd.read_parquet(out / "S_comet_registered_afend.parquet"), pd.read_parquet(out / "S_comet_registered_afweighted.parquet")
    r4 = json.load(open(out / "comet_report_afweighted.json"))
    assert json.load(open(out / "comet_report_afend.json"))["af_end_from_cycle"] == 8
    for prot, cname in comet.SHARED.items():
        col, (f, k) = f"comet_{prot}", cycle[cname]
        start_img, end_img = d2[f"comet_{f}_AF"].to_numpy(), d2[f"comet_{f}_End_AF"].to_numpy()
        np.testing.assert_array_equal(d3[f"{col}_af"], end_img if k >= 8 else d0[f"{col}_af"])
        np.testing.assert_array_equal(d3[col], np.maximum(d3[f"{col}_raw"] - d3[f"{col}_af"], 0))
        wt = r4["autofluorescence"][prot]["weight"]
        for h in (0, 1):
            np.testing.assert_allclose(d4[f"{col}_af"][half == h], start_img[half == h] + wt[f"applied_to_half_{h}"]["w"]
                                       * (end_img - start_img)[half == h])
        np.testing.assert_array_equal(d4[f"{col}_raw"], d0[f"{col}_raw"])

    d5, r5 = pd.read_parquet(out / "S_comet_registered_afelution.parquet"), json.load(open(out / "comet_report_afelution.json"))
    assert r5["af_correction"] == "elution"
    for prot, cname in comet.SHARED.items():
        col, (f, k) = f"comet_{prot}", cycle[cname]
        assert r5["autofluorescence"][prot]["weight_end_by_elutions"] == pytest.approx((k - 1) / 17)
        np.testing.assert_allclose(d5[f"{col}_af"], (1 - (k - 1) / 17) * d2[f"comet_{f}_AF"] + (k - 1) / 17 * d2[f"comet_{f}_End_AF"])
        np.testing.assert_array_equal(d5[col], np.maximum(d5[f"{col}_raw"] - d5[f"{col}_af"], 0))


def test_asinh_cofactor_is_the_anchor_cells_robust_sd():
    from synatlas.scoring import asinh_cofactor
    v = np.array([-3.0, -1, 0, 1, 3, 100, 1000])
    anchors = np.array([True, True, True, True, True, False, False])   # MAD of the first five is 1
    assert asinh_cofactor(v, anchors) == pytest.approx(1.4826)
    rng = np.random.default_rng(3)
    assert asinh_cofactor(rng.normal(-5, 12, 50000), np.ones(50000, bool)) == pytest.approx(12, rel=0.03)


def test_asinh_scale_ticks_thin_out_near_zero():
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "comet_distributions",
        os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "phase2", "comet_distributions.py"))
    cd = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cd)
    rng = np.random.default_rng(4)
    u = np.r_[rng.normal(0, 60, 20000), rng.uniform(100, 3000, 2000)]
    wide, narrow = cd.asinh_scale(u, 86.0), cd.asinh_scale(u, 6.5)
    for sc in (wide, narrow):
        t, (lo, hi) = np.asarray(sc["ticks"]), sc["lim"]
        assert "0" in sc["labels"] and np.all(np.diff(t) >= 0.06 * (hi - lo)) and lo <= t.min() and t.max() <= hi
        np.testing.assert_allclose(sc["v"], np.arcsinh(u / (86.0 if sc is wide else 6.5)))
    assert "10" not in wide["labels"] and "−30" not in wide["labels"] and "−100" in wide["labels"]
    assert {"10", "30", "−10"} <= set(narrow["labels"])


def test_cd68_leaves_mast_cells_out_of_both_groups():
    from synatlas.scoring import describe, slide_groups
    lin = np.array(["Myeloid", "Myeloid", "Stromal", "T / NK"])
    typ = np.array(["Macrophage", "Mast_cell", "Stromal", "T_cell"])
    pos, scored = slide_groups("CD68", lin, typ)
    assert pos.tolist() == [True, True, False, False] and scored.tolist() == [True, False, True, True]
    assert slide_groups("CD14", lin, typ)[1].tolist() == [True, True, True, True]     # only CD68
    assert describe("CD68") == "Myeloid vs other lineages, mast cells left out"
