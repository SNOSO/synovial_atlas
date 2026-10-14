import os
import sys

import numpy as np
import pandas as pd
import pytest
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from synatlas import calibrate as cal  # noqa: E402

# eight schools (Gelman et al., BDA3 table 5.2)
Y8 = np.array([28, 8, -3, 7, -1, 1, 18, 12.0])
S8 = np.array([15, 10, 16, 11, 9, 11, 10, 18.0])


def brute_force_predictive(y, cov, tau_prior, scale, m_grid, t_grid, q=(0.05, 0.95)):
    """Grid over (m, tau) with theta integrated out; predictive quantiles for a new theta."""
    P = len(y)
    M, T = np.meshgrid(m_grid, t_grid, indexing="ij")
    ll = np.empty(M.shape)
    for j, t in enumerate(t_grid):
        V = cov + t ** 2 * np.eye(P)
        Vi = np.linalg.inv(V)
        _, ld = np.linalg.slogdet(V)
        r = y[None, :] - m_grid[:, None]
        ll[:, j] = -0.5 * ld - 0.5 * np.einsum("ij,jk,ik->i", r, Vi, r)
    if tau_prior == "halfnormal":
        ll = ll + stats.halfnorm.logpdf(T, scale=scale)
    p = np.exp(ll - ll.max())
    p /= p.sum()
    g = np.linspace(m_grid[0] - 4 * t_grid[-1], m_grid[-1] + 4 * t_grid[-1], 1201)
    cdf = np.array([(p * stats.norm.cdf(v, M, np.maximum(T, 1e-9))).sum() for v in g])
    return np.interp(q, cdf, g)


def test_eight_schools_matches_brute_force():
    f = cal.fit_pooled(Y8, S8, tau_prior="uniform", tau_max=60, n_grid=3000)
    assert abs(f.tau_summary()["tau_median"] - 5.2) < 0.15
    lo, hi = f.predictive_interval(0.9, n=400_000, rng=1)
    blo, bhi = brute_force_predictive(Y8, np.diag(S8 ** 2), "uniform", 1, np.linspace(-60, 80, 281),
                                      np.linspace(0, 60, 301))
    assert abs(lo - blo) < 0.4 and abs(hi - bhi) < 0.4
    th = f.posterior_samples(200_000, rng=2)[:, 0]
    assert abs(th.mean() - 11.39) < 0.2 and abs(th.std() - 8.33) < 0.2


def test_correlated_errors_match_brute_force_and_widen():
    rng = np.random.default_rng(3)
    P = 9
    se = rng.uniform(0.02, 0.05, P)
    cov = (0.9 * np.ones((P, P)) + 0.1 * np.eye(P)) * np.outer(se, se)
    y = rng.normal(0.5, 0.05, P)
    f = cal.fit_pooled(y, cov=cov, tau_prior="halfnormal", tau_max=0.5, n_grid=2000)
    lo, hi = f.predictive_interval(0.9, n=400_000, rng=4)
    blo, bhi = brute_force_predictive(y, cov, "halfnormal", 1.0, np.linspace(0.2, 0.8, 301),
                                      np.linspace(0, 0.5, 301))
    assert abs(lo - blo) < 0.005 and abs(hi - bhi) < 0.005
    fi = cal.fit_pooled(y, se=se, tau_prior="halfnormal", tau_max=0.5, n_grid=2000)
    li, hi_i = fi.predictive_interval(0.9, n=400_000, rng=4)
    assert (hi - lo) > (hi_i - li)  # shared error widens the interval for a new protein


def test_diagonal_cov_equals_se():
    a = cal.fit_pooled(Y8, se=S8, tau_max=60)
    b = cal.fit_pooled(Y8, cov=np.diag(S8 ** 2), tau_max=60)
    assert np.allclose(a.post, b.post) and np.allclose(a.m_hat, b.m_hat)


def test_shift_ratio_point_and_bootstrap():
    rng = np.random.default_rng(0)
    xy = rng.uniform(0, 5000, (20_000, 2))
    x = rng.normal(1.0, 2.0, len(xy))
    y = 1.0 + 0.5 * 2.0 + 1.5 * (x - 1.0) + rng.normal(0, 0.1, len(xy))
    e = cal.shift_ratio(x, y, cal.spatial_blocks(xy, 500), n_boot=200, rng=1)
    assert abs(e.d - (y.mean() - x.mean()) / x.std()) < 1e-9
    assert abs(e.logr - np.log(y.std() / x.std())) < 1e-9
    assert e.n_blocks == 100 and e.se_d > 0 and len(e.boot_mu_c) == 200


def test_apply_correction_matches_direct_sampling():
    rng = np.random.default_rng(0)
    x = rng.normal(0, 1, 500)
    d, lr = rng.normal(0.5, 0.2, 4000), rng.normal(0.2, 0.1, 4000)
    mu, sd = rng.normal(0.1, 0.01, 4000), rng.normal(0.8, 0.01, 4000)
    got = cal.apply_correction(x, mu, sd, d, lr)
    direct = np.quantile(mu[None] + d[None] * sd[None] + np.exp(lr)[None] * (x[:, None] - mu[None]),
                         [0.05, 0.5, 0.95], axis=1).T
    assert np.abs(got - direct).max() < 0.01


def test_heldout_estimate_diagonal_case():
    """With independent errors the held out estimate is N(m, se_k^2 + tau^2) given the rest."""
    se = np.full(10, 0.05)
    y = np.random.default_rng(1).normal(0, 0.3, 10)
    draws = cal.heldout_estimate_samples(y, np.diag(se ** 2), 0, n=200_000, rng=2)
    f = cal.fit_pooled(y[1:], se=se[1:])
    pred = f.predictive_samples(200_000, rng=3) + np.random.default_rng(4).normal(0, se[0], 200_000)
    assert abs(draws.std() - pred.std()) < 0.01 and abs(draws.mean() - pred.mean()) < 0.01


def test_anchor_removes_gain_on_log_scale():
    rng = np.random.default_rng(0)
    z = rng.normal(0, 1, 5000)
    neg = rng.random(5000) < 0.5
    y1 = np.log(np.exp(z) * 10.0)
    y2 = np.log(np.exp(z) * 300.0)
    assert np.allclose(cal.anchor(y1, neg), cal.anchor(y2, neg))


def _run_calibration_runner(tmp_path, min_agree, depth=False, min_tx=100, comet_ext=".csv", floor=0.0,
                            extra=(), af_columns=False, default_background=False, plasma=False):
    """Synthetic slide where most cells labeled T or NK are really myeloid cells (HLA-DR high on
    COMET). Without depth: 52% of them, all with low label agreement. With depth: 1,500 with low
    agreement but normal depth, and 1,500 confidently labeled but near empty (40 transcripts),
    so each filter alone leaves a majority of contaminants. Runs on the log1p scale (--comet-background
    none) unless extra names a background or default_background is set. plasma: half the B cells are
    HLA-DR negative plasma cells (pred_state B-8) and anchor HLA-DR through negative_column.
    Returns (report, corrected columns)."""
    import json
    import os
    import subprocess
    import sys

    import pandas as pd

    rng = np.random.default_rng(3)
    n_mis = (1500, 1500) if depth else (1300, 0)   # (low agreement, confident but near empty)
    true = (["T cell"] * 1000 + ["NK"] * 200 + ["Myeloid"] * sum(n_mis) + ["Myeloid"] * 1500
            + ["B cell"] * 900 + ["Fibroblast"] * 1100)
    label = (["T cell"] * 1000 + ["NK"] * 200 + ["T cell"] * sum(n_mis) + ["Myeloid"] * 1500
             + ["B cell"] * 900 + ["Fibroblast"] * 1100)
    n = len(true)
    kind = np.array(["ok"] * 1200 + ["low_agree"] * n_mis[0] + ["shallow"] * n_mis[1] + ["ok"] * 3500)
    state = np.where((np.array(label) == "B cell") & (np.arange(n) % 2 == 0), "B-8", "s") if plasma else "s"
    agree = np.where(kind == "low_agree", 0.5, 0.95)
    transcripts = np.where(kind == "shallow", 40, 300)
    level = {  # true protein level per cell type
        "HLA-DR": {"T cell": 0, "NK": 0, "Myeloid": 3, "B cell": 2, "Fibroblast": 0.5},
        "CD3": {"T cell": 3, "NK": 0, "Myeloid": 0, "B cell": 0, "Fibroblast": 0},
        "CD68": {"T cell": 0, "NK": 0, "Myeloid": 3, "B cell": 0, "Fibroblast": 0.3},
        "CD44": {"T cell": 2, "NK": 2, "Myeloid": 2.5, "B cell": 2, "Fibroblast": 2.5},
    }
    xy = rng.uniform(0, 6000, (n, 2))
    imp = pd.DataFrame({"cell_id": [f"c{i}" for i in range(n)], "x": xy[:, 0], "y": xy[:, 1],
                        "pred_cell_type": label, "agree_cell_type": agree, "pred_state": state,
                        "agree_state": agree, "knn_dist_pct": 0.5, "xenium_lineage": "text label"})
    if depth:
        imp["xenium_transcript_counts"] = transcripts
    comet = pd.DataFrame({"cell_id": imp.cell_id})
    for p, lv in level.items():
        z = np.array([lv[t] for t in true]) + rng.normal(0, 0.3, n)
        # mislabeled cells are imputed from their (wrong) neighbors: they look like their label
        z_imp = np.array([lv[l] for l in label]) + rng.normal(0, 0.3, n)
        if plasma and p == "HLA-DR":                      # plasma cells: B lineage without HLA-DR
            z[state == "B-8"], z_imp[state == "B-8"] = rng.normal(0, 0.3, (2, int((state == "B-8").sum())))
        imp[p] = 0.6 * z_imp
        if p != "CD44":  # CD44 stays unmeasured
            comet[f"{p}_int"] = np.expm1(2.0 + 1.5 * z + rng.normal(0, 0.2, n)) + floor  # gain: +2 on log1p
            if af_columns:  # as comet_table.py writes them: raw, autofluorescence, and raw - af floored at 0
                unclipped = comet[f"{p}_int"].to_numpy() - 40.0
                af = rng.normal(300, 30, n)
                comet[f"{p}_int_raw"], comet[f"{p}_int_af"] = unclipped + af, af
                comet[f"{p}_int"] = np.maximum(unclipped, 0)
    imp.to_csv(tmp_path / "imp.csv", index=False)
    comet_path = tmp_path / f"comet{comet_ext}"
    comet.to_parquet(comet_path, index=False) if comet_ext == ".parquet" else comet.to_csv(comet_path, index=False)
    markers = {"HLA-DR": {"column": "HLA-DR_int", "negative": ["T cell", "NK"]},
               "CD3": {"column": "CD3_int", "negative": ["Myeloid", "B cell", "Fibroblast"]},
               "CD68": {"column": "CD68_int", "negative": ["T cell", "NK", "B cell"]}}
    if plasma:
        markers["HLA-DR"] = {"column": "HLA-DR_int", "negative": ["B-8"], "negative_column": "pred_state"}
    (tmp_path / "markers.json").write_text(json.dumps(markers))
    out = tmp_path / f"out_{min_agree}_{depth}_{min_tx}{comet_ext}" if not (floor or extra or af_columns) else \
        tmp_path / f"out_{min_agree}_{depth}_{min_tx}_{floor}_{af_columns}_{'_'.join(extra)}"
    out = out.with_name(out.name + ("_default" if default_background else "") + ("_plasma" if plasma else ""))
    background = () if default_background or "--comet-background" in extra else ("--comet-background", "none")
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    r = subprocess.run([sys.executable, os.path.join(repo, "phase2", "calibrate_slide.py"),
                        "--imputed", str(tmp_path / "imp.csv"), "--comet", str(comet_path),
                        "--markers", str(tmp_path / "markers.json"), "--out", str(out), "--n-boot", "60",
                        "--min-label-agreement", str(min_agree), "--min-anchor-transcripts", str(min_tx),
                        *background, *extra],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    rep = json.loads((out / "calibration_report.json").read_text())
    corrected = rep["corrected"]
    cols = pd.read_parquet(corrected).columns if corrected.endswith(".parquet") else pd.read_csv(corrected).columns
    return rep, list(cols)


def test_runner_anchors_on_confident_labels(tmp_path):
    rep, cols = _run_calibration_runner(tmp_path, 0.8)
    a = rep["anchors"]["HLA-DR"]
    assert a["comet_anchor"] == "confident negative cells"      # no transcript column: no depth floor
    assert abs(a["comet_offset"] - 2.0) < 0.3               # the true background (gain only)
    # label and confidence columns are never treated as proteins
    assert "CD44_median" in cols and not any(c.startswith(("agree_cell_type", "xenium_")) for c in cols)
    # without the filter, mislabeled myeloid cells (52% of the T and NK labels) pull the anchor up
    rep0, _ = _run_calibration_runner(tmp_path, 0.0)
    assert rep0["anchors"]["HLA-DR"]["comet_offset"] > a["comet_offset"] + 2.0


def test_runner_depth_floor_and_confidence_both_needed(tmp_path):
    rep, cols = _run_calibration_runner(tmp_path, 0.8, depth=True)
    a = rep["anchors"]["HLA-DR"]
    assert a["comet_anchor"] == "deep confident negative cells"
    assert abs(a["comet_offset"] - 2.0) < 0.3                       # true background
    n = a["comet_anchor_cells"]                                     # what each filter removed
    assert (n["labeled_negative"], n["removed_by_depth_floor"], n["removed_by_confidence"], n["used"]) == (4200, 1500, 1500, 1200)
    assert rep["anchor_min_transcripts"] == 100
    assert not any(c.startswith("xenium_") for c in cols)
    # either filter alone leaves a majority of contaminants, and the anchor moves up
    no_depth, _ = _run_calibration_runner(tmp_path, 0.8, depth=True, min_tx=0)
    no_conf, _ = _run_calibration_runner(tmp_path, 0.0, depth=True)
    for r in (no_depth, no_conf):
        assert r["anchors"]["HLA-DR"]["comet_offset"] > a["comet_offset"] + 2.0
    assert (tmp_path / "out_0.8_True_100.csv" / "anchors.csv").exists()


def test_runner_reads_a_parquet_comet_table(tmp_path):
    # phase2/comet_table.py writes parquet; the result must not depend on the format
    rep_csv, _ = _run_calibration_runner(tmp_path, 0.8, depth=True)
    rep_pq, _ = _run_calibration_runner(tmp_path, 0.8, depth=True, comet_ext=".parquet")
    for p in ("HLA-DR", "CD3", "CD68"):
        assert rep_pq["anchors"][p]["comet_offset"] == pytest.approx(rep_csv["anchors"][p]["comet_offset"])


def _logr(rep):
    out = os.path.dirname(rep["corrected"])
    return pd.read_csv(os.path.join(out, "shift_ratio.csv")).set_index("protein")["logr"]


def test_background_subtraction_undoes_a_floor(tmp_path):
    # COMET = floor + gain x signal: the floor compresses the log scale, most for the marker
    # with the least signal above it; subtracting each marker's negative median restores it
    clean, _ = _run_calibration_runner(tmp_path, 0.8, depth=True)
    floored, _ = _run_calibration_runner(tmp_path, 0.8, depth=True, floor=300.0)
    sub, cols = _run_calibration_runner(tmp_path, 0.8, depth=True, floor=300.0,
                                        extra=("--comet-background", "negative-median"))
    l0, lf, lb = _logr(clean), _logr(floored), _logr(sub)
    for p in ("HLA-DR", "CD3", "CD68"):
        assert lf[p] < l0[p] - 0.3                          # the floor shrinks the ratio
        assert abs(lb[p] - l0[p]) < 0.5 * abs(lf[p] - l0[p])  # subtraction recovers most of it
        a = sub["anchors"][p]
        assert abs(a["comet_offset"]) < 0.01                # anchor 0 up to the median's half gap
        assert 300 < a["comet_background"] < 330            # the floor plus the negatives' signal
    assert sub["comet_background"] == "negative-median" and "floor" in sub["scale"]


def test_fit_filter_and_fitted_values(tmp_path):
    rep, _ = _run_calibration_runner(tmp_path, 0.8, depth=True,
                                     extra=("--fit-min-transcripts", "100", "--fit-min-agreement", "0.8"))
    assert rep["cells_joined"] == 7700
    assert rep["cells_fit"] == 7700 - 1500 - 1500          # near empty and low agreement cells dropped
    fv = pd.read_parquet(os.path.join(os.path.dirname(rep["corrected"]), "fit_values.parquet"))
    assert len(fv) == rep["cells_fit"]
    assert {"cell_id", "pred_cell_type", "x_CD3", "y_CD3", "x_HLA-DR", "y_HLA-DR"} <= set(fv.columns)
    # the anchor cells already pass the atlas filter, so the anchors do not move
    full, _ = _run_calibration_runner(tmp_path, 0.8, depth=True)
    for p in ("HLA-DR", "CD3"):
        assert rep["anchors"][p]["comet_offset"] == pytest.approx(full["anchors"][p]["comet_offset"])


def test_unclipped_comet_keeps_values_below_autofluorescence(tmp_path):
    # the table floors raw - af at 0; --comet-unclipped reads raw - af itself, so the background
    # (median of the anchor cells) can go below 0 where the clipped column cannot
    args = ("--comet-background", "negative-median")
    clipped, _ = _run_calibration_runner(tmp_path, 0.8, depth=True, floor=0.0, extra=args, af_columns=True)
    unclipped, _ = _run_calibration_runner(tmp_path, 0.8, depth=True, floor=0.0, af_columns=True,
                                           extra=args + ("--comet-unclipped",))
    assert unclipped["comet_unclipped"] and not clipped["comet_unclipped"]
    for p in ("HLA-DR", "CD3", "CD68"):
        bc, bu = clipped["anchors"][p]["comet_background"], unclipped["anchors"][p]["comet_background"]
        assert bc >= 0 and bu < 0            # negatives sit about 33 below their autofluorescence here
        assert abs(unclipped["anchors"][p]["comet_offset"]) < 0.01


def test_asinh_background_spreads_negative_cells_around_0(tmp_path):
    """--comet-background asinh reads raw minus autofluorescence unclipped, centers it on the anchor's
    negative cells and scales by their robust SD: those cells spread around 0 (median 0, MAD equal to
    asinh(1 / 1.4826)) instead of half of them sitting at the floor, as with negative-median."""
    fit = ("--fit-min-transcripts", "100", "--fit-min-agreement", "0.8")
    asinh, _ = _run_calibration_runner(tmp_path, 0.8, depth=True, af_columns=True,
                                       extra=("--comet-background", "asinh") + fit)
    median, _ = _run_calibration_runner(tmp_path, 0.8, depth=True, af_columns=True,
                                        extra=("--comet-background", "negative-median", "--comet-unclipped") + fit)
    assert asinh["comet_background"] == "asinh" and asinh["comet_unclipped"]
    for rep, floored in ((asinh, False), (median, True)):
        fv = pd.read_parquet(os.path.join(os.path.dirname(rep["corrected"]), "fit_values.parquet"))
        for p in ("HLA-DR", "CD3", "CD68"):
            y = fv.loc[fv["pred_cell_type"].isin(rep["anchors"][p]["negative"]), f"y_{p}"].to_numpy()
            at_floor = np.mean(y <= y.min() + 1e-9)
            if floored:
                assert at_floor > 0.45
            else:
                assert at_floor < 0.01 and abs(np.median(y)) < 0.02 and rep["anchors"][p]["comet_asinh_cofactor"] > 0
                assert np.median(np.abs(y - np.median(y))) == pytest.approx(np.arcsinh(1 / 1.4826), abs=0.03)


def test_asinh_is_the_default_background(tmp_path):
    rep, _ = _run_calibration_runner(tmp_path, 0.8, depth=True, af_columns=True, default_background=True)
    assert rep["comet_background"] == "asinh" and rep["comet_unclipped"]


def test_negative_column_anchors_on_another_label(tmp_path):
    """HLA-DR anchored on plasma cells by AMP's fine state (pred_state B-8) instead of the cell type:
    the anchor uses exactly the confident, deep B-8 cells, centers them at 0, and fit_values carries
    the label so the figures split the cells the same way."""
    fit = ("--fit-min-transcripts", "100", "--fit-min-agreement", "0.8")
    rep, _ = _run_calibration_runner(tmp_path, 0.8, depth=True, af_columns=True, plasma=True,
                                     extra=("--comet-background", "asinh") + fit)
    a = rep["anchors"]["HLA-DR"]
    assert a["negative_column"] == "pred_state" and a["negative"] == ["B-8"]
    assert "negative_column" not in rep["anchors"]["CD3"]
    fv = pd.read_parquet(os.path.join(os.path.dirname(rep["corrected"]), "fit_values.parquet"))
    plasma = (fv["pred_state"] == "B-8").to_numpy()
    assert a["comet_anchor_cells"]["used"] == plasma.sum() > 100
    assert abs(np.median(fv.loc[plasma, "y_HLA-DR"])) < 0.02
