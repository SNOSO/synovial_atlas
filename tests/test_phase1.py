import json
import os
import sys

import numpy as np
import pandas as pd
import pytest
from scipy.stats import spearmanr

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from synatlas import io, metrics, splits  # noqa: E402


def toy_obs():
    rows = [  # sample, subject_id, CTAP, tissue_type, n cells
        ("BRI-627", "300-0251V0", "F", "Biopsy", 5), ("BRI-629", "300-0251F2", None, "Biopsy", 3),
        ("BRI-631", "300-0462V0", "M", "Biopsy", 4), ("BRI-633R", "300-0462F1", None, "Biopsy", 2),
        ("BRI-635", "300-0464V0", "F", "Biopsy", 4), ("BRI-637R", "300-0464F1", None, "Biopsy", 2),
        ("BRI-399", "301-0267", None, "Arthroplasty", 3),
    ] + [(f"BRI-{700 + i}", f"300-{1000 + i}", ["F", "M", "T + B"][i % 3], "Biopsy", 3) for i in range(12)]
    recs = [dict(sample=s, subject_id=sub, CTAP=c, tissue_type=t) for s, sub, c, t, n in rows for _ in range(n)]
    return pd.DataFrame(recs)


def test_repeats_grouped_and_stratified():
    s = splits.sample_table(toy_obs())
    by = s.set_index("sample")
    for rep, orig in splits.KNOWN_REPEATS:
        assert by.loc[rep, "donor"] == by.loc[orig, "donor"]
        assert by.loc[rep, "stratum"] == by.loc[orig, "stratum"]
    assert by.loc["BRI-399", "stratum"] == "OA"


def test_donor_kfold_no_leak():
    obs = toy_obs()
    s = splits.donor_kfold(splits.sample_table(obs), n_folds=3, seed=1, oa="test")
    assert (s.groupby("donor").fold.nunique() == 1).all()
    assert set(s.fold) == {0, 1, 2}
    d = s.set_index("sample").donor
    for k in range(3):
        tr, te = splits.train_test_masks(obs["sample"], s, k)
        assert not (tr & te).any() and (tr | te).all()
        assert not set(obs.loc[tr, "sample"].map(d)) & set(obs.loc[te, "sample"].map(d))


def test_oa_train_only_by_default():
    obs = toy_obs()
    s = splits.donor_kfold(splits.sample_table(obs), n_folds=3)
    row = s.set_index("sample").loc["BRI-399"]
    assert row.fold == splits.TRAIN_ONLY and row.role == "train_only_OA"
    oa = obs["sample"].eq("BRI-399").to_numpy()
    for k in range(3):
        tr, te = splits.train_test_masks(obs["sample"], s, k)
        assert tr[oa].all() and not te[oa].any()
    assert set(s.loc[s.fold >= 0, "role"]) == {"test_fold"}


def test_exclude_oa():
    obs = toy_obs()
    s = splits.donor_kfold(splits.sample_table(obs), n_folds=3, oa="exclude")
    assert s.set_index("sample").loc["BRI-399", "role"] == "excluded_OA"
    tr, te = splits.train_test_masks(obs["sample"], s, 0)
    oa = obs["sample"].eq("BRI-399").to_numpy()
    assert not tr[oa].any() and not te[oa].any()


def test_spearman_matches_scipy_and_handles_nan():
    rng = np.random.default_rng(0)
    t = rng.normal(size=(200, 3))
    p = t + rng.normal(size=(200, 3))
    p[:, 2] = 1.0  # constant prediction
    r = metrics.spearman_cols(t, p)
    for j in range(2):
        assert r[j] == pytest.approx(spearmanr(t[:, j], p[:, j])[0])
    assert np.isnan(r[2])
    p2 = t + rng.normal(size=(200, 3))
    p2[5, 0] = np.nan
    r2 = metrics.spearman_cols(t, p2)
    ok = np.arange(200) != 5
    assert r2[0] == pytest.approx(spearmanr(t[ok, 0], p2[ok, 0])[0])
    assert np.isfinite(r2[1])


def test_share_of_error_informative_confidence():
    err = np.linspace(1, 0, 1000)
    conf = np.linspace(0, 1, 1000)  # least confident cells carry the most error
    sh = metrics.share_of_error(err, conf)
    assert sh["share_err_bottom10"] > 0.15


def test_read_panel_formats(tmp_path):
    j = {"payload": {"targets": [
        {"type": {"descriptor": "gene", "data": {"id": "ENSG1", "name": "PTPRC"}}},
        {"type": {"descriptor": "gene", "data": {"id": "ENSG2", "name": "CD3E"}}},
        {"type": {"descriptor": "negative_control_probe", "data": {"name": "NegControlProbe_1"}}},
    ]}}
    (tmp_path / "gene_panel.json").write_text(json.dumps(j))
    assert io.read_panel(str(tmp_path / "gene_panel.json")) == ["PTPRC", "CD3E"]
    pd.DataFrame({"Gene": ["PTPRC", "BLANK_0001", "CD3E"]}).to_csv(tmp_path / "p.csv", index=False)
    assert io.read_panel(str(tmp_path / "p.csv")) == ["PTPRC", "CD3E"]
    (tmp_path / "p.txt").write_text("PTPRC\nCD3E\nPTPRC\n")
    assert io.read_panel(str(tmp_path / "p.txt")) == ["PTPRC", "CD3E"]


def test_match_panel_old_symbols():
    ref, src, missing = io.match_panel(["CCN2", "PTPRC", "SEPTIN9", "NOTAGENE"], ["CTGF", "PTPRC", "SEPT9"])
    assert ref == ["CTGF", "PTPRC", "SEPT9"]
    assert src == ["CCN2", "PTPRC", "SEPTIN9"]
    assert missing == ["NOTAGENE"]


def test_paired_bootstrap_and_lineage_choice():
    rng = np.random.default_rng(0)
    n = 600
    truth = rng.normal(size=(n, 2))
    good = truth + 0.3 * rng.normal(size=(n, 2))
    bad = truth + 3.0 * rng.normal(size=(n, 2))
    preds = {"good": good, "bad": bad}
    ct = np.repeat(["T cell", "Fibroblast"], n // 2)
    lin = np.where(ct == "T cell", "immune", "stromal")
    donor = np.tile(np.arange(20), n // 20).astype(str)
    b = metrics.donor_bootstrap(truth, preds, ct, donor, ["p0", "p1"], ["good", "bad"], n_boot=50,
                                pairs=[("good", "bad")])
    d = b[b.method == "good-minus-bad"]
    assert len(d) == 4 and (d.ci_lo > 0).all()
    expressed = {("T cell", "p0"), ("T cell", "p1"), ("Fibroblast", "p0")}
    point, draws = metrics.lineage_bootstrap(truth, preds, ct, lin, donor, ["p0", "p1"], expressed,
                                             ["good", "bad"], n_boot=30)
    assert point["good"].loc["immune", "p0"] > point["bad"].loc["immune", "p0"]
    assert np.isnan(point["good"].loc["stromal", "p1"])  # not expressed there
    assert draws["good"].shape == (30, 2, 2)


def test_thin_to_profile_hits_target_depth():
    import scipy.sparse as sp
    from synatlas.thin import thin_to_profile
    rng = np.random.default_rng(0)
    genes = [f"g{i}" for i in range(200)]
    X = sp.csr_matrix(rng.poisson(10, size=(500, 200)).astype(np.float32))  # about 2,000 counts per cell
    prof = {"name": "t", "genes": genes, "efficiency": np.ones(200), "totals": np.full(1000, 300.0),
            "median_genes": 120.0}
    Y, rep = thin_to_profile(X, genes, prof, rng)
    assert (Y <= X).toarray().all()                       # thinning never adds counts
    assert abs(rep["median_counts_after"] - 300) < 30
    assert rep["frac_cells_capped"] == 0
    # a gene with zero efficiency loses all its counts; cells too shallow are capped
    eff = np.ones(200); eff[0] = 0
    prof2 = dict(prof, efficiency=eff, totals=np.full(1000, 5000.0))
    Y2, rep2 = thin_to_profile(X, genes, prof2, rng)
    assert Y2[:, 0].sum() == 0 and rep2["frac_cells_capped"] > 0.9


def test_thinning_reaches_target_with_wide_efficiency_spread():
    import scipy.sparse as sp
    from synatlas.thin import thin_to_profile
    rng = np.random.default_rng(1)
    genes = [f"g{i}" for i in range(300)]
    X = sp.csr_matrix(rng.poisson(5, size=(400, 300)).astype(np.float32))
    eff = rng.lognormal(0, 2.0, 300)          # spans about three orders of magnitude
    prof = {"name": "t", "genes": genes, "efficiency": eff, "totals": np.full(500, 300.0), "median_genes": 150.0}
    Y, rep = thin_to_profile(X, genes, prof, rng)
    assert abs(rep["median_counts_after"] - 300) < 30, rep
    assert rep["frac_cells_capped"] < 0.05
