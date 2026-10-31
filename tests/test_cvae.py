"""Stage A of the imputation model: the negative binomial and KL terms, the depth factor, the count
calibration helpers, the inner validation and OA splits, the own gene slopes, a small fit on data
drawn from the model itself, evaluate.py scoring an added run, and the per sample term (its likelihood,
prediction, inner score, null and fit)."""
import json
import math
import os
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest
import torch
from scipy.stats import nbinom, spearmanr

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from synatlas import cvae, depth, splits  # noqa: E402


def test_nb_logpmf_matches_scipy():
    a = torch.tensor([0.0, 3.0, 10.0, 250.0])
    mean = torch.tensor([1.0, 2.0, 30.0, 180.0])
    theta = torch.tensor([2.0, 5.0, 0.5, 12.0])
    got = cvae.nb_logpmf(a, mean, theta).numpy()
    want = nbinom.logpmf(a.numpy(), theta.numpy(), (theta / (theta + mean)).numpy())
    assert np.allclose(got, want, atol=1e-4)


def test_kl_closed_form_matches_monte_carlo():
    g = torch.Generator().manual_seed(0)
    mu_q, ls_q = torch.randn(3, generator=g), 0.3 * torch.randn(3, generator=g)
    mu_p, ls_p = torch.randn(3, generator=g), 0.3 * torch.randn(3, generator=g)
    z = mu_q + torch.exp(ls_q) * torch.randn(400_000, 3, generator=g)
    logq = (-0.5 * ((z - mu_q) / torch.exp(ls_q)) ** 2 - ls_q).sum(1)
    logp = (-0.5 * ((z - mu_p) / torch.exp(ls_p)) ** 2 - ls_p).sum(1)
    assert abs(float((logq - logp).mean()) - float(cvae.kl_normal(mu_q, ls_q, mu_p, ls_p))) < 0.01


def simulated_counts(n=3000, seed=0, with_expressed=False):
    """Cells of three types, each expressing its own antibodies; every antibody has its own background
    level (spanning two orders of magnitude) and every cell a depth factor that multiplies everything."""
    rng = np.random.default_rng(seed)
    n_ab = 40
    bg = np.exp(rng.uniform(np.log(0.5), np.log(50), n_ab))
    cell_type = rng.integers(0, 3, n)
    expressed = np.zeros((3, n_ab), bool)
    for t in range(3):
        expressed[t, rng.choice(n_ab, 8, replace=False)] = True
    ell = np.exp(rng.normal(0, 0.4, n))
    signal = np.where(expressed[cell_type], 40 * bg.mean(), 0.0)
    counts = rng.poisson(ell[:, None] * (bg[None] + signal))
    out = (pd.DataFrame(counts.astype(float)), ell, cell_type)
    return out + (expressed,) if with_expressed else out


def test_depth_factor_tracks_depth_not_cell_type():
    counts, ell, cell_type = simulated_counts()
    pools = np.where(np.arange(len(counts)) % 2 == 0, "1", "2")
    cells, centers = depth.depth_factor(counts, pools)
    assert spearmanr(cells["ell"], ell).statistic > 0.8
    # true depth is the same in every type, so the estimate's medians should be too
    med = pd.Series(cells["ell"].to_numpy() / ell).groupby(cell_type).median()
    assert med.max() / med.min() < 1.15
    # an antibody that most cells express has no clear negative population and is left out
    assert centers["usable"].mean() > 0.7
    # where a cell's values form one mode, its background is the densest half of them
    fb = cells["fallback"] != ""
    assert np.allclose(cells.loc[fb, "mu1"], cells.loc[fb, "densest_half"])


def test_depth_factor_from_fit_cells_only():
    counts, ell, _ = simulated_counts()
    pools = np.where(np.arange(len(counts)) % 2 == 0, "1", "2")
    full, _ = depth.depth_factor(counts, pools)
    same, _ = depth.depth_factor(counts, pools, fit=np.ones(len(counts), bool))
    assert np.array_equal(full["ell"].to_numpy(), same["ell"].to_numpy())
    fit = np.arange(len(counts)) < 2000
    part, _ = depth.depth_factor(counts, pools, fit=fit)
    # every cell gets a factor from its own counts; the fit cells set the median
    assert np.isfinite(part["ell"]).all() and np.isclose(np.median(part["ell"].to_numpy()[fit]), 1)
    assert spearmanr(part["ell"].to_numpy()[~fit], ell[~fit]).statistic > 0.8
    # a pool without fit cells borrows the other pools' median centers
    only1 = depth.depth_factor(counts, pools, fit=pools == "1")[1]
    assert set(only1["pool"]) == {"1", "2"} and only1.loc[only1["pool"] == "2", "filled"].all()


def test_depth_factor_from_floor_cells():
    counts, ell, cell_type, expressed = simulated_counts(with_expressed=True)
    pools = np.where(np.arange(len(counts)) % 2 == 0, "1", "2")
    clr = pd.DataFrame(np.where(expressed[cell_type], 2.0, 0.0), columns=counts.columns)
    cells, centers, types = depth.depth_factor_floor(counts, clr, cell_type, pools)
    assert spearmanr(cells["ell"], ell).statistic > 0.8
    med = pd.Series(cells["ell"].to_numpy() / ell).groupby(cell_type).median()
    assert med.max() / med.min() < 1.15
    # a center is its floor cells' mean log1p count
    ab = counts.columns[0]
    m = (pools == "1") & np.isin(cell_type.astype(str), types[ab])
    c = centers[(centers["pool"] == "1") & (centers["antibody"] == ab)]["mu1"].iloc[0]
    assert np.isclose(c, np.log1p(counts[ab].to_numpy()[m]).mean())
    # two thirds of the cells give nearly the same factor: a mean cannot jump between solutions
    part = depth.depth_factor_floor(counts, clr, cell_type, pools, fit=np.arange(len(counts)) % 3 > 0)[0]
    assert spearmanr(part["ell"], cells["ell"]).statistic > 0.98
    # an antibody with too few floor cells in a pool is left out of that pool's fits
    few = depth.floor_centers(np.log1p(counts), pools, cell_type, types, np.arange(len(counts)) < 30, min_cells=20)
    assert not few["usable"].any()


def test_floor_background_from_fit_floor_cells():
    rng = np.random.default_rng(1)
    n = 4000
    ct = np.where(np.arange(n) % 2 == 0, "A", "B")           # type A carries the protein, B does not
    pools = np.where(np.arange(n) % 4 < 2, "1", "2")
    ell = np.exp(rng.normal(0, 0.3, n))
    rate = ell * (np.where(pools == "1", 2.0, 4.0) + np.where(ct == "A", 50.0, 0.0))
    counts = pd.DataFrame({"p": rng.poisson(rate).astype(float)})
    clr = pd.DataFrame({"p": np.where(ct == "A", 2.0, 0.0)})
    fit = np.ones(n, bool)
    est, floor_types, _, filled = depth.floor_background(counts, clr, ct, pools, ell, fit)
    assert floor_types == {"p": ["B"]} and not filled.to_numpy().any()
    # the trimmed mean leaves out the highest 5%, so it sits a little under the true background
    assert 0.75 * 2 < est.loc["1", "p"] < 2 and 0.75 * 4 < est.loc["2", "p"] < 4
    # a few very high counts move the plain mean, not the trimmed one
    spiked = counts.copy()
    spiked.iloc[np.flatnonzero(ct == "B")[:20], 0] = 5000
    assert abs(depth.floor_background(spiked, clr, ct, pools, ell, fit)[0].loc["1", "p"] - est.loc["1", "p"]) < 0.3
    # cells outside fit play no part; a pool with too few floor cells takes the other pools' median
    est3, _, cells3, filled3 = depth.floor_background(counts, clr, ct, pools, ell, ~((pools == "2") & (ct == "B")))
    assert cells3.loc["2", "p"] == 0 and filled3.loc["2", "p"] and est3.loc["2", "p"] == est3.loc["1", "p"]


def test_fixed_background_is_a_buffer_that_saves_and_loads(tmp_path):
    bg = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
    m = cvae.CVAE(5, 2, 2, d=2, width=8, dec_width=4, bg_init=bg, fixed_bg=True)
    assert not [n for n, _ in m.named_parameters() if "bg" in n]
    assert torch.equal(m.bg(torch.tensor([1, 0])), torch.tensor(bg)[[1, 0]])
    cvae.save(m, str(tmp_path / "m.pt"))
    m2, _ = cvae.load(str(tmp_path / "m.pt"))
    assert m2.fixed_bg and torch.equal(m2.background(), torch.tensor(bg))
    old = cvae.CVAE(5, 2, 2, d=2, width=8, dec_width=4, bg_init=bg)       # the learned background, as before
    assert [n for n, _ in old.named_parameters() if "bg" in n] == ["bg_raw"]
    assert torch.allclose(old.background(), torch.tensor(bg), atol=1e-4)


def test_background_center_with_one_mode_or_two():
    """BIC tells a single mode from a background plus clear positives, and both estimates land on the
    background's center; spread out positives in a single mode do not pull it up."""
    rng = np.random.default_rng(3)
    one = pd.DataFrame(rng.normal(1.0, 0.3, size=(400, 58)))              # background only
    two = one.copy()
    two.iloc[:, :12] += rng.uniform(2, 4, size=(400, 12))                  # 12 clear positives
    spread = one.copy()
    spread.iloc[:, :20] += rng.uniform(0, 3, size=(400, 20))               # 20 positives, spread out
    centers = pd.DataFrame({"pool": "1", "antibody": one.columns, "mu1": 0.0, "usable": True})
    for logc, label in [(one, "one mode"), (two, "")]:
        c = depth.cell_background(logc, np.full(400, "1"), centers)
        assert (c["fallback"] == label).mean() > 0.95
        assert abs(float(c["mu1"].median()) - 1.0) < 0.03
    c = depth.cell_background(spread, np.full(400, "1"), centers)
    assert abs(float(c["mu1"].median()) - 1.0) < abs(float(c["median_all"].median()) - 1.0)


def test_densest_half_mean():
    x = np.array([[0.0, 0.1, 0.2, 0.15, 5.0, 9.0], [3.0, 3.1, 2.9, 0.0, 0.0, 0.0]])
    m = np.array([[1, 1, 1, 1, 1, 1], [1, 1, 1, 0, 0, 0]], bool)
    # row 0: shortest window of 3 among 0, .1, .15, .2, 5, 9 is .1, .15, .2; row 1: of 2.9, 3, 3.1 it is 2.9, 3
    assert np.allclose(depth.densest_half_mean(x, m), [0.15, 2.95])


def test_crps_samples_matches_pairwise():
    rng = np.random.default_rng(1)
    draws = rng.poisson(5, size=(30, 4, 3)).astype(float)
    obs = rng.poisson(5, size=(4, 3)).astype(float)
    pair = np.abs(draws[:, None] - draws[None]).mean((0, 1)) / 2
    want = np.abs(draws - obs[None]).mean(0) - pair
    assert np.allclose(cvae.crps_samples(draws, obs), want)


def toy_splits():
    rows = []
    for i in range(40):
        stratum = "OA" if i >= 34 else ["A", "B", "C"][i % 3]
        fold = -2 if stratum == "OA" else i % 5
        rows.append({"sample": f"S{i}", "donor": f"D{i}", "stratum": stratum, "fold": fold, "n_cells": 10})
    return splits._roles(pd.DataFrame(rows))


def test_inner_validation_takes_a_tenth_of_training_donors_per_stratum():
    sp = toy_splits()
    inner = splits.inner_validation(sp, 0.1, seed=0)
    for k in range(5):
        r = inner[inner.fold == k]
        val = r[r.role == "inner_val"]
        assert len(val) == round(0.1 * (r.role.isin(["train", "inner_val"])).sum())
        assert set(val.donor).isdisjoint(r[r.role == "test"].donor)
        assert (r[r.role == "test"].donor.isin(sp[sp.fold == k].donor)).all()
    assert inner.equals(splits.inner_validation(sp, 0.1, seed=0))
    tr, va, te = splits.inner_masks(["S0", "S1", "S35"], inner, 0)
    assert te[0] and not (tr[0] or va[0]) and (tr[2] or va[2])


def test_deal_oa_keeps_every_other_fold():
    sp = toy_splits()
    oa = splits.deal_oa(sp, seed=0)
    assert (oa.loc[oa.stratum != "OA", "fold"].to_numpy() == sp.loc[sp.stratum != "OA", "fold"].to_numpy()).all()
    assert (oa.loc[oa.stratum == "OA", "fold"] >= 0).all()
    assert set(oa.loc[oa.stratum == "OA", "role"]) == {"test_fold"}


def test_own_slopes_forward_mode_matches_difference():
    torch.manual_seed(0)
    m = cvae.CVAE(30, 4, 1, d=3, width=12, dec_width=8, dropout=0.0)
    m.eval()
    u = torch.rand(6, 30)
    a = m.own_slopes(u, [(0, 2), (3, 7)], method="jvp")
    b = m.own_slopes(u, [(0, 2), (3, 7)], method="difference")
    assert torch.allclose(a, b, atol=1e-4)


def test_fit_on_data_from_the_model_recovers_ranks():
    """RNA and protein both follow a 2 dimensional cell state; the fit, from RNA alone on held out
    cells, should rank cells by each protein's true level."""
    rng = np.random.default_rng(0)
    n, n_genes, n_prot = 2400, 60, 4
    z = rng.normal(size=(n, 2))
    W = rng.normal(size=(2, n_genes))
    rna = rng.poisson(np.exp(0.8 * z @ W / np.sqrt(2) + 1.0))
    x = 30 * np.log1p(np.exp(z @ rng.normal(size=(2, n_prot)) * 1.5))
    bg = np.full((1, n_prot), 3.0)
    ell = np.exp(rng.normal(0, 0.2, n))
    A = rng.negative_binomial(20, 20 / (20 + ell[:, None] * (bg + x)))
    import scipy.sparse as sp
    data = cvae.Data(sp.csr_matrix(rna.astype(np.float32)), A, ell, np.zeros(n, int), torch.device("cpu"))
    unit = cvae.protein_unit(A[:2000], ell[:2000], bg)
    model = cvae.CVAE(n_genes, n_prot, 1, d=4, width=32, dec_width=16, dropout=0.0, bg_init=bg, x_scale=unit)
    state, hist = cvae.fit(model, data, np.arange(1800), np.arange(1800, 2000), batch_size=128, max_epochs=40,
                           warmup=5, patience=10, s_stop=8, log=lambda *_: None)
    model.load_state_dict(state)
    p = cvae.predict(model, data, np.arange(2000, n), S=30, seed=0, n_iw=4)
    rho = [spearmanr(p["median"][:, j], x[2000:, j]).statistic for j in range(n_prot)]
    assert min(rho) > 0.6, rho
    assert 0.6 < p["in90"].mean() <= 1.0
    assert hist[-1]["val_iw_ll"] > hist[0]["val_iw_ll"] and "val_pred_ll" in hist[-1]


def fake_fold(path, rng, cells, methods, cvae_run=False):
    import anndata as ad
    prots = ["CD3", "CD19", "CD14"]
    n = len(cells)
    types = np.array(["T cell", "B cell", "Myeloid", "Fibroblast"])[np.arange(n) % 4]
    truth = rng.normal(size=(n, 3)) + (types[:, None] == np.array(["T cell", "B cell", "Myeloid"])) * 2
    obs = pd.DataFrame({"sample": [f"S{i % 6}" for i in range(n)], "donor": [f"D{i % 6}" for i in range(n)],
                        "stratum": "A", "cell_type": types, "cluster_number": [str(i % 8) for i in range(n)],
                        "cluster_name": "c", "CTAP": "A", "tissue_type": "Biopsy"}, index=cells)
    if not cvae_run:
        obs = obs.assign(agree_state=rng.random(n), knn_dist_pct=rng.random(n), pred_cell_type=types,
                         pred_state=obs.cluster_number, agree_cell_type=rng.random(n))
    a = ad.AnnData(X=truth.astype(np.float32), obs=obs, var=pd.DataFrame(index=pd.Index(prots, name="protein")))
    for m in methods:
        a.obsm[m] = pd.DataFrame((truth + rng.normal(size=truth.shape)).astype(np.float32), index=cells, columns=prots)
    if cvae_run:
        a.obsm["cvae_q05"] = a.obsm["cvae"] - 1
        a.obsm["cvae_q95"] = a.obsm["cvae"] + 1
    else:
        a.obsm["totalvi_sd"] = pd.DataFrame(np.ones((n, 3), np.float32), index=cells, columns=prots)
        a.obsm["knn_sd"] = a.obsm["totalvi_sd"].copy()
        a.uns["args"] = json.dumps({"n_latent": 20})
    os.makedirs(path, exist_ok=True)
    a.write_h5ad(os.path.join(path, "predictions.h5ad"))


def test_evaluate_scores_an_added_run(tmp_path):
    rng = np.random.default_rng(0)
    cells = [f"c{i}" for i in range(600)]
    base = ["totalvi", "state_mean", "state_mean_pred", "knn_mean", "rna", "type_mean"]
    fake_fold(tmp_path / "donor_k5" / "fold0", rng, cells, base)
    fake_fold(tmp_path / "donor_k5_cvae" / "fold0", rng, cells, ["cvae"], cvae_run=True)
    # totalVI's history: the reference ran into its cap of 100 epochs, the query stopped early at 40
    import anndata as ad
    f0 = tmp_path / "donor_k5" / "fold0" / "predictions.h5ad"
    p = ad.read_h5ad(f0)
    p.uns["args"] = json.dumps({"n_latent": 20, "max_epochs": 100, "query_epochs": 100})
    p.uns["fold"] = 0
    p.write_h5ad(f0)
    pd.concat({"reference": pd.DataFrame({"elbo_train": np.arange(100.0)}),
               "query": pd.DataFrame({"elbo_train": np.arange(40.0)})}).to_csv(tmp_path / "donor_k5" / "fold0" / "history.csv")
    out = tmp_path / "results"
    r = subprocess.run([sys.executable, os.path.join(ROOT, "phase1", "evaluate.py"), "--work", str(tmp_path),
                        "--add-run", "cvae", "--n-boot", "5", "--min-cells", "20", "--out", str(out)],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-3000:]
    ep = pd.read_csv(out / "baseline_epochs.csv").iloc[0]
    assert (ep.reference_epochs, ep.query_epochs) == (100, 40) and ep.reference_reached_cap and not ep.query_reached_cap
    assert "reached its epoch cap in folds [0]" in r.stdout
    boot = pd.read_csv(out / "bootstrap_ci.csv")
    assert (boot.method == "cvae-minus-totalvi").any()
    assert "cvae" in set(pd.read_csv(out / "spearman_by_type.csv").method)
    ni = pd.read_csv(out / "noninferiority.csv")
    assert {"ci_lo", "margin", "passed"} <= set(ni.columns) and (ni.margin == -0.03).all()


def test_pooled_test_and_margin_rule():
    from synatlas import metrics as M
    sys.path.insert(0, os.path.join(ROOT, "phase1"))
    import margin_noise
    rng = np.random.default_rng(0)
    n, prots = 3600, ["p0", "p1", "p2"]
    truth = rng.normal(size=(n, 3))
    good = truth + rng.normal(scale=0.5, size=(n, 3))
    worse = truth + rng.normal(scale=2.0, size=(n, 3))
    cell_type = np.array(["T", "B", "M"])[np.arange(n) % 3]
    donor = np.array([f"d{i % 40}" for i in range(n)])
    expressed = {(t, p) for t in "TBM" for p in prots}
    pooled, by_type = M.pooled_median_difference_bootstrap(truth, {"a": good, "b": worse}, cell_type, donor, prots,
                                                           expressed, "a", "b", n_boot=60)
    assert pooled["ci_lo"] > 0.2 and len(by_type) == 3 and len(pooled["draws"]) == 60
    same, _ = M.pooled_median_difference_bootstrap(truth, {"a": good, "b": good}, cell_type, donor, prots, expressed,
                                                   "a", "b", n_boot=20)
    assert same["point"] == 0 and same["sd"] == 0
    # a normal bootstrap distribution with SD 0.01: a tied pair needs about -2.49 SD for 80%
    draws = rng.normal(0, 0.01, 20000)
    assert abs(M.margin_for_power(draws) + 0.0249) < 0.001
    assert abs(M.tied_pass_rate(draws, -0.0249) - 0.8) < 0.02
    rows = [{"tied_pass_at_default": 0.95, "margin_for_80": -0.012}, {"tied_pass_at_default": 0.6, "margin_for_80": -0.0236}]
    assert margin_noise.choose_margin(rows) == -0.025
    assert margin_noise.choose_margin([{"tied_pass_at_default": 0.9, "margin_for_80": -0.015}]) == -0.02


def test_selection_uses_the_epoch_the_fold_kept():
    sys.path.insert(0, os.path.join(ROOT, "phase1"))
    import evaluate_cvae
    # warmup 20: the stopping rule's window starts at epoch 19 (beta 0.95), where this run peaks
    h = pd.DataFrame({"epoch": np.arange(40), "beta": np.minimum(1.0, np.arange(40) / 20)})
    h["val_iw_ll"] = -140.0 + np.where(h.epoch == 19, 0.5, 0.0) + np.where(h.epoch == 25, 0.3, 0.0)
    assert evaluate_cvae.kept_row(h, {"best_epoch": 19}, "val_iw_ll") == 19
    assert evaluate_cvae.kept_row(h, {}, "val_iw_ll") == 25          # runs without best_epoch: beta 1 onward


def test_setting_and_lambda_rules():
    sys.path.insert(0, os.path.join(ROOT, "phase1"))
    import evaluate_cvae as E

    def table(rows):
        cols = ["run", "d", "width", "seed", "lambda_own", "thin_profile", "model_from", "best_val_iw_ll", "folds",
                "inner_share_negative_own_slope"]
        return pd.DataFrame(rows, columns=cols).set_index("run")
    grid = [["d10_w256", 10, 256, 0, 0.0, "", "", -138.01, 5, None], ["d16_w256", 16, 256, 0, 0.0, "", "", -136.55, 5, None],
            ["d16_w512", 16, 512, 0, 0.0, "", "", -137.17, 5, None], ["d20_w256", 20, 256, 0, 0.0, "", "", -136.45, 5, None]]
    s, _ = E.choose_setting(table(grid), 0.15)
    assert s.index[s.chosen].tolist() == ["d16_w256"]                         # 0.10 behind the best: tied, smaller
    grid[3][7] = -136.30
    s, _ = E.choose_setting(table(grid), 0.15)
    assert s.index[s.chosen].tolist() == ["d20_w256"]                         # 0.25 ahead: a real gain
    grid[3][8] = 3
    s, note = E.choose_setting(table(grid), 0.15)
    assert not s.chosen.any() and "fewer than 5 folds" in note
    lam = [["base", 16, 256, 0, 0.0, "", "", -136.55, 5, None], ["own0.1", 16, 256, 0, 0.1, "", "", -136.60, 5, 0.08],
           ["own1", 16, 256, 0, 1.0, "", "", -136.65, 5, 0.04], ["own10", 16, 256, 0, 10.0, "", "", -137.20, 5, 0.01],
           ["thin", 16, 256, 0, 0.0, "profile.npz", "base", -150.0, 5, None]]
    t, note = E.choose_lambda(table(lam), 0.15)
    assert not t.chosen.any() and "missing" in note                         # lambda 0's share unknown: no choice
    lam[0][9] = 0.12
    t, note = E.choose_lambda(table(lam), 0.15)
    assert t.index[t.chosen].tolist() == ["own1"] and t.lambda0_run.eq("base").all() and "thin" not in t.index
    lam[2][9] = 0.06
    t, note = E.choose_lambda(table(lam), 0.15)
    assert not t.chosen.any() and "stays off" in note
    lam[0][9] = 0.03                                                          # lambda 0 already under 5%
    t, note = E.choose_lambda(table(lam), 0.15)
    assert t.index[t.chosen].tolist() == ["base"] and "stays off" in note
    assert E.choose_lambda(table(grid), 0.15)[0] is None                      # no lambda above 0: no table


def test_own_slope_share_draws_its_own_cells():
    import scipy.sparse as sp
    torch.manual_seed(0)
    m = cvae.CVAE(30, 4, 1, d=3, width=12, dec_width=8, dropout=0.0)
    m.eval()
    rng = np.random.default_rng(0)
    data = cvae.Data(sp.csr_matrix(rng.poisson(2, (500, 30)).astype(np.float32)), rng.poisson(5, (500, 4)),
                     np.ones(500), np.zeros(500, dtype=int), torch.device("cpu"))
    rows, pairs = np.arange(100, 400), [(0, 2), (3, 7)]
    every = m.own_slopes(data.get(rows)[0], pairs).detach().numpy()
    assert cvae.own_slope_share(m, data, rows, pairs, seed=[0, 1]) == pytest.approx(float((every < 0).mean()))
    one = cvae.own_slope_share(m, data, rows, pairs, seed=[0, 1], max_cells=50, batch=16)
    assert one == cvae.own_slope_share(m, data, rows, pairs, seed=[0, 1], max_cells=50, batch=7)  # same cells
    sub = np.sort(np.random.default_rng([0, 1]).choice(rows, 50, replace=False))
    assert one == pytest.approx(float((m.own_slopes(data.get(sub)[0], pairs).detach().numpy() < 0).mean()))


def test_device_path_gives_the_host_paths_bits():
    """cvae.Data's device path matches the host path bit for bit: batches of any rows (unsorted, repeated, an
    empty row, none, all), a CSR with duplicate entries, a new ell, and a whole fit and prediction."""
    import scipy.sparse as sp
    rng = np.random.default_rng(3)
    n, g, p = 600, 40, 5
    X = sp.random(n, g, density=0.2, format="csr", random_state=4,
                  data_rvs=lambda k: rng.poisson(4, k) + 1.0).astype(np.float32)
    X = (sp.diags((np.arange(n) % 97 != 5).astype(np.float32)) @ X).tocsr()        # rows 5, 102, ... are empty
    X.eliminate_zeros()
    coo = X.tocoo()
    half = np.floor(coo.data / 2)
    dup = sp.csr_matrix((np.r_[half, coo.data - half][::-1], (np.r_[coo.row, coo.row][::-1],
                                                               np.r_[coo.col, coo.col][::-1])), shape=X.shape)
    dup.has_sorted_indices = False
    assert not dup.has_canonical_format
    A, ell, pool = rng.poisson(6, (n, p)), np.exp(rng.normal(0, 0.3, n)), rng.integers(0, 2, n)
    bits = lambda v: v.view(torch.int32) if v.dtype == torch.float32 else v
    cpu = torch.device("cpu")
    for M in (X, dup):
        dev, host = cvae.Data(M, A, ell, pool, cpu), cvae.Data(M, A, ell, pool, cpu, on_device=False)
        assert dev.on_device and dev.check_differences == 0 and not host.on_device
        assert dev.path().startswith("device") and host.path() == "host"
        for idx in [rng.permutation(n)[:128], np.array([5, 5, 0, n - 1, 102]), np.array([], dtype=int), np.arange(n)]:
            for x, y in zip(dev.get(idx), host.get(idx)):
                assert x.shape == y.shape and torch.equal(bits(x), bits(y))
    dev.ell = ell * 3
    assert torch.equal(dev.get(np.array([4, 2]))[2], torch.tensor(ell[[4, 2]] * 3, dtype=torch.float32))

    runs = []
    for on_device in (True, False):
        data = cvae.Data(X, A, ell, pool, cpu, on_device=on_device)
        unit = cvae.protein_unit(A[:400], ell[:400], np.ones((1, p))[pool[:400] * 0])
        torch.manual_seed(0)
        model = cvae.CVAE(g, p, 2, d=3, width=16, dec_width=8, dropout=0.1, bg_init=np.ones((2, p)), x_scale=unit,
                          fixed_bg=True)
        state, hist = cvae.fit(model, data, np.arange(400), np.arange(400, 500), batch_size=64, max_epochs=4,
                               warmup=2, patience=5, s_stop=4, n_iw=4, lambda_own=0.5, own_pairs=[(0, 1), (2, 3)],
                               own_k=1, log=lambda *_: None)
        model.load_state_dict(state)
        runs.append((state, [{k: v for k, v in r.items() if k != "seconds"} for r in hist],
                     cvae.predict(model, data, np.arange(500, n), S=10, seed=0, n_iw=4)))
    (s1, h1, p1), (s2, h2, p2) = runs
    assert h1 == h2
    assert all(torch.equal(s1[k], s2[k]) for k in s1)
    assert all(np.array_equal(p1[k], p2[k]) for k in p1)


def test_pit_clustering_tells_the_three_causes_apart():
    sys.path.insert(0, os.path.join(ROOT, "phase1"))
    import inner_checks as I
    rng = np.random.default_rng(0)
    n, k = 4000, 20
    ct = np.array(["T", "B"])[np.arange(n) % 2]
    log_ell = rng.normal(size=n)
    calm = rng.random((n, k))                                                  # calibrated: no clustering
    depth = calm.copy()                                                        # 10% of cells shifted one way
    hit = rng.random(n) < 0.1
    depth[hit] = np.where(log_ell[hit, None] > 0, depth[hit] * 0.1, 1 - (1 - depth[hit]) * 0.1)
    state = calm.copy()                                                        # 10% pushed both ways
    state[hit, : k // 2] *= 0.1
    state[hit, k // 2:] = 1 - (1 - state[hit, k // 2:]) * 0.1
    res = {name: I.pit_clustering(p, ct, log_ell, n_perm=10).set_index("cell_type").loc["all"]
           for name, p in [("calm", calm), ("depth", depth), ("state", state)]}
    assert abs(res["calm"].same_side_ratio - 1) < 0.1 and abs(res["calm"].opposite_ratio - 1) < 0.1
    assert res["depth"].same_side_ratio > 3 and res["depth"].opposite_ratio < 1
    assert res["depth"].spearman_high_minus_low_vs_log_ell < -0.1               # low PITs where ell is high
    assert res["state"].opposite_ratio > 1.5 and res["state"].opposite_z > 10   # the null keeps each protein's rate


def test_x_check_counts_cells_per_fold_and_donors_once():
    sys.path.insert(0, os.path.join(ROOT, "phase1"))
    import inner_checks as I
    xu = np.array([[0.01, 0.20, 0.0], [0.03, 0.20, 0.0], [0.01, 0.01, 0.0],     # pool 1: d1 in two folds, d2
                   [0.09, 0.02, 0.0], [0.02, 0.05, 0.0], [0.03, 0.05, 0.0]])    # pool 2: d3, d4 in two folds
    floor = np.array([[1, 1, 0], [1, 1, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 1, 0]], dtype=bool)
    pool = np.array(["1", "1", "1", "2", "2", "2"])
    donor = np.array(["d1", "d1", "d2", "d3", "d4", "d4"])
    t = I.x_check(xu, floor, pool, donor, ["1", "2"], ["A", "B", "C"]).set_index(["pool", "antibody"])
    assert t.loc[("1", "A"), "floor_cells"] == 3 and t.loc[("1", "A"), "donors"] == 2     # d1's rows, one donor
    assert t.loc[("1", "A"), "median_x_over_unit"] == 0.01 and t.loc[("1", "A"), "at_most_5pct"]
    assert t.loc[("1", "B"), "median_x_over_unit"] == 0.20 and not t.loc[("1", "B"), "at_most_5pct"]
    assert t.loc[("2", "A"), "floor_cells"] == 1 and not t.loc[("2", "A"), "at_most_5pct"]
    assert t.loc[("2", "B"), "median_x_over_unit"] == 0.05 and t.loc[("2", "B"), "at_most_5pct"]   # 5% passes
    assert t.loc[("2", "B"), "donors"] == 2
    assert t.loc[("1", "C"), "floor_cells"] == 0 and np.isnan(t.loc[("1", "C"), "median_x_over_unit"])
    assert len(t) == 6 and t.at_most_5pct.sum() == 2                           # a pair without floor cells fails


def test_prediction_median_is_the_decoders_x():
    """obsm cvae, which the x check and the Xenium cells read, is the median over the prior draws of x itself, the
    decoder's output: no depth factor or background in it (with a per sample term, no l^beta_i or gamma either)."""
    import anndata as ad
    import scipy.sparse as sp
    sys.path.insert(0, os.path.join(ROOT, "phase1"))
    import train_cvae as T
    rng = np.random.default_rng(2)
    n, g, p, S = 40, 15, 4, 11
    X = sp.csr_matrix(rng.poisson(2, (n, g)).astype(np.float32))
    A, ell, pool = rng.poisson(5, (n, p)), np.exp(rng.normal(0, 0.3, n)), rng.integers(0, 2, n)
    torch.manual_seed(0)
    model = cvae.CVAE(g, p, 2, d=3, width=16, dec_width=8, dropout=0.1, bg_init=np.ones((2, p)),
                      x_scale=np.full(p, 3.0), fixed_bg=True)
    idx = np.arange(5, n)
    preds = [cvae.predict(model, cvae.Data(X, A, ell * s, pool, torch.device("cpu")), idx, S=S, seed=7, n_iw=2)
             for s in (1.0, 4.0)]
    assert np.array_equal(preds[0]["median"], preds[1]["median"])                 # no depth factor in it
    with torch.no_grad():
        u = cvae.Data(X, A, ell, pool, torch.device("cpu")).get(idx)[0]
        mu, ls = model.prior(model.summary(u))
        eps = torch.randn((S,) + tuple(mu.shape), generator=torch.Generator().manual_seed(7))
        x = model.decode(mu + torch.exp(ls) * eps).numpy()
    assert np.array_equal(preds[0]["median"], np.quantile(x, [0.05, 0.5, 0.95], axis=0)[1])
    names = [f"P{j}" for j in range(p)]
    obs = pd.DataFrame({c: "a" for c in T.OBS}, index=[f"c{i}" for i in range(n)])
    a = ad.AnnData(X=X, obs=obs, obsm={"protein_clr": pd.DataFrame(rng.normal(size=(n, p)), index=obs.index,
                                                                   columns=names)})
    out = T.prediction_adata(a, idx, names, preds[0], ell)
    assert np.array_equal(out.obsm["cvae"].to_numpy(), preds[0]["median"].astype(np.float32))
    # the same weights with the per sample term: beta_i, gamma and tau move the counts, not x
    comb = cvae.CVAE(g, p, 2, d=3, width=16, dec_width=8, dropout=0.1, bg_init=np.ones((2, p)),
                     x_scale=np.full(p, 3.0), fixed_bg=True, n_samples=2)
    comb.load_state_dict(model.state_dict(), strict=False)
    with torch.no_grad():
        comb.ell_exponent.copy_(torch.tensor([0.5, 1.0, 1.5, 2.0]))
        comb.log_gamma.copy_(torch.tensor([0.3, -0.2]))
        comb.log_tau.fill_(math.log(0.6))
    pc = cvae.predict(comb, cvae.Data(X, A, ell, pool, torch.device("cpu")), idx, S=S, seed=7, n_iw=2)
    assert np.array_equal(pc["median"], preds[0]["median"]) and not np.array_equal(pc["pit"], preds[0]["pit"])
    out = T.prediction_adata(a, idx, names, pc, ell)
    assert np.array_equal(out.obsm["cvae"].to_numpy(), preds[0]["median"].astype(np.float32))


def test_combined_term_mean_likelihood_prior_and_checkpoint(tmp_path):
    """The per sample term's mean ell bg + ell^beta_i gamma_s x and its NB likelihood, gamma = 1 without a log gamma,
    the prior on log gamma, a training cell taking its own sample's gamma, and a checkpoint with and without it."""
    from scipy.stats import norm
    rng = np.random.default_rng(8)
    n, p = 7, 3
    bg = np.array([[0.5, 1.0, 2.0], [1.5, 0.2, 0.7]], dtype=np.float32)
    m = cvae.CVAE(6, p, 2, d=2, width=8, dec_width=4, bg_init=bg, fixed_bg=True, n_samples=3, tau_init=0.4)
    beta, lgam = np.array([0.6, 1.0, 1.7]), np.array([-0.3, 0.1, 0.5])
    with torch.no_grad():
        m.ell_exponent.copy_(torch.tensor(beta))
        m.log_gamma.copy_(torch.tensor(lgam))
    x, ell = rng.uniform(0, 30, (n, p)), np.exp(rng.normal(0, 0.4, n))
    pool, s = rng.integers(0, 2, n), rng.integers(0, 3, n)
    f, i = (lambda v: torch.tensor(v, dtype=torch.float32)), (lambda v: torch.tensor(v, dtype=torch.long))
    want = ell[:, None] * bg[pool] + ell[:, None] ** beta * np.exp(lgam[s])[:, None] * x
    assert np.allclose(m.mean(f(x), f(ell), i(pool), f(lgam[s])).detach().numpy(), want, rtol=1e-5)
    a = rng.poisson(want)
    th = m.theta().detach().numpy()
    ll = m.loglik(f(a), f(x), f(ell), i(pool), f(lgam[s])).detach().numpy()
    assert np.allclose(ll, nbinom.logpmf(a, th, th / (th + want)).sum(1), atol=1e-3)
    assert np.allclose(m.mean(f(x), f(ell), i(pool)).detach().numpy(),
                       ell[:, None] * bg[pool] + ell[:, None] ** beta * x, rtol=1e-5)          # no log gamma: gamma 1
    plain = cvae.CVAE(6, p, 2, d=2, width=8, dec_width=4, bg_init=bg, fixed_bg=True)
    assert np.allclose(plain.mean(f(x), f(ell), i(pool)).detach().numpy(), ell[:, None] * (bg[pool] + x), rtol=1e-6)
    assert np.isclose(float(m.gamma_log_prior()), norm.logpdf(lgam, 0, 0.4).sum(), atol=1e-5)
    obj, _ = m.objective(torch.rand(n, 6), f(a), f(ell), i(pool), sample=torch.zeros(n, dtype=torch.long))
    obj.sum().backward()
    assert m.log_gamma.grad[0] != 0 and not m.log_gamma.grad[1:].any()   # only the batch's sample is touched
    cvae.save(m, str(tmp_path / "m.pt"))
    m2, _ = cvae.load(str(tmp_path / "m.pt"))
    assert m2.n_samples == 3 and torch.equal(m2.log_gamma, m.log_gamma) and torch.equal(m2.ell_exponent, m.ell_exponent)
    assert float(m2.tau()) == pytest.approx(0.4)
    old = {k: v for k, v in plain.config.items() if k not in ("n_samples", "tau_init", "center_gamma")}   # from before
    torch.save({"config": old, "state": plain.state_dict()}, tmp_path / "old.pt")
    m3, _ = cvae.load(str(tmp_path / "old.pt"))
    assert m3.n_samples == 0 and not hasattr(m3, "log_gamma")


def test_combined_term_prediction_integrates_one_gamma_per_draw():
    """A new sample's predictive counts integrate gamma over N(0, tau^2): counts drawn from the model, every cell its
    own sample, have flat randomized PITs, and with tau at its floor (gamma ignored) the same counts fall outside far
    more often. A draw's gamma is shared by the cell's proteins, in the predictive counts' means and in the prior draw
    estimate: for a decoder that ignores z, one prior draw's estimate is the integral over one shared gamma, not the
    product of one integral per protein."""
    import scipy.sparse as sp
    rng = np.random.default_rng(4)
    n, g, p = 1500, 12, 6
    X = sp.csr_matrix(rng.poisson(2, (n, g)).astype(np.float32))
    ell, pool, idx = np.exp(rng.normal(0, 0.3, n)), np.zeros(n, dtype=int), np.arange(n)
    torch.manual_seed(1)
    m = cvae.CVAE(g, p, 1, d=2, width=16, dec_width=8, dropout=0.0, bg_init=np.full((1, p), 0.5),
                  x_scale=np.full(p, 60.0), fixed_bg=True, n_samples=3)
    with torch.no_grad():
        m.ell_exponent.copy_(torch.linspace(0.6, 1.4, p))
        m.log_tau.fill_(math.log(0.6))
        m.log_theta.fill_(math.log(50.0))
    counts, _ = cvae.simulate(m, cvae.Data(X, np.zeros((n, p)), ell, pool, torch.device("cpu")), idx,
                              [f"s{c}" for c in idx], seed=5)
    data = cvae.Data(X, counts, ell, pool, torch.device("cpu"))
    inside = lambda q: float(((q >= 0.05) & (q <= 0.95)).mean())
    pit = cvae.predict(m, data, idx, S=200, seed=0, n_iw=0)["pit"]
    assert abs(inside(pit) - 0.9) < 0.025
    with torch.no_grad():
        m.log_tau.fill_(math.log(cvae.TAU_MIN))
    assert inside(cvae.predict(m, data, idx, S=200, seed=0, n_iw=0)["pit"]) < inside(pit) - 0.1
    with torch.no_grad():
        m.log_tau.fill_(math.log(0.6))
        m.decoder[-1].weight.zero_()                                          # x the same for every z
        u, _, el, pl = data.get(np.array([0]))
        x = m.decode(torch.zeros(1, m.d))
        G = torch.randn((50, 1), generator=torch.Generator().manual_seed(3))
        means = m.mean(x.expand(50, 1, p), el, pl, G)                         # 50 draws: one gamma each, all proteins
        ratio = (means - el[:, None] * m.bg(pl)) / (torch.exp(m.ell_exponent * torch.log(el)[:, None]) * x)
        assert torch.allclose(ratio, torch.exp(G)[..., None].expand_as(ratio), rtol=1e-5)
        a1 = torch.round(m.mean(x, el, pl, torch.tensor([0.9])))             # every protein at gamma = e^0.9
        est = float(m.evaluate(u, a1, el, pl, torch.zeros((1, 1, m.d)))["pred_ll"])
        grid = 0.6 * torch.linspace(-7, 7, 4001)
        w = torch.distributions.Normal(0.0, 0.6).log_prob(grid) + math.log(float(grid[1] - grid[0]))
        per = cvae.nb_logpmf(a1, m.mean(x, el, pl, grid[:, None]), m.theta())[:, 0]     # grid x proteins
        shared = float(torch.logsumexp(per.sum(1) + w, 0))
        separate = float(torch.logsumexp(per + w[:, None], 0).sum())
    assert abs(est - shared) < 2e-3 and abs(shared - separate) > 1


def test_log_integral_gamma_matches_a_fine_grid():
    """The integral over log gamma inside a draw, on ADT-like counts (46 proteins, about 10 expressed per cell with 80 to
    900 counts, dispersions 4 to 30) and tau from 0.1 to 0.5: adaptive Gauss-Hermite matches a fine grid in float64, and
    to float32's rounding of the NB terms in float32, where plain Gauss-Hermite on the prior steps over narrow peaks."""
    rng = np.random.default_rng(0)
    n, p = 300, 46
    theta = torch.tensor(rng.uniform(4, 30, p))
    b = torch.tensor(rng.uniform(0.3, 15, (n, p)))
    s = torch.tensor(np.where(rng.random((n, p)) < 10 / 46, rng.uniform(80, 900, (n, p)), rng.uniform(0, 3, (n, p))))
    g = torch.linspace(-3, 3, 30001, dtype=torch.float64)
    t, w = np.polynomial.hermite.hermgauss(9)
    for tau in (0.1, 0.3, 0.5):
        mu = (b + s * torch.exp(torch.tensor(rng.normal(0, tau, (n, 1))))).numpy()
        a = torch.tensor(rng.negative_binomial(theta.numpy() * np.ones_like(mu), theta.numpy() / (theta.numpy() + mu)), dtype=torch.float64)
        f = cvae.nb_logpmf(a[None], b[None] + s[None] * torch.exp(g)[:, None, None], theta).sum(-1)
        ref = torch.logsumexp(f - 0.5 * (g[:, None] / tau) ** 2, 0) + math.log(float(g[1] - g[0])) - math.log(tau * math.sqrt(2 * math.pi))
        assert float((cvae.log_integral_gamma(a, b, s, theta, tau) - ref).abs().max()) < 1e-7
        f32 = cvae.log_integral_gamma(a.float(), b.float(), s.float(), theta.float(), tau).double()
        assert float((f32 - ref).abs().max()) < 2e-2 and abs(float((f32 - ref).mean())) < 1e-3
        plain = torch.logsumexp(torch.stack([cvae.nb_logpmf(a, b + s * math.exp(math.sqrt(2) * tau * tj), theta).sum(-1)
                                             + math.log(wj / math.sqrt(math.pi)) for tj, wj in zip(t, w)]), 0)
        if tau == 0.5:
            assert float((plain - ref).abs().max()) > 1                        # why the nodes follow each peak


def test_combined_term_inner_score_integrates_gamma():
    """The importance weighted estimate (the inner score) and the prior draw estimate integrate gamma over N(0, tau^2)
    inside each draw for a cell of a new sample: with many draws of z both match log p(a | u) summed on a grid over z
    and log gamma."""
    import scipy.sparse as sp
    rng = np.random.default_rng(6)
    g, p = 10, 3
    X = sp.csr_matrix(rng.poisson(2, (1, g)).astype(np.float32))
    torch.manual_seed(2)
    m = cvae.CVAE(g, p, 1, d=1, width=8, dec_width=6, dropout=0.0, bg_init=np.full((1, p), 0.8),
                  x_scale=np.full(p, 20.0), fixed_bg=True, n_samples=2)
    m.eval()
    beta, tau = torch.tensor([0.7, 1.0, 1.3]), 0.4
    with torch.no_grad():
        m.ell_exponent.copy_(beta)
        m.log_tau.fill_(math.log(tau))
    data = cvae.Data(X, np.zeros((1, p)), np.array([1.3]), np.zeros(1, dtype=int), torch.device("cpu"))
    u, _, el, pl = data.get(np.array([0]))
    a = torch.tensor([[12.0, 30.0, 7.0]])
    with torch.no_grad():
        mu_p, ls_p = m.prior(m.summary(u))
        zs = mu_p[0, 0] + torch.exp(ls_p[0, 0]) * torch.linspace(-9, 9, 1201)
        gs = tau * torch.linspace(-7, 7, 701)
        x = m.decode(zs[:, None])                                                        # z grid x proteins
        mean = el * m.background()[0] + el ** beta * torch.exp(gs)[None, :, None] * x[:, None, :]
        ll = cvae.nb_logpmf(a, mean, m.theta()).sum(-1)                                  # z grid x gamma grid
        wz = torch.distributions.Normal(mu_p[0, 0], torch.exp(ls_p[0, 0])).log_prob(zs) + math.log(float(zs[1] - zs[0]))
        wg = torch.distributions.Normal(0.0, tau).log_prob(gs) + math.log(float(gs[1] - gs[0]))
        exact = float(torch.logsumexp((ll + wz[:, None] + wg[None, :]).flatten(), 0))
        gen = torch.Generator().manual_seed(4)
        K = 100000                                     # z is still sampled: at 20,000 draws the estimates spread by 0.016
        r = m.evaluate(u, a, el, pl, torch.randn((K, 1, 1), generator=gen), eps_iw=torch.randn((K, 1, 1), generator=gen))
    # the prior sits 1.2 SD from the integrand's mass along z, so its estimate spreads about twice the helper's
    assert abs(float(r["iw_ll"]) - exact) < 0.01 and abs(float(r["pred_ll"]) - exact) < 0.02


def test_simulate_draws_one_gamma_per_sample():
    """The null's counts: one log gamma per sample, shared by all its cells, with spread tau; none without the term."""
    import scipy.sparse as sp
    rng = np.random.default_rng(7)
    n, g, p = 1200, 10, 4
    X = sp.csr_matrix(rng.poisson(2, (n, g)).astype(np.float32))
    data = cvae.Data(X, np.zeros((n, p)), np.ones(n), np.zeros(n, dtype=int), torch.device("cpu"))
    groups = np.repeat([f"s{k}" for k in range(300)], 4)
    torch.manual_seed(0)
    base = cvae.CVAE(g, p, 1, d=2, width=8, dec_width=6, dropout=0.0, bg_init=np.full((1, p), 0.5),
                     x_scale=np.full(p, 200.0), fixed_bg=True)
    assert not cvae.simulate(base, data, np.arange(n), groups, seed=1)[1].any()
    m = cvae.CVAE(g, p, 1, d=2, width=8, dec_width=6, dropout=0.0, bg_init=np.full((1, p), 0.5),
                  x_scale=np.full(p, 200.0), fixed_bg=True, n_samples=5)
    m.load_state_dict(base.state_dict(), strict=False)
    with torch.no_grad():
        m.log_tau.fill_(math.log(0.5))
        m.decoder[-1].weight.zero_()                                          # x the same in every cell
    counts, lg = cvae.simulate(m, data, np.arange(n), groups, seed=1)
    per = pd.Series(lg).groupby(groups)
    assert (per.nunique() == 1).all() and per.first().nunique() == 300
    assert abs(per.first().std() - 0.5) < 0.06
    level = pd.Series(np.log(counts.mean(1))).groupby(groups).mean()
    assert spearmanr(level, per.first().reindex(level.index)).statistic > 0.95
    again, lg2 = cvae.simulate(m, data, np.arange(n), groups, seed=1)
    assert np.array_equal(again, counts) and np.array_equal(lg2, lg)


def test_fit_with_the_combined_term_recovers_sample_scales():
    """Counts drawn with a gamma per sample and a depth exponent per protein: the fit ranks the training samples'
    gamma, finds their spread, orders the exponents, and stops on new samples whose gamma it integrates."""
    import scipy.sparse as sp
    rng = np.random.default_rng(0)
    n, n_genes, n_prot, n_s = 2400, 60, 4, 8
    z = rng.normal(size=(n, 2))
    rna = rng.poisson(np.exp(0.8 * z @ rng.normal(size=(2, n_genes)) / np.sqrt(2) + 1.0))
    x = 30 * np.log1p(np.exp(z @ rng.normal(size=(2, n_prot)) * 1.5))
    sample = np.arange(n) % n_s
    log_gamma, beta = rng.normal(0, 0.4, n_s), np.array([0.6, 1.0, 1.4, 1.0])
    bg, ell = np.full((1, n_prot), 3.0), np.exp(rng.normal(0, 0.3, n))
    mean = ell[:, None] * bg + ell[:, None] ** beta * np.exp(log_gamma[sample])[:, None] * x
    A = rng.negative_binomial(20, 20 / (20 + mean))
    train, val = np.flatnonzero(sample < 6), np.flatnonzero(sample >= 6)          # samples 6 and 7 are new
    data = cvae.Data(sp.csr_matrix(rna.astype(np.float32)), A, ell, np.zeros(n, int), torch.device("cpu"),
                     sample=np.where(sample < 6, sample, -1))
    torch.manual_seed(0)
    model = cvae.CVAE(n_genes, n_prot, 1, d=4, width=32, dec_width=16, dropout=0.0, bg_init=bg,
                      x_scale=cvae.protein_unit(A[train], ell[train], bg), fixed_bg=True, n_samples=6)
    state, hist = cvae.fit(model, data, train, val, lr=1e-2, batch_size=128, max_epochs=40, warmup=5, patience=10,
                           s_stop=8, n_iw=8, log=lambda *_: None)
    model.load_state_dict(state)
    assert spearmanr(model.log_gamma.detach().numpy(), log_gamma[:6]).statistic > 0.8
    assert 0.15 < float(model.tau()) < 0.8 and all("tau" in r for r in hist)
    b = model.ell_exponent.detach().numpy()
    assert b[0] < b[1] < b[2]
    assert np.isfinite(hist[-1]["val_iw_ll"]) and hist[-1]["val_iw_ll"] > hist[0]["val_iw_ll"]
    with pytest.raises(AssertionError):                                          # a training cell needs its gamma
        cvae.fit(model, data, val, train, max_epochs=1, log=lambda *_: None)


def test_centered_log_gamma_sums_to_zero_and_ignores_a_shared_shift():
    """With center_gamma the training samples' log gamma are g minus its mean: they sum to 0, and the loss (the cells'
    objective and the prior, as fit takes them) is the same when every g_s shifts by one constant, so its gradient in g
    sums to 0. Without center_gamma log gamma is the parameter itself, as in every run before it."""
    rng = np.random.default_rng(3)
    n, p, n_s = 40, 3, 5
    bg = np.array([[0.5, 1.0, 2.0]], dtype=np.float32)
    f, i = (lambda v: torch.tensor(v, dtype=torch.float32)), (lambda v: torch.tensor(v, dtype=torch.long))
    torch.manual_seed(0)
    m = cvae.CVAE(6, p, 1, d=2, width=8, dec_width=4, dropout=0.0, bg_init=bg, fixed_bg=True, n_samples=n_s,
                  tau_init=0.3, center_gamma=True)
    g = rng.normal(0.4, 0.2, n_s)
    with torch.no_grad():
        m.log_gamma.copy_(f(g))
    lg = m.sample_log_gamma()
    assert abs(float(lg.sum())) < 1e-5 and np.allclose(lg.detach().numpy(), g - g.mean(), atol=1e-6)
    u, a = torch.rand(n, 6), f(rng.poisson(5, (n, p)))
    ell, pool, s = f(np.exp(rng.normal(0, 0.3, n))), i(np.zeros(n)), i(rng.integers(0, n_s, n))

    def loss():
        torch.manual_seed(1)                                             # the same helper draw each time
        obj, _ = m.objective(u, a, ell, pool, sample=s)
        return -obj.mean() - m.gamma_log_prior() / n

    l0 = loss()
    m.zero_grad()
    l0.backward()
    assert m.log_gamma.grad.abs().max() > 1e-3 and abs(float(m.log_gamma.grad.sum())) < 1e-6
    with torch.no_grad():
        m.log_gamma.add_(0.7)
    assert float(loss()) == pytest.approx(float(l0), abs=1e-5)
    raw = cvae.CVAE(6, p, 1, d=2, width=8, dec_width=4, bg_init=bg, fixed_bg=True, n_samples=n_s)
    assert not raw.center_gamma and raw.sample_log_gamma() is raw.log_gamma


def test_center_gamma_saves_loads_and_leaves_runs_without_the_term_alone(tmp_path):
    """center_gamma is saved with the model; a checkpoint from before it loads uncentered, as it trained; and without
    the per sample term the flag changes nothing: a toy fit gives the same weights and history bit for bit."""
    import scipy.sparse as sp
    m = cvae.CVAE(6, 3, 1, d=2, width=8, dec_width=4, fixed_bg=True, n_samples=3, center_gamma=True)
    with torch.no_grad():
        m.log_gamma.copy_(torch.tensor([0.2, 0.5, 0.9]))
    cvae.save(m, str(tmp_path / "c.pt"))
    m2, _ = cvae.load(str(tmp_path / "c.pt"))
    assert m2.center_gamma and torch.equal(m2.sample_log_gamma(), m.sample_log_gamma())
    old = {k: v for k, v in m.config.items() if k != "center_gamma"}          # a term run from before the flag
    torch.save({"config": old, "state": m.state_dict()}, tmp_path / "old.pt")
    m3, _ = cvae.load(str(tmp_path / "old.pt"))
    assert not m3.center_gamma and torch.equal(m3.sample_log_gamma(), m.log_gamma)
    rng = np.random.default_rng(5)
    n, g, p = 300, 10, 3
    X, A = sp.csr_matrix(rng.poisson(2, (n, g)).astype(np.float32)), rng.poisson(6, (n, p)).astype(np.float32)
    data = cvae.Data(X, A, np.exp(rng.normal(0, 0.3, n)), np.zeros(n, dtype=int), torch.device("cpu"))
    runs = []
    for flag in (False, True):
        torch.manual_seed(2)
        mm = cvae.CVAE(g, p, 1, d=2, width=8, dec_width=4, bg_init=np.ones((1, p)), x_scale=np.full(p, 5.0),
                       fixed_bg=True, center_gamma=flag)
        state, hist = cvae.fit(mm, data, np.arange(240), np.arange(240, n), batch_size=64, max_epochs=3, warmup=1,
                               s_stop=4, n_iw=4, log=lambda *_: None)
        runs.append((state, [{k: v for k, v in r.items() if k != "seconds"} for r in hist]))
    assert runs[0][0].keys() == runs[1][0].keys() and all(torch.equal(runs[0][0][k], runs[1][0][k]) for k in runs[0][0])
    assert runs[0][1] == runs[1][1] and "g_mean" not in runs[0][1][0]


def test_centered_fit_finds_the_samples_spread_with_an_offset():
    """Counts drawn with sample scales centered away from 0 (log gamma ~ N(0.5, 0.4^2)): centered, the fit ranks the
    training samples' gamma, its centered values sum to 0, tau ends within a tenth of their SD (their spread, which
    is now their root mean square), and the history logs the raw g's mean and SD beside tau."""
    import scipy.sparse as sp
    rng = np.random.default_rng(0)
    n, n_genes, n_prot, n_s = 2400, 60, 4, 8
    z = rng.normal(size=(n, 2))
    rna = rng.poisson(np.exp(0.8 * z @ rng.normal(size=(2, n_genes)) / np.sqrt(2) + 1.0))
    x = 30 * np.log1p(np.exp(z @ rng.normal(size=(2, n_prot)) * 1.5))
    sample = np.arange(n) % n_s
    log_gamma = 0.5 + rng.normal(0, 0.4, n_s)
    bg, ell = np.full((1, n_prot), 3.0), np.exp(rng.normal(0, 0.3, n))
    A = rng.negative_binomial(20, 20 / (20 + ell[:, None] * bg + ell[:, None] * np.exp(log_gamma[sample])[:, None] * x))
    train, val = np.flatnonzero(sample < 6), np.flatnonzero(sample >= 6)
    data = cvae.Data(sp.csr_matrix(rna.astype(np.float32)), A, ell, np.zeros(n, int), torch.device("cpu"),
                     sample=np.where(sample < 6, sample, -1))
    torch.manual_seed(0)
    model = cvae.CVAE(n_genes, n_prot, 1, d=4, width=32, dec_width=16, dropout=0.0, bg_init=bg,
                      x_scale=cvae.protein_unit(A[train], ell[train], bg), fixed_bg=True, n_samples=6, center_gamma=True)
    state, hist = cvae.fit(model, data, train, val, lr=1e-2, batch_size=128, max_epochs=40, warmup=5, patience=10,
                           s_stop=8, n_iw=8, log=lambda *_: None)
    model.load_state_dict(state)
    lg = model.sample_log_gamma().detach().numpy()
    assert spearmanr(lg, log_gamma[:6]).statistic > 0.8 and abs(lg.sum()) < 1e-4
    assert all("g_mean" in r and "g_sd" in r for r in hist)
    assert abs(float(model.tau()) - lg.std()) < 0.1 * lg.std()


def test_draw_log_gamma_one_per_sample_and_simulate_uses_it():
    """One log gamma per group, shared by its cells, with spread tau and a seed of its own; zeros without the term;
    simulate's gammas are the helper's on seed + 1."""
    import scipy.sparse as sp
    groups = np.repeat([f"s{k}" for k in range(400)], 3)[np.random.default_rng(0).permutation(1200)]
    plain = cvae.CVAE(6, 3, 1, d=2, width=8, dec_width=4, fixed_bg=True)
    assert not cvae.draw_log_gamma(plain, groups, seed=3).any()
    m = cvae.CVAE(6, 3, 1, d=2, width=8, dec_width=4, fixed_bg=True, n_samples=2)
    with torch.no_grad():
        m.log_tau.fill_(math.log(0.4))
    lg = cvae.draw_log_gamma(m, groups, seed=3)
    per = pd.Series(lg).groupby(groups)
    assert (per.nunique() == 1).all() and per.first().nunique() == 400 and abs(per.first().std() - 0.4) < 0.05
    assert np.array_equal(lg, cvae.draw_log_gamma(m, groups, seed=3)) and not np.array_equal(lg, cvae.draw_log_gamma(m, groups, seed=4))
    rng = np.random.default_rng(1)
    data = cvae.Data(sp.csr_matrix(rng.poisson(2, (1200, 6)).astype(np.float32)), np.zeros((1200, 3)), np.ones(1200),
                     np.zeros(1200, dtype=int), torch.device("cpu"))
    assert np.array_equal(cvae.simulate(m, data, np.arange(1200), groups, seed=8)[1], cvae.draw_log_gamma(m, groups, seed=9))


def test_pass_items_counts_the_combined_terms_items_1_to_4():
    sys.path.insert(0, os.path.join(ROOT, "phase1"))
    import inner_checks as I
    e = np.r_[np.ones(78, bool), np.zeros(198, bool)]
    cov = np.r_[np.full(68, 0.9), np.full(10, 0.80), np.full(198, 0.97)]           # 10 expressed under 85%, none over 95%
    pit_ok = np.r_[np.ones(78, bool), np.ones(194, bool), np.zeros(4, bool)]       # 194 of 198 unexpressed inside by PIT
    cal = pd.DataFrame({"expressed_in_type": e, "coverage90": cov, "pass_pit": pit_ok})
    r = I.pass_items(cal, [0.85, 0.90, 0.95, 0.93, 0.88])                        # the bounds themselves are inside
    assert (r["expressed_below_85"], r["expressed_above_95"], r["unexpressed_inside_by_pit"]) == (10, 0, 194)
    assert r["items_1_to_4"] and (r["expressed_pairs"], r["unexpressed_pairs"]) == (78, 198)
    cal.loc[67, "coverage90"] = 0.84                                               # an 11th expressed pair under 85%
    assert not I.pass_items(cal, [0.9] * 5)["item1"]
    cal.loc[67, "coverage90"] = 0.96                                               # instead the 1st over 95%
    r = I.pass_items(cal, [0.9] * 5)
    assert r["item1"] and r["item2"] and r["expressed_above_95"] == 1
    cal.loc[60:65, "coverage90"] = 0.99                                            # 7 over 95%
    assert not I.pass_items(cal, [0.9] * 5)["item2"]
    cal.loc[60:65, "coverage90"] = 0.9
    cal.loc[100, "pass_pit"] = False                                               # 193 inside by PIT
    assert not I.pass_items(cal, [0.9] * 5)["item3"]
    cal.loc[100, "pass_pit"] = True
    assert not I.pass_items(cal, [0.9, 0.9, 0.951, 0.9, 0.9])["item4"] and I.pass_items(cal, [0.9] * 5)["items_1_to_4"]


def test_ell_trend_splits_within_and_between_donors():
    """Extremes that follow the donor's depth read as between donors, those that follow a cell's depth within its donor
    as within; donors with under 20 cells of the type are left out."""
    sys.path.insert(0, os.path.join(ROOT, "phase1"))
    import inner_checks as I
    rng = np.random.default_rng(0)
    donors, n = 12, 60
    d = rng.normal(0, 0.5, donors)                                                 # donors' log depth
    rows = []
    for t in ("T", "B"):
        for j in range(donors):
            e = rng.normal(0, 0.2, n)                                              # cells' depth within the donor
            drive = d[j] if t == "T" else 3 * e                                    # T: the donor; B: the cell
            ph, pl = 0.3 / (1 + np.exp(4 * drive)), 0.3 / (1 + np.exp(-4 * drive))
            for c in range(n):
                u = rng.random(10)
                rows.append((t, f"d{j}", d[j] + e[c], np.r_[np.where(u < ph[c] if t == "B" else u < ph, 0.97,
                                                                      np.where(u > 1 - (pl[c] if t == "B" else pl), 0.03, 0.5)),
                                                             rng.random(2)]))
    rows += [("T", "few", 0.0, np.r_[np.full(10, 0.97), rng.random(2)])] * 10      # a donor with 10 cells of T
    ct, donor = np.array([r[0] for r in rows]), np.array([r[1] for r in rows])
    log_ell, pit = np.array([r[2] for r in rows]), np.array([r[3] for r in rows])
    prots = [f"P{k}" for k in range(12)]
    expressed = pd.DataFrame([[k < 10 for k in range(12)]] * 2, index=["B", "T"], columns=prots)
    t = I.ell_trend(pit, ct, donor, log_ell, prots, expressed).set_index("cell_type")
    assert t.loc["T", "donors"] == 12 and t.loc["T", "cells"] == 12 * n
    assert t.loc["T", "between_donors"] < -0.8 and abs(t.loc["T", "within_donors"]) < 0.1 and t.loc["T", "total"] < -0.3
    assert t.loc["B", "within_donors"] < -0.3
    assert 0.6 < t.loc["T", "log_ell_variance_between_donors"] < 1


def test_pool_background_protein_part_is_the_models_mean():
    """The protein part of the expected count per unit depth: x without the per sample term, and with it the mean over a
    new sample's gamma of the model's protein term, l^(beta_i - 1) E[gamma] x."""
    sys.path.insert(0, os.path.join(ROOT, "phase1"))
    import pool_background as PB
    rng = np.random.default_rng(3)
    n, p = 20, 4
    x, ell = rng.uniform(0, 20, (n, p)), np.exp(rng.normal(0, 0.4, n))
    plain = cvae.CVAE(6, p, 1, d=2, width=8, dec_width=4, bg_init=np.full((1, p), 2.0), fixed_bg=True)
    assert np.array_equal(PB.protein_part(plain, x, ell), x)
    m = cvae.CVAE(6, p, 1, d=2, width=8, dec_width=4, bg_init=np.full((1, p), 2.0), fixed_bg=True, n_samples=3)
    with torch.no_grad():
        m.ell_exponent.copy_(torch.tensor([0.6, 1.0, 1.2, 0.8]))
        m.log_tau.fill_(math.log(0.3))
    part = PB.protein_part(m, x, ell)
    beta = np.array([0.6, 1.0, 1.2, 0.8])
    assert np.allclose(part, ell[:, None] ** (beta - 1) * np.exp(0.3 ** 2 / 2) * x)
    G = torch.randn((100000, n), generator=torch.Generator().manual_seed(0), dtype=torch.float64) * 0.3
    with torch.no_grad():
        mean = m.mean(torch.tensor(x), torch.tensor(ell), torch.zeros(n, dtype=torch.long), G).mean(0).numpy()
    assert np.allclose(mean / ell[:, None] - 2.0, part, rtol=5e-3)


def test_beta_reading_weights_types_by_cells_and_reads_the_ranges():
    sys.path.insert(0, os.path.join(ROOT, "phase1"))
    import beta_reading as BR
    rel = pd.DataFrame({"fold": [0, 0, 1, 1], "cell_type": ["T", "B", "T", "B"], "training_cells": [3000, 1000, 3000, 1000],
                        "r_full_within_donors": [0.80, 0.60, 0.82, 0.62],
                        "r_full_within_donors_min_over_splits": [0.78, 0.58, 0.80, 0.60],
                        "r_full_within_donors_max_over_splits": [0.81, 0.61, 0.84, 0.64]})
    prots = ["A", "B", "C", "D", "E"]
    expressed = pd.DataFrame([[True, True, True, True, True], [False, False, False, False, True]], index=["T", "B"],
                             columns=prots)
    rp = BR.protein_reliability(rel, expressed, prots).set_index(["fold", "protein"])
    assert rp.loc[(0, "A"), "reliability"] == pytest.approx(0.80) and rp.loc[(0, "A"), "types"] == "T"
    assert rp.loc[(0, "E"), "reliability"] == pytest.approx((3000 * 0.80 + 1000 * 0.60) / 4000)     # weighted by cells
    betas = pd.DataFrame({"A": [0.79, 0.83], "B": [0.50, 0.55], "C": [0.90, 0.97], "D": [1.10, 1.20], "E": [0.70, 0.76]},
                         index=[0, 1])
    t = BR.beta_table(betas, BR.protein_reliability(rel, expressed, prots)).set_index("protein")
    assert t.loc["A", "reading"] == BR.READINGS[0] and t.loc["B", "reading"] == BR.READINGS[1]
    assert t.loc["C", "reading"] == BR.READINGS[2] and t.loc["D", "reading"] == BR.READINGS[3]
    assert t.loc["E", "reading"] == BR.READINGS[0]                     # 0.70 to 0.76 against 0.73 to 0.79
    assert t.loc["A", "reliability_lo"] == pytest.approx(0.78) and t.loc["A", "reliability_hi"] == pytest.approx(0.84)
    assert BR.reading(np.nan, 1.0, 0.7, 0.8) == "not read"


def test_donor_checks_count_one_sided_donors():
    sys.path.insert(0, os.path.join(ROOT, "phase1"))
    import inner_checks as I
    rng = np.random.default_rng(0)
    prots = [f"P{j}" for j in range(16)]
    expressed = pd.DataFrame([[j < 12 for j in range(16)]] * 2, index=["B", "T"], columns=prots)
    donor = np.r_[np.repeat(["d0", "d1", "d2", "d3"], 60), np.repeat("d4", 10)]
    ct = np.r_[np.tile(np.repeat(["T", "B"], 30), 4), np.repeat("T", 10)]                # d4 has too few cells
    pit, null = rng.random((250, 16)), rng.random((250, 16))
    pit[donor == "d0", :12] = 0.5 + 0.5 * pit[donor == "d0", :12]                       # d0's expressed PITs high
    t = I.donor_checks(pit, null, ct, donor, prots, expressed)
    assert list(t.index) == ["d0", "d1", "d2", "d3"] and (t.pairs == 24).all() and t.loc["d0", "above"] == 24
    assert t.loc["d0", "p_sign"] < 0.01 and t.loc["d0", "mean_shift"] > 0.15 and (t.p_sign_null > 0.01).all()
    s = I.donor_summary(t)
    assert s["donors"] == 4 and s["one_side_p01"] == 1 and s["one_side_p01_null"] == 0
    assert s["sd_mean_shift_expressed"] > 3 * s["sd_mean_shift_expressed_null"]


def test_in_work_finds_bare_and_broken_names(tmp_path):
    from synatlas import io
    (tmp_path / "splits_donor_k5_inner.csv").write_text("x")
    work = str(tmp_path)
    assert io.in_work("splits_donor_k5_inner.csv", work) == os.path.join(work, "splits_donor_k5_inner.csv")
    assert io.in_work("/splits_donor_k5_inner.csv", work) == os.path.join(work, "splits_donor_k5_inner.csv")
    assert io.in_work("", work) == "" and io.in_work("/nowhere/x.csv", work) == "/nowhere/x.csv"

