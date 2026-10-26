"""Stage A of the imputation model: the negative binomial and KL terms, the depth factor, the count
calibration helpers, the inner validation and OA splits, the own gene slopes, a small fit on data
drawn from the model itself, and evaluate.py scoring an added run."""
import json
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


def test_in_work_finds_bare_and_broken_names(tmp_path):
    from synatlas import io
    (tmp_path / "splits_donor_k5_inner.csv").write_text("x")
    work = str(tmp_path)
    assert io.in_work("splits_donor_k5_inner.csv", work) == os.path.join(work, "splits_donor_k5_inner.csv")
    assert io.in_work("/splits_donor_k5_inner.csv", work) == os.path.join(work, "splits_donor_k5_inner.csv")
    assert io.in_work("", work) == "" and io.in_work("/nowhere/x.csv", work) == "/nowhere/x.csv"

