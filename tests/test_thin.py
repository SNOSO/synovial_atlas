"""Stage B's round 1 draw (synatlas/thin.py StageBDraw; notes/stage_b_simulator.md) on made up data: the targets by
type and the Unassigned share, the jitter's spread and that a slide's cells share it, cells short of their target, the
same bits whatever the threads, blocks or prefetching, the efficiency within types against the profile scripts'
arithmetic, the stage B profile and its jitter check against phase1/stage_b_jitter.py, and the training hooks
(cvae.Data.set_counts, cvae.fit's before_epoch, train_cvae.py's StageB), which leave a run without them as it was, and
phase1/compare_inner_models.py's check that every fold trained with the same simulator."""
import argparse
import json
import os
import subprocess
import sys

import h5py
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "phase1"))
from synatlas import cvae, thin  # noqa: E402

SIGMA = thin.STAGE_B_SIGMA


def profile(name, types, medians, u, n_genes, rng, cells=4000):
    """A made up stage B profile: each group's transcripts per cell spread around its median, and the slide's shares."""
    totals = {t: np.sort(rng.uniform(0.6, 1.4, cells) * m) for t, m in zip(types + [thin.UNASSIGNED], medians)}
    shares = {t: rng.dirichlet(np.ones(n_genes) * 5) for t in types}
    return {"name": name, "genes": [f"g{j}" for j in range(n_genes)], "types": types, "shares": shares,
            "cells": {t: cells for t in types}, "totals": totals, "u": u}


def cells(rng, n, n_genes, mean, types=("A", "B")):
    X = sp.csr_matrix(rng.poisson(mean, (n, n_genes)).astype(np.float32))
    X.eliminate_zeros()
    return X, np.array(types)[np.arange(n) % len(types)]


def test_targets_follow_type_and_slide_with_the_unassigned_share():
    rng = np.random.default_rng(0)
    n_genes = 60
    profs = [profile("S0", ["A", "B"], [100, 400, 30], 0.1, n_genes, rng),
             profile("S1", ["A", "B"], [50, 200, 15], 0.3, n_genes, rng)]
    X, types = cells(rng, 6000, n_genes, 40)                        # about 2,400 counts per cell: none short
    eff = np.exp(rng.normal(0, 0.5, (2, n_genes)))
    sim = thin.StageBDraw(X, types, profs, eff)
    kept, rep = sim.draw(np.random.default_rng(1))
    assert kept.shape == X.data.shape and kept.dtype == np.float32
    assert np.all(kept <= X.data) and np.all(kept == np.round(kept))
    for k, p in enumerate(profs):
        r = rep["slides"][p["name"]]
        assert abs(r["share_of_cells"] - 0.5) < 0.03
        assert abs(r["unassigned_share"] - p["u"]) < 0.03
        assert r["short_of_target"] == 0.0
        for t in ["A", "B", thin.UNASSIGNED]:
            want = np.median(p["totals"][t])
            assert abs(r["median_target"][t] / want - 1) < 0.03, (p["name"], t)
            assert abs(r["median_kept"][t] / want - 1) < 0.05, (p["name"], t)
        assert abs(r["jitter_sd"] - SIGMA) < 0.05


def test_jitter_is_fresh_per_draw_shared_within_a_slide_and_sized_sigma():
    """With every count kept below its cap, the keep chance of gene g in a cell of slide k is s_c e_kg exp(jitter_kg):
    pooled over the slide's cells, log(kept_g / count_g) - log e_kg is jitter_kg plus a constant, so its spread over
    genes is sigma if the slide's cells share the jitter (a jitter per cell would average away) and it changes
    between draws."""
    rng = np.random.default_rng(2)
    n_genes, n = 2000, 3000
    profs = [profile(s, ["A"], [m, m, m], 0.0, n_genes, rng) for s, m in [("S0", 3000), ("S1", 2000)]]
    X = sp.csr_matrix(np.full((n, n_genes), 40, dtype=np.float32))  # 80,000 counts per cell, targets 2,000 to 3,000
    eff = np.exp(rng.normal(0, 0.3, (2, n_genes)))
    sim = thin.StageBDraw(X, np.full(n, "A"), profs, eff)
    draws = [sim.draw(np.random.default_rng(3)), sim.draw(np.random.default_rng(4))]
    est = []
    for (kept, rep), seed in zip(draws, (3, 4)):
        slide = np.random.default_rng(seed).integers(0, 2, size=n)     # the draw's first numbers: the slides
        K = sp.csr_matrix((kept, X.indices, X.indptr), shape=X.shape)
        sel = slide == 0
        ratio = np.log(np.asarray(K[sel].sum(0)).ravel() / np.asarray(X[sel].sum(0)).ravel()) - np.log(eff[0])
        est.append(ratio - ratio.mean())
        assert abs(rep["slides"]["S0"]["jitter_sd"] - SIGMA) < 0.01
    for e in est:
        assert abs(e.std() - SIGMA) < 0.015                              # shared by the slide's cells
    assert np.corrcoef(est[0], est[1])[0, 1] < 0.1                       # fresh in each draw


def test_cells_short_of_their_target_keep_all_their_counts():
    rng = np.random.default_rng(5)
    n_genes = 30
    profs = [profile(s, ["A", "B"], [5000, 5000, 5000], 0.2, n_genes, rng) for s in ("S0", "S1")]
    X, types = cells(rng, 500, n_genes, 2)                          # about 60 counts per cell, targets near 5,000
    kept, rep = thin.StageBDraw(X, types, profs, np.exp(rng.normal(0, 0.5, (2, n_genes)))).draw(
        np.random.default_rng(6))
    assert np.array_equal(kept, X.data)
    assert all(r["short_of_target"] == 1.0 for r in rep["slides"].values())


def test_same_bits_whatever_the_threads_blocks_and_prefetching():
    rng = np.random.default_rng(7)
    n_genes = 40
    profs = [profile("S0", ["A", "B"], [80, 150, 20], 0.15, n_genes, rng),
             profile("S1", ["A", "B"], [40, 90, 10], 0.25, n_genes, rng)]
    X, types = cells(rng, 1500, n_genes, 6)
    eff = np.exp(rng.normal(0, 0.8, (2, n_genes)))
    one = thin.StageBDraw(X, types, profs, eff, threads=1, block=10 ** 6)
    many = thin.StageBDraw(X, types, profs, eff, threads=3, block=37)
    a, ra = one.draw(np.random.default_rng(8))
    b, rb = many.draw(np.random.default_rng(8))
    assert np.array_equal(a, b)
    assert {k: v for k, v in ra.items() if k != "seconds"} == {k: v for k, v in rb.items() if k != "seconds"}
    seqs = []
    for prefetch in (False, True):
        d = thin.EpochDraws(thin.StageBDraw(X, types, profs, eff, threads=2, block=101), seed=9, prefetch=prefetch)
        seqs.append([d.get(e)[0] for e in range(3)])
        d.close()
    assert all(np.array_equal(x, y) for x, y in zip(*seqs))
    assert not np.array_equal(seqs[0][0], seqs[0][1])                   # each epoch its own draw
    first = thin.StageBDraw(X, types, profs, eff).draw(np.random.default_rng(9))[0]
    assert np.array_equal(first, seqs[0][0])                             # epoch 0 is the stream's first draw
    with pytest.raises(AssertionError):
        thin.EpochDraws(one, seed=9, prefetch=False).get(1)              # epochs in order only
    many.close()


def test_efficiency_within_types_is_the_profile_scripts_arithmetic():
    import stage_b_jitter as J
    import xenium_profile as XP
    rng = np.random.default_rng(10)
    M = sp.csr_matrix(rng.poisson(3, (300, 25)).astype(np.float32))
    R = sp.csr_matrix(rng.poisson(5, (400, 25)).astype(np.float32))
    xl = np.array(["T cell", "B cell", "Myeloid"])[rng.integers(0, 3, 300)]
    rl = np.array(["T cell", "B cell", "Myeloid", "NK"])[rng.integers(0, 4, 400)]
    for got, want in zip(thin.group_shares(M, xl), XP.shares(M, xl)):
        assert set(got) == set(want) and all(np.array_equal(got[k], want[k]) for k in want)
    rs, rn = XP.shares(R, rl)
    xs, xn = XP.shares(M, xl)
    le, common = thin.log_efficiency(xs, xn, rs, rn)
    le_j, common_j, _ = J.within_type(M, xl, rs, rn)
    assert common == common_j == ["B cell", "Myeloid", "T cell"] and np.array_equal(le, le_j)
    prof = {"name": "S", "types": sorted(set(xl)), "shares": xs, "cells": xn}
    assert np.array_equal(thin.stage_b_efficiency(prof, R, rl), np.exp(le))


def write_xenium_h5(path, M, genes, barcodes):
    """A cell_feature_matrix.h5 in 10x's layout (features x barcodes, CSC), with one control probe feature: the arrays
    of a features x cells CSC are those of the cells x features CSR."""
    full = sp.hstack([M, sp.csr_matrix(np.ones((M.shape[0], 1), dtype=np.float32))]).tocsr()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with h5py.File(path, "w") as f:
        m = f.create_group("matrix")
        m["data"], m["indices"], m["indptr"] = full.data.astype(np.int32), full.indices, full.indptr
        m["shape"] = np.array([full.shape[1], full.shape[0]])
        m["barcodes"] = np.array([b.encode() for b in barcodes])
        ft = m.create_group("features")
        ft["name"] = np.array([g.encode() for g in genes] + [b"NegControlProbe_1"])
        ft["feature_type"] = np.array([b"Gene Expression"] * len(genes) + [b"Negative Control Probe"])


def test_stage_b_profile_and_its_jitter_check_reproduce_stage_b_jitter(tmp_path):
    """Two made up slides with labels, their panel in an order not the reference's: xenium_profile.py --stage-b
    holds the groups, totals, u and shares as the note defines them, in the reference's gene order, and --sigma-check
    gives phase1/stage_b_jitter.py's jitter_size.csv to the bit."""
    import anndata as ad
    rng = np.random.default_rng(11)
    n_genes = 80
    genes = [f"G{j}" for j in range(n_genes)]
    amp = np.array(["B cell", "Endothelial", "Fibroblast", "Myeloid", "NK", "T cell"])
    R = sp.csr_matrix(rng.poisson(4, (1200, n_genes)).astype(np.float32))
    ref = ad.AnnData(X=R, obs=pd.DataFrame({"cell_type": pd.Categorical(amp[np.arange(1200) % 6])},
                                           index=[f"r{i}" for i in range(1200)]),
                     var=pd.DataFrame(index=genes))
    work, labels = tmp_path / "work", tmp_path / "labels"
    os.makedirs(work)
    ref.write_h5ad(work / "ref_panel.h5ad")
    xlabels = list(thin.STAGE_B_MAP) + ["Unassigned"] * 4 + ["Mast_cell", "Proliferating"]
    panel = rng.permutation(n_genes)                         # the slides' panel order, as both real slides share one
    for s in ["100153F1S", "PSRGEN_051_023PA4"]:
        n = 900
        means = np.r_[np.full(10, 25.0), rng.uniform(0.05, 3, n_genes - 10)]     # 10 genes over 10,000 transcripts
        M = sp.csr_matrix(rng.poisson(means, (n, n_genes)).astype(np.float32))       # in the reference's order
        bc = [f"{s}_c{i}" for i in range(n)]
        write_xenium_h5(str(labels / s / "xenium" / "cell_feature_matrix.h5"), M[:, panel].tocsr(),
                        [genes[j] for j in panel], bc)
        lab = pd.DataFrame({"cell_id": bc[:-7], "xenium_cell_type": np.array(xlabels)[rng.integers(0, len(xlabels),
                                                                                                  n - 7)]})
        lab.to_parquet(labels / s / "imputed_totalvi.parquet")
        base = [sys.executable, os.path.join(ROOT, "phase1", "xenium_profile.py"),
                "--xenium", str(labels / s / "xenium"), "--ref", str(work / "ref_panel.h5ad"), "--name", s]
        for extra in ([], ["--stage-b", "--labels-table", str(labels / s / "imputed_totalvi.parquet")]):
            out = str(work / (f"profile_stageb_{s}.npz" if extra else f"profile_{s}.npz"))
            r = subprocess.run(base + extra + ["--out", out], capture_output=True, text=True)
            assert r.returncode == 0, r.stderr
        p = thin.load_stage_b_profile(str(work / f"profile_stageb_{s}.npz"))
        tot = np.asarray(M.sum(1)).ravel()
        keep = tot >= 10
        lab_of = pd.Index(bc).map(lab.set_index("cell_id").xenium_cell_type.to_dict()).to_numpy().astype(object)
        mapped = np.array([thin.STAGE_B_MAP.get(v) if isinstance(v, str) else None for v in lab_of], dtype=object)
        ok, un = keep & pd.notna(mapped), keep & (lab_of == "Unassigned")
        assert p["genes"] == genes and p["types"] == sorted(amp)
        assert np.array_equal(p["gene_counts"], np.asarray(M[ok].sum(0)).ravel())  # each gene's own column
        assert abs(p["u"] - un.sum() / (un.sum() + ok.sum())) < 1e-12
        assert np.array_equal(p["totals"]["Unassigned"], np.sort(tot[un]).astype(np.float32))
        for t in amp:
            assert np.array_equal(p["totals"][t], np.sort(tot[ok & (mapped == t)]).astype(np.float32))
            assert p["cells"][t] == int((ok & (mapped == t)).sum())
        info = json.load(open(work / f"profile_stageb_{s}.json"))
        assert info["left_out"]["cells"] == int((keep & ~ok & ~un).sum())
    sig = str(tmp_path / "sigma.json")
    r = subprocess.run([sys.executable, os.path.join(ROOT, "phase1", "xenium_profile.py"), "--sigma-check",
                        str(work / "profile_stageb_100153F1S.npz"), str(work / "profile_stageb_PSRGEN_051_023PA4.npz"),
                        "--ref", str(work / "ref_panel.h5ad"), "--out", sig], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    r = subprocess.run([sys.executable, os.path.join(ROOT, "phase1", "stage_b_jitter.py"), "--out", str(tmp_path / "j"),
                        "--work", str(work), "--labels", str(labels)], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    want = pd.read_csv(tmp_path / "j" / "jitter_size.csv", float_precision="round_trip")
    got = pd.DataFrame(json.load(open(sig))["rows"])
    assert list(got.genes) == list(want.genes) and list(got.n_genes) == list(want.n_genes)
    assert (got.n_genes >= 10).all()
    for c in [c for c in got.columns if c != "genes"]:
        assert np.array_equal(got[c].to_numpy(), want[c].to_numpy()), c


def test_set_counts_keeps_both_paths_and_leaves_the_given_matrix():
    rng = np.random.default_rng(12)
    n, g, p = 300, 20, 4
    X = sp.random(n, g, density=0.3, format="csr", random_state=13,
                  data_rvs=lambda k: rng.poisson(5, k) + 1.0).astype(np.float32)
    before = X.data.copy()
    A, ell, pool = rng.poisson(6, (n, p)), np.exp(rng.normal(0, 0.3, n)), rng.integers(0, 2, n)
    cpu = torch.device("cpu")
    dev, host = cvae.Data(X, A, ell, pool, cpu), cvae.Data(X, A, ell, pool, cpu, on_device=False)
    idx = rng.permutation(n)[:120]                                   # unsorted rows
    pos = dev.entries(idx)
    assert np.array_equal(X.data[pos], X[idx].data)                  # entries lists them as X[idx] does
    new = np.floor(X[idx].data / 2).astype(np.float32)               # some become 0 and stay stored
    want = X.data.copy()
    want[:5] = 0
    want[pos] = new
    for d in (dev, host):
        d.set_counts(slice(0, 5), np.zeros(5, np.float32))
        d.set_counts(pos, new)
    assert np.array_equal(X.data, before)                            # the given matrix is not changed
    assert np.array_equal(dev.X.data, want) and np.array_equal(host.X.data, want)
    bits = lambda v: v.view(torch.int32) if v.dtype == torch.float32 else v
    Xw = sp.csr_matrix((want, X.indices, X.indptr), shape=X.shape)
    for rows in [idx, rng.permutation(n)[:64], np.arange(n)]:
        u = torch.from_numpy(np.log1p(Xw[rows].toarray().astype(np.float32)))
        for x, y in zip(dev.get(rows), host.get(rows)):
            assert torch.equal(bits(x), bits(y))
        assert torch.equal(bits(dev.get(rows)[0]), bits(u))
    assert dev.differences(3) == 0


def test_before_epoch_draws_nothing_from_fit_and_adds_its_fields():
    rng = np.random.default_rng(14)
    n, g, p = 500, 25, 4
    X = sp.random(n, g, density=0.3, format="csr", random_state=15,
                  data_rvs=lambda k: rng.poisson(5, k) + 1.0).astype(np.float32)
    A, ell, pool = rng.poisson(6, (n, p)), np.exp(rng.normal(0, 0.3, n)), np.zeros(n, int)
    runs, called = [], []
    for hook in (None, lambda e: called.append(e), lambda e: {"draw_seconds": float(e)}):
        data = cvae.Data(X, A, ell, pool, torch.device("cpu"))
        torch.manual_seed(0)
        model = cvae.CVAE(g, p, 1, d=3, width=16, dec_width=8, dropout=0.1, bg_init=np.ones((1, p)), fixed_bg=True)
        state, hist = cvae.fit(model, data, np.arange(400), np.arange(400, 500), batch_size=64, max_epochs=3, warmup=1,
                               patience=5, s_stop=4, n_iw=4, log=lambda *_: None, before_epoch=hook)
        runs.append((state, [{k: v for k, v in r.items() if k not in ("seconds", "draw_seconds")} for r in hist], hist))
    assert called == [0, 1, 2]
    (s0, h0, _), (s1, h1, _), (s2, h2, raw2) = runs
    assert h0 == h1 == h2 and all(torch.equal(s0[k], s1[k]) and torch.equal(s0[k], s2[k]) for k in s0)
    assert [r["draw_seconds"] for r in raw2] == [0.0, 1.0, 2.0]


def test_train_cvae_stage_b_holds_the_stopping_draw_and_fresh_training_draws(tmp_path):
    import train_cvae as T
    rng = np.random.default_rng(16)
    n_genes, n = 40, 900
    genes = [f"g{j}" for j in range(n_genes)]
    paths = []
    for s, (ma, mb, mu, u) in [("S0", (90, 160, 25, 0.1)), ("S1", (45, 80, 12, 0.3))]:
        types = ["A", "B"]
        totals = [np.sort(rng.uniform(0.6, 1.4, 500) * m).astype(np.float32) for m in (ma, mb, mu)]
        shares = np.vstack([rng.dirichlet(np.ones(n_genes) * 5) for _ in types])
        path = str(tmp_path / f"profile_stageb_{s}.npz")
        np.savez(path, name=s, genes=np.array(genes), types=np.array(types), groups=np.array(types + ["Unassigned"]),
                 shares=shares, type_cells=np.array([500, 500]), shares_half=np.stack([shares, shares]),
                 cells_half=np.array([[250, 250], [250, 250]]), gene_counts=np.ones(n_genes), u=u,
                 totals=np.concatenate(totals), totals_ptr=np.r_[0, np.cumsum([len(t) for t in totals])],
                 median_genes=20.0, min_counts=10)
        paths.append(path)
    X = sp.csr_matrix(rng.poisson(8, (n, n_genes)).astype(np.float32))
    X.eliminate_zeros()
    A, ell, pool = rng.poisson(6, (n, 3)).astype(np.float32), np.exp(rng.normal(0, 0.3, n)), np.zeros(n, int)
    cell_type = np.array(["A", "B"])[np.arange(n) % 2]
    tr_idx, va_idx = np.flatnonzero(np.arange(n) % 3 != 0)[:500], np.flatnonzero(np.arange(n) % 3 == 0)[:150]
    args = argparse.Namespace(simulate=paths, sim_sigma=SIGMA, sim_threads=2, seed=0, fold=2, data_path="device")
    sb = T.StageB(args, X, A, ell, pool, None, tr_idx, va_idx, cell_type, genes, torch.device("cpu"))
    d = sb.data
    assert d.X.shape[0] == len(tr_idx) + len(va_idx) and sb.split == X[tr_idx].nnz
    profs = [thin.load_stage_b_profile(p) for p in paths]
    eff = np.vstack([thin.stage_b_efficiency(p, X[tr_idx], cell_type[tr_idx]) for p in profs])
    stop = thin.StageBDraw(X[va_idx], cell_type[va_idx], profs, eff).draw(np.random.default_rng(2001))[0]
    assert np.array_equal(d.X.data[sb.split:], stop)                  # the stopping draw, seed + 1000 x fold + 1
    assert np.array_equal(d.X.data[:sb.split], X[tr_idx].data)         # training rows at full depth until epoch 0
    train = thin.EpochDraws(thin.StageBDraw(X[tr_idx], cell_type[tr_idx], profs, eff), 2002, prefetch=False)
    for e in range(2):
        extra = sb.before_epoch(e)
        assert np.array_equal(d.X.data[:sb.split], train.get(e)[0])    # seed + 1000 x fold + 2, one draw per epoch
        assert np.array_equal(d.X.data[sb.split:], stop)
        assert set(extra) >= {"draw_seconds", "draw_wait_seconds", "draw_median_kept_S0", "draw_median_kept_S1"}
    assert sb.checks == [0, 0]
    model = cvae.CVAE(n_genes, 3, 1, d=2, width=8, dec_width=4, dropout=0.0, bg_init=np.ones((1, 3)), fixed_bg=True)
    share = sb.finish(model, [(0, 1)])
    assert 0 <= share <= 1 and sb.info["training_draws"] == 2
    assert np.array_equal(d.X.data, sb.X.data) and np.array_equal(sb.X.data, X[np.r_[tr_idx, va_idx]].data)
    bits = lambda v: v.view(torch.int32) if v.dtype == torch.float32 else v
    host = cvae.Data(X[np.r_[tr_idx, va_idx]], A[np.r_[tr_idx, va_idx]], ell[np.r_[tr_idx, va_idx]],
                     pool[np.r_[tr_idx, va_idx]], torch.device("cpu"), on_device=False)
    rows = np.arange(len(tr_idx) + len(va_idx))
    assert all(torch.equal(bits(x), bits(y)) for x, y in zip(d.get(rows), host.get(rows)))   # full depth again


def test_chunked_quantile_is_one_calls_bits():
    rng = np.random.default_rng(17)
    tot = np.sort(rng.gamma(2, 250, 5000).astype(np.float32))
    q = (rng.permutation(20000) + 0.5) / 20000
    assert np.array_equal(thin.chunked_quantile(tot, q, chunk=999), np.quantile(tot, q))
    assert np.array_equal(thin.chunked_quantile(tot, q[:10]), np.quantile(tot, q[:10]))


def test_compare_inner_models_needs_one_simulator_in_every_fold():
    """phase1/compare_inner_models.py's simulator check (2026-12-01): the folds' gap.json must record the same stage B
    profiles (name and SHA256, in order) and sigma; a fold with another sigma or profile checksum is a problem, and
    the folds' seeds, which differ on purpose, are not compared."""
    import compare_inner_models as C

    def gap(sigma=0.22, h0="a" * 64, h1="b" * 64, fold=0):
        return {"simulate": {"profiles": [{"path": "/x/p0.npz", "name": "S0", "sha256": h0, "u": 0.06},
                                          {"path": "/x/p1.npz", "name": "S1", "sha256": h1, "u": 0.11}],
                             "sigma": sigma, "seeds": {"stopping": 1000 * fold + 1, "training": 1000 * fold + 2}}}

    same = {k: gap(fold=k) for k in range(5)}
    got, problems = C.simulator_settings(same)
    assert problems == [] and got["sigma"] == 0.22 and got["folds"] == [0, 1, 2, 3, 4]
    assert got["profiles"] == [{"name": "S0", "sha256": "a" * 64}, {"name": "S1", "sha256": "b" * 64}]
    for bad in (gap(sigma=0.3), gap(h1="c" * 64), gap(h0="b" * 64, h1="a" * 64)):    # sigma, a checksum, the order
        got, problems = C.simulator_settings({**same, 3: bad})
        assert got is None and len(problems) == 1 and "differ" in problems[0] and "fold 3" in problems[0]
    lacking = gap()
    del lacking["simulate"]["profiles"][0]["sha256"]
    got, problems = C.simulator_settings({**same, 2: lacking})
    assert got is None and problems == ["fold 2: the simulator block lacks sigma or a profile's sha256"]
    got, problems = C.simulator_settings({**same, 4: {}})            # no block: gap_problems reports that fold
    assert problems == [] and got["folds"] == [0, 1, 2, 3]
    assert C.gap_problems({}, "/nonexistent")[:1] == ["the sample term is not set"]
