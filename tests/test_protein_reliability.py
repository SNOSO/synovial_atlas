"""phase1/protein_reliability.py on made up data: the stand in's form, the split and its 2r / (1 + r) correction, the
ceiling at or below 0, the floored stand in (zero counts first, then the lowest values, ties at the cut by the seed,
the floor below all others), a reliability that separates a protein with signal from pure counting noise, and the
whole script on made up files in the real files' layout, with its checks stopping it before anything is written.
phase1/protein_reliability_left_out.py on the same files: the antibodies left out of the model through the same pass,
the model proteins' rows equal to protein_reliability.py's table, and its checks stopping it."""
import json
import os
import sys

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "phase1"))
import protein_reliability as R  # noqa: E402
import protein_reliability_left_out as L  # noqa: E402
from synatlas import metrics as M  # noqa: E402


def test_older_clr_is_log1p_minus_the_cells_mean():
    x = np.array([[0, 3, 10], [5, 0, 0]], dtype=float)
    lx = np.log1p(x)
    assert np.allclose(R.older_clr(x), lx - lx.mean(axis=1, keepdims=True))
    assert R.older_clr(x)[1, 1] < 0                       # a zero count is not 0 in this form


def test_spearman_brown_and_ceiling():
    assert np.isclose(R.spearman_brown(0.5), 2 / 3)
    assert np.isclose(R.spearman_brown(0.0), 0.0)
    assert np.allclose(R.ceiling([-0.2, 0.0, np.nan, 0.64]), [0.0, 0.0, 0.0, 0.8])


def test_split_counts_add_up_and_repeat_by_seed():
    counts = np.random.default_rng(1).poisson(20, (500, 6))
    a, b = R.split_counts(counts, 0)
    assert (a + b == counts).all() and a.min() >= 0 and b.min() >= 0
    a2, _ = R.split_counts(counts, 0)
    a3, _ = R.split_counts(counts, 1)
    assert (a == a2).all() and not (a == a3).all()
    assert abs(a.sum() / counts.sum() - 0.5) < 0.01


def test_floor_takes_zero_counts_first_then_the_lowest():
    values = np.array([5.0, 1.0, 3.0, 0.5, 2.0, 4.0])
    zero = np.array([False, False, True, False, False, False])    # a zero count with a high value
    out = R.floor_to_share(values, zero, 3, np.random.default_rng(0))
    floored = out == out.min()
    assert floored.tolist() == [False, True, True, True, False, False]
    assert out.min() < values[~floored].min()                       # below all the others
    assert (out[~floored] == values[~floored]).all()


def test_floor_gives_nothing_more_once_zero_counts_reach_the_share():
    values = np.array([3.0, 2.5, 4.0, 0.5, 2.0, 6.0])
    zero = np.array([True, True, True, False, False, False])
    out = R.floor_to_share(values, zero, 2, np.random.default_rng(0))
    assert (out == out.min()).tolist() == [True, True, True, False, False, False]
    assert out[3] == 0.5


def test_floor_breaks_ties_at_the_cut_by_the_seed():
    values = np.array([1.0, 1.0, 1.0, 1.0, 5.0, 6.0])
    zero = np.zeros(6, dtype=bool)
    picks = set()
    for s in range(20):
        out = R.floor_to_share(values, zero, 2, np.random.default_rng([s, 0, 0, 0]))
        assert (out == out.min()).sum() == 2 and out[4:].tolist() == [5.0, 6.0]
        again = R.floor_to_share(values, zero, 2, np.random.default_rng([s, 0, 0, 0]))
        assert (out == again).all()
        picks.add(tuple(np.flatnonzero(out == out.min())))
    assert len(picks) > 1                                             # the tied cells are chosen at random


def test_reliability_separates_signal_from_counting_noise():
    rng = np.random.default_rng(3)
    n = 4000
    signal = rng.poisson(np.exp(rng.normal(3.0, 1.0, n)))             # varies between cells
    noise = rng.poisson(20.0, (n, 29))                                # counting noise only
    counts = np.column_stack([signal, noise])
    cell_type = np.array(["A"] * n)
    k = np.zeros((1, 2), dtype=int)
    res = R.split_reliability(counts, [0, 1], cell_type, ["A"], k, 0)
    assert res["reliability_plain"][0, 0] > 0.9
    assert abs(res["reliability_plain"][0, 1]) < 0.1
    # with no truth zeros the floor only ties each half's zero counts, so the floored values stay close
    assert abs(res["reliability_floored"][0, 0] - res["reliability_plain"][0, 0]) < 0.02
    # a floor holding most cells removes most of the ranking
    res2 = R.split_reliability(counts, [0, 1], cell_type, ["A"], np.array([[int(0.9 * n), 0]]), 0)
    assert res2["reliability_floored"][0, 0] < res["reliability_floored"][0, 0]


PROTS = ["CD127", "HLA-DR", "CD3", "CD45RA"]                           # two off the panel, one on it, one isoform
AMP_ABS = PROTS + ["EXTRA1", "EXTRA2"]                                 # the CLR runs over all the antibodies
TYPES = np.array(["B cell", "Myeloid", "T cell"])


def write_inputs(tmp, rng, n=900, amp_order=None):
    """Made up files in the real files' layout: work/ref_panel.h5ad, work/splits_donor_k5.csv, amp.h5ad (with AMP's
    values for every antibody, whose float32 cast is ref_panel.h5ad's truth for the model proteins) and the check
    table, which takes its rna rows and expressed flags from the same arithmetic as the script."""
    import anndata as ad
    work = tmp / "work"
    work.mkdir(exist_ok=True)
    names = np.array([f"c{i}" for i in range(n)])
    cell_type = TYPES[rng.integers(0, 3, n)]
    sample = np.array([f"S{i}" for i in range(11)])[rng.integers(0, 11, n)]
    level = np.exp(rng.normal(2.5, 0.8, (n, len(AMP_ABS))))
    counts = rng.poisson(level).astype(float)
    amp_clr = np.maximum(R.older_clr(counts) - 0.3, 0)                 # AMP's values, every antibody (no new draws)
    truth = amp_clr[:, :4].astype(np.float32)
    panel_genes = ["CD3E"] + [f"G{i}" for i in range(7)]
    dense = rng.poisson(3.0, (n, len(panel_genes))).astype(np.float32)
    dense[:, 0] += counts[:, 2] // 2                                    # CD3E follows CD3 a little
    panel = sp.csr_matrix(dense)
    obs = pd.DataFrame({"sample": sample, "cell_type": cell_type}, index=names)
    a = ad.AnnData(X=panel, obs=obs, var=pd.DataFrame(index=panel_genes))
    a.obsm["protein_counts"] = pd.DataFrame(counts[:, :4], index=names, columns=PROTS)
    a.obsm["protein_clr"] = pd.DataFrame(truth, index=names, columns=PROTS)
    a.uns["encoding_gene"] = {"CD127": "IL7R", "HLA-DR": "HLA-DRA", "CD3": "CD3E", "CD45RA": "PTPRC"}
    a.write_h5ad(work / "ref_panel.h5ad")
    splits = pd.DataFrame({"sample": [f"S{i}" for i in range(11)], "fold": [0, 0, 1, 1, 2, 2, 3, 3, 4, 4, -2],
                           "role": ["test_fold"] * 10 + ["train_only_OA"]})
    splits.to_csv(work / "splits_donor_k5.csv", index=False)
    full_genes = panel_genes + ["IL7R", "HLA-DRA", "PTPRC", "X1"]
    extra = rng.poisson(2.0, (n, 4)).astype(np.float32)
    extra[:, 0] += counts[:, 0] // 3                                    # IL7R follows CD127 a little
    fx = sp.hstack([panel, sp.csr_matrix(extra)]).tocsr().astype(np.float32)
    order = np.arange(n) if amp_order is None else amp_order
    b = ad.AnnData(X=fx[order], obs=pd.DataFrame(index=names[order]), var=pd.DataFrame(index=full_genes))
    b.obsm["protein_counts"] = pd.DataFrame(counts[order], index=names[order], columns=AMP_ABS)
    b.obsm["protein_clr"] = pd.DataFrame(amp_clr[order], index=names[order], columns=AMP_ABS)
    b.write_h5ad(tmp / "amp.h5ad")
    # the check table: as evaluate.py writes spearman_by_type.csv, from the same held out cells
    held = np.concatenate([np.flatnonzero(np.isin(sample, [f"S{2 * k}", f"S{2 * k + 1}"])) for k in range(5)])
    ct, tr = cell_type[held], truth[held].astype(np.float64)
    expr = R.expressed_mask(tr, ct, PROTS)
    xh = panel[held]
    lib = np.asarray(xh.sum(1)).ravel()
    rna = np.full((len(held), 4), np.nan, dtype=np.float32)
    rna[:, 2] = R.own_gene_rna(np.asarray(xh[:, 0].todense()).ravel(), lib)
    g = M.grouped_spearman(tr, {"rna": rna.astype(np.float64), "cvae": tr + 0.1}, pd.DataFrame({"cell_type": ct}),
                           PROTS, 50)
    g["expressed_in_type"] = [bool(expr.loc[(t, p)]) for t, p in zip(g.cell_type, g.protein)]
    table = tmp / "spearman_by_type.csv"
    g.to_csv(table, index=False)
    return work, tmp / "amp.h5ad", table


def run(work, amp, table, out):
    R.main(["--work", str(work), "--amp", str(amp), "--check-table", str(table), "--out", str(out)])


def test_the_script_end_to_end_on_made_up_files(tmp_path, monkeypatch):
    monkeypatch.delenv("SLURM_JOB_ID", raising=False)
    work, amp, table = write_inputs(tmp_path, np.random.default_rng(5))
    out = tmp_path / "out"
    run(work, amp, table, out)
    rel = pd.read_csv(out / "reliability.csv")
    assert len(rel) == 3 * len(PROTS)
    assert set(rel.group) <= set(R.GROUPS.values())
    assert np.allclose(rel.ceiling, R.ceiling(rel.reliability_floored_seed0))
    assert (rel.stable == (rel.reliability_floored_seed0 >= 0.5)).all()
    assert {"reliability_plain_seed1", "reliability_floored_seed1", "standin_vs_truth",
            "floored_standin_vs_truth"} <= set(rel.columns)
    og = pd.read_csv(out / "own_gene_full.csv")
    assert set(og.protein) == {"CD127", "HLA-DR"} and len(og) == 6 and not og.on_xenium_panel.any()
    assert set(og.gene) == {"IL7R", "HLA-DRA"}
    checks = json.load(open(out / "checks.json"))
    assert checks["expressed_flags"]["differ_from_check_table"] == 0
    assert checks["own_gene_rna_panel"]["identical"] == checks["own_gene_rna_panel"]["pairs_with_panel_gene"] == 3
    summary = json.load(open(out / "summary.json"))
    assert summary["label"] == "Mac debugging" and summary["seeds"] == [0, 1]
    assert open(out / "log.txt").readline().startswith("Mac debugging")


def test_the_checks_stop_it_before_anything_is_written(tmp_path, monkeypatch):
    monkeypatch.delenv("SLURM_JOB_ID", raising=False)
    work, amp, table = write_inputs(tmp_path, np.random.default_rng(5))
    t = pd.read_csv(table, float_precision="round_trip")
    t.loc[(t.method == "rna") & (t.protein == "CD3") & (t.cell_type == "T cell"), "spearman"] += 1e-9
    t.to_csv(table, index=False)
    with pytest.raises(SystemExit, match="own gene RNA doesn't reproduce"):
        run(work, amp, table, tmp_path / "out1")
    assert not (tmp_path / "out1").exists()
    work, amp, table = write_inputs(tmp_path, np.random.default_rng(5))
    t = pd.read_csv(table, float_precision="round_trip")
    t.loc[(t.protein == "CD45RA") & (t.cell_type == "B cell"), "expressed_in_type"] ^= True
    t.to_csv(table, index=False)
    with pytest.raises(SystemExit, match="expressed flags differ"):
        run(work, amp, table, tmp_path / "out2")
    rng = np.random.default_rng(5)
    work, amp, table = write_inputs(tmp_path, rng, amp_order=np.random.default_rng(9).permutation(900))
    with pytest.raises(SystemExit, match="different cells or order"):
        run(work, amp, table, tmp_path / "out3")
    assert not (tmp_path / "out3").exists()


def run_left_out(work, amp, committed, out):
    L.main(["--work", str(work), "--amp", str(amp), "--check-reliability", str(committed), "--out", str(out)])


def test_the_left_out_antibodies_end_to_end(tmp_path, monkeypatch):
    import anndata as ad
    from synatlas.splits import train_test_masks
    monkeypatch.delenv("SLURM_JOB_ID", raising=False)
    work, amp, table = write_inputs(tmp_path, np.random.default_rng(5))
    run(work, amp, table, tmp_path / "out")
    committed = tmp_path / "out" / "reliability.csv"
    run_left_out(work, amp, committed, tmp_path / "left")
    lo = pd.read_csv(tmp_path / "left" / "reliability.csv")
    rel = pd.read_csv(committed)
    assert lo.protein.tolist() == ["EXTRA1", "EXTRA2"] * 3 and (lo.antibody == lo.protein).all()
    assert list(lo.columns) == (["cell_type", "protein", "antibody"]
                                + [c for c in rel.columns if c not in ("cell_type", "protein", "own_gene_off_panel")])
    assert np.allclose(lo.ceiling, R.ceiling(lo.reliability_floored_seed0))
    assert (lo.stable == (lo.reliability_floored_seed0 >= 0.5)).all()
    assert lo.group.tolist() == [R.GROUPS[(e, s)] for e, s in zip(lo.expressed_in_type, lo.stable)]
    # the held out cells in fold order, AMP's values for all six antibodies cast to float32
    p = ad.read_h5ad(work / "ref_panel.h5ad")
    samples = p.obs["sample"].astype(str).to_numpy()
    splits = pd.read_csv(work / "splits_donor_k5.csv")
    held = np.concatenate([np.flatnonzero(train_test_masks(samples, splits, f)[1]) for f in range(5)])
    ct = p.obs["cell_type"].astype(str).to_numpy()[held]
    b = ad.read_h5ad(amp)
    vals = b.obsm["protein_clr"][AMP_ABS].to_numpy(dtype=np.float32)[held].astype(np.float64)
    expr = R.expressed_mask(vals, ct, AMP_ABS)                       # each antibody against its own overall mean
    assert lo.expressed_in_type.tolist() == [bool(expr.loc[(t, q)]) for t, q in zip(lo.cell_type, lo.protein)]
    # the same splits as the model proteins', the left out antibodies numbered after them
    counts = b.obsm["protein_counts"][AMP_ABS].to_numpy()[held].astype(np.int64)
    types = sorted(np.unique(ct))
    k = np.stack([(vals[ct == t] == 0).sum(0) for t in types])
    for s in (0, 1):
        res = R.split_reliability(counts, list(range(len(AMP_ABS))), ct, types, k, s)
        for key in ("reliability_plain", "reliability_floored"):
            assert np.array_equal(lo[f"{key}_seed{s}"], res[key][:, len(PROTS):].ravel(), equal_nan=True)
    checks = json.load(open(tmp_path / "left" / "checks.json"))
    assert checks["rows_of_model_proteins"]["rows"] == 3 * len(PROTS)
    assert checks["rows_of_model_proteins"]["columns_that_differ"] == {}
    assert checks["rows_of_model_proteins"]["identical_byte_for_byte"] is True
    assert checks["amp_values_of_model_proteins"]["differ_from_ref_panel"] == 0
    assert checks["expressed_flags_of_model_proteins"]["differ_from_check_reliability"] == 0
    summary = json.load(open(tmp_path / "left" / "summary.json"))
    assert summary["label"] == "Mac debugging" and summary["left_out"] == ["EXTRA1", "EXTRA2"]
    assert open(tmp_path / "left" / "log.txt").readline().startswith("Mac debugging")


def test_the_left_out_checks_stop_it_before_anything_is_written(tmp_path, monkeypatch):
    import anndata as ad
    monkeypatch.delenv("SLURM_JOB_ID", raising=False)
    work, amp, table = write_inputs(tmp_path, np.random.default_rng(5))
    run(work, amp, table, tmp_path / "out")
    committed = tmp_path / "out" / "reliability.csv"
    t = pd.read_csv(committed, float_precision="round_trip")
    t.loc[t.reliability_floored_seed0.first_valid_index(), "reliability_floored_seed0"] += 1e-12
    t.to_csv(tmp_path / "off.csv", index=False)                      # one model protein's value, off by a little
    with pytest.raises(SystemExit, match="model proteins' rows from this pass differ"):
        run_left_out(work, amp, tmp_path / "off.csv", tmp_path / "left1")
    t = pd.read_csv(committed, float_precision="round_trip")
    t.loc[0, "expressed_in_type"] = not t.loc[0, "expressed_in_type"]
    t.to_csv(tmp_path / "flag.csv", index=False)                     # one model protein's expressed flag
    with pytest.raises(SystemExit, match="expressed_in_type"):
        run_left_out(work, amp, tmp_path / "flag.csv", tmp_path / "left2")
    b = ad.read_h5ad(amp)
    clr = b.obsm["protein_clr"].copy()
    clr.iloc[0, 1] += 1e-3                                           # AMP's value for a model protein in one cell
    b.obsm["protein_clr"] = clr
    b.write_h5ad(tmp_path / "amp_value.h5ad")
    with pytest.raises(SystemExit, match="AMP's values for the model proteins differ"):
        run_left_out(work, tmp_path / "amp_value.h5ad", committed, tmp_path / "left3")
    b = ad.read_h5ad(amp)
    b.obsm["protein_clr"] = b.obsm["protein_clr"][AMP_ABS[::-1]]     # AMP's two tables in different orders
    b.write_h5ad(tmp_path / "amp_order.h5ad")
    with pytest.raises(SystemExit, match="don't name the same antibodies in the same order"):
        run_left_out(work, tmp_path / "amp_order.h5ad", committed, tmp_path / "left4")
    work, amp, _ = write_inputs(tmp_path, np.random.default_rng(5), amp_order=np.random.default_rng(9).permutation(900))
    with pytest.raises(SystemExit, match="different cells or order"):
        run_left_out(work, amp, committed, tmp_path / "left5")
    for d in ("left1", "left2", "left3", "left4", "left5"):
        assert not (tmp_path / d).exists()
