"""phase1/protein_reliability.py on made up data: the stand in's form, the split and its 2r / (1 + r) correction, the
ceiling at or below 0, the floored stand in (zero counts first, then the lowest values, ties at the cut by the seed,
the floor below all others), a reliability that separates a protein with signal from pure counting noise, and the
whole script on made up files in the real files' layout, with its checks stopping it before anything is written."""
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
    """Made up files in the real files' layout: work/ref_panel.h5ad, work/splits_donor_k5.csv, amp.h5ad and the
    check table, which takes its rna rows and expressed flags from the same arithmetic as the script."""
    import anndata as ad
    work = tmp / "work"
    work.mkdir(exist_ok=True)
    names = np.array([f"c{i}" for i in range(n)])
    cell_type = TYPES[rng.integers(0, 3, n)]
    sample = np.array([f"S{i}" for i in range(11)])[rng.integers(0, 11, n)]
    level = np.exp(rng.normal(2.5, 0.8, (n, len(AMP_ABS))))
    counts = rng.poisson(level).astype(float)
    truth = np.maximum(R.older_clr(counts)[:, :4] - 0.3, 0).astype(np.float32)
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
