"""phase1/mixing_calibration.py on a made up slide, AMP reference and stage B profile: a chain of touching fibroblasts
and macrophages whose fibroblasts hold CD14 (a myeloid marker AMP's fibroblasts don't express) and CD68 (which they
do, so it leaves their other lineage set), whose macrophages hold lining (PRG4) and sublining (PDGFRA) fibroblast
genes, and isolated fibroblasts far from any cell. The partner mix comes from each type's excess over AMP's lining and
sublining fibroblasts and the other types, the guard per partner group leaves out a group with no share, a partner
failing the weight line is dropped and the fit redone, the whole cell estimate returns the hand worked F, each cell's
f follows its ring share and is capped at it, the guard sends a type to the slide's F, AMP's cut and round 2's
efficiencies follow the rules, the filters drop what Xenium doesn't count, reading in small row groups gives what one
read gives, touching follows the tolerance, strata pool as the rule says, and the checks stop it before anything is
written."""
import json
import os
import sys

import numpy as np
import pandas as pd
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "phase1"))
import mixing_calibration as MC  # noqa: E402

M_D = [0.1, 0.2, 0.3, 0.4, 0.5]          # per ring bin, the chain fibroblasts' share of RNA like the macrophages'
RING = 40                                # transcripts per ring bin
EXTRA = 50                               # more nuclear transcripts in cell4, so its ring share is lower
HK = "HK1"                               # a gene in no set
CHAIN_O = sum(int(round(RING * m)) // 2 + 1 for m in M_D)        # a chain fibroblast's CD14 transcripts
SUB, LIN = 3, 1                          # per ring bin, a macrophage's PDGFRA (sublining) and PRG4 (lining)


def toy(folder, row_group_size=None, counts_off=0, nuclear_off=False, profile_off=0):
    """The slide's files in Xenium's layout, the label table, AMP's reference and the stage B profile (.npz, .json)."""
    import anndata as ad
    import h5py
    import pyarrow as pa
    import pyarrow.parquet as pq
    folder.mkdir(parents=True, exist_ok=True)
    panel = MC.SET_GENES + [HK, "HK2", "PANELONLY"]
    with h5py.File(folder / "cell_feature_matrix.h5", "w") as f:
        f["matrix/features/name"] = np.array([g.encode() for g in panel + ["NegControlProbe_1"]])
        f["matrix/features/feature_type"] = np.array([b"Gene Expression"] * len(panel) + [b"Negative Control Probe"])
    genes = [g for g in panel if g != "PANELONLY"]
    # AMP: 20 cells of each type; fibroblasts hold CD68 at 40% of the myeloid cells' share and no CD14, the lining
    # half PRG4 and the sublining half PDGFRA
    own = {"T cell": [({"CD3E": 25, HK: 25}, "T-0")], "B cell": [({"MS4A1": 25, HK: 25}, "B-0")],
           "NK": [({HK: 50}, "NK-0")], "Myeloid": [({"CD68": 25, "CD14": 25, HK: 50}, "M-0")],
           "Fibroblast": [({"PRG4": 40, "CD68": 10, HK: 50}, MC.LINING[0]),
                          ({"PRG4": 40, "CD68": 10, HK: 50}, MC.LINING[1]),
                          ({"PDGFRA": 40, "CD68": 10, HK: 50}, "F-2: CD34+ sublining"),
                          ({"PDGFRA": 40, "CD68": 10, HK: 50}, "F-3: POSTN+ sublining")],
           "Endothelial": [({"PECAM1": 25, HK: 25}, "E-0")]}
    X, ctype, state = [], [], []
    for t in MC.TYPES:
        for prof, name in own[t]:
            row = np.zeros(len(genes), np.float32)
            for g, c in prof.items():
                row[genes.index(g)] = c
            k = 20 // len(own[t])
            X += [row] * k
            ctype += [t] * k
            state += [name] * k
    ad.AnnData(np.vstack(X), obs=pd.DataFrame({"cell_type": ctype, "cluster_name": state},
                                              index=[f"a{i}" for i in range(len(ctype))]),
               var=pd.DataFrame(index=genes)).write_h5ad(folder / "ref.h5ad")
    # the stage B profile: even shares, and depth targets above every AMP cell's depth, so every count is kept
    types, groups = MC.TYPES, MC.TYPES + [MC.UNASSIGNED]
    shares = np.full((len(types), len(genes)), 1.0 / len(genes))
    totals = [np.full(5, 10000.0) for _ in groups]
    np.savez(folder / "profile.npz", name="toy", genes=np.array(genes), types=np.array(types), groups=np.array(groups),
             shares=shares, type_cells=np.full(len(types), 100), shares_half=np.stack([shares, shares]),
             cells_half=np.full((2, len(types)), 50), gene_counts=np.full(len(genes), 20000.0), u=0.1,
             totals=np.concatenate(totals), totals_ptr=np.r_[0, np.cumsum([len(x) for x in totals])])
    in_profile = {t: {"cells": 0} for t in groups}
    in_profile["Fibroblast"]["cells"], in_profile["Myeloid"]["cells"] = 7 + profile_off, 4
    json.dump({"groups": in_profile}, open(folder / "profile.json", "w"))
    # the slide: a chain F M F M F M F M of touching 10 µm squares, and three isolated fibroblasts 200 µm apart
    kinds = ["F", "M"] * 4 + ["F", "F", "F"]
    xs = [10.0 * i for i in range(8)] + [1000.0, 1200.0, 1400.0]
    ids = [f"cell{i}" for i in range(len(kinds))]
    rows = []                                                  # cell_id, gene, nucleus, distance, qv, is_gene
    for i, (cid, k) in enumerate(zip(ids, kinds)):
        mine = "PDGFRA" if k == "F" else "CD68"
        rows += [(cid, mine, 1, 0.0, 30.0, True)] * 25 + [(cid, HK, 1, 0.0, 30.0, True)] * (25 + EXTRA * (i == 4))
        for d, m in enumerate(M_D):
            dist = d + 0.5
            if k == "F":
                nb = int(round(RING * m)) if i < 8 else 0
                ring = [(cid, g, 0, dist, 30.0, True) for g in ("CD14", "CD68") for _ in range(nb // 2)]
                ring += [(cid, "CD14", 0, dist, 30.0, True)]                     # one more in every fibroblast's bin
            else:
                ring = [(cid, "PDGFRA", 0, dist, 30.0, True)] * SUB + [(cid, "PRG4", 0, dist, 30.0, True)] * LIN
            ring += [(cid, mine, 0, dist, 30.0, True)] * (RING - len(ring))
            rows += ring
    assert rows[55] == ("cell0", "PDGFRA", 0, 0.5, 30.0, True)
    rows[55] = ("cell0", "PDGFRA", 0, 0.0, 30.0, True)                         # off the nucleus at distance 0
    if nuclear_off:
        rows[0] = ("cell0", "PDGFRA", 1, 0.3, 30.0, True)
    rows += [("cell0", "PDGFRA", 1, 0.0, 10.0, True), ("cell2", "NegControlProbe_1", 0, 1.0, 30.0, False),
             ("UNASSIGNED", "CD14", 0, 7.0, 30.0, True)]                        # dropped: low qv, control, no cell
    t = pd.DataFrame(rows, columns=["cell_id", "feature_name", "overlaps_nucleus", "nucleus_distance", "qv", "is_gene"])
    t["overlaps_nucleus"] = t["overlaps_nucleus"].astype(np.uint8)
    t["nucleus_distance"] = t["nucleus_distance"].astype(np.float32)
    t["qv"] = t["qv"].astype(np.float32)
    pq.write_table(pa.Table.from_pandas(t, preserve_index=False), folder / "transcripts.parquet",
                   row_group_size=row_group_size or len(t))
    kept = t[(t.qv >= 20) & t.is_gene & (t.cell_id != "UNASSIGNED")].groupby("cell_id").size()
    tc = kept.reindex(ids).to_numpy()
    tc[0] += counts_off
    pd.DataFrame({"cell_id": ids, "transcript_counts": tc}).to_parquet(folder / "cells.parquet", index=False)
    b = [(cid, float(vx), float(vy), 1) for cid, x in zip(ids, xs)
         for vx, vy in [(x, 0), (x + 10, 0), (x + 10, 10), (x, 10), (x, 0)]]
    pd.DataFrame(b, columns=["cell_id", "vertex_x", "vertex_y", "label_id"]).to_parquet(
        folder / "cell_boundaries.parquet", index=False)
    pd.DataFrame({"cell_id": ids, "xenium_cell_type": ["Stromal" if k == "F" else "Macrophage" for k in kinds]}
                 ).to_parquet(folder / "labels.parquet", index=False)
    return ids, kinds


def run(folder, out):
    MC.main(["--name", "toy", "--xenium", str(folder), "--labels", str(folder / "labels.parquet"),
             "--ref", str(folder / "ref.h5ad"), "--profile", str(folder / "profile.npz"),
             "--sigma-profiles", str(folder / "profile.npz"), str(folder / "profile.npz"), "--out", str(out),
             "--min-cells", "1"])


def test_the_whole_cell_estimate(tmp_path, monkeypatch):
    monkeypatch.delenv("SLURM_JOB_ID", raising=False)
    ids, kinds = toy(tmp_path / "slide")
    run(tmp_path / "slide", tmp_path / "out")
    leaving = pd.read_csv(tmp_path / "out" / "other_lineage_genes.csv")
    gone = leaving[leaving.leaves]
    assert "CD68" in set(gone[gone.type == "Fibroblast"].gene) and "CD14" not in set(gone.gene)
    # the partner mix: the fibroblasts' excess is CD14 alone, which only the macrophages hold (25 in 100); the
    # macrophages' is PDGFRA and PRG4 at 3 to 1, held by the sublining and lining fibroblasts (40 in 100 each)
    mix = pd.read_csv(tmp_path / "out" / "partner_mix.csv").set_index("type")
    fib, mye = mix.loc["Fibroblast"], mix.loc["Myeloid"]
    assert fib.w_Myeloid == pytest.approx(1) and fib.r2 == pytest.approx(1) and fib.guard_left_out == "NK"
    assert mye["w_Fibroblast sublining"] == pytest.approx(SUB / (SUB + LIN))
    assert mye["w_Fibroblast lining"] == pytest.approx(LIN / (SUB + LIN)) and mye.r2 == pytest.approx(1)
    assert mye.guard_left_out == "NK" and mye.s_partner == pytest.approx(0.4) and fib.s_partner == pytest.approx(0.25)
    assert pd.isna(fib.dropped) and pd.isna(mye.dropped) and mix.loc["NK", "status"] == "no excess to fit"
    # by hand: F per stratum is the stratum's share of the type's other lineage genes over the partner mix's
    N = {c: 50 + 5 * RING + EXTRA * (c == "cell4") for c in ids}
    O = {c: CHAIN_O if i < 8 else 5 for i, c in enumerate(ids)}
    ring = {c: 5 * RING / N[c] for c in ids}
    est = lambda cs: sum(O[c] for c in cs) / sum(N[c] for c in cs) / 0.25  # noqa: E731
    one_end, inside, iso = ["cell0"], ["cell2", "cell4", "cell6"], ["cell8", "cell9", "cell10"]
    F_end, F_inside, F_iso = est(one_end), est(inside), est(iso)
    F_mye = 5 * (SUB + LIN) / (50 + 5 * RING) / 0.4
    cal = pd.read_csv(tmp_path / "out" / "calibration.csv")
    one = cal[cal.tolerance_um == 1.0]
    strata = one[(one.type == "Fibroblast") & (one.level == "stratum")].set_index("stratum")
    assert list(strata.index) == ["0", "1", "2+"] and list(strata.cells) == [3, 1, 3]
    for s, F in (("0", F_iso), ("1", F_end), ("2+", F_inside)):
        r = strata.loc[s]
        assert r.s_amp == 0 and r.s_partner == pytest.approx(0.25) and r.guard_pass and r.source == "own"
        assert r.F == pytest.approx(F) and r.F_used == pytest.approx(F) and r.cells_capped == 0
    m = one[(one.type == "Myeloid") & (one.level == "stratum")]
    assert list(m.stratum) == ["0-1", "2+"] and np.allclose(m.F, F_mye) and m.guard_pass.all()
    slide_F = one[one.level == "slide"].F.iloc[0]
    assert slide_F == pytest.approx((3 * F_iso + F_end + 3 * F_inside + 4 * F_mye) / 11)
    nk = one[(one.type == "NK") & (one.level == "stratum")].iloc[0]
    assert nk.stratum == "0+" and nk.source == "slide" and nk.F_used == pytest.approx(slide_F)
    cells = pd.read_parquet(tmp_path / "out" / "cells.parquet").set_index("cell_id")
    mean_inside = np.mean([ring[c] for c in inside])
    want = {"cell0": F_end, **{c: F_inside * ring[c] / mean_inside for c in inside}, **{c: F_iso for c in iso}}
    for c, k in zip(ids, kinds):
        assert cells.loc[c, "ring_share"] == pytest.approx(ring[c])
        assert cells.loc[c, "f"] == pytest.approx(want.get(c, F_mye))
    assert cells.loc[inside, "f"].mean() == pytest.approx(F_inside)               # the stratum's mean f is its F
    assert list(cells.loc[ids[:8], "contact_1um"]) == [1, 2, 2, 2, 2, 2, 2, 1]
    nb = pd.read_csv(tmp_path / "out" / "neighbors.csv")
    row = nb[(nb.tolerance_um == 1.0) & (nb.type == "Fibroblast") & (nb.stratum == "all")].iloc[0]
    assert row.share_Myeloid == 1.0 and row.touching_pairs == 7
    eff = pd.read_csv(tmp_path / "out" / "efficiency.csv").set_index("panel_name")
    assert eff.loc["CD14", "types_counted_round2"] == 1 and eff.loc[HK, "types_counted_round2"] == 6
    checks = json.load(open(tmp_path / "out" / "checks.json"))
    assert all(v["ok"] for v in checks.values())
    assert checks["nucleus_distance"]["edge_off_nucleus_at_zero"] == 1
    assert checks["fibroblast_states"]["states"] == {MC.LINING[0]: 5, MC.LINING[1]: 5, "F-2: CD34+ sublining": 5,
                                                     "F-3: POSTN+ sublining": 5}
    summary = json.load(open(tmp_path / "out" / "summary.json"))
    assert summary["label"] == "Mac debugging" and summary["transcripts"]["unassigned"] == 1
    assert summary["amp_cells_short_of_target"] == 120                            # every AMP cell, kept whole
    assert all(r["sigma_per_slide"] == 0 for r in summary["sigma_round2"])        # one profile against itself
    assert summary["by_tolerance"]["1.0"]["f_capped"] == 0 and summary["by_tolerance"]["1.0"]["f_capped_strata"] == []
    assert open(tmp_path / "out" / "log.txt").readline().startswith("Mac debugging")


def test_a_partner_failing_the_weight_line_is_dropped_and_the_fit_redone():
    # two fibroblast genes and a T gene: the sublining group holds the first fibroblast gene, NK cells the second and a
    # little of the T gene, which carries under 5% of the excess; NK cells take half the first fit's mix
    gene_sets = np.array(["fibroblast", "fibroblast", "T"])
    e = np.array([0.04, 0.03, 0.001])
    A = np.array([[0.4, 0.0], [0.0, 0.3], [0.0, 0.02]])
    w, fit_sum, r2, r2_first, dropped = MC.partner_mix(e, A, ["Fibroblast sublining", "NK"], gene_sets)
    assert dropped == [("NK", 1)] and w == {"Fibroblast sublining": 1.0, "NK": 0.0}
    assert r2_first == pytest.approx(1, abs=1e-3)
    assert fit_sum == pytest.approx(0.1) and r2 == pytest.approx(1 - (0.03 ** 2 + 0.001 ** 2) / (e ** 2).sum())
    # with the T gene at 10% of the excess, NK cells stay
    e2 = np.array([0.04, 0.03, 0.0079])
    w2, _, _, _, dropped2 = MC.partner_mix(e2, A, ["Fibroblast sublining", "NK"], gene_sets)
    assert dropped2 == [] and w2["NK"] > MC.WEIGHT_LINE


def test_the_guard_sends_a_type_to_the_slides_F():
    # two fibroblasts and two macrophages in a row, and two T cells touching each other; with 2 cells at least, each
    # type's strata pool into one
    group = np.array(["Fibroblast", "Myeloid", "Fibroblast", "Myeloid", "T cell", "T cell"])
    n = len(group)
    edges = (np.array([0, 1, 2, 4]), np.array([1, 2, 3, 5]))
    contact = np.bincount(edges[0], minlength=n) + np.bincount(edges[1], minlength=n)
    i14, ipd = MC.SET_GENES.index("CD14"), MC.SET_GENES.index("PDGFRA")
    by_gene = np.zeros((n, len(MC.SET_GENES)), np.int64)
    by_gene[[0, 2], i14] = [10, 20]
    by_gene[[1, 3], ipd] = [40, 8]
    ring = np.array([0.6, 0.5, 0.1, 0.5, 0.5, 0.5])
    keep45 = {t: [] for t in MC.TYPES}
    keep45.update({"Fibroblast": [i14], "Myeloid": [ipd], "T cell": [i14]})
    amp45 = {t: np.zeros(len(MC.SET_GENES)) for t in MC.TYPES}
    amp45["Fibroblast"][[i14, ipd]] = [0.10, 0.40]          # the fibroblasts' own share is close to their partners'
    s_partner_of = {t: np.nan for t in MC.TYPES}
    s_partner_of.update({"Fibroblast": 0.12, "Myeloid": 0.40, "T cell": 0.0})
    rows, slide_F, f, capped, strata = MC.whole_cell(group, np.ones(n, bool), contact, by_gene, np.full(n, 100.0),
                                                     ring, keep45, amp45, s_partner_of, 2, MC.GUARD)
    by = {(r["type"], r["level"]): r for r in rows}
    m = by[("Myeloid", "stratum")]
    assert m["stratum"] == "0+" and m["guard_pass"] and m["F"] == pytest.approx(0.24 / 0.4)
    fs = by[("Fibroblast", "stratum")]
    assert fs["s_partner"] == pytest.approx(0.12) and fs["F_raw"] == pytest.approx((0.15 - 0.10) / 0.02)
    assert not fs["guard_pass"] and not by[("Fibroblast", "type")]["guard_pass"]   # 0.12 is under 1.5 x 0.10
    ts = by[("T cell", "stratum")]
    assert ts["contrast"] == 0 and not ts["guard_pass"]                             # no contrast with its partners
    assert slide_F == pytest.approx(0.6)
    assert fs["source"] == ts["source"] == "slide" and fs["F_used"] == ts["F_used"] == pytest.approx(0.6)
    # each stratum's F (0.6) is above its mean ring share (0.35, 0.5 and 0.5), so every cell takes its ring share
    assert list(f) == list(ring) and capped == 6
    assert strata == ["Fibroblast 0+", "Myeloid 0+", "T cell 0+"] and fs["cells_capped"] == 2
    assert fs["mean_f"] == pytest.approx(0.35)


def test_the_cap_at_the_ring_share_binds_whole_strata():
    # one stratum of two fibroblasts: F 0.3 against a mean ring share of 0.4, then of 0.25
    i14 = MC.SET_GENES.index("CD14")
    group = np.array(["Fibroblast", "Myeloid", "Fibroblast", "Myeloid"])
    edges = (np.array([0, 1, 2]), np.array([1, 2, 3]))
    contact = np.bincount(edges[0], minlength=4) + np.bincount(edges[1], minlength=4)
    by_gene = np.zeros((4, len(MC.SET_GENES)), np.int64)
    by_gene[[0, 2], i14] = [3, 3]                          # s_slide 0.03 against a partner share of 0.1: F 0.3
    keep45 = {t: [] for t in MC.TYPES}
    keep45["Fibroblast"] = [i14]
    amp45 = {t: np.zeros(len(MC.SET_GENES)) for t in MC.TYPES}
    s_partner_of = {t: np.nan for t in MC.TYPES}
    s_partner_of["Fibroblast"] = 0.1
    for ring, binds in ((np.array([0.6, 0.5, 0.2, 0.5]), False), (np.array([0.3, 0.5, 0.2, 0.5]), True)):
        rows, _, f, capped, strata = MC.whole_cell(group, np.ones(4, bool), contact, by_gene, np.full(4, 100.0), ring,
                                                   keep45, amp45, s_partner_of, 2, MC.GUARD)
        fs = [r for r in rows if r["type"] == "Fibroblast" and r["level"] == "stratum"][0]
        assert fs["F_used"] == pytest.approx(0.3)
        if binds:
            assert f[0] == 0.3 and f[2] == 0.2 and capped == 2 and strata == ["Fibroblast 0+"]
        else:
            assert f[0] == pytest.approx(0.45) and f[2] == pytest.approx(0.15) and capped == 0 and strata == []
            assert fs["mean_f"] == pytest.approx(0.3)


def test_small_row_groups_give_what_one_read_gives(tmp_path, monkeypatch):
    monkeypatch.delenv("SLURM_JOB_ID", raising=False)
    toy(tmp_path / "one")
    toy(tmp_path / "many", row_group_size=97)
    run(tmp_path / "one", tmp_path / "out_one")
    run(tmp_path / "many", tmp_path / "out_many")
    for f in ("calibration.csv", "partner_mix.csv", "neighbors.csv", "f_distribution.csv"):
        assert pd.read_csv(tmp_path / "out_one" / f).equals(pd.read_csv(tmp_path / "out_many" / f))
    assert pd.read_parquet(tmp_path / "out_one" / "cells.parquet").equals(
        pd.read_parquet(tmp_path / "out_many" / "cells.parquet"))


def test_touching_follows_the_tolerance(tmp_path):
    # two squares 1.5 µm apart: touching at 2 µm, not at 1 or 0.5; a third square sharing an edge with the second
    sq = lambda x: [(x, 0), (x + 10, 0), (x + 10, 10), (x, 10), (x, 0)]  # noqa: E731
    rows = [(f"c{i}", vx, vy) for i, x in enumerate([0.0, 11.5, 21.5]) for vx, vy in sq(x)]
    pd.DataFrame(rows, columns=["cell_id", "vertex_x", "vertex_y"]).to_parquet(tmp_path / "b.parquet", index=False)
    x, y, owner, info = MC.boundary_points(tmp_path / "b.parquet", pd.Index(["c0", "c1", "c2"]))
    assert info["runs_ok"] and info["unknown"] == 0 and info["cells_with_boundary"] == 3
    assert np.hypot(np.diff(x), np.diff(y))[np.diff(owner) == 0].max() <= MC.STEP + 1e-9
    lo, hi, d = MC.touching_pairs(x, y, owner, 2.0)
    pairs = {(int(a), int(b)): float(v) for a, b, v in zip(lo, hi, d)}
    assert set(pairs) == {(0, 1), (1, 2)}
    assert pairs[(0, 1)] == pytest.approx(1.5) and pairs[(1, 2)] == pytest.approx(0.0)


def test_strata_pool_as_the_rule_says():
    assert MC.merge_strata({0: 900, 1: 600, 2: 100, 3: 50, 4: 700}, 500) == [[0], [1], [2, 3, 4]]
    assert MC.merge_strata({0: 30, 1: 600, 2: 600, 3: 600, 4: 600}, 500) == [[0, 1], [2], [3], [4]]
    assert MC.merge_strata({0: 600, 1: 600, 2: 600, 3: 600, 4: 10}, 500) == [[0], [1], [2], [3, 4]]
    assert MC.merge_strata({}, 500) == [[0, 1, 2, 3, 4]]
    assert [MC.stratum_label(g) for g in ([0], [0, 1], [2, 3, 4], [4], [3, 4], [0, 1, 2, 3, 4])] == \
        ["0", "0-1", "2+", "4+", "3+", "0+"]


@pytest.mark.parametrize("kw, failed", [(dict(counts_off=1), "kept_equal_transcript_counts"),
                                        (dict(nuclear_off=True), "nucleus_distance"),
                                        (dict(profile_off=1), "profile_cells")])
def test_the_checks_stop_it_before_anything_is_written(tmp_path, monkeypatch, kw, failed):
    monkeypatch.delenv("SLURM_JOB_ID", raising=False)
    toy(tmp_path / "slide", **kw)
    with pytest.raises(SystemExit, match=failed):
        run(tmp_path / "slide", tmp_path / "out")
    assert not (tmp_path / "out").exists()
