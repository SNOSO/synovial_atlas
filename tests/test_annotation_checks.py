"""phase2/annotation_checks.py, the v2 mixed flag (phase2/mixed_flags.py) and the scoring changes they rely on:
expected detection after thinning, the low depth rule, the tissue edge distance, foreign gene sets, and
Proliferating cells given a lineage."""
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "phase2"))
import annotation_checks as ac  # noqa: E402
import mixed_flags as mf  # noqa: E402
from synatlas.scoring import V2_VARIANTS, slide_groups  # noqa: E402


def test_expected_detection_thins_each_cell_to_the_depth():
    # one reference cell with 100 transcripts: one count of A, three of B; thinned to 50 transcripts each count
    # survives with probability 1/2, so A stays detected with 1/2 and B with 1 - 1/8
    counts = pd.DataFrame({"A": [1, 0], "B": [3, 0], "total_counts": [100, 40]})
    ref = np.array([True, True])                       # the second cell has fewer than 50 transcripts: not used
    got = ac.expected_detection(counts, ["A", "B"], ref, [50, 100])
    assert np.allclose(got, [(0.5 + 0.875) / 2, 1.0])


def test_low_depth_call_needs_half_the_expected_level_and_a_clear_lead():
    assert ac.low_depth_call({"T_cell": 0.9, "Stromal": 0.2, "B_cell": 0.05}) == "T_cell"
    assert ac.low_depth_call({"T_cell": 0.58, "Plasma_cell": 0.52}) == "Unassigned"        # no clear lead
    assert ac.low_depth_call({"Macrophage": 0.47, "T_cell": 0.1}) == "Unassigned"          # under half the level


def test_reason_groups_the_rules():
    assert ac.reason("median 45 transcripts") == "few transcripts (median under 50)"
    assert ac.reason("few stromal genes, no other identity") == "lineage genes low, no other identity"
    assert ac.reason("no clear identity") == "no clear identity (remaining round)"


def test_tissue_distance_grows_inward():
    g = np.stack(np.meshgrid(np.arange(0, 1000, 10.0), np.arange(0, 1000, 10.0)), axis=-1).reshape(-1, 2)
    d = ac.tissue_distance(g, pixel_um=20.0, close_px=1)
    center = np.argmin(np.hypot(g[:, 0] - 500, g[:, 1] - 500))
    corner = np.argmin(np.hypot(g[:, 0], g[:, 1]))
    assert d[center] > 400 and d[corner] <= 40


def test_mixed_v2_flags_only_foreign_sets_at_their_level():
    t = {k: 0.0 for k in mf.MIXED_SETS}
    plasma_in_t = pd.Series(dict(t, T=0.3, plasma=0.45))
    assert mf.foreign_sets(plasma_in_t, "T / NK lymphoid") == "plasma"
    t_in_plasma = pd.Series(dict(t, T=0.15, plasma=0.6))
    assert mf.foreign_sets(t_in_plasma, "B / plasma") == ""                       # T under its 0.2 level
    assert mf.foreign_sets(t_in_plasma, "B / plasma", scale=0.75) == "T"          # 0.15 reaches 0.75 x 0.2
    fibro_in_pericytes = pd.Series(dict(t, fibroblast=0.5))
    assert mf.foreign_sets(fibro_in_pericytes, "Stromal") == ""                   # a stromal type's own genes


def test_subcluster_detection_drops_rare_genes_as_the_round_did():
    genes = sorted({g for gs, _, _ in mf.MIXED_SETS.values() for g in gs})
    counts = pd.DataFrame(0, index=[f"c{i}" for i in range(20)], columns=genes)
    counts.loc[[f"c{i}" for i in range(10)], "CD3E"] = 1          # CD3E in 10 cells (kept), CD3G in 2 (dropped)
    counts.loc[["c0", "c1"], "CD3G"] = 1
    cells = pd.DataFrame({"cell_id": counts.index, "subcluster": ["a"] * 10 + ["b"] * 10})
    det = mf.subcluster_detection(counts, cells)
    # CD3G (2 cells) and the T set's undetected genes are dropped, so the T set's detection is CD3E's alone
    assert det.loc["a", "T"] == 1.0 and det.loc["b", "T"] == 0.0


def test_proliferating_cells_with_a_lineage_count_in_lineage_rules_only():
    lin = np.array(["T / NK", "T / NK", "Myeloid", "Myeloid", None], dtype=object)
    typ = np.array(["T_cell", "Proliferating", "Macrophage", "Proliferating", "Proliferating"], dtype=object)
    pos, scored = slide_groups("CD3", lin, typ)                   # a cell type rule: proliferating cells left out
    assert scored.tolist() == [True, False, True, False, False]
    pos, scored = slide_groups("CD14", lin, typ)                  # a lineage rule: they count in their lineage
    assert pos.tolist() == [False, False, True, True, False] and scored.tolist() == [True, True, True, True, False]


def test_v2_variants_keep_only_the_cd68_row():
    assert list(V2_VARIANTS) == ["CD68, stromal and plasma cells as negative"]
