"""synatlas.scoring: the v2 marks table's groups and the AMP cluster to slide type map."""
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from synatlas.scoring import amp_slide_type, marks_groups  # noqa: E402


def test_marks_groups():
    marks = {"CD3": {"T_cell": "+", "NK_cell": "x", "B_cell": "-"}}
    types = ["T_cell", "NK_cell", "B_cell", "Unassigned"]
    pos, scored = marks_groups("CD3", types, marks)
    assert pos.tolist() == [True, False, False, False] and scored.tolist() == [True, False, True, False]
    pos, scored = marks_groups("CD3", types, marks, {"NK_cell": "-"})      # the NK variant
    assert scored.tolist() == [True, True, True, False]


def test_amp_slide_type():
    o = pd.DataFrame({"cell_type": ["T cell", "T cell", "T cell", "T cell", "T cell", "NK", "NK", "B cell", "B cell",
                                    "Myeloid", "Myeloid", "Myeloid", "Fibroblast", "Fibroblast", "Endothelial", "Endothelial"],
                      "cluster_name": ["T-0: CD4+ IL7R+ memory", "T-8: CD4+ CD25-high Treg", "T-13: CD8+ GZMK/B+ memory",
                                       "T-22: Vdelta1", "T-20: CD38+", "NK-0: CD56dim CD16+ IFNG-", "NK-12: IL7R+ ILC",
                                       "B-2: IgM+IgD+TCL1A+ naive", "B-7: HLA-DR+IgG+ plasmablast", "M-0: MERTK+ SELENOP+ LYVE1+",
                                       "M-7: IL1B+ FCN1+ HBEGF+", "M-13: pDC", "F-0: PRG4+ CLIC5+ lining", "Mu-0: Mural",
                                       "E-1: LIFR+ venular", "E-4: Lymphatic"]})
    assert amp_slide_type(o).tolist() == ["CD4_T_cell", "Treg", "CD8_T_cell", "gamma_delta_T_cell", "T_cell", "NK_cell", None,
                                          "B_cell", "Plasma_cell", "Macrophage", "Monocyte", "Dendritic_cell", "Stromal",
                                          "Pericyte_SMC", "Endothelial", "Lymphatic_endothelial"]


def test_share_rule_needs_rna_support():
    import os
    import sys
    import numpy as np
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "phase2"))
    import scoring_table as st
    from synatlas.scoring import PROTEINS
    n = 100
    obs = pd.DataFrame({"cell_type": ["Myeloid"] * n + ["T cell"] * n + ["Endothelial"] * n,
                        "cluster_name": ["M-0: mac"] * n + ["T-0: CD4+ memory"] * n + ["E-0: capillary"] * n})
    X = pd.DataFrame(0.0, index=range(3 * n), columns=list(PROTEINS))
    X.loc[:n - 1, "CD14"] = 3.0                                   # macrophages: the main type
    X.loc[n:n + 29, "CD14"] = 1.5                                 # 30% of T cells at 1 or above, median 0
    X.loc[2 * n:2 * n + 29, "CD14"] = 1.5                         # 30% of endothelial cells too
    genes = sorted({st.gene_of(p) for p in PROTEINS})
    rna = pd.DataFrame(False, index=X.index, columns=genes)
    rna.loc[:n - 1, "CD14"] = True                                # macrophages detect CD14 RNA
    rna.loc[2 * n:2 * n + 49, "CD14"] = True                      # half the endothelial cells do, no T cell does
    t = st.amp_table(obs, X, rna).set_index(["protein", "cell_type"])
    assert t.loc[("CD14", "Macrophage"), "mark"] == "+"
    assert t.loc[("CD14", "Endothelial"), "mark"] == "x"           # share rule with RNA support
    assert t.loc[("CD14", "CD4_T_cell"), "mark"] == "-"            # share rule without RNA support
    cut = st.cutoff_table(t.reset_index()).set_index(["protein", "cell_type"])
    assert cut.loc[("CD14", "CD4_T_cell"), "flips_at_20%"] and not cut.loc[("CD14", "CD4_T_cell"), "flips_at_20%_with_rna"]
