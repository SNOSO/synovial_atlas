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
