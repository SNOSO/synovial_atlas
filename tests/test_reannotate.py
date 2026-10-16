"""phase2/reannotate.py: the subcluster naming rules."""
import os
import sys

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "phase2"))
import reannotate as ra  # noqa: E402


def frame(rows):
    base = {k: 0.0 for k in ra.MARKERS}
    det = pd.DataFrame({k: dict(base, **v) for k, v in rows.items()}).T
    return det, pd.Series(400.0, index=det.index)


def test_tnk_rules_follow_their_order_and_v2_adds_dendritic_cells():
    det, tx = frame({"few transcripts": {"T": 0.3}, "cycling": {"T": 0.3, "prolif": 0.4},
                     "nk": {"T": 0.08, "NK": 0.3}, "plasma": {"T": 0.05, "Plasma_cell": 0.6},
                     "nothing": {"T": 0.05}, "treg": {"T": 0.35, "Treg": 0.4, "CD4": 0.4},
                     "cd8": {"T": 0.3, "CD8": 0.5, "CD4": 0.1}, "cd4": {"T": 0.3, "CD4": 0.4, "CD8": 0.1},
                     "gd": {"T": 0.25, "gd": 0.6, "CD4": 0.1, "CD8": 0.1}, "unresolved": {"T": 0.3, "CD4": 0.3, "CD8": 0.25},
                     "pdc": {"T": 0.05, "pDC": 0.6}, "pdc beside t cells": {"T": 0.3, "pDC": 0.6, "CD4": 0.4}})
    tx["few transcripts"] = 20
    v1 = ra.label_tnk(det, tx, 50, 0.3, rules="v1")["label"].to_dict()
    v2 = ra.label_tnk(det, tx, 50, 0.3, rules="v2")["label"].to_dict()
    expected = {"few transcripts": "Unassigned", "cycling": "Proliferating", "nk": "NK_cell", "plasma": "Plasma_cell",
                "nothing": "Unassigned", "treg": "Treg", "cd8": "CD8_T_cell", "cd4": "CD4_T_cell",
                "gd": "gamma_delta_T_cell", "unresolved": "T_cell", "pdc beside t cells": "CD4_T_cell"}
    assert v1 == dict(expected, pdc="Unassigned")
    assert v2 == dict(expected, pdc="Dendritic_cell")


def test_bplasma_rules():
    det, tx = frame({"plasma": {"B_lineage": 0.5, "plasma_genes": 0.7, "B_genes": 0.03},
                     "b": {"B_lineage": 0.6, "plasma_genes": 0.17, "B_genes": 0.6},
                     "both, b ahead": {"B_lineage": 0.5, "plasma_genes": 0.5, "B_genes": 0.3},
                     "neither clear": {"B_lineage": 0.5, "plasma_genes": 0.25, "B_genes": 0.1},
                     "t cells": {"B_lineage": 0.1, "T": 0.3}, "macrophages": {"B_lineage": 0.1, "Macrophage": 0.5},
                     "cycling": {"B_lineage": 0.5, "prolif": 0.4, "plasma_genes": 0.6}})
    calls = ra.label_bplasma(det, tx, 50, 0.5)["label"].to_dict()
    assert calls == {"plasma": "Plasma_cell", "b": "B_cell", "both, b ahead": "B_cell", "neither clear": "Unassigned",
                     "t cells": "T_cell",
                     "macrophages": "Macrophage", "cycling": "Proliferating"}


def test_myeloid_rules():
    det, tx = frame({"mast": {"myeloid_lineage": 0.4, "mast_genes": 0.6},
                     "pdc": {"myeloid_lineage": 0.3, "pDC": 0.7}, "mature dc": {"myeloid_lineage": 0.2, "mregDC": 0.7},
                     "t cells": {"myeloid_lineage": 0.1, "T": 0.3}, "fibroblasts": {"myeloid_lineage": 0.1, "Stromal": 0.6},
                     "osteoclasts": {"myeloid_lineage": 0.7, "osteo_genes": 0.7},
                     "monocytes": {"myeloid_lineage": 0.65, "mono_genes": 0.33, "mac_genes": 0.38},
                     "macrophages": {"myeloid_lineage": 0.7, "mac_genes": 0.6, "mono_genes": 0.05}})
    calls = ra.label_myeloid(det, tx, 50, 0.64)["label"].to_dict()
    assert calls == {"mast": "Mast_cell", "pdc": "Dendritic_cell", "mature dc": "Dendritic_cell", "t cells": "T_cell",
                     "fibroblasts": "Stromal", "osteoclasts": "Osteoclast", "monocytes": "Monocyte", "macrophages": "Macrophage"}


def test_stromal_vascular_and_remaining_rules():
    det, tx = frame({"fibroblast": {"stromal_lineage": 0.5, "fibro_genes": 0.35, "mural_genes": 0.05},
                     "pericyte": {"stromal_lineage": 0.4, "fibro_genes": 0.12, "mural_genes": 0.45},
                     "fat": {"stromal_lineage": 0.15, "adipo_genes": 0.6},
                     "nerve": {"stromal_lineage": 0.3, "schwann_genes": 0.5},
                     "vessel in stroma": {"stromal_lineage": 0.3, "fibro_genes": 0.2, "mural_genes": 0.1, "vascular_lineage": 0.5},
                     "plasma in stroma": {"stromal_lineage": 0.1, "plasma_genes": 0.6},
                     "low depth": {"stromal_lineage": 0.1}})
    st = ra.label_stromal(det, tx, 50, 0.4)["label"].to_dict()
    assert st == {"fibroblast": "Stromal", "pericyte": "Pericyte_SMC", "fat": "Adipocyte", "nerve": "Schwann_cell",
                  "vessel in stroma": "Endothelial", "plasma in stroma": "Plasma_cell", "low depth": "Unassigned"}
    det, tx = frame({"mural, few broad stromal genes": {"stromal_lineage": 0.14, "mural_genes": 0.33}})
    assert ra.label_stromal(det, tx, 50, 0.4, rules="v1")["label"].iloc[0] == "Unassigned"
    assert ra.label_stromal(det, tx, 50, 0.4, rules="v2")["label"].iloc[0] == "Pericyte_SMC"
    det, tx = frame({"endothelial": {"vascular_lineage": 0.55}, "lymphatic": {"vascular_lineage": 0.5, "lymph_genes": 0.6},
                     "mural": {"vascular_lineage": 0.1, "mural_genes": 0.5}, "cycling": {"vascular_lineage": 0.5, "prolif": 0.4}})
    vs = ra.label_vascular(det, tx, 50, 0.5)["label"].to_dict()
    assert vs == {"endothelial": "Endothelial", "lymphatic": "Lymphatic_endothelial", "mural": "Pericyte_SMC",
                  "cycling": "Proliferating"}
    det, tx = frame({"mast": {"mast_genes": 0.7}, "b": {"B_genes": 0.21, "plasma_genes": 0.1}, "t": {"T": 0.25},
                     "nothing": {"fibro_genes": 0.1}, "macrophage": {"myeloid_lineage": 0.5}})
    rm = ra.label_remaining(det, tx, 50)["label"].to_dict()
    assert rm == {"mast": "Mast_cell", "b": "B_cell", "t": "T_cell", "nothing": "Unassigned", "macrophage": "Macrophage"}
