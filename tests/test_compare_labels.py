"""phase2/compare_labels.py: the cells kept in, dropped from, added to and never in a group."""
import os
import sys

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "phase2"))
import compare_labels as cl  # noqa: E402

LINEAGE = {"CD4_T_cell": "T / NK lymphoid", "NK_cell": "T / NK lymphoid", "Stromal": "Stromal", "Unassigned": "Unassigned"}


def labels(types):
    return pd.DataFrame({"xenium_cell_type": types, "xenium_lineage": [LINEAGE[t] for t in types]})


def test_shift_sets():
    a = labels(["CD4_T_cell", "CD4_T_cell", "Stromal", "Stromal", "CD4_T_cell", "Unassigned", "NK_cell"])
    b = labels(["CD4_T_cell", "Stromal", "CD4_T_cell", "Stromal", "Unassigned", "Unassigned", "NK_cell"])
    s = {k: v.astype(int).tolist() for k, v in cl.shift_sets("CD3", a, b).items()}
    assert s == {"kept": [1, 0, 0, 0, 0, 0, 0], "dropped": [0, 1, 0, 0, 1, 0, 0], "added": [0, 0, 1, 0, 0, 0, 0],
                 "never": [0, 0, 0, 1, 0, 0, 1]}     # Unassigned is scored under neither set, so never in "never"


def test_amp_calls_split_plasma_states():
    lab = pd.DataFrame({"pred_cell_type": ["B cell", "B cell", "T cell"], "pred_state": ["B-0", "B-7", "T-1"]})
    assert cl.amp_calls(lab).tolist() == ["B cell", "B cell, plasma state", "T cell"]
