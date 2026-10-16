"""phase2/mast_rescue.py: the frozen rule flags dropped mast calls with mast genes and few lineage genes."""
import os
import sys

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "phase2"))
import mast_rescue as mr  # noqa: E402


def test_flag():
    # cluster "s": mostly stromal cells; cluster "q": no majority lineage
    cells = {"dropped, mast genes, few stromal genes": ("s", "Mast_cell", "Stromal", {"KIT": 1, "HDC": 1, "MS4A2": 2, "THY1": 1}),
             "dropped, mast genes, typical stromal genes": ("s", "Mast_cell", "Stromal", {"KIT": 1, "HDC": 1, "MS4A2": 2, "THY1": 1, "PDGFRA": 1, "FAP": 1}),
             "dropped, two mast genes": ("s", "Mast_cell", "Stromal", {"KIT": 1, "HDC": 1}),
             "kept mast cell": ("s", "Mast_cell", "Mast_cell", {"KIT": 1, "HDC": 1, "MS4A2": 1}),
             "never a mast call": ("s", "Stromal", "Stromal", {"KIT": 1, "HDC": 1, "MS4A2": 1}),
             "dropped, no majority cluster": ("q", "Mast_cell", "Unassigned", {"KIT": 1, "HPGDS": 1, "GATA2": 1, "CD68": 3})}
    stromal = {f"s{i}": ("s", "Stromal", "Stromal", {}) for i in range(10)}
    other = {f"q{i}": ("q", "T_cell" if i % 2 else "Plasma_cell", "x", {}) for i in range(4)}
    allc = {**cells, **stromal, **other}
    ids = list(allc)
    lin = {"Mast_cell": "Myeloid", "Stromal": "Stromal", "T_cell": "T / NK lymphoid", "Plasma_cell": "B / plasma"}
    cur = pd.DataFrame({"cell_id": ids, "xenium_cell_type": [allc[i][1] for i in ids],
                        "xenium_lineage": [lin[allc[i][1]] if allc[i][0] == "q" or allc[i][1] != "Mast_cell" else "Stromal" for i in ids],
                        "xenium_transcript_counts": 300.0})
    new = pd.DataFrame({"cell_id": ids, "xenium_cell_type": [allc[i][2] for i in ids]})
    leiden = pd.Series([allc[i][0] for i in ids], index=ids)
    counts = pd.DataFrame([allc[i][3] for i in ids], index=ids).fillna(0)
    t = mr.flag(cur, new, leiden, counts).set_index("cell_id")
    assert t.loc["dropped, mast genes, few stromal genes", "mast_rescue_v1"]
    assert not t.loc["dropped, mast genes, typical stromal genes", "mast_rescue_v1"]   # 3 stromal genes: typical
    assert not t.loc["dropped, two mast genes", "mast_rescue_v1"]
    assert not t.loc["kept mast cell", "mast_rescue_v1"]
    assert not t.loc["never a mast call", "mast_rescue_v1"] and t.loc["never a mast call", "meets_rule"]
    assert t.loc["dropped, no majority cluster", "mast_rescue_v1"]
