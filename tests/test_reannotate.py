"""phase2/reannotate_tnk.py: the subcluster labeling rules."""
import os
import sys

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "phase2"))
import reannotate_tnk as rt  # noqa: E402


def test_label_subclusters_follows_the_rules_in_order():
    base = {k: 0.0 for k in rt.MARKERS}
    rows = {"few transcripts": dict(base, T=0.3), "cycling": dict(base, T=0.3, prolif=0.4),
            "nk": dict(base, T=0.08, NK=0.3), "plasma": dict(base, T=0.05, Plasma_cell=0.6),
            "nothing": dict(base, T=0.05), "treg": dict(base, T=0.35, Treg=0.4, CD4=0.4),
            "cd8": dict(base, T=0.3, CD8=0.5, CD4=0.1), "cd4": dict(base, T=0.3, CD4=0.4, CD8=0.1),
            "gd": dict(base, T=0.25, gd=0.6, CD4=0.1, CD8=0.1), "unresolved": dict(base, T=0.3, CD4=0.3, CD8=0.25)}
    det = pd.DataFrame(rows).T
    tx = pd.Series(400.0, index=det.index)
    tx["few transcripts"] = 20
    calls = rt.label_subclusters(det, tx, 50, t_ref=0.3)["label"].to_dict()
    assert calls == {"few transcripts": "Unassigned", "cycling": "Proliferating", "nk": "NK_cell",
                     "plasma": "Plasma_cell", "nothing": "Unassigned", "treg": "Treg", "cd8": "CD8_T_cell",
                     "cd4": "CD4_T_cell", "gd": "gamma_delta_T_cell", "unresolved": "T_cell"}
