"""phase2/comet_diagnostics.py helpers: outline contacts and the block bootstrap share."""
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "phase2"))
import comet_diagnostics as cd  # noqa: E402


def square(cell_id, label, x0, x1, y0=0.0, y1=10.0):
    """A closed outline as cell_boundaries.parquet stores it (first vertex repeated)."""
    return pd.DataFrame({"cell_id": cell_id, "vertex_x": [x0, x1, x1, x0, x0], "vertex_y": [y0, y0, y1, y1, y0],
                         "label_id": label})


def test_boundary_points_trace_each_outline_without_gaps():
    pts, owner = cd.boundary_points(pd.concat([square("a", 1, 0, 10), square("b", 2, 20, 23)]), step=0.5)
    for lab, perimeter in ((1, 40), (2, 26)):
        p = pts[owner == lab]
        assert len(p) == perimeter / 0.5
        assert np.hypot(*np.diff(np.vstack([p, p[:1]]), axis=0).T).max() <= 0.5 + 1e-9


def test_touching_counts_the_target_cells_whose_outlines_meet():
    # a shares an edge with b; d sits 0.3 um from b and shares an edge with c; e is alone
    b = pd.concat([square("a", 1, 0, 10), square("b", 2, 10, 20), square("d", 3, 20.3, 30),
                   square("c", 4, 30, 40), square("e", 5, 60, 70)])
    assert cd.touching(b, ["a", "d", "e", "missing"], ["b", "c"], touch_um=0.5).tolist() == [1, 2, 0, 0]
    assert cd.touching(b, ["d"], ["b", "c"], touch_um=0.2).tolist() == [1]
    assert cd.touching(b, ["b"], ["b", "c"], touch_um=0.5).tolist() == [0]       # not itself


def test_block_share_and_its_interval():
    rng = np.random.default_rng(0)
    blocks = np.repeat(np.arange(20), 50)
    hit, m = rng.random(1000) < 0.3, np.arange(1000) % 3 > 0
    W = np.stack([np.bincount(rng.integers(0, 20, 20), minlength=20) for _ in range(200)]).astype(float)
    share, lo, hi = cd.block_share(hit, m, blocks, W)
    assert share == hit[m].mean() and lo < share < hi
    assert np.allclose(cd.block_share(hit, m, blocks, np.ones((3, 20)))[1:], share)   # every block once
