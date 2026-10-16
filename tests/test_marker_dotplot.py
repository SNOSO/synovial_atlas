"""phase2/marker_dotplot.py: the dot plot's columns are reannotate.py's naming sets, each gene once, and the
panels stack left aligned."""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "phase2"))
import marker_dotplot as md  # noqa: E402
from reannotate import MARKERS  # noqa: E402


def test_columns_hold_each_naming_set_once_and_drop_genes_off_the_panel():
    genes = {g for v in MARKERS.values() for g in v} - {"CALCR"}
    panels = md.marker_columns(genes)
    assert list(panels) == list(md.PANELS)
    cols = [g for var in panels.values() for v in var.values() for g in v]
    assert len(cols) == len(set(cols))                                     # each gene once
    assert "CALCR" not in cols and "ACP5" in panels["Immune cell genes"]["osteoclast"]
    assert panels["Immune cell genes"]["plasma"][-1] == "XBP1"            # the T / NK round's plasma gene
    assert "KIT" in panels["Immune cell genes"]["mast"]                    # in no earlier set
    assert not {"CXCR2", "CXCR1", "COL2A1", "DPT"} & set(cols)            # neutrophil, cartilage, fibroblast sets out


def test_stack_left_aligns_on_white():
    from PIL import Image
    a, b = Image.new("RGB", (30, 10), "black"), Image.new("RGB", (20, 5), "black")
    out = md.stack([a, b], gap=4)
    assert out.size == (30, 19)
    assert out.getpixel((25, 16)) == (255, 255, 255) and out.getpixel((5, 16)) == (0, 0, 0)
