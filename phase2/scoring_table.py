"""Scoring rules v2: every slide cell type marked expected positive (+), expected negative (-) or
excluded (x) for each of the ten shared proteins. A sensitivity analysis; v1 (synatlas.scoring's
lineage and cell type rules) stays the reported version. COMET is not used.

    python phase2/scoring_table.py --amp ~/AMP_RA/amp_ra_synovium_citeseq_2023-03-12.h5ad \
        --out phase2/scoring_rules_v2.csv --wide results/scoring_rules_v2_wide.csv

Marks come from AMP's CITE-seq protein where the reference has the type (QC'd CLR, background 0;
AMP cells take the slide type their cluster stands for, synatlas.scoring.amp_slide_type; T_cell,
the slide's T cells with the subset unresolved, is read on all AMP T cells):
    +   the median is at least 1
    -   the median is at the background (0) and under 20% of the type's cells reach 1
    x   otherwise: the median between 0 and 1, or 20% or more of the type's cells at 1 or above
        (the share rule)
A cell counts as positive at a CLR of 1, the level the median rule asks of a + type.

CITE-seq stains live cells and sees only surface protein; COMET stains fixed, permeabilized
sections and reaches protein inside the cell as well. Six of the COMET clones bind cytoplasmic
epitopes (TAL 1B5, C8/144B, E7X9M, D9M8I, LN10, L26) and KP1 binds lysosomal CD68 (EPITOPES, also in
comet_antibodies.csv). So where the literature puts a protein mostly inside a cell type, the mark
comes from the literature, as CD68's did in the draft (OVERRIDES, each with its reason and
citation). Types AMP lacks (mast cells, neutrophils, osteoclasts) come from the literature
(LITERATURE), and an entry with no source found is x. Proliferating and Unassigned are excluded
throughout; Th1, Th17 and TRM (current labels only) copy CD4 T cells or T cells. NOTES add context to
an AMP mark without changing it.

Writes --out (protein, cell type, mark, rule, reason, citation, AMP median, share at 1 or above,
AMP cells) and --wide (cell types by protein).
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from synatlas.scoring import PROTEINS, amp_slide_type  # noqa: E402

SHARE = 0.2                  # the share rule: 20% or more of a type at CLR 1 or above makes it x
AMP_SOURCE = {"T_cell": "all AMP T clusters", "CD4_T_cell": "AMP T clusters named CD4+, Tregs (T-8, T-9) aside",
              "Treg": "AMP T-8, T-9 (Tregs)", "CD8_T_cell": "AMP T clusters named CD8+",
              "gamma_delta_T_cell": "AMP T-22 (Vdelta1) and T-23 (Vdelta2)", "NK_cell": "AMP NK clusters, ILCs (NK-12, NK-13) aside",
              "B_cell": "AMP B-0 to B-5", "Plasma_cell": "AMP B-6, B-7, B-8", "Macrophage": "AMP M-0 to M-6, M-8",
              "Monocyte": "AMP M-7, M-11", "Dendritic_cell": "AMP M-9, M-10, M-12, M-13, M-14", "Stromal": "AMP F clusters",
              "Pericyte_SMC": "AMP Mu-0", "Endothelial": "AMP E-0 to E-3", "Lymphatic_endothelial": "AMP E-4"}
SAME_AS = {"Th1": "CD4_T_cell", "Th17": "CD4_T_cell", "TRM": "T_cell"}

# COMET clone epitopes: protein -> (clone, location, source)
EPITOPES = {
    "CD3": ("LN10", "intracellular: the C-terminal (cytoplasmic) region of CD3", "Leica NCL-L-CD3-565 instructions for use, rev D 2018"),
    "CD4": ("BL-155-1C11", "extracellular domain (residues 26 to 397)", "Bethyl/Fortis A700-015 datasheet, 2024"),
    "CD8a": ("C8/144B", "intracellular: the 13 C-terminal residues of the CD8 alpha cytoplasmic tail", "Mason 1992, J Clin Pathol, PMID 1479035"),
    "CD14": ("SP192", "extracellular (residues 50 to 150; CD14 is GPI anchored)", "Abcam ab183322 datasheet, 2020 archive"),
    "CD20": ("L26", "intracellular: the C-terminal cytoplasmic region", "Mason 1990, Am J Pathol, PMID 1694056"),
    "CD45": ("D9M8I", "intracellular: the C-terminal (phosphatase) domain", "Cell Signaling Technology 13917 datasheet"),
    "CD56": ("E7X9M", "intracellular: around Pro799 in the cytoplasmic domain, so not the GPI anchored NCAM-120",
             "Cell Signaling Technology 99746 / 88856 datasheet"),
    "CD68": ("KP1", "lysosomal: CD68 sits mostly in lysosomes and late endosomes, a few percent at the surface",
             "Pulford 1989, J Clin Pathol, PMID 2654191; Ramprasad 1996, PNAS, PMID 8962141"),
    "HLA-DR": ("TAL 1B5", "intracellular: the C-terminal cytoplasmic tail of the DR alpha chain", "Gruneberg 1997, Hum Immunol, PMID 9127145"),
    "CD31": ("EPR17259", "extracellular (raised against mouse CD31 residues 1 to 250)", "Abcam ab182981 datasheet, 2019 archive"),
}
MONO_CD4 = ("monocytes and macrophages carry CD4, much of it inside the cell, at lower levels than T cells",
            "Wood 1983, J Immunol, PMID 6408171; Filion 1990, J Immunol Methods, PMID 1703191; Kazazi 1989, J Gen Virol, PMID 2677236")
LYSOSOMAL_CD68 = ("lysosomal pan macrophage protein; CITE-seq reads only its surface share (about 4% on THP-1 cells)",
                  "Holness 1993, Blood, PMID 7680921; Ramprasad 1996, PNAS, PMID 8962141; Pulford 1989, J Clin Pathol, PMID 2654191")
# (protein, cell type) -> (mark, reason, citation)
OVERRIDES = {
    ("CD3", "NK_cell"): ("x", "NK cells hold cytoplasmic CD3 epsilon without surface CD3 (more when activated), and LN10 binds CD3's "
                              "cytoplasmic C-terminal region",
                         "Lanier 1992, J Immunol, PMID 1387664; Phillips 1992, J Exp Med, PMID 1372642; Chan 1995, Hum Pathol, PMID 7557948"),
    ("CD4", "Macrophage"): ("x",) + MONO_CD4,
    ("CD4", "Monocyte"): ("x",) + MONO_CD4,
    ("CD4", "T_cell"): ("x", "T cells with the subset unresolved: a mix of CD4 and CD8 T cells", ""),
    ("CD8a", "T_cell"): ("x", "T cells with the subset unresolved: a mix of CD4 and CD8 T cells", ""),
    ("CD68", "Macrophage"): ("+",) + LYSOSOMAL_CD68,
    ("CD68", "Monocyte"): ("+",) + LYSOSOMAL_CD68,
    ("CD68", "Stromal"): ("x", "KP1 also stains synovial fibroblasts, inside the cell", "Kunisch 2004, Ann Rheum Dis, PMID 15194571"),
    ("CD68", "Plasma_cell"): ("x", "reactive plasma cells are often KP1 positive in tissue", "Beschorner 1999, Histol Histopathol, PMID 10425550"),
    ("HLA-DR", "Stromal"): ("x", "HLA-DR high sublining fibroblasts are expanded in RA (AMP's F-5, CD74-high); AMP's share at 1 or above, "
                                 "19%, sits just under the share rule",
                            "Zhang 2019, Nat Immunol, PMID 31061532; Zhang 2023, Nature, PMID 37938773"),
}
# context for an AMP mark that stays as it is: (protein, cell type) -> (note, citation)
NOTES = {
    ("CD31", "gamma_delta_T_cell"): ("Vdelta1 cells are CD31 positive and Vdelta2 cells negative, in line with AMP's 53% at 1 or above",
                                     "Poggi 2002, J Immunol, PMID 12055216"),
    ("CD45", "Plasma_cell"): ("tissue plasma cells are CD45 bright; bone marrow plasma cells lose it as they mature",
                              "Pellat-Deceunynck 2004, Blood Cells Mol Dis, PMID 15003821; Liu 2012, J Clin Pathol, PMID 22685235"),
    ("CD31", "Plasma_cell"): ("tissue staining with another clone (JC70) found CD31 only on occasional bone marrow plasma cells",
                              "Parums 1990, J Clin Pathol, PMID 2212067"),
    ("CD31", "Macrophage"): ("CD31 positive macrophages are common in tissue", "McKenney 2001, Am J Surg Pathol, PMID 11688576"),
    ("CD56", "Stromal"): ("no tissue source for CD56 on synovial fibroblasts; nerves and non-myelinating Schwann cells, inside the "
                          "Stromal label, carry it", "Mechtersheimer 1991, Cancer Res, PMID 1705171; Pestronk 2023, Neuropathol Appl Neurobiol, PMID 36868780"),
}
NONE_FOUND = ("x", "no source found", "")
ESCRIBANO, KRAUTH, BEIL = "Escribano 1998, Anal Cell Pathol, PMID 9699944", "Krauth 2005, Int Arch Allergy Immunol, PMID 16179791", \
    "Beil 1998, Exp Hematol, PMID 9472805"
ATHANASOU90, ATHANASOU91 = "Athanasou 1990, J Clin Pathol, PMID 2266187", "Athanasou 1991, J Clin Pathol, PMID 1890200"
# cell types AMP lacks: {protein: (mark, reason, citation)}
LITERATURE = {
    "Mast_cell": {
        "CD3": ("-", "mast cells lack CD3", f"{ESCRIBANO}; {BEIL}"),
        "CD4": ("-", "tissue mast cells lack CD4 (mast cell progenitors carry a little)", f"{KRAUTH}; {BEIL}"),
        "CD8a": NONE_FOUND,
        "CD14": ("-", "mast cells lack CD14", f"{ESCRIBANO}; {KRAUTH}; {BEIL}"),
        "CD20": ("-", "mast cells lack CD20", f"{ESCRIBANO}; Li 1996, Mod Pathol, PMID 8902835"),
        "CD45": ("+", "mast cells are CD45 positive", f"{ESCRIBANO}; {KRAUTH}; Ghannadan 1998, J Invest Dermatol, PMID 9764855"),
        "CD56": NONE_FOUND,
        "CD68": ("x", "KP1 stains mast cell granules", "Horny 1990, J Clin Pathol, PMID 2212064; Horny 1993, Hum Pathol, PMID 8491475"),
        "HLA-DR": ("-", "normal mast cells lack HLA-DR (interferon gamma can induce it)", ESCRIBANO),
        "CD31": ("-", "tissue mast cells lack CD31", f"{KRAUTH}; Jordan 2001, Hum Pathol, PMID 11381374")},
    "Neutrophil": {
        "CD3": NONE_FOUND,
        "CD4": ("x", "CD4 on neutrophils in a minority of donors", "Biswas 2003, Blood, PMID 12531788"),
        "CD8a": NONE_FOUND,
        "CD14": ("x", "neutrophils carry little CD14 (about 3% of a monocyte's)", "Antal-Szalmas 1997, J Leukoc Biol, PMID 9201263"),
        "CD20": NONE_FOUND,
        "CD45": ("+", "CD45 is on all nucleated blood forming cells", "Hermiston 2003, Annu Rev Immunol, PMID 12414720"),
        "CD56": NONE_FOUND,
        "CD68": ("x", "KP1 stains a subset of neutrophil primary granules", "Saito 1991, Am J Pathol, PMID 1719819; Pulford 1989, J Clin Pathol, PMID 2654191"),
        "HLA-DR": ("x", "fresh neutrophils lack surface class II, but RA synovial fluid neutrophils hold class II inside the cell, "
                        "which TAL 1B5's intracellular epitope can reach", "Cross 2003, Arthritis Rheum, PMID 14558085; Gosselin 1993, J Immunol, PMID 8335942"),
        "CD31": ("+", "neutrophils carry CD31", "Stockinger 1990, J Immunol, PMID 1700999; Parums 1990, J Clin Pathol, PMID 2212067; "
                                               "Newman 1990, Science, PMID 1690453")},
    "Osteoclast": {
        "CD3": NONE_FOUND, "CD4": NONE_FOUND, "CD8a": NONE_FOUND, "CD20": NONE_FOUND, "CD56": NONE_FOUND,
        "CD14": ("-", "osteoclasts lose CD14", f"{ATHANASOU90}; Maggiani 2011, J Clin Pathol, PMID 21561891"),
        "CD45": ("+", "osteoclasts are CD45 positive", f"{ATHANASOU90}; {ATHANASOU91}"),
        "CD68": ("+", "osteoclasts stain with KP1", ATHANASOU91),
        "HLA-DR": ("-", "osteoclasts lack HLA-DR, by TAL 1B5 among others", f"{ATHANASOU91}; Doussis 1992, J Clin Pathol, PMID 1597517; "
                                                                           "Maggiani 2011, J Clin Pathol, PMID 21561891"),
        "CD31": ("x", "one indirect source (absent from a table of osteoclast antigens)", ATHANASOU90)},
}


def amp_table(obs, X):
    """AMP median and share at CLR 1 or above per slide cell type and protein, with the AMP mark."""
    types = amp_slide_type(obs)
    t_all = obs["cell_type"].to_numpy() == "T cell"
    rows = []
    for ct in AMP_SOURCE:
        m = t_all if ct == "T_cell" else types == ct
        for p in PROTEINS:
            v = X.loc[m, p].to_numpy()
            med, share = float(np.median(v)), float((v >= 1).mean())
            if med >= 1:
                mark, rule = "+", "AMP: median at least 1"
            elif med == 0 and share < SHARE:
                mark, rule = "-", "AMP: median at the background, under 20% at 1 or above"
            elif med == 0:
                mark, rule = "x", "AMP share rule: median at the background, 20% or more at 1 or above"
            else:
                mark, rule = "x", "AMP: median between the background and 1"
            rows.append({"protein": p, "cell_type": ct, "mark": mark, "rule": rule,
                         "reason": f"{AMP_SOURCE[ct]}: median {med:.2f}, {share:.0%} at 1 or above", "citation": "AMP",
                         "amp_median": med, "amp_share_at_least_1": share, "amp_cells": int(m.sum())})
    return pd.DataFrame(rows)


def apply_rules(t):
    """Overrides, the literature types, copies and the excluded types, on the AMP table."""
    t = t.copy()
    for (p, ct), (mark, reason, cite) in OVERRIDES.items():
        m = (t["protein"] == p) & (t["cell_type"] == ct)
        t.loc[m, "rule"] = f"override (AMP gave {t.loc[m, 'mark'].iloc[0]})"
        t.loc[m, ["mark", "reason", "citation"]] = [mark, reason + "; " + t.loc[m, "reason"].iloc[0], cite]
    for (p, ct), (note, cite) in NOTES.items():
        m = (t["protein"] == p) & (t["cell_type"] == ct)
        t.loc[m, ["reason", "citation"]] = [t.loc[m, "reason"].iloc[0] + "; " + note, cite]
    rows = []
    for ct, ref in SAME_AS.items():
        for r in t[t["cell_type"] == ref].to_dict("records"):
            rows.append(dict(r, cell_type=ct, rule=f"as {ref}"))
    for ct, marks in LITERATURE.items():
        for p in PROTEINS:
            mark, reason, cite = marks[p]
            rows.append({"protein": p, "cell_type": ct, "mark": mark, "rule": "literature (not in AMP)",
                         "reason": reason, "citation": cite})
    for ct in ("Proliferating", "Unassigned"):
        for p in PROTEINS:
            rows.append({"protein": p, "cell_type": ct, "mark": "x", "rule": "no single identity", "reason": "", "citation": ""})
    return pd.concat([t, pd.DataFrame(rows)], ignore_index=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--amp", required=True)
    ap.add_argument("--out", required=True, help="the marks table (csv)")
    ap.add_argument("--wide", default=None, help="cell types by protein (csv)")
    args = ap.parse_args()
    import anndata as ad
    a = ad.read_h5ad(os.path.expanduser(args.amp), backed="r")
    obs = a.obs[["cell_type", "cluster_name"]].astype(str)
    X = a.obsm["protein_clr"][[v[0] for v in PROTEINS.values()]].copy()
    X.columns = list(PROTEINS)
    t = apply_rules(amp_table(obs, X))
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    t.to_csv(args.out, index=False)
    wide = t.pivot(index="cell_type", columns="protein", values="mark")[list(PROTEINS)]
    if args.wide:
        os.makedirs(os.path.dirname(os.path.abspath(args.wide)), exist_ok=True)
        wide.to_csv(args.wide)
    print(wide.to_string())
    print(t[t["rule"].str.startswith(("override", "AMP share"))][["protein", "cell_type", "mark", "rule"]].to_string(index=False))


if __name__ == "__main__":
    main()
