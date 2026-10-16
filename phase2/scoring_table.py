"""Scoring rules v2: every slide cell type marked expected positive (+), expected negative (-) or
excluded (x) for each of the ten shared proteins. The two versions answer different questions: v1
(synatlas.scoring's lineage and cell type rules) tests the labels and stays the reported version; v2
tests whether COMET agrees with the reference's pattern of which cell types carry each protein. COMET
is not used to set either.

    python phase2/scoring_table.py --amp ~/AMP_RA/amp_ra_synovium_citeseq_2023-03-12.h5ad \
        --out phase2/scoring_rules_v2.csv --wide results/scoring_rules_v2/scoring_rules_v2_wide.csv

Marks come from AMP's CITE-seq protein where the reference has the type (QC'd CLR, background 0;
AMP cells take the slide type their cluster stands for, synatlas.scoring.amp_slide_type; T_cell,
the slide's T cells with the subset unresolved, is read on all AMP T cells):
    +   the median is at least 1
    -   the median is at the background (0) and under 20% of the type's cells reach 1
    x   otherwise: the median between 0 and 1, or 20% or more of the type's cells at 1 or above
        when the reference RNA backs it (the share rule)
A cell counts as positive at a CLR of 1, the level the median rule asks of a + type. The share rule
needs RNA support: it flips a type only if the protein's gene is detected in that type, in AMP's full
RNA, at a quarter or more of its rate in the protein's main positive type (the type with the highest
median). --cutoffs reports every entry it could flip at 15%, 20% and 25%, with and without that
condition.

CITE-seq stains live cells and sees only surface protein; COMET stains fixed, permeabilized
sections and reaches protein inside the cell as well. Six of the COMET clones bind cytoplasmic
epitopes (TAL 1B5, C8/144B, E7X9M, D9M8I, LN10, L26) and KP1 binds lysosomal CD68 (EPITOPES, also in
comet_antibodies.csv). So where the literature puts a protein mostly inside a cell type, the mark
comes from the literature, as CD68's did in the draft. Every manual override (OVERRIDES) records its
kind, reason and citation: inside the cell (COMET reaches protein CITE-seq cannot see), literature (a
manual call where AMP's reading falls short: CD4 on monocytes, HLA-DR on stromal cells) or subset
unresolved. Types AMP lacks (mast cells, neutrophils, osteoclasts, Schwann cells, adipocytes) come from
the literature (LITERATURE), general statements of a marker's lineage included and named as such, and
an entry with no source found is x. Proliferating and Unassigned are excluded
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
from synatlas.proteins import ENCODING_GENE  # noqa: E402
from synatlas.scoring import PROTEINS, amp_slide_type  # noqa: E402

SHARE = 0.2                  # the share rule: 20% or more of a type at CLR 1 or above makes it x ...
RNA_FRACTION = 0.25          # ... when the protein's gene is detected in the type at a quarter of its main type's rate
CUTOFFS = (0.15, 0.2, 0.25)  # share cutoffs reported for every entry the share rule could flip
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
LYSOSOMAL_CD68 = ("lysosomal pan macrophage protein; CITE-seq reads only its surface share (about 4% on THP-1 cells)",
                  "Holness 1993, Blood, PMID 7680921; Ramprasad 1996, PNAS, PMID 8962141; Pulford 1989, J Clin Pathol, PMID 2654191")
# (protein, cell type) -> (mark, reason, citation, kind). Kinds: "inside the cell" (COMET reaches protein the
# type holds inside the cell, which CITE-seq on live cells cannot see), "literature" (a manual override from
# the literature where AMP's reading falls short), "subset unresolved"
OVERRIDES = {
    ("CD3", "NK_cell"): ("x", "NK cells hold cytoplasmic CD3 epsilon without surface CD3 (more when activated), and LN10 binds CD3's "
                              "cytoplasmic C-terminal region",
                         "Lanier 1992, J Immunol, PMID 1387664; Phillips 1992, J Exp Med, PMID 1372642; Chan 1995, Hum Pathol, PMID 7557948",
                         "inside the cell"),
    ("CD4", "Monocyte"): ("x", "most monocytes carry CD4 on their surface (65% to 91% by flow cytometry) and more inside the cell, at "
                               "lower levels than T cells; COMET's clone binds CD4's extracellular domain",
                          "Kazazi 1989, J Gen Virol, PMID 2677236; Filion 1990, J Immunol Methods, PMID 1703191", "literature"),
    ("CD4", "T_cell"): ("x", "T cells with the subset unresolved: a mix of CD4 and CD8 T cells", "", "subset unresolved"),
    ("CD8a", "T_cell"): ("x", "T cells with the subset unresolved: a mix of CD4 and CD8 T cells", "", "subset unresolved"),
    ("CD68", "Macrophage"): ("+",) + LYSOSOMAL_CD68 + ("inside the cell",),
    ("CD68", "Monocyte"): ("+",) + LYSOSOMAL_CD68 + ("inside the cell",),
    ("CD68", "Stromal"): ("x", "KP1 also stains synovial fibroblasts, inside the cell", "Kunisch 2004, Ann Rheum Dis, PMID 15194571",
                          "inside the cell"),
    ("CD68", "Plasma_cell"): ("x", "reactive plasma cells are often KP1 positive in tissue", "Beschorner 1999, Histol Histopathol, PMID 10425550",
                              "inside the cell"),
    ("HLA-DR", "Stromal"): ("x", "HLA-DR high sublining fibroblasts are expanded in RA (AMP's F-5, CD74-high); AMP's share at 1 or above, "
                                 "19%, sits just under the share rule",
                            "Zhang 2019, Nat Immunol, PMID 31061532; Zhang 2023, Nature, PMID 37938773", "literature"),
}
# context for a mark that stays as it is (added to the reason): macrophage CD4 is x by the share rule
NOTES_EXTRA = {("CD4", "Macrophage"): ("macrophages carry CD4 at lower levels than T cells and lose much of it from the surface as they "
                                       "mature", "Kazazi 1989, J Gen Virol, PMID 2677236; Wood 1983, J Immunol, PMID 6408171")}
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
LN10_IFU, L26_IFU = "Leica NCL-L-CD3-565 instructions for use, rev D 2018", "Leica NCL-L-CD20-L26 instructions for use, 2018"
TROWBRIDGE, HERMISTON = "Trowbridge 1994, Annu Rev Immunol, PMID 8011300", "Hermiston 2003, Annu Rev Immunol, PMID 12414720"
WOODFIN, MIETTINEN94 = "Woodfin 2007, Arterioscler Thromb Vasc Biol, PMID 17872453", "Miettinen 1994, Mod Pathol, PMID 7512718"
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
    "Schwann_cell": {
        "CD3": ("-", "LN10 stains only T cells among normal tissues and no nerve sheath tumor", LN10_IFU),
        "CD4": ("-", "CD4 is carried by blood derived cells (general statement; no Schwann cell report)", "Biswas 2003, Blood, PMID 12531788"),
        "CD8a": ("-", "CD8 alpha is on T and NK cells (general statement); C8/144B shows no nerve staining",
                 "Moebius 1991, Eur J Immunol, PMID 1831127; Dako M7103 datasheet"),
        "CD14": ("x", "no human tissue source; cultured Schwann cells carry CD14 RNA, and many non-myeloid cells carry a little CD14",
                 "Cheng 2007, Cell Mol Neurobiol, PMID 17902045; Jersmann 2005, Immunol Cell Biol, PMID 16174094"),
        "CD20": ("-", "L26 stains only B lineage cells among normal tissues", f"{L26_IFU}; Tedder 1994, Immunol Today, PMID 7524522"),
        "CD45": ("-", "CD45 is restricted to blood forming lineage cells (general statement)", f"{TROWBRIDGE}; {HERMISTON}"),
        "CD56": ("+", "non-myelinating Schwann cells and thin nerve fibers carry NCAM (myelinating Schwann cells inside nerves do not)",
                 "Pestronk 2023, Neuropathol Appl Neurobiol, PMID 36868780; Reinisch 2012, J Dermatol Sci, PMID 22305014; "
                 "Mechtersheimer 1991, Cancer Res, PMID 1705171; Miettinen 1993, Hum Pathol, PMID 7678094"),
        "CD68": ("x", "KP1 does not stain normal nerve but stains Schwann cells in damaged nerve", "Kaiserling 1993, Mod Pathol, PMID 8415593"),
        "HLA-DR": ("x", "Schwann cells lack class II at rest; interferon gamma and inflammatory neuropathy induce it",
                   "Atkinson 1993, Neuropathol Appl Neurobiol, PMID 7682673; Samuel 1987, Clin Exp Immunol, PMID 3115648; "
                   "Meyer zu Horste 2010, Glia, PMID 19544394"),
        "CD31": ("-", "PECAM-1 is restricted to endothelium, platelets and leukocytes (general statement)", f"{WOODFIN}; {MIETTINEN94}")},
    "Adipocyte": {
        "CD3": ("-", "LN10 stains only T cells among normal tissues", LN10_IFU),
        "CD4": ("x", "human adipose cells carry CD4 at low levels", "Hazan 2002, FASEB J, PMID 12153994; Munier 2003, AIDS, PMID 14600528"),
        "CD8a": ("-", "CD8 alpha is on T and NK cells (general statement)", "Moebius 1991, Eur J Immunol, PMID 1831127"),
        "CD14": ("x", "isolated adipocytes carry CD14 RNA, more in obesity; the protein in tissue adipocytes is not shown",
                 "Fernandez-Real 2011, Diabetes, PMID 21700881"),
        "CD20": ("-", "L26 stains only B lineage cells among normal tissues", f"{L26_IFU}; Tedder 1994, Immunol Today, PMID 7524522"),
        "CD45": ("-", "adipose stromal cells are CD45 negative; CD45 is restricted to blood forming lineage cells",
                 f"Bourin 2013, Cytotherapy, PMID 23570660; {TROWBRIDGE}"),
        "CD56": ("x", "no human source (NCAM is reported on mouse adipocyte precursors)", "Yang 2011, J Cell Sci, PMID 21730021"),
        "CD68": ("x", "no adipocyte source; KP1 stains several non-myeloid cells, and macrophages ring dying adipocytes",
                 "Gottfried 2008, Scand J Immunol, PMID 18405323; Cinti 2005, J Lipid Res, PMID 16150820"),
        "HLA-DR": ("x", "adipocytes raise class II in obesity and with interferon gamma",
                   "Deng 2013, Cell Metab, PMID 23473035; Yin 2014, Mol Cell Endocrinol, PMID 25011057"),
        "CD31": ("-", "adipose stromal cells are CD31 negative; PECAM-1 is restricted to endothelium, platelets and leukocytes",
                 f"Bourin 2013, Cytotherapy, PMID 23570660; {WOODFIN}")},
}


def amp_rna_detection(path, genes, chunk=20000):
    """Cells x genes: whether each AMP cell detects each gene (at least one count), read in row chunks
    from the h5ad's CSR matrix (the full RNA, so genes off the Xenium panel such as PTPRC and HLA-DRA
    are there too)."""
    import h5py
    with h5py.File(os.path.expanduser(path), "r") as f:
        var = f["var"]
        names = var[var.attrs["_index"]][:]
        names = np.array([n.decode() if isinstance(n, bytes) else str(n) for n in names])
        lookup = np.full(len(names), -1, np.int16)
        for k, g in enumerate(genes):
            lookup[np.flatnonzero(names == g)[0]] = k
        X = f["X"]
        indptr = X["indptr"][:]
        n = len(indptr) - 1
        out = np.zeros((n, len(genes)), bool)
        for s in range(0, n, chunk):
            e = min(n, s + chunk)
            k = lookup[X["indices"][indptr[s]:indptr[e]]]
            rows = np.repeat(np.arange(s, e), np.diff(indptr[s:e + 1]))
            hit = k >= 0
            out[rows[hit], k[hit]] = True
    return pd.DataFrame(out, columns=genes)


def gene_of(p):
    return ENCODING_GENE[PROTEINS[p][0]]


def amp_table(obs, X, rna):
    """AMP median and share at CLR 1 or above per slide cell type and protein, the RNA detection of the
    protein's gene in the type and in the protein's main positive type (the type with the highest
    median), and the AMP mark: the share rule flips a type only with RNA support."""
    types = amp_slide_type(obs)
    t_all = obs["cell_type"].to_numpy() == "T cell"
    masks = {ct: (t_all if ct == "T_cell" else types == ct) for ct in AMP_SOURCE}
    rows = []
    for p in PROTEINS:
        g = gene_of(p)
        stats = {ct: (float(np.median(X.loc[m, p])), float((X.loc[m, p] >= 1).mean()), float(rna.loc[m, g].mean()), int(m.sum()))
                 for ct, m in masks.items()}
        main = max(stats, key=lambda ct: stats[ct][0])          # the highest median (for CD68 no type reaches 1)
        r_main = stats[main][2]
        for ct, (med, share, r, n) in stats.items():
            supported = r >= RNA_FRACTION * r_main
            if med >= 1:
                mark, rule = "+", "AMP: median at least 1"
            elif med == 0 and share < SHARE:
                mark, rule = "-", "AMP: median at the background, under 20% at 1 or above"
            elif med == 0 and supported:
                mark, rule = "x", "AMP share rule: median at the background, 20% or more at 1 or above, RNA supports it"
            elif med == 0:
                mark, rule = "-", "AMP share rule not applied: 20% or more at 1 or above, but no RNA support"
            else:
                mark, rule = "x", "AMP: median between the background and 1"
            rows.append({"protein": p, "cell_type": ct, "mark": mark, "rule": rule,
                         "reason": f"{AMP_SOURCE[ct]}: median {med:.2f}, {share:.0%} at 1 or above; {g} RNA in {r:.0%} "
                                   f"(main type {main}: {r_main:.0%})", "citation": "AMP",
                         "amp_median": med, "amp_share_at_least_1": share, "amp_rna_detection": r, "amp_main_type": main,
                         "amp_main_rna_detection": r_main, "rna_supported": supported, "amp_cells": n})
    return pd.DataFrame(rows)


def cutoff_table(t):
    """Every entry with its AMP median at the background and at least the lowest cutoff's share at 1 or
    above: whether it flips at each share cutoff, with and without the RNA condition."""
    c = t[(t["amp_median"] == 0) & (t["amp_share_at_least_1"] >= min(CUTOFFS))].copy()
    for k in CUTOFFS:
        c[f"flips_at_{k:.0%}"] = c["amp_share_at_least_1"] >= k
        c[f"flips_at_{k:.0%}_with_rna"] = c[f"flips_at_{k:.0%}"] & c["rna_supported"]
    keep = ["protein", "cell_type", "amp_share_at_least_1", "amp_rna_detection", "amp_main_type", "amp_main_rna_detection",
            "rna_supported"] + [x for k in CUTOFFS for x in (f"flips_at_{k:.0%}", f"flips_at_{k:.0%}_with_rna")]
    return c[keep].sort_values(["protein", "cell_type"])


def apply_rules(t):
    """Overrides, notes, the literature types, copies and the excluded types, on the AMP table."""
    t = t.copy()
    for (p, ct), (mark, reason, cite, kind) in OVERRIDES.items():
        m = (t["protein"] == p) & (t["cell_type"] == ct)
        t.loc[m, "rule"] = f"manual override, {kind} (AMP gave {t.loc[m, 'mark'].iloc[0]})"
        t.loc[m, ["mark", "reason", "citation"]] = [mark, reason + "; " + t.loc[m, "reason"].iloc[0], cite]
    for (p, ct), (note, cite) in {**NOTES, **NOTES_EXTRA}.items():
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
    ap.add_argument("--cutoffs", default=None, help="the share rule's entries at 15%, 20% and 25% (csv)")
    args = ap.parse_args()
    import anndata as ad
    a = ad.read_h5ad(os.path.expanduser(args.amp), backed="r")
    obs = a.obs[["cell_type", "cluster_name"]].astype(str)
    X = a.obsm["protein_clr"][[v[0] for v in PROTEINS.values()]].copy()
    X.columns = list(PROTEINS)
    a.file.close()
    rna = amp_rna_detection(args.amp, sorted({gene_of(p) for p in PROTEINS}))
    rna.index = X.index
    amp = amp_table(obs, X, rna)
    t = apply_rules(amp)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    t.to_csv(args.out, index=False)
    wide = t.pivot(index="cell_type", columns="protein", values="mark")[list(PROTEINS)]
    if args.wide:
        os.makedirs(os.path.dirname(os.path.abspath(args.wide)), exist_ok=True)
        wide.to_csv(args.wide)
    pd.set_option("display.width", 250)
    if args.cutoffs:
        cut = cutoff_table(amp)
        cut.to_csv(args.cutoffs, index=False)
        print(cut.round(3).to_string(index=False))
    print(wide.to_string())
    print(t[t["rule"].str.contains("override|share rule")][["protein", "cell_type", "mark", "rule"]].to_string(index=False))


if __name__ == "__main__":
    main()
