"""Cluster first labels for one lineage of a slide, beside its current labels. The current labels
score every cell for about 20 marker gene sets (sc.tl.score_genes) and take the highest score above
0, cell by cell (the PsA clustering step, 04_clustering_annotation_synovium.py). Here each lineage
is labeled by clustering first, one round per lineage, and the rounds chain: a round reads the label
table the previous one wrote.

    python phase2/reannotate.py --slide 100153F1S --lineage tnk --rules v2 --out work/labels/tnk_v2 \
        --amp ~/AMP_RA/amp_ra_synovium_citeseq_2023-03-12.h5ad
    python phase2/reannotate.py --slide 100153F1S --lineage bplasma --rules v1 \
        --labels work/labels/tnk_v2/100153F1S/imputed_totalvi.parquet --out work/labels/tnk_v2_bplasma_v1 --amp ...
    python phase2/reannotate.py --slide 100153F1S --lineage myeloid --rules v1 \
        --labels work/labels/tnk_v2_bplasma_v1/100153F1S/imputed_totalvi.parquet --out work/labels/tnk_v2_bplasma_v1_myeloid_v1 --amp ...
    then --lineage stromal, vascular and remaining the same way, each reading the previous round's table

A round takes the slide's Leiden clusters where most cells carry the lineage's labels (xenium_leiden in
<slide>/imputed.h5ad, from the PsA clustering step; --cluster names them instead) and subclusters
them on their own: counts from <slide>/xenium/cell_feature_matrix.h5, normalized per cell and log
transformed, 2,000 highly variable genes scaled, 30 principal components, 15 neighbors and Leiden
(--resolution); where cells with identical profiles leave the neighbor graph with undefined weights, a jitter
of 1e-6 SD on the principal components breaks the ties (on PSRGEN's stromal and remaining clusters; never on
100153F1S). The T / NK round subclusters again the subclusters with an NK signal (KLRF1, NCR1,
SH2D1B at least 0.1), since NK cells and the T cells that share their genes fall together at the
first pass. Each subcluster is then named from the share of its cells detecting marker genes
(MARKERS; a set's value is the mean over its genes of the share with at least one count), by the
round's rules below. Names come from RNA alone: the AMP transfer's calls are reported beside each
subcluster as a check and never used, and COMET is never used.

T / NK rules, in order ("low" = under half the first pass subclusters' median of the set named):
    few transcripts   median under --min-transcripts                            -> Unassigned
    proliferating     MKI67, TOP2A at least 0.25                                 -> Proliferating
    T cell genes low  NK (KLRF1, NCR1, SH2D1B) at least 0.2                       -> NK_cell
                      else another lineage's set at least 0.4                     -> that type
                      else                                                        -> Unassigned
    T cells           FOXP3 at least 0.25 -> Treg; CD8A, CD8B at least 0.2 and twice CD4, CD40LG ->
                      CD8_T_cell; the reverse -> CD4_T_cell; TRDC at least 0.3 -> gamma_delta_T_cell;
                      else T_cell (subset unresolved)
  v1 (set on 100153F1S, frozen at commit d2f417e): the other lineages are plasma, B, myeloid,
     stromal, endothelial and mast cells.
  v2 adds dendritic cells to the other lineages: cDC1 (CLEC9A, XCR1), cDC2 (CD1C, FCER1A, CLEC10A)
     and pDC (LILRA4, CLEC4C, IL3RA), each named Dendritic_cell. PSRGEN prompted it (three of its
     T / NK subclusters were unnamed dendritic cells under v1), so v2 has no held out replication;
     PSRGEN under v1 remains the held out result.

Myeloid rules (v1, set on 100153F1S from RNA and frozen before PSRGEN; "low" as above for the broad
myeloid set CD68, CSF1R, CD14, SPI1, CYBB, ITGAM):
    few transcripts, proliferating                                                as above
    mast              the PsA clustering step's mast set (KIT, HPGDS, HDC, CTSG, MS4A2, GATA2) at least 0.4
                                                                                  -> Mast_cell
    dendritic cells   cDC1, cDC2 or pDC (as in T / NK v2) or mature DC (LAMP3, CCL19, FSCN1) at
                      least 0.4                                                   -> Dendritic_cell
    myeloid genes low T cell genes at least 0.2 -> T_cell; else plasma, B, stromal or endothelial
                      genes at least 0.4 -> that type; else -> Unassigned
    osteoclast        ACP5, CTSK, MMP9, NFATC1, TNFRSF11A, ITGB3, CALCR at least 0.4 -> Osteoclast
    neutrophil        CSF3R, FCGR3B, CXCR2, CXCR1 at least 0.4                     -> Neutrophil
    monocyte          FCN1, CCR2, LILRB2, CD300E at least 0.25                     -> Monocyte
    else                                                                          -> Macrophage

B / plasma rules (v1, set on 100153F1S; PSRGEN has no B / plasma cluster, so there they act only
through the T / NK round and the discordant step):
    few transcripts, proliferating                                                as above
    B lineage genes low (CD79A, CD79B under half the median): T cell genes (the T / NK set) at
                      least 0.2 -> T_cell; else another lineage's set at least 0.4 -> that type
                      (dendritic cells included); else -> Unassigned
    B or plasma       plasma genes (MZB1, PRDM1, TNFRSF17, DERL3, FKBP11) against B genes (MS4A1,
                      CD19, PAX5, BANK1, CD22): Plasma_cell when the plasma set is at least 0.3 and
                      the B set under half of it, B_cell when the B set is at least 0.2 and the
                      plasma set under twice it, else Unassigned (neither set clear)

Stromal rules (v1, set on 100153F1S and frozen before PSRGEN; "low" for the broad stromal set PDGFRA,
PDGFRB, THY1, CDH11, CD248, CCDC80; the panel has no collagens, ACTA2 or MYH11):
    few transcripts, proliferating                                                as above
    fat, nerve, cartilage  adipocyte (ADIPOQ, PLIN1, PLIN4, LEP, CIDEC, LIPE), Schwann cell (SOX10, MPZ,
                      SCN7A, L1CAM, NGFR) or cartilage (COL2A1, COMP, CHAD, COL10A1) genes at least 0.3
                                                                -> Adipocyte, Schwann_cell, Chondrocyte
    stromal genes low T cell genes at least 0.2 -> T_cell; else plasma, B, myeloid, mast, endothelial,
                      lymphatic or dendritic genes at least 0.4 -> that type; else -> Unassigned
    vessels           endothelial (PECAM1, CDH5, PLVAP, CLDN5, KDR, TIE1, ERG, CD93, EGFL7) or lymphatic
                      (PROX1, FLT4, RELN) genes at least 0.4 and above the mural and fibroblast sets
                      -> Endothelial, or Lymphatic_endothelial with the lymphatic set at least 0.3
    mural             RGS5, NOTCH3, MCAM, CSPG4, KCNJ8 at least 0.3 and above the fibroblast set (PDGFRA,
                      DPT, MFAP5, CCDC80, PI16, CD34, CXCL12, SFRP1, FAP, PRG4, CD55, POSTN, DKK3, HTRA1)
                                                                                  -> Pericyte_SMC
    else                                                                          -> Stromal
  v2 adds mural genes at least 0.3 -> Pericyte_SMC to the stromal genes low branch, first: on PSRGEN a
     mural subcluster (14,905 cells, AMP mural 73%) whose broad stromal set is low went Unassigned
     under v1. Prompted by PSRGEN, so v2 has no held out replication; PSRGEN under v1 remains the held
     out result, and v2 names 100153F1S's subclusters as v1 does.
Vascular rules (v1, likewise; "low" for the endothelial set):
    few transcripts, proliferating                                                as above
    endothelial genes low  mural genes at least 0.3 -> Pericyte_SMC; T cell genes at least 0.2 -> T_cell;
                      else fibroblast, plasma, B, myeloid, mast, dendritic, fat, nerve or cartilage genes
                      at least 0.4 -> that type; else -> Unassigned
    lymphatic         PROX1, FLT4, RELN at least 0.3                              -> Lymphatic_endothelial
    else                                                                          -> Endothelial
Remaining rules (v1, likewise), for the clusters no round subclustered (no lineage holds most of their
cells; mostly low quality):
    few transcripts, proliferating                                                as above
    mast genes at least 0.4 -> Mast_cell; fat, nerve or cartilage genes at least 0.3 -> that type;
    dendritic genes at least 0.4 -> Dendritic_cell; T cell genes at least 0.2 -> T_cell; B genes at
    least 0.2 and above the plasma set -> B_cell; plasma, myeloid, fibroblast, mural, endothelial or
    lymphatic genes at least 0.4 -> that type; else -> Unassigned
New types: Adipocyte (lineage Stromal), Schwann_cell and Chondrocyte (lineage Other, as the clustering
step files keratinocytes; Other is not scored). They were prompted partly by PSRGEN (its CD56 positive
NK calls turned out to be Schwann cells, and an adipocyte cluster carries pericyte labels), so on
PSRGEN they have no held out replication.

Labels of cells outside the round's clusters: cells whose label is one of the lineage's types and
that no earlier round relabeled take their cluster's main cell type (the most common label among the
cluster's cells of other types) and are flagged discordant. Writes <out>/<slide>/, leaving the
slide's own files untouched:
    imputed_totalvi.parquet  the input label table with xenium_cell_type and xenium_lineage replaced
                             as above; xenium_label_source (<lineage> subcluster, <lineage> cluster
                             main type, or the earlier round's, or unchanged) and xenium_discordant
                             (set by this or an earlier round)
    comet, xenium, comet_level1  links to the slide's folders, so every script runs on --slide <out>/<slide>
    <lineage>_subclusters.parquet / .csv  each subclustered cell's subcluster and label; per subcluster:
                             cells, median transcripts, label and the rule, each marker set's detection,
                             the AMP transfer's cell types and top states, the input labels
    label_change.csv         cells by input label and new label
    label_cluster_concordance.csv  every input cell type's cells inside the clusters where most cells
                             share its lineage and elsewhere
    fig_<lineage>_dotplot.png  marker genes by subcluster, labeled with each subcluster's name; each gene is
                             scaled 0 to 1 across the plot's rows (standard_scale="var", as the color bar
                             says), so a color stands for different absolute levels in different plots
--dotplot-only redraws fig_<lineage>_dotplot.png from the round's saved subclusters (<out>/<slide>/
<lineage>_subclusters.parquet and .csv) without relabeling.
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

MARKERS = {"T": ["CD3E", "CD3G", "CD5", "CD6", "CD28", "BCL11B"], "CD4": ["CD4", "CD40LG"],
           "CD8": ["CD8A", "CD8B"], "Treg": ["FOXP3"], "gd": ["TRDC"], "NK": ["KLRF1", "NCR1", "SH2D1B"],
           "prolif": ["MKI67", "TOP2A"], "Plasma_cell": ["MZB1", "XBP1", "PRDM1", "TNFRSF17"],
           "B_cell": ["MS4A1", "CD79A", "CD19", "PAX5"], "Macrophage": ["CD68", "CD14", "CD163", "CSF1R"],
           "Stromal": ["PDGFRA"], "Endothelial": ["PECAM1", "CDH5", "PLVAP"], "Mast_cell": ["KIT", "MS4A2"],
           # T / NK v2: dendritic cells
           "cDC1": ["CLEC9A", "XCR1"], "cDC2": ["CD1C", "FCER1A", "CLEC10A"], "pDC": ["LILRA4", "CLEC4C", "IL3RA"],
           # B / plasma v1
           "B_lineage": ["CD79A", "CD79B"], "plasma_genes": ["MZB1", "PRDM1", "TNFRSF17", "DERL3", "FKBP11"],
           "B_genes": ["MS4A1", "CD19", "PAX5", "BANK1", "CD22"],
           # myeloid v1 (mast_genes: the PsA clustering step's mast set)
           "myeloid_lineage": ["CD68", "CSF1R", "CD14", "SPI1", "CYBB", "ITGAM"],
           "mac_genes": ["CD163", "MRC1", "MERTK", "MSR1", "MARCO", "SIGLEC1", "TREM2", "FOLR2", "LYVE1", "STAB1", "F13A1"],
           "mono_genes": ["FCN1", "CCR2", "LILRB2", "CD300E"], "neut_genes": ["CSF3R", "FCGR3B", "CXCR2", "CXCR1"],
           "osteo_genes": ["ACP5", "CTSK", "MMP9", "NFATC1", "TNFRSF11A", "ITGB3", "CALCR"],
           "mast_genes": ["KIT", "HPGDS", "HDC", "CTSG", "MS4A2", "GATA2"], "mregDC": ["LAMP3", "CCL19", "FSCN1"],
           # stromal v1, vascular v1, remaining v1 (no collagens, ACTA2, MYH11, VWF, S100B or PLP1 on the panel)
           "stromal_lineage": ["PDGFRA", "PDGFRB", "THY1", "CDH11", "CD248", "CCDC80"],
           "fibro_genes": ["PDGFRA", "DPT", "MFAP5", "CCDC80", "PI16", "CD34", "CXCL12", "SFRP1", "FAP", "PRG4", "CD55",
                           "POSTN", "DKK3", "HTRA1"],
           "mural_genes": ["RGS5", "NOTCH3", "MCAM", "CSPG4", "KCNJ8"],
           "vascular_lineage": ["PECAM1", "CDH5", "PLVAP", "CLDN5", "KDR", "TIE1", "ERG", "CD93", "EGFL7"],
           "lymph_genes": ["PROX1", "FLT4", "RELN"],
           "schwann_genes": ["SOX10", "MPZ", "SCN7A", "L1CAM", "NGFR"],
           "adipo_genes": ["ADIPOQ", "PLIN1", "PLIN4", "LEP", "CIDEC", "LIPE"],
           "chondro_genes": ["COL2A1", "COMP", "CHAD", "COL10A1"]}
OTHER_V1 = ["Plasma_cell", "B_cell", "Macrophage", "Stromal", "Endothelial", "Mast_cell"]
DC = ["cDC1", "cDC2", "pDC"]
NAME = {"cDC1": "Dendritic_cell", "cDC2": "Dendritic_cell", "pDC": "Dendritic_cell", "plasma_genes": "Plasma_cell",
        "B_genes": "B_cell", "myeloid_lineage": "Macrophage", "mast_genes": "Mast_cell", "fibro_genes": "Stromal",
        "mural_genes": "Pericyte_SMC", "vascular_lineage": "Endothelial", "lymph_genes": "Lymphatic_endothelial",
        "schwann_genes": "Schwann_cell", "adipo_genes": "Adipocyte", "chondro_genes": "Chondrocyte"}
LINEAGE = {"tnk": "T / NK lymphoid", "bplasma": "B / plasma", "myeloid": "Myeloid", "stromal": "Stromal",
           "vascular": "Vascular", "remaining": None}
# lineages of the types the rounds add (Schwann cells and chondrocytes are not synovial stroma: Other, as the
# clustering step files keratinocytes; Other is not scored)
NEW_TYPE_LINEAGE = {"Adipocyte": "Stromal", "Schwann_cell": "Other", "Chondrocyte": "Other"}
TYPES = {"tnk": ["T_cell", "CD4_T_cell", "CD8_T_cell", "Treg", "Th1", "Th17", "TRM", "gamma_delta_T_cell", "NK_cell"],
         "bplasma": ["B_cell", "Plasma_cell"],
         "myeloid": ["Macrophage", "Monocyte", "Dendritic_cell", "Neutrophil", "Mast_cell", "Osteoclast"],
         "stromal": ["Stromal", "Fibroblast", "Synoviocyte_FLS", "Pericyte_SMC"],
         "vascular": ["Endothelial", "Lymphatic_endothelial"], "remaining": []}
REFERENCE = {"tnk": "T", "bplasma": "B_lineage", "myeloid": "myeloid_lineage",     # the set whose first pass median sets "low"
             "stromal": "stromal_lineage", "vascular": "vascular_lineage", "remaining": None}
DOTPLOT = {
    "tnk": {"T": ["CD3E", "CD3G", "CD5", "CD6", "CD28", "BCL11B", "CD2", "LCK"],
            "CD4": ["CD4", "CD40LG", "TCF7", "CCR7"], "CD8": ["CD8A", "CD8B", "GZMK", "GZMB", "PRF1"],
            "Treg": ["FOXP3", "IL2RA", "CTLA4"], "Tfh/Tph": ["CXCL13", "PDCD1", "TOX"], "gd": ["TRDC"],
            "NK": ["KLRF1", "NCR1", "SH2D1B", "NCAM1", "FCGR3A", "KLRD1", "KLRB1", "XCL2"],
            "cycling": ["MKI67", "TOP2A"], "plasma, B": ["MZB1", "XBP1", "MS4A1", "CD79A"],
            "myeloid": ["CD68", "CD14", "CD163"], "DC": ["CLEC9A", "CD1C", "FCER1A", "LILRA4", "CLEC4C", "LAMP3"],
            "other": ["PDGFRA", "PECAM1", "KIT"]},
    "bplasma": {"B lineage": ["CD79A", "CD79B"], "B": ["MS4A1", "CD19", "PAX5", "BANK1", "CD22", "CR2", "TNFRSF13C"],
                "plasma": ["MZB1", "XBP1", "PRDM1", "TNFRSF17", "DERL3", "FKBP11", "CD38"],
                "cycling": ["MKI67", "TOP2A"], "T": ["CD3E", "CD3G", "CD2"], "myeloid": ["CD68", "CD14", "CD163"],
                "DC": ["CLEC9A", "CD1C", "LILRA4"], "stromal, vessels": ["PDGFRA", "PECAM1", "CDH5"], "mast": ["KIT"]},
    "myeloid": {"myeloid": ["CD68", "CSF1R", "CD14", "SPI1", "CYBB"],
                "macrophage": ["CD163", "MRC1", "MERTK", "MARCO", "FOLR2", "LYVE1", "TREM2"],
                "monocyte": ["FCN1", "CCR2", "LILRB2", "CD300E"], "neutrophil": ["CSF3R", "FCGR3B", "CXCR2"],
                "osteoclast": ["ACP5", "CTSK", "MMP9", "NFATC1", "CALCR"],
                "mast": ["KIT", "HPGDS", "HDC", "CTSG", "MS4A2", "GATA2"],
                "DC": ["CLEC9A", "CD1C", "FCER1A", "LILRA4", "CLEC4C", "LAMP3"], "cycling": ["MKI67", "TOP2A"],
                "other": ["CD3E", "MZB1", "MS4A1", "PDGFRA", "PECAM1"]},
    "stromal": {"stromal": ["PDGFRA", "PDGFRB", "THY1", "CDH11", "CD248"], "lining": ["PRG4", "CD55", "HTRA1"],
                "sublining": ["CXCL12", "CD34", "PI16", "DPT", "MFAP5", "POSTN", "FAP"],
                "mural": ["RGS5", "NOTCH3", "MCAM", "CSPG4", "KCNJ8"], "vessels": ["PECAM1", "CDH5", "PLVAP", "PROX1", "FLT4"],
                "fat": ["ADIPOQ", "PLIN1", "PLIN4", "LEP"], "nerve": ["SOX10", "MPZ", "SCN7A", "NGFR", "L1CAM"],
                "cartilage": ["COL2A1", "COMP", "CHAD"], "cycling": ["MKI67", "TOP2A"],
                "immune": ["CD3E", "MZB1", "MS4A1", "CD68", "CD14", "KIT"]},
    "vascular": {"endothelial": ["PECAM1", "CDH5", "PLVAP", "CLDN5", "KDR", "TIE1", "ERG", "CD93", "EGFL7"],
                 "venular": ["SELE", "SELP"], "lymphatic": ["PROX1", "FLT4", "RELN", "LYVE1", "PDPN"],
                 "mural": ["RGS5", "NOTCH3", "MCAM", "CSPG4", "KCNJ8"], "fibroblast": ["PDGFRA", "DPT", "CXCL12", "PRG4"],
                 "cycling": ["MKI67", "TOP2A"], "immune": ["CD3E", "MZB1", "CD68", "CD14", "KIT"]},
    "remaining": {"T": ["CD3E", "CD3G", "CD2"], "B, plasma": ["MS4A1", "CD79A", "MZB1"], "myeloid": ["CD68", "CD14", "CSF1R"],
                  "mast": ["KIT", "HPGDS", "MS4A2"], "DC": ["CLEC9A", "CD1C", "LILRA4"], "stromal": ["PDGFRA", "THY1", "PRG4"],
                  "mural": ["RGS5", "NOTCH3"], "vessels": ["PECAM1", "CDH5", "PROX1"], "fat": ["ADIPOQ", "PLIN1"],
                  "nerve": ["SOX10", "MPZ", "SCN7A"], "cycling": ["MKI67", "TOP2A"]}}


DOTPLOT_SCALE = "Mean expression in group,\nscaled 0 to 1 per gene\nacross this plot's rows"


def draw_dotplot(a, sub, table, lineage, name, clusters, n_cells, rules, out):
    """The round's dot plot: marker genes (DOTPLOT) by subcluster, rows ordered by label then size. a: the
    round's cells, log normalized; sub: each cell's subcluster; table: the subcluster table (n_cells, label).
    Each gene is scaled 0 to 1 across the rows (standard_scale="var")."""
    import scanpy as sc
    order = table.sort_values(["label", "n_cells"], ascending=[True, False]).index
    a.obs["group"] = pd.Categorical([f"{s}: {table.loc[s, 'label']}" for s in sub],
                                    categories=[f"{s}: {table.loc[s, 'label']}" for s in order])
    var = {k: [g for g in v if g in a.var_names] for k, v in DOTPLOT[lineage].items()}
    dp = sc.pl.dotplot(a, var, groupby="group", standard_scale="var", return_fig=True, show=False,
                       colorbar_title=DOTPLOT_SCALE,
                       title=f"{name}: Leiden cluster {', '.join(clusters)} subclustered ({n_cells:,} cells), "
                             f"{lineage} rules {rules}")
    dp.savefig(os.path.join(out, f"fig_{lineage}_dotplot.png"), dpi=200, bbox_inches="tight")


def read_round_cells(slide, cell_ids):
    """The round's cells from <slide>/xenium/cell_feature_matrix.h5, genes in fewer than 10 of them dropped,
    with raw counts in layers["counts"] and X normalized per cell and log transformed."""
    import scanpy as sc
    a = sc.read_10x_h5(os.path.join(slide, "xenium", "cell_feature_matrix.h5"))
    a.var_names_make_unique()
    a = a[a.obs_names.isin(cell_ids)].copy()
    sc.pp.filter_genes(a, min_cells=10)
    a.layers["counts"] = a.X.copy()
    sc.pp.normalize_total(a)
    sc.pp.log1p(a)
    return a


def leiden_clusters(a, resolution, seed):
    """2,000 highly variable genes scaled, 30 principal components, 15 neighbors and Leiden on a
    (log normalized X); the cluster of each cell."""
    import scanpy as sc
    sc.pp.highly_variable_genes(a, n_top_genes=2000)
    h = a[:, a.var["highly_variable"]].copy()
    sc.pp.scale(h, max_value=10)
    sc.pp.pca(h, n_comps=30, random_state=seed)
    a.obsm["X_pca"] = h.obsm["X_pca"]
    sc.pp.neighbors(a, n_neighbors=15, use_rep="X_pca", method="gauss", transformer="sklearn", random_state=seed)
    w = a.obsp["connectivities"]
    if not np.isfinite(w.data).all():
        # cells with identical profiles (very few counts) give the Gaussian kernel a zero width and the graph
        # undefined weights; a jitter of 1e-6 SD on the principal components breaks the ties (only then)
        print(f"{int((~np.isfinite(w.data)).sum()):,} undefined graph weights from identical cells; jittering the PCs")
        rng = np.random.default_rng(seed)
        a.obsm["X_pca"] = a.obsm["X_pca"] + rng.normal(0, 1e-6, a.obsm["X_pca"].shape).astype(a.obsm["X_pca"].dtype)
        sc.pp.neighbors(a, n_neighbors=15, use_rep="X_pca", method="gauss", transformer="sklearn", random_state=seed)
    sc.tl.leiden(a, resolution=resolution, flavor="igraph", n_iterations=2, random_state=seed, key_added="leiden_sub")
    return a.obs["leiden_sub"].astype(str).to_numpy()


def label_tnk(det, tx, min_transcripts, ref, rules="v2"):
    """T / NK names and rules per subcluster from det (subclusters x marker sets, mean detection), tx
    (median transcripts per subcluster) and ref (the T cell set's median over the first pass)."""
    other_sets = OTHER_V1 + (DC if rules == "v2" else [])
    rows = []
    for sc_id, r in det.iterrows():
        low_t = r["T"] < 0.5 * ref
        other = r[other_sets].astype(float)
        if tx[sc_id] < min_transcripts:
            lab, why = "Unassigned", f"median {tx[sc_id]:.0f} transcripts"
        elif r["prolif"] >= 0.25:
            lab, why = "Proliferating", "MKI67, TOP2A"
        elif low_t and r["NK"] >= 0.2:
            lab, why = "NK_cell", "NK genes, few T cell genes"
        elif low_t and other.max() >= 0.4:
            lab, why = NAME.get(other.idxmax(), other.idxmax()), f"{other.idxmax()} genes, few T cell genes"
        elif low_t:
            lab, why = "Unassigned", "few T cell genes, no other identity"
        elif r["Treg"] >= 0.25:
            lab, why = "Treg", "FOXP3"
        elif r["CD8"] >= 0.2 and r["CD8"] >= 2 * r["CD4"]:
            lab, why = "CD8_T_cell", "CD8A, CD8B"
        elif r["CD4"] >= 0.2 and r["CD4"] >= 2 * r["CD8"]:
            lab, why = "CD4_T_cell", "CD4, CD40LG"
        elif r["gd"] >= 0.3:
            lab, why = "gamma_delta_T_cell", "TRDC"
        else:
            lab, why = "T_cell", "T cell genes, subset unresolved"
        rows.append({"subcluster": sc_id, "label": lab, "rule": why})
    return pd.DataFrame(rows).set_index("subcluster")


def label_bplasma(det, tx, min_transcripts, ref, rules="v1"):
    """B / plasma names and rules per subcluster; ref is the B lineage set's (CD79A, CD79B) first
    pass median."""
    other_sets = ["Macrophage", "Stromal", "Endothelial", "Mast_cell"] + DC
    rows = []
    for sc_id, r in det.iterrows():
        low_b = r["B_lineage"] < 0.5 * ref
        other = r[other_sets].astype(float)
        pl, b = r["plasma_genes"], r["B_genes"]
        if tx[sc_id] < min_transcripts:
            lab, why = "Unassigned", f"median {tx[sc_id]:.0f} transcripts"
        elif r["prolif"] >= 0.25:
            lab, why = "Proliferating", "MKI67, TOP2A"
        elif low_b and r["T"] >= 0.2:
            lab, why = "T_cell", "T cell genes, few B lineage genes"
        elif low_b and other.max() >= 0.4:
            lab, why = NAME.get(other.idxmax(), other.idxmax()), f"{other.idxmax()} genes, few B lineage genes"
        elif low_b:
            lab, why = "Unassigned", "few B lineage genes, no other identity"
        elif pl >= 0.3 and b < 0.5 * pl:
            lab, why = "Plasma_cell", "plasma genes, few B genes"
        elif b >= 0.2 and pl < 2 * b:
            lab, why = "B_cell", "B genes"
        else:
            lab, why = "Unassigned", "neither B nor plasma genes clear"
        rows.append({"subcluster": sc_id, "label": lab, "rule": why})
    return pd.DataFrame(rows).set_index("subcluster")


def label_myeloid(det, tx, min_transcripts, ref, rules="v1"):
    """Myeloid names and rules per subcluster; ref is the broad myeloid set's (CD68, CSF1R, CD14, SPI1,
    CYBB, ITGAM) first pass median."""
    other_sets = ["plasma_genes", "B_genes", "Stromal", "Endothelial"]
    rows = []
    for sc_id, r in det.iterrows():
        low_m = r["myeloid_lineage"] < 0.5 * ref
        other = r[other_sets].astype(float)
        dc = r[DC + ["mregDC"]].astype(float)
        if tx[sc_id] < min_transcripts:
            lab, why = "Unassigned", f"median {tx[sc_id]:.0f} transcripts"
        elif r["prolif"] >= 0.25:
            lab, why = "Proliferating", "MKI67, TOP2A"
        elif r["mast_genes"] >= 0.4:
            lab, why = "Mast_cell", "mast genes"
        elif dc.max() >= 0.4:
            lab, why = "Dendritic_cell", f"{dc.idxmax()} genes"
        elif low_m and r["T"] >= 0.2:
            lab, why = "T_cell", "T cell genes, few myeloid genes"
        elif low_m and other.max() >= 0.4:
            lab, why = NAME.get(other.idxmax(), other.idxmax()), f"{other.idxmax()} genes, few myeloid genes"
        elif low_m:
            lab, why = "Unassigned", "few myeloid genes, no other identity"
        elif r["osteo_genes"] >= 0.4:
            lab, why = "Osteoclast", "osteoclast genes"
        elif r["neut_genes"] >= 0.4:
            lab, why = "Neutrophil", "neutrophil genes"
        elif r["mono_genes"] >= 0.25:
            lab, why = "Monocyte", "monocyte genes"
        else:
            lab, why = "Macrophage", "myeloid genes"
        rows.append({"subcluster": sc_id, "label": lab, "rule": why})
    return pd.DataFrame(rows).set_index("subcluster")


SPECIFIC = ["adipo_genes", "schwann_genes", "chondro_genes"]      # tissue types without a lineage of their own here


def label_stromal(det, tx, min_transcripts, ref, rules="v1"):
    """Stromal names and rules per subcluster; ref is the broad stromal set's (PDGFRA, PDGFRB, THY1, CDH11,
    CD248, CCDC80) first pass median."""
    other_sets = ["plasma_genes", "B_genes", "myeloid_lineage", "mast_genes", "vascular_lineage", "lymph_genes"] + DC
    rows = []
    for sc_id, r in det.iterrows():
        low_s = r["stromal_lineage"] < 0.5 * ref
        other = r[other_sets].astype(float)
        specific = r[SPECIFIC].astype(float)
        vessel = max(r["vascular_lineage"], r["lymph_genes"])
        if tx[sc_id] < min_transcripts:
            lab, why = "Unassigned", f"median {tx[sc_id]:.0f} transcripts"
        elif r["prolif"] >= 0.25:
            lab, why = "Proliferating", "MKI67, TOP2A"
        elif specific.max() >= 0.3:
            lab, why = NAME[specific.idxmax()], f"{specific.idxmax()}"
        elif low_s and rules == "v2" and r["mural_genes"] >= 0.3:
            lab, why = "Pericyte_SMC", "mural genes, few broad stromal genes"
        elif low_s and r["T"] >= 0.2:
            lab, why = "T_cell", "T cell genes, few stromal genes"
        elif low_s and other.max() >= 0.4:
            lab, why = NAME.get(other.idxmax(), other.idxmax()), f"{other.idxmax()}, few stromal genes"
        elif low_s:
            lab, why = "Unassigned", "few stromal genes, no other identity"
        elif vessel >= 0.4 and vessel > max(r["mural_genes"], r["fibro_genes"]):
            lab = "Lymphatic_endothelial" if r["lymph_genes"] >= 0.3 else "Endothelial"
            why = "vessel genes above mural and fibroblast genes"
        elif r["mural_genes"] >= 0.3 and r["mural_genes"] > r["fibro_genes"]:
            lab, why = "Pericyte_SMC", "mural genes above fibroblast genes"
        else:
            lab, why = "Stromal", "stromal genes"
        rows.append({"subcluster": sc_id, "label": lab, "rule": why})
    return pd.DataFrame(rows).set_index("subcluster")


def label_vascular(det, tx, min_transcripts, ref, rules="v1"):
    """Vascular names and rules per subcluster; ref is the endothelial set's (PECAM1, CDH5, PLVAP, CLDN5,
    KDR, TIE1, ERG, CD93, EGFL7) first pass median."""
    other_sets = ["fibro_genes", "plasma_genes", "B_genes", "myeloid_lineage", "mast_genes"] + DC + SPECIFIC
    rows = []
    for sc_id, r in det.iterrows():
        low_v = r["vascular_lineage"] < 0.5 * ref
        other = r[other_sets].astype(float)
        if tx[sc_id] < min_transcripts:
            lab, why = "Unassigned", f"median {tx[sc_id]:.0f} transcripts"
        elif r["prolif"] >= 0.25:
            lab, why = "Proliferating", "MKI67, TOP2A"
        elif low_v and r["mural_genes"] >= 0.3:
            lab, why = "Pericyte_SMC", "mural genes, few endothelial genes"
        elif low_v and r["T"] >= 0.2:
            lab, why = "T_cell", "T cell genes, few endothelial genes"
        elif low_v and other.max() >= 0.4:
            lab, why = NAME.get(other.idxmax(), other.idxmax()), f"{other.idxmax()}, few endothelial genes"
        elif low_v:
            lab, why = "Unassigned", "few endothelial genes, no other identity"
        elif r["lymph_genes"] >= 0.3:
            lab, why = "Lymphatic_endothelial", "PROX1, FLT4, RELN"
        else:
            lab, why = "Endothelial", "endothelial genes"
        rows.append({"subcluster": sc_id, "label": lab, "rule": why})
    return pd.DataFrame(rows).set_index("subcluster")


def label_remaining(det, tx, min_transcripts, ref=None, rules="v1"):
    """Names for the clusters no lineage round took (no majority lineage, mostly low quality): the
    clearest identity of any set, else Unassigned."""
    broad = ["plasma_genes", "B_genes", "myeloid_lineage", "fibro_genes", "mural_genes", "vascular_lineage", "lymph_genes"]
    rows = []
    for sc_id, r in det.iterrows():
        spec, dc, b = r[SPECIFIC].astype(float), r[DC + ["mregDC"]].astype(float), r[broad].astype(float)
        if tx[sc_id] < min_transcripts:
            lab, why = "Unassigned", f"median {tx[sc_id]:.0f} transcripts"
        elif r["prolif"] >= 0.25:
            lab, why = "Proliferating", "MKI67, TOP2A"
        elif r["mast_genes"] >= 0.4:
            lab, why = "Mast_cell", "mast_genes"
        elif spec.max() >= 0.3:
            lab, why = NAME[spec.idxmax()], f"{spec.idxmax()}"
        elif dc.max() >= 0.4:
            lab, why = "Dendritic_cell", f"{dc.idxmax()} genes"
        elif r["T"] >= 0.2:
            lab, why = "T_cell", "T cell genes"
        elif r["B_genes"] >= 0.2 and r["B_genes"] > r["plasma_genes"]:      # the B / plasma round's B cell level
            lab, why = "B_cell", "B genes"
        elif b.max() >= 0.4:
            lab, why = NAME[b.idxmax()], f"{b.idxmax()}"
        else:
            lab, why = "Unassigned", "no clear identity"
        rows.append({"subcluster": sc_id, "label": lab, "rule": why})
    return pd.DataFrame(rows).set_index("subcluster")


RULES = {"tnk": {"v1": lambda *x: label_tnk(*x, rules="v1"), "v2": lambda *x: label_tnk(*x, rules="v2")},
         "bplasma": {"v1": lambda *x: label_bplasma(*x, rules="v1")},
         "myeloid": {"v1": lambda *x: label_myeloid(*x, rules="v1")},
         "stromal": {"v1": lambda *x: label_stromal(*x, rules="v1"), "v2": lambda *x: label_stromal(*x, rules="v2")},
         "vascular": {"v1": lambda *x: label_vascular(*x, rules="v1")},
         "remaining": {"v1": lambda *x: label_remaining(*x, rules="v1")}}
REFINE = {"tnk": lambda det: det.index[det["NK"] >= 0.1], "bplasma": lambda det: det.index[:0],
          "myeloid": lambda det: det.index[:0], "stromal": lambda det: det.index[:0],
          "vascular": lambda det: det.index[:0], "remaining": lambda det: det.index[:0]}


def amp_state_names(path):
    """AMP state code (e.g. T-22) -> cluster name (T-22: Vdelta1)."""
    import anndata as ad
    a = ad.read_h5ad(path, backed="r")
    names = a.obs["cluster_name"].astype(str).unique()
    a.file.close()
    return {n.split(":")[0]: n for n in names}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--slide", required=True, help="slide folder (imputed.h5ad, imputed_totalvi.parquet, xenium/)")
    ap.add_argument("--lineage", choices=list(LINEAGE), required=True)
    ap.add_argument("--rules", default=None, help="rule version (default: the lineage's latest)")
    ap.add_argument("--labels", default=None, help="input label table (default <slide>/imputed_totalvi.parquet; "
                                                     "an earlier round's output to chain rounds)")
    ap.add_argument("--cluster", default="auto",
                    help="comma separated xenium_leiden clusters to subcluster (auto: every cluster where most "
                         "cells carry the lineage's labels)")
    ap.add_argument("--out", required=True, help="parent folder; writes <out>/<slide>/")
    ap.add_argument("--resolution", type=float, default=1.0)
    ap.add_argument("--refine-resolution", type=float, default=1.0)
    ap.add_argument("--min-transcripts", type=float, default=50)
    ap.add_argument("--amp", default=None, help="AMP h5ad, to name the AMP transfer's states")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dotplot-only", action="store_true",
                    help="redraw fig_<lineage>_dotplot.png from the round's saved subclusters in <out>/<slide>/")
    args = ap.parse_args(argv)
    import anndata as ad
    import matplotlib
    matplotlib.use("Agg")
    import scanpy as sc

    lineage, lin_name = args.lineage, LINEAGE[args.lineage]
    rules = args.rules or sorted(RULES[lineage])[-1]
    slide = os.path.normpath(args.slide)
    name = os.path.basename(slide)
    out = os.path.join(args.out, name)
    os.makedirs(out, exist_ok=True)

    meta = ad.read_h5ad(os.path.join(slide, "imputed.h5ad"), backed="r")
    ids = meta.obs["cell_id"].astype(str).to_numpy() if "cell_id" in meta.obs else meta.obs.index.astype(str).to_numpy()
    leiden = pd.Series(meta.obs["xenium_leiden"].astype(str).to_numpy(), index=ids)
    meta.file.close()
    if args.dotplot_only:
        cells = pd.read_parquet(os.path.join(out, f"{lineage}_subclusters.parquet"))
        cells["cell_id"] = cells["cell_id"].astype(str)
        table = pd.read_csv(os.path.join(out, f"{lineage}_subclusters.csv"), dtype={"subcluster": str}).set_index("subcluster")
        clusters = sorted(leiden.reindex(cells["cell_id"]).dropna().unique(), key=int)
        a = read_round_cells(slide, cells["cell_id"])
        sub = cells.set_index("cell_id")["subcluster"].astype(str).reindex(a.obs_names).to_numpy()
        draw_dotplot(a, sub, table, lineage, name, clusters, int(leiden.isin(clusters).sum()), rules, out)
        print(f"redrew {os.path.join(out, f'fig_{lineage}_dotplot.png')}")
        return
    lab = pd.read_parquet(args.labels or os.path.join(slide, "imputed_totalvi.parquet"))
    lab["cell_id"] = lab["cell_id"].astype(str)
    for col in ("xenium_cell_type", "xenium_lineage"):
        lab[col] = lab[col].astype(str)
    cur = lab.set_index("cell_id")
    by_cluster = pd.crosstab(leiden, cur["xenium_lineage"].reindex(leiden.index), normalize="index")
    majority = by_cluster.idxmax(axis=1).where(by_cluster.max(axis=1) > 0.5, "no majority")
    if args.cluster != "auto":
        clusters = [c.strip() for c in args.cluster.split(",")]
    elif lin_name is None:                     # remaining: the clusters no round subclustered
        src = cur["xenium_label_source"] if "xenium_label_source" in cur else pd.Series("unchanged", index=cur.index)
        done = src.reindex(leiden.index).astype(str).str.endswith("subcluster").groupby(leiden).any()
        clusters = sorted(done.index[~done], key=int)
    else:
        clusters = sorted(majority.index[majority == lin_name], key=int)
    if lin_name is not None:
        print(f"{name}, {lineage} rules {rules}: share of each cluster's cells with {lin_name} labels: " + ", ".join(
            f"{c} {v:.0%}" for c, v in by_cluster.get(lin_name, pd.Series(dtype=float)).sort_values(ascending=False).head(4).items()))
    keep = leiden.index[leiden.isin(clusters)]
    print(f"{len(keep):,} cells in Leiden cluster(s) {', '.join(clusters) or 'none'}")

    new = lab.copy()
    if "xenium_label_source" not in new:
        new["xenium_label_source"] = "unchanged"
    if "xenium_discordant" not in new:
        new["xenium_discordant"] = False
    in_sub = np.zeros(len(new), bool)
    if len(keep):
        a = read_round_cells(slide, keep)
        sub = pd.Series(leiden_clusters(a, args.resolution, args.seed), index=a.obs_names)
        print(f"{sub.nunique()} subclusters at resolution {args.resolution}")
        genes = sorted({g for v in MARKERS.values() for g in v} & set(a.var_names))
        det_cells = pd.DataFrame((a[:, genes].layers["counts"] > 0).toarray(), index=a.obs_names, columns=genes)

        def detection(groups):
            share = det_cells.groupby(groups).mean()
            return pd.DataFrame({k: share[[g for g in v if g in share]].mean(axis=1) for k, v in MARKERS.items()})

        first = detection(sub.to_numpy())
        ref = float(first[REFERENCE[lineage]].median()) if REFERENCE[lineage] else None
        for s in REFINE[lineage](first):
            m = (sub == s).to_numpy()
            inner = leiden_clusters(a[m].copy(), args.refine_resolution, args.seed)
            sub.loc[m] = [f"{s}.{x}" for x in inner]
            print(f"subcluster {s} ({int(m.sum()):,} cells) split into {len(set(inner))}")
        det = detection(sub.to_numpy())
        tx = cur.reindex(a.obs_names)["xenium_transcript_counts"].groupby(sub.to_numpy()).median()
        calls = RULES[lineage][rules](det, tx, args.min_transcripts, ref)

        names = amp_state_names(args.amp) if args.amp else {}
        amp_type = cur.reindex(a.obs_names)["pred_cell_type"].astype(str)
        amp_state = cur.reindex(a.obs_names)["pred_state"].astype(str).map(lambda s: names.get(s, s))
        table = calls.join(det.round(3))
        table.insert(0, "n_cells", sub.value_counts())
        table.insert(1, "median_transcripts", tx)
        table = table.join(pd.crosstab(sub.to_numpy(), amp_type.to_numpy(), normalize="index").round(3).add_prefix("amp_"))
        table["amp_top_states"] = [
            "; ".join(f"{k} {v:.0%}" for k, v in amp_state[sub.to_numpy() == s].value_counts(normalize=True).head(3).items())
            for s in table.index]
        table["input_labels"] = [
            "; ".join(f"{k} {v:.0%}" for k, v in cur.reindex(a.obs_names[sub.to_numpy() == s])["xenium_cell_type"]
                      .value_counts(normalize=True).head(3).items()) for s in table.index]
        table = table.sort_values("n_cells", ascending=False)
        table.index.name = "subcluster"
        table.to_csv(os.path.join(out, f"{lineage}_subclusters.csv"))
        new_sub = pd.DataFrame({"cell_id": a.obs_names, "subcluster": sub.to_numpy(),
                                "label": calls.loc[sub.to_numpy(), "label"].to_numpy()})
        new_sub.to_parquet(os.path.join(out, f"{lineage}_subclusters.parquet"), index=False)
        pd.set_option("display.width", 250)
        sets = {"tnk": ["T", "NK", "CD4", "CD8", "Treg", "gd", "prolif"] + DC,
                "bplasma": ["B_lineage", "plasma_genes", "B_genes", "T", "prolif", "Macrophage"],
                "myeloid": ["myeloid_lineage", "mac_genes", "mono_genes", "neut_genes", "osteo_genes", "mast_genes",
                            "cDC2", "pDC", "T", "plasma_genes", "prolif"],
                "stromal": ["stromal_lineage", "fibro_genes", "mural_genes", "vascular_lineage", "lymph_genes"] + SPECIFIC
                           + ["T", "plasma_genes", "myeloid_lineage", "prolif"],
                "vascular": ["vascular_lineage", "lymph_genes", "mural_genes", "fibro_genes", "T", "plasma_genes",
                             "myeloid_lineage", "prolif"],
                "remaining": ["T", "plasma_genes", "B_genes", "myeloid_lineage", "mast_genes", "fibro_genes", "mural_genes",
                              "vascular_lineage"] + SPECIFIC + ["prolif"]}[lineage]
        show = ["n_cells", "median_transcripts", "label", "rule"] + sets + ["amp_top_states", "input_labels"]
        print(table[show].to_string())
        in_sub = new["cell_id"].isin(new_sub["cell_id"]).to_numpy()
        new.loc[in_sub, "xenium_cell_type"] = new["cell_id"].map(new_sub.set_index("cell_id")["label"])[in_sub]
        new.loc[in_sub, "xenium_label_source"] = f"{lineage} subcluster"

        draw_dotplot(a, sub.to_numpy(), table, lineage, name, clusters, len(keep), rules, out)

    # the lineage's labels outside its clusters, not relabeled by an earlier round: their cluster's
    # main cell type, flagged discordant (the method labels by cluster)
    elsewhere = (~in_sub & lab["xenium_cell_type"].isin(TYPES[lineage]).to_numpy()
                 & new["xenium_label_source"].eq("unchanged").to_numpy())
    others = lab[~lab["xenium_cell_type"].isin(TYPES[lineage])]
    main_type = others.groupby(others["cell_id"].map(leiden))["xenium_cell_type"].agg(lambda s: s.mode()[0])
    new.loc[elsewhere, "xenium_cell_type"] = new.loc[elsewhere, "cell_id"].map(leiden).map(main_type).fillna(
        "Unassigned").to_numpy()
    new.loc[elsewhere, "xenium_label_source"] = f"{lineage} cluster main type"
    new["xenium_discordant"] = new["xenium_discordant"].astype(bool) | elsewhere
    print(f"{int(elsewhere.sum()):,} {lineage} labeled cells outside the cluster(s) take their cluster's main type "
          f"(discordant): " + "; ".join(f"{k} {v:,}" for k, v in new.loc[elsewhere, "xenium_cell_type"].value_counts().head(5).items()))

    lineage_of = lab.groupby("xenium_cell_type")["xenium_lineage"].agg(lambda s: s.mode()[0]).to_dict()
    lineage_of.update({"Unassigned": "Unassigned", "Proliferating": "Proliferating", "NK_cell": "T / NK lymphoid",
                       "gamma_delta_T_cell": "T / NK lymphoid", "Dendritic_cell": "Myeloid", "T_cell": "T / NK lymphoid",
                       "B_cell": "B / plasma", "Plasma_cell": "B / plasma", "Macrophage": "Myeloid",
                       "Monocyte": "Myeloid", "Neutrophil": "Myeloid", "Mast_cell": "Myeloid", "Osteoclast": "Myeloid",
                       "Stromal": "Stromal", "Pericyte_SMC": "Stromal", "Endothelial": "Vascular",
                       "Lymphatic_endothelial": "Vascular", **NEW_TYPE_LINEAGE})
    changed = in_sub | elsewhere
    new.loc[changed, "xenium_lineage"] = new.loc[changed, "xenium_cell_type"].map(lineage_of).fillna("Unassigned")
    new.to_parquet(os.path.join(out, "imputed_totalvi.parquet"), index=False)
    change = pd.crosstab(lab["xenium_cell_type"], new["xenium_cell_type"])
    change.index.name, change.columns.name = "input", "new"
    long = change.stack().rename("n_cells").reset_index()
    long[long["n_cells"] > 0].sort_values("n_cells", ascending=False).to_csv(os.path.join(out, "label_change.csv"), index=False)

    rows = []                                  # how far each input type's labels stray from its clusters
    cell_major = lab["cell_id"].map(leiden).map(majority).fillna("no cluster")
    for ct, g in lab.groupby("xenium_cell_type"):
        lin = str(g["xenium_lineage"].mode()[0])
        maj = cell_major.loc[g.index]
        away = maj[maj != lin].value_counts()
        rows.append({"cell_type": ct, "lineage": lin, "n_cells": len(g), "in_own_lineage_clusters": int((maj == lin).sum()),
                     "elsewhere": int((maj != lin).sum()), "share_elsewhere": round(float((maj != lin).mean()), 3),
                     "elsewhere_by_cluster_majority": "; ".join(f"{k} {v:,}" for k, v in away.items())})
    pd.DataFrame(rows).sort_values("n_cells", ascending=False).to_csv(
        os.path.join(out, "label_cluster_concordance.csv"), index=False)
    for d in ("comet", "xenium", "comet_level1"):
        link = os.path.join(out, d)
        if not os.path.lexists(link) and os.path.exists(os.path.join(slide, d)):
            os.symlink(os.path.relpath(os.path.join(slide, d), out), link)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
