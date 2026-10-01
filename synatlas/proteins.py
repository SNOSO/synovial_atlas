"""Antibody metadata for the AMP phase 2 synovial CITE-seq panel (58 antibodies).

Names match the columns of obsm["protein_counts"] / obsm["protein_clr"] in the
reference h5ad. Each entry maps the antibody to the gene that encodes its target,
used for the "RNA of the encoding gene" baseline.
"""

# antibody -> encoding gene (None when the target has no single encoding gene)
ENCODING_GENE = {
    "CD107a/LAMP1": "LAMP1",
    "CD112/Nectin-2": "NECTIN2",
    "CD119/IFN-gamma-R-alpha-chain": "IFNGR1",
    "CD11b": "ITGAM",
    "CD11c": "ITGAX",
    "CD127/IL-7R-alpha": "IL7R",
    "CD140a/PDGFR-alpha": "PDGFRA",
    "CD141/Thrombomodulin": "THBD",
    "CD144/VE-Cadherin": "CDH5",
    "CD146": "MCAM",
    "CD14": "CD14",
    "CD155/PVR": "PVR",
    "CD161": "KLRB1",
    "CD163": "CD163",
    "CD16": "FCGR3A",
    "CD192/CCR2": "CCR2",
    "CD195/CCR5": "CCR5",
    "CD196/CCR6": "CCR6",
    "CD19": "CD19",
    "CD1c": "CD1C",
    "CD206/MMR": "MRC1",
    "CD209/DC-SIGN": "CD209",
    "CD20": "MS4A1",
    "CD21": "CR2",
    "CD226/DNAM-1(11A8)": "CD226",
    "CD24": "CD24",
    "CD273/B7-DC/PD-L2": "PDCD1LG2",
    "CD274/B7-H1/PD-L1": "CD274",
    "CD278/ICOS": "ICOS",
    "CD279/PD-1": "PDCD1",
    "CD27(LG.3A10)": "CD27",
    "CD304/Neuropilin-1": "NRP1",
    "CD309/VEGFR2": "KDR",
    "CD314/NKG2D": "KLRK1",
    "CD31": "PECAM1",
    "CD34": "CD34",
    "CD38(HIT2)": "CD38",
    "CD3": "CD3E",
    "CD44": "CD44",
    "CD45(2D1)": "PTPRC",
    "CD45RA": "PTPRC",  # isoform; RNA cannot separate RA from RO
    "CD45RO": "PTPRC",
    "CD4": "CD4",
    "CD55": "CD55",
    "CD56/NCAM": "NCAM1",
    "CD64": "FCGR1A",
    "CD68": "CD68",
    "CD69": "CD69",
    "CD86": "CD86",
    "CD8a": "CD8A",
    "CD90/THY1": "THY1",
    "CX3CR1": "CX3CR1",
    "EGFR": "EGFR",
    "FR-beta": "FOLR2",
    "HLA-DR": "HLA-DRA",
    "IgG-Fc": None,
    "IgM": "IGHM",
    "Podoplanin": "PDPN",
}

# Targets that are mostly intracellular, where surface CITE-seq and total protein
# imaging are expected to disagree. Interpret these separately on ST.
MOSTLY_INTRACELLULAR = {"CD68", "CD107a/LAMP1"}

# Reference antibodies whose targets are also on the COMET SeqIF panel measured on the
# PsA Xenium slides: the proteins phase 2 can validate. CD56 is in the weak eta^2 tier
# (NK cells are 3% of cells) but still separates NK cells, so it is trained on anyway.
COMET_OVERLAP = ["CD3", "CD4", "CD8a", "CD14", "CD20", "CD45(2D1)", "CD56/NCAM", "CD68",
                 "HLA-DR", "CD31"]

# Signal tiers from the protein QC (eta^2 of the 77 states, see protein_qc_by_lineage.csv).
STRONG_ETA2 = 0.5
USABLE_ETA2 = 0.2


def short_name(protein):
    """Name without the '/alias' part (CD90/THY1 -> CD90). h5ad keys cannot hold '/'."""
    return protein.split("/")[0]


def usable_proteins(protein_qc, min_eta2=USABLE_ETA2, extra=()):
    """Antibodies with eta^2 >= min_eta2 (45 at the default), plus any named in extra."""
    keep = protein_qc.loc[protein_qc["eta2_77clusters"] >= min_eta2, "protein"].tolist()
    keep += [p for p in extra if p not in keep]
    return keep
