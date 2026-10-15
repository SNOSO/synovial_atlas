"""Draft, not applied: scoring rules v2, one table marking every slide cell type expected positive,
expected negative or excluded for each of the ten proteins, from the AMP CITE-seq protein where the
reference has the cell type and from the literature otherwise. COMET is not used.

    python phase2/scoring_table_draft.py --amp ~/AMP_RA/amp_ra_synovium_citeseq_2023-03-12.h5ad \
        --out results/scoring_rules_v2_draft

Each slide type is matched to AMP clusters (AMP_GROUPS) and read on AMP's QC'd CLR (obsm protein_clr,
background set to 0): positive when the median is at least 1, negative when the median sits at the
background (0), excluded in between, where part of the type expresses it. Overrides, each with its
reason: T cells with the subset unresolved are excluded for CD4 and CD8a (a mix of both); CD68 is a
lysosomal protein that CITE-seq reads only at the surface, so macrophages and monocytes (AMP's highest
CD68, median 0.67) are positive from the literature. Types AMP lacks (mast cells, neutrophils,
osteoclasts) come from the literature, flagged for a citation check; Proliferating and Unassigned are
excluded throughout. Writes <out>.csv (protein, cell type, mark, source, AMP median, share above 1,
AMP cells) and <out>_wide.csv (cell types by protein).
"""
import argparse
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from synatlas.scoring import PROTEINS  # noqa: E402

AMP_GROUPS = {"T_cell": "all T clusters", "CD4_T_cell": "T clusters named CD4+, Tregs (T-8, T-9) aside",
              "Treg": "T-8, T-9", "CD8_T_cell": "T clusters named CD8+", "gamma_delta_T_cell": "T-22, T-23",
              "NK_cell": "NK clusters, ILCs (NK-12, NK-13) aside", "B_cell": "B-0 to B-5", "Plasma_cell": "B-6, B-7, B-8",
              "Macrophage": "M-0 to M-6, M-8", "Monocyte": "M-7, M-11", "Dendritic_cell": "M-9, M-10, M-12, M-13, M-14",
              "Stromal": "F-0 to F-8", "Pericyte_SMC": "Mu-0", "Endothelial": "E-0 to E-3", "Lymphatic_endothelial": "E-4"}
SAME_AS = {"Th1": "CD4_T_cell", "Th17": "CD4_T_cell", "TRM": "T_cell"}     # current label types without an AMP match
LITERATURE = {   # cell types AMP lacks: (mark per protein, reason); citations still to check
    "Mast_cell": ({"CD3": "-", "CD4": "-", "CD8a": "-", "CD14": "-", "CD20": "-", "CD45": "+", "CD56": "-",
                   "CD68": "x", "HLA-DR": "-", "CD31": "x"},
                  "human mast cells are CD45+ and lack CD14 and, at rest, HLA-DR; KP1 (CD68) stains their granules; CD31 unclear"),
    "Neutrophil": ({"CD3": "-", "CD4": "x", "CD8a": "-", "CD14": "x", "CD20": "-", "CD45": "+", "CD56": "-",
                    "CD68": "x", "HLA-DR": "-", "CD31": "+"},
                   "neutrophils are CD45+, CD31+ and HLA-DR-; CD14 dim; CD4 and CD68 unclear"),
    "Osteoclast": ({"CD3": "-", "CD4": "-", "CD8a": "-", "CD14": "-", "CD20": "-", "CD45": "x", "CD56": "-",
                    "CD68": "+", "HLA-DR": "x", "CD31": "x"},
                   "osteoclasts stain for CD68 (KP1) and lose CD14; CD45, HLA-DR and CD31 unclear")}


def amp_masks(obs):
    cl = obs["cluster_name"].str.split(":").str[0]
    t = obs["cell_type"] == "T cell"
    return {"T_cell": t, "CD4_T_cell": t & obs["cluster_name"].str.contains("CD4+", regex=False) & ~cl.isin(["T-8", "T-9"]),
            "Treg": cl.isin(["T-8", "T-9"]), "CD8_T_cell": t & obs["cluster_name"].str.contains("CD8+", regex=False),
            "gamma_delta_T_cell": cl.isin(["T-22", "T-23"]), "NK_cell": (obs["cell_type"] == "NK") & ~cl.isin(["NK-12", "NK-13"]),
            "B_cell": cl.isin([f"B-{i}" for i in range(6)]), "Plasma_cell": cl.isin(["B-6", "B-7", "B-8"]),
            "Macrophage": cl.isin(["M-0", "M-1", "M-2", "M-3", "M-4", "M-5", "M-6", "M-8"]), "Monocyte": cl.isin(["M-7", "M-11"]),
            "Dendritic_cell": cl.isin(["M-9", "M-10", "M-12", "M-13", "M-14"]), "Stromal": cl.isin([f"F-{i}" for i in range(9)]),
            "Pericyte_SMC": cl.isin(["Mu-0"]), "Endothelial": cl.isin(["E-0", "E-1", "E-2", "E-3"]),
            "Lymphatic_endothelial": cl.isin(["E-4"])}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--amp", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    import anndata as ad
    a = ad.read_h5ad(args.amp, backed="r")
    obs = a.obs[["cell_type", "cluster_name"]].astype(str)
    X = a.obsm["protein_clr"][[v[0] for v in PROTEINS.values()]].copy()
    X.columns = list(PROTEINS)
    rows = []
    for ct, m in amp_masks(obs).items():
        m = m.to_numpy()
        for p in PROTEINS:
            v = X.loc[m, p].to_numpy()
            med, share = float(pd.Series(v).median()), float((v > 1).mean())
            mark = "+" if med >= 1 else "-" if med == 0 else "x"
            source = f"AMP CITE-seq ({AMP_GROUPS[ct]}): median {med:.2f}, {share:.0%} above 1"
            if ct == "T_cell" and p in ("CD4", "CD8a"):
                mark, source = "x", source + "; subset unresolved, a mix of CD4 and CD8 T cells"
            if p == "CD68" and ct in ("Macrophage", "Monocyte"):
                mark, source = "+", source + "; literature: lysosomal pan macrophage protein, CITE-seq reads only its surface share"
            rows.append({"protein": p, "cell_type": ct, "mark": mark, "source": source, "amp_median": med,
                         "amp_share_above_1": share, "amp_cells": int(m.sum())})
    for ct, ref in SAME_AS.items():
        for r in [r for r in rows if r["cell_type"] == ref]:
            rows.append(dict(r, cell_type=ct, source=f"as {ref}: " + r["source"]))
    for ct, (marks, why) in LITERATURE.items():
        for p in PROTEINS:
            rows.append({"protein": p, "cell_type": ct, "mark": marks[p], "source": f"literature, not in AMP (citation to check): {why}"})
    for ct in ("Proliferating", "Unassigned"):
        for p in PROTEINS:
            rows.append({"protein": p, "cell_type": ct, "mark": "x", "source": "no single identity"})
    t = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    t.to_csv(f"{args.out}.csv", index=False)
    wide = t.pivot(index="cell_type", columns="protein", values="mark")[list(PROTEINS)]
    wide.to_csv(f"{args.out}_wide.csv")
    print(wide.to_string())


if __name__ == "__main__":
    main()
