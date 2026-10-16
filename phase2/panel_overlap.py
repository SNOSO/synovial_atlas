"""COMET's 31 antibodies against the AMP CITE-seq panel (58 antibodies, 46 kept for Phase 1), matched
by the gene each one's target is encoded by, with each reference protein's Phase 1 within type
Spearman and its rank among the 46.

    python phase2/panel_overlap.py --phase1 results/phase1/spearman_by_type.csv --out results/panel_overlap/panel_overlap

Within type Spearman is totalVI's against measured CLR protein in held out donors, in each cell type
that expresses the protein (Phase 1's rule), summarized by the median over those types. Writes
<out>_comet.csv (one row per COMET antibody: target gene(s), the reference antibodies on the same
gene) and <out>_phase1_rank.csv (the 46 proteins ranked, with the COMET overlap marked).
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from synatlas.proteins import ENCODING_GENE, short_name  # noqa: E402

# COMET channel name -> genes encoding the target (complement fragments map to their parent gene)
COMET_GENES = {
    "HuHLADR": ["HLA-DRA"], "HuCD8_400": ["CD8A"], "HuCD68(Johnson)": ["CD68"], "HuCD56 Carrier Free_1000": ["NCAM1"],
    "HuCD45_400 _CST": ["PTPRC"], "CD4_50": ["CD4"], "HuCD31_500": ["PECAM1"], "huCD3-conc": ["CD3E"],
    "HuCD20_1000": ["MS4A1"], "HuCD14": ["CD14"], "HuC1q (JL-1)": ["C1QA", "C1QB", "C1QC"], "HuC3a": ["C3"],
    "HuC3d29_20000": ["C3"], "HuC3d_panC3": ["C3"], "HuC4d": ["C4A", "C4B"], "HuC5": ["C5"], "HuC5AR1": ["C5AR1"],
    "HuC5a": ["C5"], "HuCD138_2000": ["SDC1"], "HuClic5": ["CLIC5"], "HuFABP4_800": ["FABP4"], "HuFactorH": ["CFH"],
    "HuGranzymeB_with carrier_500": ["GZMB"], "HuGranzymeK_250": ["GZMK"], "HuIFNG": ["IFNG"], "HuIL1b": ["IL1B"],
    "HuIRF7": ["IRF7"], "HuLYVE1_200": ["LYVE1"], "HuMERTK": ["MERTK"], "HuTGFB": ["TGFB1"],
    "huSPP1 (Osteopontin)": ["SPP1"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase1", required=True, help="Phase 1 spearman_by_type.csv")
    ap.add_argument("--antibodies", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "comet_antibodies.csv"))
    ap.add_argument("--method", default="totalvi")
    ap.add_argument("--out", required=True, help="output path prefix")
    args = ap.parse_args()
    t = pd.read_csv(args.phase1)
    t = t[(t["method"] == args.method) & t["expressed_in_type"]]
    rank = (t.groupby("protein").agg(median_within_type=("spearman", "median"), types=("cell_type", lambda s: ", ".join(sorted(s))))
            .sort_values("median_within_type", ascending=False))
    rank["rank_of_46"] = np.arange(1, len(rank) + 1)
    by_gene = {}
    for ab, gene in ENCODING_GENE.items():
        by_gene.setdefault(gene, []).append(ab)
    ab = pd.read_csv(args.antibodies)
    rows = []
    for r in ab.itertuples(index=False):
        genes = COMET_GENES[r[1]]
        ref = [a for g in genes for a in by_gene.get(g, [])]
        in46 = [short_name(a) for a in ref if short_name(a) in rank.index]
        rows.append({"comet_channel": r[1], "clone": r[5], "target_genes": ", ".join(genes),
                     "reference_antibodies_same_gene": ", ".join(ref), "in_phase1_46": ", ".join(in46),
                     "phase1_median_within_type": "; ".join(f"{a} {rank.loc[a, 'median_within_type']:.3f}" for a in in46),
                     "phase1_rank_of_46": "; ".join(f"{a} {rank.loc[a, 'rank_of_46']}" for a in in46)})
    comet = pd.DataFrame(rows)
    on_comet = {a for v in comet["in_phase1_46"] for a in v.split(", ") if a}
    rank["on_comet"] = rank.index.isin(on_comet)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    comet.to_csv(f"{args.out}_comet.csv", index=False)
    rank.to_csv(f"{args.out}_phase1_rank.csv")
    pd.set_option("display.width", 250)
    pd.set_option("display.max_colwidth", 60)
    print(comet[["comet_channel", "target_genes", "reference_antibodies_same_gene", "phase1_rank_of_46"]].to_string(index=False))
    print(rank.round(3).to_string())


if __name__ == "__main__":
    main()
