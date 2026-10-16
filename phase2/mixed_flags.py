"""Mixed subclusters v1: a flag beside the cluster first labels for stromal subclusters that also carry
macrophage RNA, as the synovial lining does, where fibroblasts and lining macrophages sit side by side
and one Xenium outline can hold both. It never changes a label; the AUCs it reports leave the flagged
cells out, as a sensitivity check.

    python phase2/mixed_flags.py --slide PSRGEN_051_023PA4 \
        --labels labels_cluster_first/PSRGEN_051_023PA4/imputed_totalvi.parquet \
        --subclusters labels_tnk_v2_bplasma_v1_myeloid_v1_stromal_v2/PSRGEN_051_023PA4/stromal_subclusters \
        --out labels_cluster_first/PSRGEN_051_023PA4/mixed_v1.parquet \
        --summary results/labels_tnk_v2_bplasma_v1_myeloid_v1_stromal_v2_vascular_v1_remaining_v1/mixed_v1/PSRGEN_051_023PA4

Rule v1: a stromal round subcluster named Stromal whose cells detect the broad myeloid set (CD68, CSF1R,
CD14, SPI1, CYBB, ITGAM) at 0.4 or more, the level at which the rounds name another lineage
(--subclusters: the round's <prefix>.csv and <prefix>.parquet). Writes <out> (cell_id, subcluster,
mixed_v1, reason) and <summary>_auc.csv (COMET AUC per protein with all cells and with the flagged
cells left out of both groups).
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from synatlas.scoring import PROTEINS, SLIDE_LINEAGE, mask_auc, slide_groups  # noqa: E402

VERSION = "v1"
MIN_MYELOID = 0.4


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--slide", required=True, help="slide folder (comet/)")
    ap.add_argument("--labels", required=True, help="the final label table")
    ap.add_argument("--subclusters", required=True, help="the stromal round's subcluster table prefix (.csv, .parquet)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--summary", required=True)
    args = ap.parse_args()
    slide = os.path.basename(os.path.normpath(args.slide))
    table = pd.read_csv(f"{args.subclusters}.csv", dtype={"subcluster": str}).set_index("subcluster")
    flagged = table.index[(table["label"] == "Stromal") & (table["myeloid_lineage"] >= MIN_MYELOID)]
    cells = pd.read_parquet(f"{args.subclusters}.parquet")
    cells["subcluster"] = cells["subcluster"].astype(str)
    cells["mixed_v1"] = cells["subcluster"].isin(flagged)
    cells["reason"] = np.where(cells["mixed_v1"], "stromal subcluster with myeloid genes at 0.4 or more (lining mix)", "")
    cells["rule_version"] = VERSION
    lab = pd.read_parquet(args.labels, columns=["cell_id", "xenium_cell_type", "xenium_lineage"])
    comet = pd.read_parquet(os.path.join(args.slide, "comet", f"{slide}_comet_registered.parquet"),
                            columns=["cell_id"] + [c for _, c, _ in PROTEINS.values()])
    d = comet.merge(lab, on="cell_id")
    out = d["cell_id"].isin(cells.loc[cells["mixed_v1"], "cell_id"]).to_numpy()
    lin = d["xenium_lineage"].astype(str).map(SLIDE_LINEAGE).to_numpy()
    rows = []
    for prot, (_, col, _) in PROTEINS.items():
        v = np.log1p(np.clip(d[col].to_numpy(float), 0, None))
        pos, scored = slide_groups(prot, lin, d["xenium_cell_type"].astype(str).to_numpy())
        rows.append({"protein": prot, "auc_all": mask_auc(v, pos & scored, ~pos & scored)[0],
                     "auc_mixed_left_out": mask_auc(v, pos & scored & ~out, ~pos & scored & ~out)[0],
                     "flagged_in_comet_area": int(out.sum())})
    auc = pd.DataFrame(rows)
    auc["change"] = auc["auc_mixed_left_out"] - auc["auc_all"]
    for path in (args.out, args.summary):
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    cells[["cell_id", "subcluster", "mixed_v1", "reason", "rule_version"]].to_parquet(args.out, index=False)
    auc.to_csv(f"{args.summary}_auc.csv", index=False)
    show = table.loc[flagged, ["n_cells", "median_transcripts", "fibro_genes", "myeloid_lineage", "amp_top_states"]]
    pd.set_option("display.width", 250)
    pd.set_option("display.max_colwidth", 90)
    print(f"{slide}: flagged subclusters\n{show.to_string()}")
    print(auc.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
