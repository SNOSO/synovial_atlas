"""Mixed subclusters v1: a flag beside the cluster first labels for stromal subclusters that also carry
macrophage RNA, as the synovial lining does, where fibroblasts and lining macrophages sit side by side
and one Xenium outline can hold both. It never changes a label; the AUCs it reports leave the flagged
cells out, as a sensitivity check.

    python phase2/mixed_flags.py --slide PSRGEN_051_023PA4 \
        --labels labels/final/PSRGEN_051_023PA4/imputed_totalvi.parquet \
        --subclusters labels/rounds/stromal_v2/PSRGEN_051_023PA4/stromal_subclusters \
        --out labels/final/PSRGEN_051_023PA4/mixed_v1.parquet \
        --summary labels/final/figures/mixed_v1/PSRGEN_051_023PA4

Rule v1: a stromal round subcluster named Stromal whose cells detect the broad myeloid set (CD68, CSF1R,
CD14, SPI1, CYBB, ITGAM) at 0.4 or more, the level at which the rounds name another lineage
(--subclusters: the round's <prefix>.csv and <prefix>.parquet). Writes <out> (cell_id, subcluster,
mixed_v1, reason) and <summary>_auc.csv (COMET AUC per protein with all cells and with the flagged
cells left out of both groups).

Rule v2, a proposal (written on 2026-10-15 after seeing the final annotation's dot plots; not adopted):
every round's subclusters, flagged when they detect any foreign lineage's gene set at the level at
which the rounds name that lineage: T cell genes (CD3E, CD3G, CD5, CD6, CD28, BCL11B) at 0.2; plasma
(MZB1, PRDM1, TNFRSF17, DERL3, FKBP11), B (MS4A1, CD19, PAX5, BANK1, CD22), broad myeloid, fibroblast
(PDGFRA, DPT, MFAP5, CCDC80, PI16, CD34, CXCL12, SFRP1, FAP, PRG4, CD55, POSTN, DKK3, HTRA1) and
endothelial (PECAM1, CDH5, PLVAP, CLDN5, KDR, TIE1, ERG, CD93, EGFL7) genes at 0.4. A set is foreign
when it is not the lineage of the subcluster's label (fibroblast genes are a pericyte's or adipocyte's
own), and only subclusters with a scored lineage are flagged. Detection is recomputed from the counts
on each round's cells as the round computed it (genes in fewer than 10 of the round's cells dropped),
since the early rounds' tables lack some of the sets; a cell takes the flag of the subcluster that gave
its final label. --low reports a second, lower level (default 0.75 of each).

    python phase2/mixed_flags.py --rules v2 --slide PSRGEN_051_023PA4 \
        --labels labels/final/PSRGEN_051_023PA4/imputed_totalvi.parquet --rounds labels/rounds \
        --out labels/final/figures/mixed_v2_proposal/PSRGEN_051_023PA4_cells.parquet \
        --summary labels/final/figures/mixed_v2_proposal/PSRGEN_051_023PA4

Writes <out> (cell_id, round, subcluster, mixed_v2, mixed_v2_low, foreign), <summary>_subclusters.csv
(every round subcluster: label, lineage, cells, cells whose final label it gave and those in the COMET
area, each set's detection, the foreign sets at the level and at the lower level), <summary>_auc.csv
(COMET AUC with all cells and with the flagged cells left out at each level) and <summary>_protein.csv
(each subcluster flagged at either level: its COMET cells' AUC for each protein against that rule's rest
group, beside the expressing group's, to see whether both cells' proteins are there).
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from synatlas.io import read_xenium_genes  # noqa: E402
from synatlas.scoring import PROTEINS, SLIDE_LINEAGE, mask_auc, slide_groups  # noqa: E402
from reannotate import MARKERS  # noqa: E402

VERSION = "v1"
MIN_MYELOID = 0.4
# v2: set -> (genes, level, the lineage it names)
MIXED_SETS = {"T": (MARKERS["T"], 0.2, "T / NK lymphoid"), "plasma": (MARKERS["plasma_genes"], 0.4, "B / plasma"),
              "B": (MARKERS["B_genes"], 0.4, "B / plasma"), "myeloid": (MARKERS["myeloid_lineage"], 0.4, "Myeloid"),
              "fibroblast": (MARKERS["fibro_genes"], 0.4, "Stromal"), "endothelial": (MARKERS["vascular_lineage"], 0.4, "Vascular")}


def subcluster_detection(counts, cells, min_cells=10):
    """Per subcluster of one round (cells: cell_id, subcluster), each MIXED_SETS set's detection: the mean
    over its genes of the share of cells with at least one count, genes in fewer than min_cells of the
    round's cells dropped (as the round's filter_genes did)."""
    c = counts.reindex(cells["cell_id"].to_numpy()) > 0
    kept = c.columns[c.sum(axis=0).to_numpy() >= min_cells]
    share = c[kept].groupby(cells["subcluster"].to_numpy()).mean()
    return pd.DataFrame({k: share[[g for g in genes if g in share]].mean(axis=1) for k, (genes, _, _) in MIXED_SETS.items()})


def foreign_sets(det, lineage, scale=1.0):
    """The foreign sets a subcluster detects at scale x each set's level ('' if none)."""
    return ", ".join(k for k, (_, level, own) in MIXED_SETS.items() if own != lineage and det[k] >= round(scale * level, 6))


def mixed_v2(args, comet_cols):
    """Rule v2 (a proposal): every round's subclusters, any foreign lineage's set at its naming level."""
    import glob
    slide = os.path.basename(os.path.normpath(args.slide))
    lab = pd.read_parquet(args.labels, columns=["cell_id", "xenium_cell_type", "xenium_lineage", "xenium_label_source"])
    lab["cell_id"] = lab["cell_id"].astype(str)
    lineage_of = lab.groupby("xenium_cell_type")["xenium_lineage"].agg(lambda x: x.mode()[0]).to_dict()
    counts, _ = read_xenium_genes(os.path.join(args.slide, "xenium", "cell_feature_matrix.h5"),
                                  sorted({g for genes, _, _ in MIXED_SETS.values() for g in genes}))
    comet = pd.read_parquet(os.path.join(args.slide, "comet", f"{slide}_comet_registered.parquet"), columns=["cell_id"] + comet_cols)
    in_comet = set(comet["cell_id"].astype(str))
    final_round = lab.set_index("cell_id")["xenium_label_source"].str.replace(" subcluster", "", regex=False)
    tables, flags = [], []
    for path in sorted(glob.glob(os.path.join(args.rounds, "*", slide, "*_subclusters.parquet"))):
        rnd = os.path.basename(path)[:-len("_subclusters.parquet")]
        cells = pd.read_parquet(path)
        cells["cell_id"], cells["subcluster"] = cells["cell_id"].astype(str), cells["subcluster"].astype(str)
        det = subcluster_detection(counts, cells)
        label = cells.groupby("subcluster")["label"].first()
        mine = cells[final_round.reindex(cells["cell_id"]).to_numpy() == rnd]
        t = det.round(3)
        t.insert(0, "label", label)
        t.insert(1, "lineage", label.map(lineage_of).fillna("Unassigned"))
        t.insert(2, "n_cells", cells["subcluster"].value_counts())
        t.insert(3, "n_final", mine["subcluster"].value_counts().reindex(t.index).fillna(0).astype(int))
        t.insert(4, "n_final_comet", mine[mine["cell_id"].isin(in_comet)]["subcluster"].value_counts()
                 .reindex(t.index).fillna(0).astype(int))
        scored = t["lineage"].map(SLIDE_LINEAGE).notna()
        t["foreign"] = [foreign_sets(det.loc[i], t.loc[i, "lineage"]) if scored[i] else "" for i in t.index]
        t["foreign_low"] = [foreign_sets(det.loc[i], t.loc[i, "lineage"], args.low) if scored[i] else "" for i in t.index]
        t.insert(0, "round", os.path.basename(os.path.dirname(os.path.dirname(path))))
        t.index.name = "subcluster"
        tables.append(t.reset_index())
        f = mine[["cell_id", "subcluster"]].assign(round=t["round"].iloc[0])
        f["foreign"] = f["subcluster"].map(t["foreign"])
        f["foreign_low"] = f["subcluster"].map(t["foreign_low"])
        flags.append(f)
    table = pd.concat(tables, ignore_index=True)
    cells = pd.concat(flags, ignore_index=True)
    cells["mixed_v2"] = cells["foreign"].ne("")
    cells["mixed_v2_low"] = cells["foreign_low"].ne("")
    cells["rule_version"] = "v2 (proposal)"
    d = comet.merge(lab, on="cell_id").merge(cells[["cell_id", "mixed_v2", "mixed_v2_low"]], on="cell_id", how="left")
    lin = d["xenium_lineage"].astype(str).map(SLIDE_LINEAGE).to_numpy()
    rows = []
    for prot, (_, col, _) in PROTEINS.items():
        v = np.log1p(np.clip(d[col].to_numpy(float), 0, None))
        pos, scored = slide_groups(prot, lin, d["xenium_cell_type"].astype(str).to_numpy())
        row = {"protein": prot, "auc_all": mask_auc(v, pos & scored, ~pos & scored)[0]}
        for k in ("mixed_v2", "mixed_v2_low"):
            out = d[k].fillna(False).to_numpy(bool)
            row[f"auc_{k}_left_out"] = mask_auc(v, pos & scored & ~out, ~pos & scored & ~out)[0]
            row[f"change_{k}"] = row[f"auc_{k}_left_out"] - row["auc_all"]
            row[f"{k}_expressing_left_out"] = int((pos & scored & out).sum())
            row[f"{k}_rest_left_out"] = int((~pos & scored & out).sum())
        rows.append(row)
    auc = pd.DataFrame(rows)
    prows = []
    for r in table[table["foreign_low"].ne("")].itertuples(index=False):
        m = d["cell_id"].isin(cells.loc[(cells["round"] == r.round) & (cells["subcluster"] == r.subcluster), "cell_id"]).to_numpy()
        if m.sum() < 20:
            continue
        row = {"round": r.round, "subcluster": r.subcluster, "label": r.label, "foreign": r.foreign, "foreign_low": r.foreign_low,
               "n_comet": int(m.sum())}
        for prot, (_, col, _) in PROTEINS.items():
            v = np.log1p(np.clip(d[col].to_numpy(float), 0, None))
            pos, scored = slide_groups(prot, lin, d["xenium_cell_type"].astype(str).to_numpy())
            rest = ~pos & scored & ~m
            row[prot] = mask_auc(v, m, rest)[0]
            row[f"{prot}_expressing_group"] = mask_auc(v, pos & scored & ~m, rest)[0]
        prows.append(row)
    for path in (args.out, args.summary):
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    cells.to_parquet(args.out, index=False)
    table.to_csv(f"{args.summary}_subclusters.csv", index=False)
    auc.to_csv(f"{args.summary}_auc.csv", index=False)
    pd.DataFrame(prows).to_csv(f"{args.summary}_protein.csv", index=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_colwidth", 60)
    show = table[table["foreign_low"].ne("")]
    print(f"{slide}: subclusters with foreign genes at {args.low:g} of the level or more\n"
          + show[["round", "subcluster", "label", "n_final", "n_final_comet", "foreign", "foreign_low"]].to_string(index=False))
    for k in ("mixed_v2", "mixed_v2_low"):
        m = cells[k]
        print(f"{k}: {int(m.sum()):,} cells flagged ({int(cells.loc[m, 'cell_id'].isin(in_comet).sum()):,} in the COMET area)")
    print(auc.round(4).to_string(index=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--slide", required=True, help="slide folder (comet/, xenium/)")
    ap.add_argument("--labels", required=True, help="the final label table")
    ap.add_argument("--rules", choices=["v1", "v2"], default="v1", help="v1 (adopted) or v2 (a proposal)")
    ap.add_argument("--subclusters", default=None, help="v1: the stromal round's subcluster table prefix (.csv, .parquet)")
    ap.add_argument("--rounds", default="labels/rounds", help="v2: the folder of round folders (<round>/<slide>/)")
    ap.add_argument("--low", type=float, default=0.75, help="v2: the second, lower level as a share of each set's level")
    ap.add_argument("--out", required=True)
    ap.add_argument("--summary", required=True)
    args = ap.parse_args()
    if args.rules == "v2":
        return mixed_v2(args, [c for _, c, _ in PROTEINS.values()])
    if not args.subclusters:
        ap.error("v1 needs --subclusters")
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
