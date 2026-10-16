"""Mast cell rescue v1: a flag beside the cluster first labels for per cell mast calls the rounds
dropped that still look like mast cells. It never changes a label; the AUCs it reports treat the
flagged cells three ways, as a sensitivity check.

    python phase2/mast_rescue.py --slide 100153F1S \
        --labels labels/tnk_v2_bplasma_v1_myeloid_v1/100153F1S/imputed_totalvi.parquet \
        --out labels/tnk_v2_bplasma_v1_myeloid_v1/100153F1S/mast_rescue_v1.parquet \
        --summary results/labels/tnk_v2_bplasma_v1_myeloid_v1/mast_rescue_v1/100153F1S \
        --amp ~/AMP_RA/amp_ra_synovium_citeseq_2023-03-12.h5ad

Rule v1, set on 100153F1S and frozen (the README's draft, unchanged): a per cell mast call (the
slide's current labels, --current) that the cluster first labels dropped is flagged when it detects
at least three of KIT, HPGDS, HDC, CTSG, MS4A2 and GATA2, and fewer of its Leiden cluster's lineage
genes (LINEAGE_GENES) than that lineage's typical cell on 100153F1S (TYPICAL, the median among the
cells not called mast). A cluster's lineage is the one more than half its cells carry in the
current labels; cells of clusters with no such lineage need only the mast genes. The same test on
cells never called mast is the false positive check.

Writes:
    <out>                 cell_id, mast genes detected, Leiden cluster, its majority lineage, that
                          lineage's genes detected, whether the cluster is low quality (median
                          transcripts under 100), the per cell mast call, meets_rule (any cell) and
                          mast_rescue_v1 (a dropped mast call that meets it)
    <summary>_counts.csv  mast calls, kept, dropped, flagged (and from low quality clusters), cells
                          never called mast that meet the rule, flagged cells by cluster lineage
    <summary>_auc.csv     COMET AUC per protein with the labels as they are, the flagged cells as mast
                          cells (lineage Myeloid) and the flagged cells left out
    <summary>_amp.csv     the AMP transfer's calls (cell type and state; all cells and the confident
                          ones, agreement at least 0.8) for the flagged cells and the slide's mast cells
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from synatlas.scoring import PROTEINS, SLIDE_LINEAGE, mask_auc, slide_groups  # noqa: E402

VERSION = "v1"
MAST_GENES = ["KIT", "HPGDS", "HDC", "CTSG", "MS4A2", "GATA2"]
MIN_MAST_GENES = 3
LINEAGE_GENES = {"Stromal": ["PDGFRA", "PDGFRB", "THY1", "FAP", "PRG4", "CXCL12"], "Vascular": ["PECAM1", "CDH5", "PLVAP"],
                 "Myeloid": ["CD68", "CSF1R", "CD14", "SPI1", "CYBB", "ITGAM"], "T / NK lymphoid": ["CD3E", "CD3G", "CD2"],
                 "B / plasma": ["MZB1", "CD79A", "CD79B", "MS4A1"]}
TYPICAL = {"B / plasma": 2, "Myeloid": 4, "Stromal": 3, "T / NK lymphoid": 1, "Vascular": 2}   # set on 100153F1S
LOW_QUALITY_TX = 100


def flag(cur, new, leiden, counts):
    """The rule over all cells. cur, new: current and cluster first labels (cell_id, xenium_cell_type;
    cur also xenium_lineage and xenium_transcript_counts), aligned; leiden: cluster per cell_id;
    counts: cells x genes, aligned. Returns a table per cell."""
    t = pd.DataFrame({"cell_id": cur["cell_id"].to_numpy(), "cluster": leiden.reindex(cur["cell_id"]).to_numpy()})
    lin = pd.Series(cur["xenium_lineage"].astype(str).to_numpy())
    share = pd.crosstab(t["cluster"], lin, normalize="index")
    major = share.idxmax(axis=1).where(share.max(axis=1) > 0.5, "no majority")
    t["cluster_lineage"] = t["cluster"].map(major).fillna("no majority").to_numpy()
    tx = pd.Series(cur["xenium_transcript_counts"].to_numpy(float)).groupby(t["cluster"]).median()
    t["low_quality_cluster"] = t["cluster"].map(tx).lt(LOW_QUALITY_TX).to_numpy()
    genes = list(dict.fromkeys(MAST_GENES + [g for v in LINEAGE_GENES.values() for g in v]))
    det = pd.DataFrame(counts.reindex(columns=genes, fill_value=0).to_numpy() > 0, columns=genes)
    t["mast_genes"] = det[MAST_GENES].sum(axis=1).to_numpy()
    t["lineage_genes"] = np.nan
    for lineage, lin_genes in LINEAGE_GENES.items():
        m = (t["cluster_lineage"] == lineage).to_numpy()
        t.loc[m, "lineage_genes"] = det.loc[m, lin_genes].sum(axis=1).to_numpy()
    few = (t["cluster_lineage"] == "no majority") | (t["lineage_genes"] < t["cluster_lineage"].map(TYPICAL))
    t["mast_call"] = cur["xenium_cell_type"].astype(str).eq("Mast_cell").to_numpy()
    t["mast_now"] = new["xenium_cell_type"].astype(str).eq("Mast_cell").to_numpy()
    t["meets_rule"] = ((t["mast_genes"] >= MIN_MAST_GENES) & few).to_numpy()
    t["mast_rescue_v1"] = t["mast_call"] & ~t["mast_now"] & t["meets_rule"]
    return t


def aucs(comet, labels, flagged):
    """COMET AUC per protein: labels as they are, flagged cells as mast cells, flagged cells left out."""
    d = comet.merge(labels, on="cell_id")
    fl = d["cell_id"].isin(flagged).to_numpy()
    typ = d["xenium_cell_type"].astype(str).to_numpy()
    lin = d["xenium_lineage"].astype(str).to_numpy()
    variants = {"as labeled": (typ, lin, np.ones(len(d), bool)),
                "flagged as mast cells": (np.where(fl, "Mast_cell", typ), np.where(fl, "Myeloid", lin), np.ones(len(d), bool)),
                "flagged left out": (typ, lin, ~fl)}
    rows = []
    for prot, (_, col, _) in PROTEINS.items():
        v = np.log1p(np.clip(d[col].to_numpy(float), 0, None))
        r = {"protein": prot, "n_flagged_in_comet_area": int(fl.sum())}
        for name, (t, l, keep) in variants.items():
            pos, scored = slide_groups(prot, pd.Series(l).map(SLIDE_LINEAGE).to_numpy(), t)
            r[f"auc_{name.replace(' ', '_')}"] = mask_auc(v, pos & scored & keep, ~pos & scored & keep)[0]
        rows.append(r)
    return pd.DataFrame(rows)


def amp_calls(cur, sets, names=None):
    """AMP transfer calls (cell type, top states) for each named set of cells."""
    rows = []
    sure = cur["agree_cell_type"].to_numpy(float) >= 0.8
    for name, m in sets.items():
        for which, mm in (("all", m), ("confident", m & sure)):
            ct = cur.loc[mm, "pred_cell_type"].astype(str).value_counts(normalize=True)
            st = cur.loc[mm, "pred_state"].astype(str).value_counts(normalize=True)
            rows.append({"cells": name, "calls": which, "n": int(mm.sum()),
                         "cell_types": "; ".join(f"{k} {v:.0%}" for k, v in ct.head(5).items()),
                         "states": "; ".join(f"{(names or {}).get(k, k)} {v:.0%}" for k, v in st.head(5).items())})
    return pd.DataFrame(rows)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--slide", required=True, help="slide folder (imputed.h5ad, imputed_totalvi.parquet, xenium/, comet/)")
    ap.add_argument("--labels", required=True, help="the cluster first label table")
    ap.add_argument("--current", default=None, help="the current labels (default <slide>/imputed_totalvi.parquet)")
    ap.add_argument("--out", required=True, help="the flag table (parquet)")
    ap.add_argument("--summary", required=True, help="path prefix for the summary tables")
    ap.add_argument("--amp", default=None, help="AMP h5ad, for state names")
    args = ap.parse_args(argv)
    import anndata as ad
    from comet_diagnostics import Slide
    slide = os.path.basename(os.path.normpath(args.slide))
    cur = pd.read_parquet(args.current or os.path.join(args.slide, "imputed_totalvi.parquet"),
                          columns=["cell_id", "xenium_cell_type", "xenium_lineage", "xenium_transcript_counts",
                                   "pred_cell_type", "pred_state", "agree_cell_type"])
    new = pd.read_parquet(args.labels, columns=["cell_id", "xenium_cell_type", "xenium_lineage"])
    for t in (cur, new):
        t["cell_id"] = t["cell_id"].astype(str)
    new = new.set_index("cell_id").reindex(cur["cell_id"]).reset_index()
    a = ad.read_h5ad(os.path.join(args.slide, "imputed.h5ad"), backed="r")
    ids = a.obs["cell_id"].astype(str).to_numpy() if "cell_id" in a.obs else a.obs_names.astype(str).to_numpy()
    leiden = pd.Series(a.obs["xenium_leiden"].astype(str).to_numpy(), index=ids)
    a.file.close()
    genes = MAST_GENES + [g for v in LINEAGE_GENES.values() for g in v]
    counts = Slide(args.slide).counts(list(dict.fromkeys(genes)), None).reindex(cur["cell_id"].to_numpy()).fillna(0)
    t = flag(cur, new, leiden, counts)
    flagged = t.loc[t["mast_rescue_v1"], "cell_id"]
    counts_row = {"slide": slide, "mast_calls": int(t["mast_call"].sum()), "mast_now": int(t["mast_now"].sum()),
                  "kept": int((t["mast_call"] & t["mast_now"]).sum()), "dropped": int((t["mast_call"] & ~t["mast_now"]).sum()),
                  "flagged": int(t["mast_rescue_v1"].sum()),
                  "flagged_from_low_quality_clusters": int((t["mast_rescue_v1"] & t["low_quality_cluster"]).sum()),
                  "never_called_mast_meeting_rule": int((~t["mast_call"] & t["meets_rule"]).sum()),
                  "flagged_by_cluster_lineage": "; ".join(f"{k} {v:,}" for k, v in
                                                         t.loc[t["mast_rescue_v1"], "cluster_lineage"].value_counts().items())}
    comet = pd.read_parquet(os.path.join(args.slide, "comet", f"{slide}_comet_registered.parquet"),
                            columns=["cell_id"] + [c for _, c, _ in PROTEINS.values()])
    auc = aucs(comet, new, set(flagged))
    names = None
    if args.amp:
        from reannotate import amp_state_names
        names = amp_state_names(os.path.expanduser(args.amp))
    amp = amp_calls(cur, {"flagged (mast rescue v1)": t["mast_rescue_v1"].to_numpy(),
                          "mast cells of the cluster first labels": t["mast_now"].to_numpy()}, names)
    t["rule_version"] = VERSION
    for path in (args.out, args.summary):
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    t.to_parquet(args.out, index=False)
    pd.DataFrame([counts_row]).to_csv(f"{args.summary}_counts.csv", index=False)
    auc.to_csv(f"{args.summary}_auc.csv", index=False)
    amp.to_csv(f"{args.summary}_amp.csv", index=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_colwidth", 140)
    print(pd.DataFrame([counts_row]).T.to_string(header=False))
    print(auc.round(4).to_string(index=False))
    print(amp.to_string(index=False))
    print(f"wrote {args.out} and {args.summary}_counts.csv, _auc.csv, _amp.csv")


if __name__ == "__main__":
    main()
