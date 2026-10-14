"""Bring a mapping's per cell tables up to date without rerunning the mapping.

    # add the slide's own labels (from the PsA clustering step, 04) and sync the tables
    python phase2/attach_labels.py --mapping $PHASE2/PSRGEN_051_023PA4 \
        --annotated <run>/processed/anndata/<run>_annotated.h5ad

    # only sync the tables with what imputed.h5ad already holds (e.g. transcript counts)
    python phase2/attach_labels.py --mapping $PHASE2/100153F1S

With --annotated, xenium_cell_type, xenium_lineage, xenium_leiden (and
xenium_transcript_counts, if missing) are added to imputed.h5ad, matched on cell ID. In
every case, xenium_cell_type, xenium_lineage and xenium_transcript_counts are then copied
from imputed.h5ad into imputed_totalvi.parquet and imputed_knn_mean.parquet, which the
calibration reads (its anchors need transcript counts for the depth floor).
"""
import argparse
import os

import pandas as pd

LABELS = ["cell_type", "lineage", "leiden"]
TABLE_COLS = ["xenium_cell_type", "xenium_lineage", "xenium_transcript_counts"]
FRONT = ["cell_id", "x", "y", "pred_cell_type", "agree_cell_type", "pred_state", "agree_state",
         "knn_dist_pct"] + TABLE_COLS


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mapping", required=True, help="output folder of phase2/map_xenium.py")
    ap.add_argument("--annotated", help="the slide's _annotated.h5ad from 04 (optional)")
    args = ap.parse_args()

    import anndata as ad
    path = os.path.join(args.mapping, "imputed.h5ad")
    a = ad.read_h5ad(path)
    ids = a.obs["cell_id"].astype(str) if "cell_id" in a.obs else pd.Series(a.obs_names.astype(str), index=a.obs_names)

    if args.annotated:
        ann = ad.read_h5ad(args.annotated, backed="r")
        cols = [c for c in LABELS if c in ann.obs]
        if "xenium_transcript_counts" not in a.obs and "transcript_counts" in ann.obs:
            cols.append("transcript_counts")
        lab = ann.obs[cols].copy()
        ann.file.close()
        lab.index = lab.index.astype(str)
        found = ids.isin(lab.index)
        print(f"{found.sum():,} of {len(ids):,} mapped cells found in {os.path.basename(args.annotated)}")
        if found.mean() < 0.9:
            raise SystemExit("fewer than 90% of cells matched; is this the annotated file for the same slide?")
        for c in cols:
            v = lab[c].reindex(ids.values)
            a.obs[f"xenium_{c}"] = v.to_numpy() if c == "transcript_counts" else pd.Categorical(v.astype(str).to_numpy())
        a.write_h5ad(path)
        print(f"added {', '.join('xenium_' + c for c in cols)} to imputed.h5ad")

    have = [c for c in TABLE_COLS if c in a.obs]
    if not have:
        raise SystemExit("imputed.h5ad has none of " + ", ".join(TABLE_COLS) + "; pass --annotated")
    add = a.obs[have].copy()
    add.index = ids.values
    for m in ["totalvi", "knn_mean"]:
        tp = os.path.join(args.mapping, f"imputed_{m}.parquet")
        if not os.path.exists(tp):
            continue
        t = pd.read_parquet(tp)
        # drop old copies (and a stray key_0 left by an earlier version of this script)
        t = t.drop(columns=[c for c in t.columns if c.startswith("xenium_") or c == "key_0"])
        key = t["cell_id"].astype(str)
        for c in have:
            t[c] = key.map(add[c]).to_numpy()
        missing = int(t[have[0]].isna().sum())
        front = [c for c in FRONT if c in t]
        t[front + [c for c in t.columns if c not in front]].to_parquet(tp, index=False)
        print(f"{os.path.basename(tp)}: now carries {', '.join(have)}" + (f" ({missing:,} cells unmatched)" if missing else ""))


if __name__ == "__main__":
    main()
