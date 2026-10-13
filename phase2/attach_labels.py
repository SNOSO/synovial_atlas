"""Add a slide's own labels (from the PsA clustering step, 04) to an existing mapping,
without rerunning it. Use it when a slide was mapped before its annotated file existed.

    python phase2/attach_labels.py --mapping $PHASE2/PSRGEN_051_023PA4 \
        --annotated <run>/processed/anndata/<run>_annotated.h5ad

Adds xenium_cell_type, xenium_lineage and xenium_leiden to imputed.h5ad, and
xenium_cell_type and xenium_lineage to imputed_totalvi.parquet and imputed_knn_mean.parquet,
matched on cell ID. Cells missing from the annotated file get empty labels.
"""
import argparse
import os

import pandas as pd

LABELS = ["cell_type", "lineage", "leiden"]
TABLE_LABELS = ["cell_type", "lineage"]   # the per cell tables carry these two, as map_xenium.py writes them


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mapping", required=True, help="output folder of phase2/map_xenium.py")
    ap.add_argument("--annotated", required=True, help="the slide's _annotated.h5ad from 04")
    args = ap.parse_args()

    import anndata as ad
    ann = ad.read_h5ad(args.annotated, backed="r")
    lab = ann.obs[[c for c in LABELS if c in ann.obs]].copy()
    ann.file.close()
    lab.index = lab.index.astype(str)
    if lab.empty:
        raise SystemExit(f"{args.annotated} has none of the label columns {LABELS}")

    path = os.path.join(args.mapping, "imputed.h5ad")
    a = ad.read_h5ad(path)
    ids = a.obs["cell_id"].astype(str) if "cell_id" in a.obs else a.obs_names.astype(str)
    found = ids.isin(lab.index)
    print(f"{found.sum():,} of {len(ids):,} mapped cells found in {os.path.basename(args.annotated)}")
    if found.mean() < 0.9:
        raise SystemExit("fewer than 90% of cells matched; is this the annotated file for the same slide?")
    for c in lab.columns:
        a.obs[f"xenium_{c}"] = pd.Categorical(lab[c].astype(str).reindex(ids.values).to_numpy())
    a.write_h5ad(path)

    for m in ["totalvi", "knn_mean"]:
        tp = os.path.join(args.mapping, f"imputed_{m}.parquet")
        if not os.path.exists(tp):
            continue
        t = pd.read_parquet(tp)
        t = t.drop(columns=[c for c in t.columns if c.startswith("xenium_")])
        add = lab[[c for c in TABLE_LABELS if c in lab]].astype(str).add_prefix("xenium_")
        t = t.merge(add, left_on=t["cell_id"].astype(str), right_index=True, how="left").drop(columns="key_0", errors="ignore")
        # keep the cell description columns first, proteins after
        front = [c for c in ["cell_id", "x", "y", "pred_cell_type", "agree_cell_type", "pred_state", "agree_state",
                             "knn_dist_pct", "xenium_cell_type", "xenium_lineage"] if c in t]
        t[front + [c for c in t.columns if c not in front]].to_parquet(tp, index=False)
    print(f"added {', '.join('xenium_' + c for c in lab.columns)} to {args.mapping}")
    print(pd.crosstab(a.obs.get("xenium_lineage", a.obs[f"xenium_{lab.columns[0]}"]), a.obs["pred_cell_type"]).to_string())


if __name__ == "__main__":
    main()
