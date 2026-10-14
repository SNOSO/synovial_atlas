"""Phase 2, step 2: map one Xenium slide onto the full totalVI reference and impute
protein for every cell from RNA.

    python phase2/map_xenium.py --reference work/phase2/reference \
        --xenium <run>/processed/anndata/<run>_qc_filtered.h5ad --name 100153F1S \
        --out work/phase2/100153F1S

The slide is mapped with the same scArches query step as the Phase 1 held out donors:
its protein is unobserved (set to zero, so totalVI masks it), it gets its own batch,
and protein is read out as if measured in the reference's sequencing pools. Raw
counts are taken from layers["counts"] (or .raw); Xenium gene symbols renamed since the
reference was built are matched through their older names.

Writes to --out:
    imputed.h5ad              all cells: obs (cell_id, x, y, transferred labels and their
                              agreement, neighbor distance, the slide's own annotation
                              if present), obsm totalvi / totalvi_sd / knn_mean / knn_sd
                              (log1p protein; knn columns are reference CLR), latent
    imputed_totalvi.parquet   one row per cell: cell_id, x, y, transferred labels with their
                              neighbor agreement, the slide's own labels if present, 46 proteins
    imputed_knn_mean.parquet  the same with the neighbor mean in totalVI's latent space
    mapping_report.json       genes matched, depth, epochs, label composition
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import scipy.sparse as sp

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from synatlas import io  # noqa: E402
from synatlas.transfer import impute_protein, knn_transfer  # noqa: E402


def log(msg, t0=[time.time()]):
    print(f"[{time.time() - t0[0]:7.0f}s] {msg}", flush=True)


def raw_counts(a):
    """Raw counts from layers['counts'], .raw or X, whichever is first to hold integers.
    Older PsA QC files keep normalized values in .raw (it shared X's memory when X was
    normalized), so every source is checked rather than trusted by name."""
    sources = []
    if "counts" in a.layers:
        sources.append(("layers['counts']", a.layers["counts"], list(a.var_names)))
    if a.raw is not None:
        sources.append((".raw", a.raw.X, list(a.raw.var_names)))
    sources.append(("X", a.X, list(a.var_names)))
    for name, M, genes in sources:
        M = sp.csr_matrix(M)
        sample = M.data[:100_000]
        if M.nnz and np.allclose(sample, np.round(sample)) and sample.min() >= 0:
            print(f"raw counts from {name}", flush=True)
            return M, genes
    raise SystemExit("no integer counts in layers['counts'], .raw or X; rerun 01_load_xenium.py and "
                     "02_qc_xenium.py (they keep raw counts in layers['counts'])")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reference", required=True, help="output folder of phase2/train_reference.py")
    ap.add_argument("--xenium", required=True, help="QC filtered h5ad of one slide")
    ap.add_argument("--name", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--query-epochs", type=int, default=300)  # matches the reference; see train_reference.py
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--n-samples", type=int, default=25)
    ap.add_argument("--k", type=int, default=30)
    ap.add_argument("--max-cells", type=int, default=0, help="random subset (smoke tests only)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--accelerator", default="auto")
    args = ap.parse_args()

    import anndata as ad
    import scvi
    import torch
    scvi.settings.seed = args.seed
    torch.set_float32_matmul_precision("high")
    log(f"scvi {scvi.__version__}, torch {torch.__version__}, cuda={torch.cuda.is_available()}")
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.reference, "proteins.json")) as f:
        meta = json.load(f)
    proteins, batch_key = meta["proteins"], meta["batch_key"]
    run_id = meta.get("reference_run_id")  # read now, with the model; checked again at the end
    model_dir = os.path.join(args.reference, "model_ref")
    # the reference's gene names and order, read from the saved model (adata is not touched)
    ref_vars = list(scvi.model.TOTALVI.prepare_query_anndata(
        ad.AnnData(X=sp.csr_matrix((1, 1))), model_dir, return_reference_var_names=True))

    # --- the slide, as raw counts on reference gene names
    x = ad.read_h5ad(args.xenium)
    if 0 < args.max_cells < x.n_obs:
        x = x[np.sort(np.random.default_rng(args.seed).choice(x.n_obs, args.max_cells, replace=False))].copy()
    X, xgenes = raw_counts(x)
    rgenes, src, missing = io.match_panel(xgenes, ref_vars)
    cols = [xgenes.index(g) for g in src]
    q = ad.AnnData(X=X[:, cols].astype(np.float32), obs=pd.DataFrame(index=x.obs_names.astype(str)),
                   var=pd.DataFrame(index=pd.Index(rgenes)))
    absent = [g for g in ref_vars if g not in set(rgenes)]
    log(f"{args.name}: {q.n_obs:,} cells; {len(rgenes)} of {len(ref_vars)} reference genes on the slide "
        f"({sum(s != r for s, r in zip(src, rgenes))} via older symbols; {len(absent)} reference genes absent, "
        f"zero filled); median counts {np.median(np.asarray(q.X.sum(1)).ravel()):.0f}")
    q.obs[batch_key] = f"xenium_{args.name}"
    q.obsm["protein_counts"] = pd.DataFrame(0.0, index=q.obs_names, columns=proteins, dtype=np.float32)
    scvi.model.TOTALVI.prepare_query_anndata(q, model_dir)

    # --- map with scArches, protein unobserved
    vq = scvi.model.TOTALVI.load_query_data(q, model_dir, accelerator=args.accelerator)
    vq.train(max_epochs=args.query_epochs, batch_size=args.batch_size, early_stopping=True,
             accelerator=args.accelerator, plan_kwargs=dict(weight_decay=0.0, scale_adversarial_loss=0.0))
    pd.concat({"query": pd.concat({k: v.iloc[:, 0] for k, v in vq.history.items()}, axis=1)}).to_csv(
        os.path.join(args.out, "history.csv"))
    log(f"mapped in {len(vq.history['elbo_train'])} epochs")

    totalvi, totalvi_sd = impute_protein(vq, q, meta["train_batches"], args.n_samples, len(proteins))
    lat = vq.get_latent_representation(q).astype(np.float32)
    rc = ad.read_h5ad(os.path.join(args.reference, "reference_cells.h5ad"))
    if run_id is not None and rc.uns.get("reference_run_id") != run_id:
        raise SystemExit(f"{args.reference} was rewritten by another training run while this slide was being "
                         f"mapped (run {run_id} at the start, {rc.uns.get('reference_run_id')} now); the model "
                         "and the reference latent coordinates no longer match. Rerun the mapping.")
    labels = {"state": rc.obs["cluster_number"].astype(str).to_numpy(),
              "cell_type": rc.obs["cell_type"].astype(str).to_numpy()}
    conf, knn_mean, knn_sd = knn_transfer(rc.obsm["latent"], labels, lat, args.k,
                                          np.asarray(rc.obsm["protein_clr"]), seed=args.seed)
    log("imputed and transferred labels")

    # --- outputs
    obs = pd.DataFrame(index=q.obs_names)
    obs["cell_id"] = q.obs_names
    xy = x.obsm["spatial"] if "spatial" in x.obsm else np.full((x.n_obs, 2), np.nan)
    obs["x"], obs["y"] = xy[:, 0], xy[:, 1]
    for k, v in conf.items():
        obs[k] = v
    for c in ["cell_type", "lineage", "leiden", "transcript_counts", "cell_area"]:
        if c in x.obs:
            obs[f"xenium_{c}"] = x.obs[c].to_numpy()
    out = ad.AnnData(obs=obs)
    for k, v in {"totalvi": totalvi, "totalvi_sd": totalvi_sd, "knn_mean": knn_mean, "knn_sd": knn_sd}.items():
        out.obsm[k] = pd.DataFrame(np.asarray(v, dtype=np.float32), index=obs.index, columns=proteins)
    out.obsm["latent"] = lat
    out.uns["proteins"] = proteins
    out.write_h5ad(os.path.join(args.out, "imputed.h5ad"))
    base = obs[["cell_id", "x", "y", "pred_cell_type", "agree_cell_type", "pred_state", "agree_state",
                "knn_dist_pct"] + [c for c in ["xenium_cell_type", "xenium_lineage", "xenium_transcript_counts"]
                                   if c in obs]]
    for m in ["totalvi", "knn_mean"]:
        pd.concat([base, out.obsm[m]], axis=1).to_parquet(os.path.join(args.out, f"imputed_{m}.parquet"),
                                                           index=False)
    report = {"name": args.name, "xenium": os.path.abspath(args.xenium), "n_cells": int(q.n_obs),
              "genes_matched": len(rgenes), "reference_genes": len(ref_vars), "reference_genes_absent": absent,
              "unmatched_slide_genes": missing, "query_epochs": len(vq.history["elbo_train"]),
              "median_counts": float(np.median(np.asarray(q.X.sum(1)).ravel())),
              "transferred_cell_types": pd.Series(conf["pred_cell_type"]).value_counts().to_dict(),
              "median_state_agreement": float(np.median(conf["agree_state"])),
              "median_knn_dist_pct": float(np.median(conf["knn_dist_pct"])), "scvi": str(scvi.__version__),
              "reference_run_id": run_id}
    with open(os.path.join(args.out, "mapping_report.json"), "w") as f:
        json.dump(report, f, indent=1, default=str)
    log(f"wrote {args.out}: transferred cell types {report['transferred_cell_types']}; median neighbor "
        f"distance percentile {report['median_knn_dist_pct']:.2f} (0.5 = as close as reference cells are "
        f"to each other)")


if __name__ == "__main__":
    main()
