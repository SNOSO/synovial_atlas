"""Phase 1, step 2: train totalVI on the training donors of one fold and predict
protein for the held out donors from RNA alone.

    python phase1/train_fold.py --work work/ --scheme donor_k5 --fold 0

totalVI uses raw protein counts with sequencing_pool as the batch. The held out donors
are mapped onto the reference with scArches (query protein set to zero, so totalVI
treats it as missing, and one query batch per pool), the same route the Xenium cells
take in phase 2. Writes work/<scheme>/fold<k>/:
    predictions.h5ad   X = measured CLR protein (truth); obsm holds one DataFrame per
                       method; obs holds mapping confidence and predicted labels
    model_ref/         trained reference model
    history.csv        training losses
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from synatlas.splits import train_test_masks  # noqa: E402


def log(msg, t0=[time.time()]):
    print(f"[{time.time() - t0[0]:7.0f}s] {msg}", flush=True)


def group_mean(values, labels):
    df = pd.DataFrame(values).groupby(np.asarray(labels), observed=True).mean()
    return df


def knn_transfer(ref_latent, ref_labels, query_latent, k, ref_protein, seed=0):
    from sklearn.neighbors import NearestNeighbors
    nn = NearestNeighbors(n_neighbors=k).fit(ref_latent)
    dist, ind = nn.kneighbors(query_latent)
    out = {}
    for name, lab in ref_labels.items():
        lab = np.asarray(lab)
        nb = lab[ind]
        codes, inv = np.unique(nb, return_inverse=True)
        inv = inv.reshape(nb.shape)
        counts = np.zeros((nb.shape[0], len(codes)), dtype=np.int32)
        np.add.at(counts, (np.arange(nb.shape[0])[:, None], inv), 1)
        out[f"pred_{name}"] = codes[counts.argmax(1)]
        out[f"agree_{name}"] = counts.max(1) / k
    out["knn_dist"] = dist.mean(1)
    # distance relative to the reference's own neighbor distances, as a percentile
    rng = np.random.default_rng(seed)
    probe = rng.choice(len(ref_latent), size=min(20_000, len(ref_latent)), replace=False)
    d_ref, _ = nn.kneighbors(ref_latent[probe], n_neighbors=k + 1)
    ref_d = np.sort(d_ref[:, 1:].mean(1))
    out["knn_dist_pct"] = np.searchsorted(ref_d, out["knn_dist"]) / len(ref_d)
    # neighbor mean protein and its spread across the k neighbors, in chunks to bound memory
    ref_protein = np.asarray(ref_protein, dtype=np.float32)
    knn_mean = np.empty((len(ind), ref_protein.shape[1]), dtype=np.float32)
    knn_sd = np.empty_like(knn_mean)
    for a in range(0, len(ind), 20_000):
        nb = ref_protein[ind[a:a + 20_000]]  # (cells, k, proteins)
        knn_mean[a:a + 20_000] = nb.mean(1)
        knn_sd[a:a + 20_000] = nb.std(1)
    return out, knn_mean, knn_sd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True)
    ap.add_argument("--scheme", default="donor_k5", help="donor_k5 or lo_ctap (matches splits_<scheme>.csv)")
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--batch-key", default="sequencing_pool")
    ap.add_argument("--max-epochs", type=int, default=100)
    ap.add_argument("--query-epochs", type=int, default=100)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--n-latent", type=int, default=20)
    ap.add_argument("--n-samples", type=int, default=25, help="posterior samples for protein mean and SD")
    ap.add_argument("--n-transform-batches", type=int, default=0,
                    help="predict protein as if measured in the N largest training batches (0 = all)")
    ap.add_argument("--k", type=int, default=30, help="neighbors for label transfer and confidence")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--accelerator", default="auto")
    ap.add_argument("--run-name", default="",
                    help="write to work/<scheme>_<run-name>/ instead of work/<scheme>/ (e.g. e300, thin_100153F1S)")
    ap.add_argument("--ref-model-from", default="",
                    help="reuse the reference model saved in work/<this>/fold<k>/model_ref instead of "
                         "training one (e.g. donor_k5); only the query mapping is redone")
    ap.add_argument("--thin-profile", default="",
                    help="Xenium profile .npz from phase1/xenium_profile.py: thin the held out RNA to "
                         "that slide's depth and gene detection before mapping")
    args = ap.parse_args()

    import anndata as ad
    import scvi
    import torch
    scvi.settings.seed = args.seed
    torch.set_float32_matmul_precision("high")
    log(f"scvi {scvi.__version__}, torch {torch.__version__}, cuda={torch.cuda.is_available()}")

    run = args.scheme + (f"_{args.run_name}" if args.run_name else "")
    out_dir = os.path.join(args.work, run, f"fold{args.fold}")
    os.makedirs(out_dir, exist_ok=True)
    a = ad.read_h5ad(os.path.join(args.work, "ref_panel.h5ad"))
    sp = pd.read_csv(os.path.join(args.work, f"splits_{args.scheme}.csv"))
    tr, te = train_test_masks(a.obs["sample"], sp, args.fold)
    assert not (set(a.obs.loc[tr, "donor"]) & set(a.obs.loc[te, "donor"])), "donor leak across split"
    ref = a[tr].copy()
    query = a[te].copy()
    log(f"train {ref.n_obs:,} cells / {ref.obs.donor.nunique()} donors; "
        f"test {query.n_obs:,} cells / {query.obs.donor.nunique()} donors; {a.n_vars} genes")
    proteins = list(a.obsm["protein_counts"].columns)
    ref.obs[args.batch_key] = ref.obs[args.batch_key].astype(str)
    # Held out donors share sequencing pools with training donors. Giving them their own
    # query batch per pool lets scArches learn query specific batch weights for cells
    # whose protein is unobserved, instead of reusing a pool that was seen with protein.
    query.obs[args.batch_key] = "query_" + query.obs[args.batch_key].astype(str)

    thin_report = None
    if args.thin_profile:
        from synatlas.thin import load_profile, thin_to_profile
        prof = load_profile(args.thin_profile)
        query.X, thin_report = thin_to_profile(query.X, list(query.var_names), prof,
                                               np.random.default_rng(args.seed + 1000 * args.fold))
        log(f"thinned held out RNA to {prof['name']}: median counts {thin_report['median_counts_before']:.0f} "
            f"-> {thin_report['median_counts_after']:.0f} (target {thin_report['target_median_counts']:.0f}); "
            f"median genes {thin_report['median_genes_before']:.0f} -> {thin_report['median_genes_after']:.0f} "
            f"(target {thin_report['target_median_genes']:.0f}); {thin_report['frac_cells_capped']:.1%} of cells "
            f"could not reach their target depth")

    # reference model, with the architecture scArches needs for query mapping
    if args.ref_model_from:
        src = os.path.join(args.work, args.ref_model_from, f"fold{args.fold}")
        model = scvi.model.TOTALVI.load(os.path.join(src, "model_ref"), adata=ref, accelerator=args.accelerator)
        hpath = os.path.join(src, "history.csv")
        hist = (pd.read_csv(hpath, index_col=[0, 1]).loc["reference"] if os.path.exists(hpath)
                else pd.DataFrame())
        log(f"reference model loaded from {src}")
    else:
        scvi.model.TOTALVI.setup_anndata(ref, protein_expression_obsm_key="protein_counts",
                                         batch_key=args.batch_key)
        model = scvi.model.TOTALVI(ref, n_latent=args.n_latent, latent_distribution="normal",
                                   use_layer_norm="both", use_batch_norm="none",
                                   n_layers_decoder=2, n_layers_encoder=2)
        model.train(max_epochs=args.max_epochs, batch_size=args.batch_size, early_stopping=True,
                    accelerator=args.accelerator)
        model.save(os.path.join(out_dir, "model_ref"), overwrite=True)
        hist = pd.concat({k: v.iloc[:, 0] for k, v in model.history.items()}, axis=1)
        log(f"reference trained, {len(model.history['elbo_train'])} epochs")

    # query: protein unobserved (all zero, so totalVI masks it for these batches)
    query.obsm["protein_counts"] = pd.DataFrame(0.0, index=query.obs_names, columns=proteins,
                                                dtype=np.float32)
    scvi.model.TOTALVI.prepare_query_anndata(query, model)
    vq = scvi.model.TOTALVI.load_query_data(query, model, accelerator=args.accelerator)
    vq.train(max_epochs=args.query_epochs, batch_size=args.batch_size, early_stopping=True,
             accelerator=args.accelerator,
             plan_kwargs=dict(weight_decay=0.0, scale_adversarial_loss=0.0))
    qhist = pd.concat({k: v.iloc[:, 0] for k, v in vq.history.items()}, axis=1)
    pd.concat({"reference": hist, "query": qhist}).to_csv(os.path.join(out_dir, "history.csv"))
    log("query mapped")

    tb = ref.obs[args.batch_key].value_counts().index.tolist()
    if args.n_transform_batches > 0:
        tb = tb[:args.n_transform_batches]
    _, samp = vq.get_normalized_expression(query, n_samples=args.n_samples, return_mean=False,
                                           transform_batch=tb, gene_list=[a.var_names[0]],
                                           return_numpy=True)
    samp = np.asarray(samp, dtype=np.float32)
    if samp.ndim == 3 and samp.shape[0] == query.n_obs:  # scvi returns (cells, proteins, samples)
        samp = np.moveaxis(samp, -1, 0)
    assert samp.shape[1:] == (query.n_obs, len(proteins)), samp.shape
    samp = np.log1p(samp)  # (samples, cells, proteins)
    totalvi = samp.mean(0)
    totalvi_sd = samp.std(0)
    log("protein imputed")

    ref_lat = model.get_latent_representation(ref)
    q_lat = vq.get_latent_representation(query)
    ref_clr = ref.obsm["protein_clr"][proteins].to_numpy()
    labels = {"state": ref.obs["cluster_number"].astype(str).to_numpy(),
              "cell_type": ref.obs["cell_type"].astype(str).to_numpy()}
    conf, knn_prot, knn_sd = knn_transfer(ref_lat, labels, q_lat, args.k, ref_clr, seed=args.seed)
    log("label transfer done")

    # baselines, all fit on the training donors only
    state_mean = group_mean(ref_clr, labels["state"])
    type_mean = group_mean(ref_clr, labels["cell_type"])
    true_state = query.obs["cluster_number"].astype(str).to_numpy()
    true_type = query.obs["cell_type"].astype(str).to_numpy()

    def lookup(table, keys):
        return table.reindex(keys).to_numpy()

    Xq = query.X.tocsr() if hasattr(query.X, "tocsr") else query.X
    lib = np.asarray(Xq.sum(1)).ravel()
    enc = a.uns["encoding_gene"]
    rna = np.full((query.n_obs, len(proteins)), np.nan, dtype=np.float32)
    for j, p in enumerate(proteins):
        g = enc.get(p, "")
        if g and g in query.var_names:
            c = np.asarray(Xq[:, query.var_names.get_loc(g)].todense()).ravel()
            rna[:, j] = np.log1p(c / np.maximum(lib, 1) * 1e4)

    preds = {
        "totalvi": totalvi,
        "knn_mean": knn_prot,
        "state_mean": lookup(state_mean, true_state),
        "state_mean_pred": lookup(state_mean, conf["pred_state"]),
        "type_mean": lookup(type_mean, true_type),
        "rna": rna,
    }
    out = ad.AnnData(X=query.obsm["protein_clr"][proteins].to_numpy().astype(np.float32),
                     obs=query.obs[["sample", "donor", "stratum", "cell_type", "cluster_number",
                                    "cluster_name", "CTAP", "tissue_type"]].copy(),
                     var=pd.DataFrame(index=pd.Index(proteins, name="protein")))
    for k, v in conf.items():
        out.obs[k] = v
    for k, v in preds.items():
        out.obsm[k] = pd.DataFrame(np.asarray(v, dtype=np.float32), index=out.obs_names, columns=proteins)
    out.obsm["totalvi_sd"] = pd.DataFrame(totalvi_sd, index=out.obs_names, columns=proteins)
    out.obsm["knn_sd"] = pd.DataFrame(knn_sd, index=out.obs_names, columns=proteins)
    out.obsm["latent"] = q_lat.astype(np.float32)
    out.uns["fold"] = args.fold
    out.uns["scheme"] = args.scheme
    out.uns["transform_batches"] = tb
    out.uns["standin_panel"] = bool(a.uns.get("standin_panel", False))
    out.uns["versions"] = {"scvi": str(scvi.__version__), "torch": str(torch.__version__),
                           "anndata": str(ad.__version__), "cuda": str(torch.cuda.is_available())}
    out.uns["n_train_cells"] = int(ref.n_obs)
    out.uns["n_train_donors"] = int(ref.obs.donor.nunique())
    out.uns["epochs"] = {"reference": int(hist["elbo_train"].notna().sum()) if "elbo_train" in hist else -1,
                         "query": len(vq.history["elbo_train"])}
    out.uns["run"] = run
    out.uns["ref_model_from"] = args.ref_model_from
    if thin_report is not None:
        out.uns["thinning"] = {k: (float(v) if isinstance(v, (int, float, np.floating, np.integer)) else str(v))
                               for k, v in thin_report.items()}
    out.uns["args"] = json.dumps(vars(args))
    out.write_h5ad(os.path.join(out_dir, "predictions.h5ad"))
    log(f"wrote {out_dir}/predictions.h5ad")


if __name__ == "__main__":
    main()
