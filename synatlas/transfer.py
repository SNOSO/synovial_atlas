"""Reference to query transfer shared by phase 1 (held out donors) and phase 2 (Xenium):
protein imputation from a mapped totalVI model, and neighbor based label transfer,
confidence and neighbor mean protein in the totalVI latent space."""
import numpy as np


def impute_protein(model, adata, transform_batches, n_samples, n_proteins):
    """Posterior mean and SD of log1p protein (foreground) for every cell of adata, as if
    measured in each of transform_batches (averaged). Returns two (cells, proteins) arrays."""
    _, samp = model.get_normalized_expression(adata, n_samples=n_samples, return_mean=False,
                                              transform_batch=transform_batches,
                                              gene_list=[adata.var_names[0]], return_numpy=True)
    samp = np.asarray(samp, dtype=np.float32)
    if samp.ndim == 2:  # n_samples == 1
        samp = samp[None]
    elif samp.shape[0] == adata.n_obs:  # scvi returns (cells, proteins, samples)
        samp = np.moveaxis(samp, -1, 0)
    assert samp.shape[1:] == (adata.n_obs, n_proteins), samp.shape
    samp = np.log1p(samp)  # (samples, cells, proteins)
    return samp.mean(0), samp.std(0)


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


