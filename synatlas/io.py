"""Reading the reference h5ad and the Xenium gene panel."""
import json
import os

import h5py
import numpy as np
import pandas as pd
import scipy.sparse as sp


def read_panel(path):
    """Gene symbols from a Xenium panel file.

    Accepts the gene_panel.json shipped in a Xenium output bundle, the panel
    metadata CSV from 10x (a 'Gene' or 'gene_name' column), or plain text with one
    symbol per line. Negative controls and blank codewords are dropped.
    """
    ext = os.path.splitext(path)[1].lower()
    if ext == ".json":
        with open(path) as f:
            j = json.load(f)
        targets = j["payload"]["targets"]
        genes = []
        for t in targets:
            info = t.get("type", {})
            if info.get("descriptor", "gene") != "gene":
                continue
            data = info.get("data", {})
            genes.append(data.get("name") or data.get("id"))
    elif ext in (".csv", ".tsv"):
        df = pd.read_csv(path, sep="," if ext == ".csv" else "\t")
        col = next((c for c in df.columns if c.lower() in ("gene", "gene_name", "name", "gene name")), None)
        if col is None:
            raise ValueError(f"no gene column in {path}: {list(df.columns)}")
        genes = df[col].astype(str).tolist()
    else:
        with open(path) as f:
            genes = [ln.strip() for ln in f if ln.strip() and not ln.startswith("#")]
    bad = ("NegControl", "BLANK", "Unassigned", "Deprecated", "Intergenic")
    genes = [g for g in genes if g and not g.startswith(bad)]
    return list(dict.fromkeys(genes))


def read_obs_var(path):
    import anndata as ad
    a = ad.read_h5ad(path, backed="r")
    obs, var_names = a.obs.copy(), a.var_names.copy()
    a.file.close()
    return obs, var_names


def read_obsm_frame(path, key):
    import anndata as ad
    with h5py.File(path, "r") as f:
        return ad.io.read_elem(f[f"obsm/{key}"])


def read_csr_columns(path, col_idx, chunk_rows=20_000, verbose=True):
    """Rows of X restricted to col_idx, read in chunks so the full 33K gene matrix is
    never held in memory. X must be stored as CSR."""
    col_idx = np.asarray(col_idx)
    with h5py.File(path, "r") as f:
        X = f["X"]
        enc = X.attrs.get("encoding-type")
        if enc != "csr_matrix":
            raise ValueError(f"X must be CSR, found {enc}")
        n_rows, n_cols = X.attrs["shape"]
        remap = np.full(n_cols, -1, dtype=np.int64)
        remap[col_idx] = np.arange(len(col_idx))
        indptr = X["indptr"][:]
        parts = []
        for start in range(0, n_rows, chunk_rows):
            stop = min(start + chunk_rows, n_rows)
            a, b = indptr[start], indptr[stop]
            idx = remap[X["indices"][a:b]]
            dat = X["data"][a:b]
            keep = idx >= 0
            row_counts = np.diff(indptr[start:stop + 1])
            rows = np.repeat(np.arange(stop - start), row_counts)[keep]
            parts.append(sp.csr_matrix((dat[keep], (rows, idx[keep])),
                                       shape=(stop - start, len(col_idx)), dtype=np.float32))
            if verbose and (start // chunk_rows) % 5 == 0:
                print(f"  rows {stop:,}/{n_rows:,}", flush=True)
    return sp.vstack(parts, format="csr")
