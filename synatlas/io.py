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
    if not genes:
        raise ValueError(f"no gene targets read from {path}")
    return list(dict.fromkeys(genes))


# Current HGNC symbols used by Xenium panels -> the older symbols in the AMP reference
# (its 33,538 genes are Cell Ranger's GRCh38 3.0.0 reference, not 2020-A). Used only when the
# current symbol is absent.
OLD_SYMBOL = {
    "CCN1": "CYR61", "CCN2": "CTGF", "CCN3": "NOV", "CCN4": "WISP1", "CCN5": "WISP2",
    "MRTFA": "MKL1", "MRTFB": "MKL2", "SEPTIN5": "SEPT5", "SEPTIN6": "SEPT6", "SEPTIN9": "SEPT9",
    "NIBAN1": "FAM129A", "CBLIF": "GIF", "ECRG4": "C2orf40", "RO60": "TROVE2", "TAFA4": "FAM19A4",
    "TAFA5": "FAM19A5", "TASOR": "FAM208A", "TASOR2": "FAM208B", "LRATD2": "FAM84B",
    "PACC1": "TMEM206", "PRXL2A": "FAM213A", "POGLUT2": "KDELC1", "ITPRID2": "SSFA2",
    "MTRES1": "C6orf203", "EZHIP": "CXorf67", "SHFL": "C19orf66", "EEF1AKNMT": "METTL13",
    "ATPSCKMT": "FAM173B", "PWWP3A": "MUM1", "TSBP1": "C6orf10", "NOTCH2NLA": "NOTCH2NL",
}


def in_work(path, work):
    """A file argument as given if it exists; otherwise the same file name inside the work folder,
    when it is there. Job arguments then need not expand $WORK at submission, and an argument whose
    $WORK expanded empty (/splits_donor_k5_inner.csv) still finds its file, with a note."""
    if not path or os.path.exists(path):
        return path
    alt = os.path.join(work, os.path.basename(path))
    if os.path.exists(alt):
        if os.path.dirname(path):
            print(f"note: {path} not found; using {alt}", flush=True)
        return alt
    return path


def match_panel(panel, var_names):
    """Map panel symbols onto reference genes. Returns (reference names, panel names
    they came from, panel names not found)."""
    have = set(var_names)
    ref, src, missing = [], [], []
    for g in panel:
        hit = g if g in have else OLD_SYMBOL.get(g) if OLD_SYMBOL.get(g) in have else None
        if hit is None or hit in ref:
            if hit is None:
                missing.append(g)
            continue
        ref.append(hit)
        src.append(g)
    return ref, src, missing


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


def read_xenium_genes(h5_path, genes):
    """Counts of the listed genes for every cell of a Xenium cell_feature_matrix.h5 (cells x genes, indexed
    by cell_id; genes off the panel are skipped) and each cell's total over all gene features."""
    with h5py.File(h5_path, "r") as f:
        m = f["matrix"]
        names = np.array([x.decode() for x in m["features/name"][:]])
        is_gene = np.array([x.decode() for x in m["features/feature_type"][:]]) == "Gene Expression"
        cells = np.array([x.decode() for x in m["barcodes"][:]])
        X = sp.csc_matrix((m["data"][:], m["indices"][:], m["indptr"][:]), shape=tuple(m["shape"][:])).tocsr()
    have = [g for g in genes if (is_gene & (names == g)).any()]
    rows = [int(np.flatnonzero(is_gene & (names == g))[0]) for g in have]
    counts = pd.DataFrame(X[rows].T.toarray().astype(np.int32), index=pd.Index(cells, name="cell_id"), columns=have)
    total = pd.Series(np.asarray(X[np.flatnonzero(is_gene)].sum(axis=0)).ravel(), index=counts.index, name="total_counts")
    return counts, total
