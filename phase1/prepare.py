"""Phase 1, step 1: restrict the reference to the Xenium panel and define donor splits.

    python phase1/prepare.py --ref /path/amp_ra_synovium_citeseq_2023-03-12.h5ad \
        --panel slideA/gene_panel.json slideB/gene_panel.json --out work/

Writes, under --out:
    ref_panel.h5ad         raw counts for panel genes; obsm protein_counts and protein_clr
                           for the usable antibodies; obs with donor and stratum
    splits_donor_k5.csv    one row per sample with its test fold (stratified by CTAP) and
                           role (test_fold, or train_only_OA: OA donors never enter a test fold)
    splits_lo_ctap.csv     leave one CTAP out folds
    panel_report.json      panel genes found and missing, encoding genes in the panel

Reads X in row chunks, so peak memory stays near the size of the panel matrix.
--standin-top N replaces the panel with the N most detected genes; use it only to
smoke test the pipeline before the real panel file is in hand.
"""
import argparse
import json
import os
import sys

import h5py
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from synatlas import io, splits  # noqa: E402
from synatlas.proteins import (COMET_OVERLAP, ENCODING_GENE, MOSTLY_INTRACELLULAR,  # noqa: E402
                               short_name, usable_proteins)  # noqa: E402

OBS_KEEP = ["sample", "cell_type", "cluster_number", "cluster_name", "subject_id", "CTAP",
            "tissue_type", "sequencing_pool", "pipeline_date"]


def most_detected(path, n):
    with h5py.File(path, "r") as f:
        n_cols = f["X"].attrs["shape"][1]
        ind = f["X"]["indices"]
        counts = np.zeros(n_cols, dtype=np.int64)
        step = 100_000_000
        for a in range(0, ind.shape[0], step):
            counts += np.bincount(ind[a:a + step], minlength=n_cols)
    return np.argsort(-counts)[:n]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", required=True)
    ap.add_argument("--panel", nargs="+",
                    help="Xenium gene_panel.json, 10x panel CSV, or one gene per line; with several "
                         "files (one per slide) the genes common to all of them are used")
    ap.add_argument("--standin-top", type=int, help="smoke test only: use the N most detected genes")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--min-eta2", type=float, default=0.2)
    ap.add_argument("--extra-proteins", nargs="*", default=[],
                    help="more antibodies to keep below the eta^2 cut; the COMET overlap "
                         "proteins (including CD56/NCAM) are always kept")
    ap.add_argument("--oa", choices=["train", "exclude", "test"], default="train",
                    help="OA donors: train only (default), excluded, or dealt into test folds")
    ap.add_argument("--subsample", type=float, default=1.0,
                    help="keep this fraction of cells per sample (smoke tests)")
    args = ap.parse_args()
    if bool(args.panel) == bool(args.standin_top):
        ap.error("give exactly one of --panel or --standin-top")
    os.makedirs(args.out, exist_ok=True)

    obs, var_names = io.read_obs_var(args.ref)
    report = {}
    if args.panel:
        panels = {p: io.read_panel(p) for p in args.panel}
        common = set.intersection(*(set(g) for g in panels.values()))
        panel = [g for g in next(iter(panels.values())) if g in common]
        not_shared = {os.path.abspath(p): sorted(set(g) - common) for p, g in panels.items()}
        for p, g in panels.items():
            print(f"{p}: {len(g)} genes, {len(not_shared[os.path.abspath(p)])} not on every panel")
        found, src, missing = io.match_panel(panel, var_names)
        col_idx = var_names.get_indexer(found)
        renamed = {p: r for p, r in zip(src, found) if p != r}
        report.update(panel_file=", ".join(os.path.abspath(p) for p in args.panel),
                      panel_files=[os.path.abspath(p) for p in args.panel],
                      genes_not_on_every_panel=not_shared, n_panel=len(panel),
                      n_found=len(found), matched_by_old_symbol=renamed, missing=missing,
                      standin=False)
        print(f"{len(renamed)} matched by old symbol; missing {len(missing)}: {missing}")
    else:
        col_idx = np.sort(most_detected(args.ref, args.standin_top))
        found = var_names[col_idx].tolist()
        report.update(panel_file=None, n_panel=args.standin_top, n_found=len(found),
                      missing=[], standin=True)
    print(f"panel genes in reference: {len(found)}")

    with h5py.File(args.ref, "r") as f:
        import anndata as ad
        pqc = ad.io.read_elem(f["uns/protein_qc"])
    prots = usable_proteins(pqc, args.min_eta2, list(COMET_OVERLAP) + args.extra_proteins)
    print(f"usable proteins: {len(prots)}")
    enc = {p: ENCODING_GENE[p] for p in prots}
    report["proteins"] = [{"protein": p, "short_name": short_name(p), "gene": g, "gene_in_panel": g in found if g else False,
                           "eta2": float(pqc.set_index("protein").loc[p, "eta2_77clusters"]),
                           "mostly_intracellular": p in MOSTLY_INTRACELLULAR,
                           "comet_overlap": p in COMET_OVERLAP} for p, g in enc.items()]

    # donor table and splits are defined on the full reference, before any subsampling
    samples = splits.sample_table(obs)
    kf = splits.donor_kfold(samples, n_folds=args.n_folds, seed=args.seed, oa=args.oa)
    lo = splits.leave_one_ctap_out(samples, oa=args.oa)
    kf.to_csv(os.path.join(args.out, f"splits_donor_k{args.n_folds}.csv"), index=False)
    lo.to_csv(os.path.join(args.out, "splits_lo_ctap.csv"), index=False)
    print(kf.groupby(["fold", "stratum"]).donor.nunique().unstack(fill_value=0))
    print(kf.groupby("role").agg(samples=("sample", "size"), donors=("donor", "nunique"),
                                  cells=("n_cells", "sum")))
    report["oa"] = args.oa
    report["oa_samples"] = kf.loc[kf.stratum.eq("OA"), "sample"].tolist()

    print("reading panel columns of X ...")
    X = io.read_csr_columns(args.ref, col_idx)
    short = [short_name(p) for p in prots]
    assert len(set(short)) == len(short)
    pc = io.read_obsm_frame(args.ref, "protein_counts")[prots].set_axis(short, axis=1)
    clr = io.read_obsm_frame(args.ref, "protein_clr")[prots].set_axis(short, axis=1)

    keep = np.ones(len(obs), dtype=bool)
    if args.subsample < 1.0:
        rng = np.random.default_rng(args.seed)
        keep = rng.random(len(obs)) < args.subsample

    o = obs[OBS_KEEP].copy()
    d = samples.set_index("sample")
    o["donor"] = o["sample"].astype(str).map(d["donor"]).astype("category")
    o["stratum"] = o["sample"].astype(str).map(d["stratum"]).astype("category")
    import anndata as ad
    a = ad.AnnData(X=X[keep], obs=o.loc[keep],
                   var=pd.DataFrame(index=pd.Index(found, name="gene")))
    a.obsm["protein_counts"] = pc.loc[keep].astype(np.float32)
    a.obsm["protein_clr"] = clr.loc[keep].astype(np.float32)
    a.uns["encoding_gene"] = {short_name(p): (g or "") for p, g in enc.items()}
    a.uns["protein_full_name"] = {short_name(p): p for p in prots}
    a.uns["standin_panel"] = bool(report["standin"])
    out = os.path.join(args.out, "ref_panel.h5ad")
    a.write_h5ad(out)
    report["n_cells"] = int(a.n_obs)
    with open(os.path.join(args.out, "panel_report.json"), "w") as f:
        json.dump(report, f, indent=1)
    print(a)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
