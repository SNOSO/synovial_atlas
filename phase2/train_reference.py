"""Phase 2, step 1: train one totalVI reference on every AMP donor (all 82 samples,
OA included), restricted to the Xenium panel genes, for mapping the PsA slides.

    python phase2/train_reference.py --work work/ --out work/phase2/reference

Uses work/ref_panel.h5ad from phase1/prepare.py, so the genes and the 46 proteins are
exactly those of the Phase 1 benchmark, with the same architecture and batch key.
Writes to --out:
    model_ref/            the trained model (scArches ready)
    reference_cells.h5ad  every reference cell's latent coordinates, cell state and
                          cell type labels and measured CLR protein, for neighbor transfer
    proteins.json         protein order, batch key and the training batches
    history.csv           training curves (check with phase1/convergence.py logic)
"""
import argparse
import json
import os
import sys
import time
import uuid

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def log(msg, t0=[time.time()]):
    print(f"[{time.time() - t0[0]:7.0f}s] {msg}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True, help="folder with ref_panel.h5ad")
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch-key", default="sequencing_pool")
    # 300: in Phase 1 fold 2, 300 epochs converged (100 had not quite) and raised within cell
    # type accuracy in endothelial and B cells without lowering it elsewhere
    ap.add_argument("--max-epochs", type=int, default=300)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--n-latent", type=int, default=20)
    ap.add_argument("--subsample", type=float, default=1.0, help="fraction of cells (smoke tests only)")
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

    ref = ad.read_h5ad(os.path.join(args.work, "ref_panel.h5ad"))
    if args.subsample < 1:
        keep = np.random.default_rng(args.seed).random(ref.n_obs) < args.subsample
        ref = ref[keep].copy()
    ref.obs[args.batch_key] = ref.obs[args.batch_key].astype(str)
    proteins = list(ref.obsm["protein_counts"].columns)
    log(f"reference: {ref.n_obs:,} cells, {ref.obs.donor.nunique()} donors, {ref.n_vars} genes, "
        f"{len(proteins)} proteins")

    scvi.model.TOTALVI.setup_anndata(ref, protein_expression_obsm_key="protein_counts",
                                     batch_key=args.batch_key)
    model = scvi.model.TOTALVI(ref, n_latent=args.n_latent, latent_distribution="normal",
                               use_layer_norm="both", use_batch_norm="none",
                               n_layers_decoder=2, n_layers_encoder=2)
    model.train(max_epochs=args.max_epochs, batch_size=args.batch_size, early_stopping=True,
                accelerator=args.accelerator)
    model.save(os.path.join(args.out, "model_ref"), overwrite=True)
    hist = pd.concat({k: v.iloc[:, 0] for k, v in model.history.items()}, axis=1)
    pd.concat({"reference": hist}).to_csv(os.path.join(args.out, "history.csv"))
    log(f"trained {len(model.history['elbo_train'])} epochs")

    # one ID per training run, stored with the latent coordinates and in proteins.json, so a
    # mapping job can tell if the reference folder was rewritten by another run meanwhile
    run_id = uuid.uuid4().hex
    cells = ad.AnnData(obs=ref.obs[["sample", "donor", "cell_type", "cluster_number", "cluster_name",
                                    "CTAP", args.batch_key]].copy())
    cells.uns["reference_run_id"] = run_id
    cells.obsm["latent"] = model.get_latent_representation(ref).astype(np.float32)
    cells.obsm["protein_clr"] = ref.obsm["protein_clr"][proteins].astype(np.float32)
    cells.write_h5ad(os.path.join(args.out, "reference_cells.h5ad"))
    meta = {"proteins": proteins, "batch_key": args.batch_key,
            "train_batches": ref.obs[args.batch_key].value_counts().index.tolist(),
            "encoding_gene": dict(ref.uns.get("encoding_gene", {})),
            "n_cells": int(ref.n_obs), "n_donors": int(ref.obs.donor.nunique()),
            "epochs": len(model.history["elbo_train"]), "max_epochs": args.max_epochs,
            "scvi": str(scvi.__version__), "seed": args.seed, "reference_run_id": run_id,
            "slurm_job": os.environ.get("SLURM_JOB_ID", "")}
    with open(os.path.join(args.out, "proteins.json"), "w") as f:
        json.dump(meta, f, indent=1)
    log(f"wrote {args.out}")


if __name__ == "__main__":
    main()
