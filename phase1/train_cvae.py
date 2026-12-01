"""Stage A of the imputation model: train the conditional VAE (synatlas/cvae.py) on one fold's
training donors (clean CITE-seq, no simulator), stop on its inner validation donors, and predict
the held out donors from RNA alone.

    python phase1/train_cvae.py --work work/ --scheme donor_k5 --fold 0 --run-name cvae

Reads, under --work: ref_panel.h5ad and splits_<scheme>_inner.csv (phase1/prepare.py and
phase1/prepare_cvae.py), and the fold's depth factors (each cell's, from its own ADT background,
held out cells included) and backgrounds: with --background fixed cvae_folds_<scheme>/fold<k>_depth.csv.gz
and fold<k>_background.csv (phase1/prepare_cvae_folds.py), with --background learned cvae_depth.csv.gz
and cvae_bg_init.csv. Writes <work>/<scheme>_<run-name>/fold<k>/:
    predictions.h5ad  train_fold.py's layout (X = measured CLR protein of the held out cells, the same
                      obs and cell order): obsm cvae (median of x over S prior draws), cvae_q05 and
                      cvae_q95; the count checks against each cell's measured ADT, from predictive
                      counts NB(ell (bg + x_s), theta): cvae_pit (randomized PIT), cvae_in90 (inside the
                      90% interval), cvae_width90 and cvae_crps; obs cvae_pred_ll (prior predictive log
                      likelihood), cvae_elbo (helper sees ADT) and cvae_iw_ll (importance weighted)
    history.csv       per epoch: training loss and its parts, and the inner validation donors'
                      importance weighted log likelihood (the stopping criterion, K fixed helper
                      draws), prior predictive log likelihood (S fixed prior draws) and ELBO
    model.pt          the chosen epoch's weights and settings
    gap.json          held out donors' three estimates (importance weighted, the reference; prior
                      draws; ELBO), coverage, the epoch kept, the share of negative own gene slopes on
                      held out and inner validation donors (the latter chooses lambda), sizes, runtime,
                      where batches were built (data_path; data_check_differences, the start check)
    own_slopes.csv    per protein with its own gene on the panel: the share of held out cells whose
                      prediction from RNA alone falls as the gene rises (before and after L_own)
    sample_scale.csv, ell_exponent.csv   with --sample-term: each training sample's log gamma (with its donor and
                      training cells; centered with --center-gamma), and each protein's depth exponent beta_i; tau is
                      in gap.json, and each epoch's in history.csv (with --center-gamma beside the raw g's mean and SD)
With --model-from RUN the model of work/<scheme>_<RUN>/fold<k>/ is loaded instead of trained, and
--thin-profile thins the held out RNA to a Xenium slide first (the degraded stress test).

--sample-term (the combined term, recorded on 2026-10-30): the readout's mean becomes ell bg + ell^beta_i gamma_s x,
one depth exponent per protein learned from 1 and one scale per training sample, log gamma_s ~ N(0, tau^2) with tau
learned (synatlas/cvae.py). Held out and inner validation donors' samples are new to the model, so their counts and
log likelihoods integrate gamma over N(0, tau^2); the predicted protein (obsm cvae) is x itself. A --model-from run
follows the loaded model. --center-gamma (with --sample-term; recorded on 2026-10-30, after d 20's inner checks):
log gamma_s = g_s - the mean of g over the training samples, the prior N(0, tau^2) on the centered values, so x
carries the level and tau the samples' spread; everything else as --sample-term.

--simulate (stage B's round 1, notes/stage_b_simulator.md, from 2026-11-24): trains on degraded RNA. It takes the two
slides' stage B profiles (phase1/xenium_profile.py --stage-b) and keeps only the training and inner validation cells, no
held out cell, so it needs --skip-held-out. Each slide's efficiency within matched types takes its AMP side from the
fold's training cells. The inner validation cells' RNA is one draw of the simulator, fixed for the run (seed + 1000 x
fold + 1), and stopping is scored on it. Every epoch then gives every training cell a fresh draw (one stream, seed +
1000 x fold + 2; synatlas/thin.py StageBDraw, each draw made on a worker thread while the epoch before trains, the
scales solved on --sim-threads threads). The jitter's SD is --sim-sigma, 0.22 as the note settles. Only the RNA
changes: the depth factors, backgrounds and protein counts are stage A's. history.csv adds each epoch's draw time, its
wait and the median kept total per slide. gap.json adds a simulate block: the profiles with their SHA256, the seeds, the
efficiency's spread, the stopping draw's and the first training draw's reports, and the batch check after the draws.
After training, the share of negative own gene slopes on the inner validation donors is taken at full depth, as stage
A's, with the share on the stopping draw beside it. --skip-held-out: no held out prediction, clean or thinned, and no
own_slopes.csv. The fold folder holds model.pt, history.csv, gap.json and, with the per sample term, sample_scale.csv
and ell_exponent.csv, and a finished fold is one with gap.json. Without these options every output is as before, bit
for bit.

--background fixed (the default since 2026-10-22, option (a)): the depth factors and the background per pool
and protein come from the fold's training cells (phase1/prepare_cvae_folds.py, <work>/cvae_folds_<scheme>/),
and the background is held fixed. --background learned: the design before, one depth factor and starting
background for all folds (cvae_depth.csv.gz, cvae_bg_init.csv) and a learned background; kept so earlier runs
can be repeated. A --model-from run follows the loaded model's choice. The starting weights follow --seed.
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from synatlas import cvae, io  # noqa: E402
from synatlas.splits import inner_masks  # noqa: E402

OBS = ["sample", "donor", "stratum", "cell_type", "cluster_number", "cluster_name", "CTAP", "tissue_type"]


def log(msg, t0=[time.time()]):
    print(f"[{time.time() - t0[0]:7.0f}s] {msg}", flush=True)


def pick_device(name):
    import torch
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def own_pairs(proteins, genes, encoding):
    """(protein index, gene index) for the proteins whose encoding gene is on the panel, matched as
    io.match_panel does (the current symbol, else its older one)."""
    pos = {g: j for j, g in enumerate(genes)}
    pairs = []
    for i, p in enumerate(proteins):
        g = encoding.get(p) or ""
        g = g if g in pos else io.OLD_SYMBOL.get(g, "")
        if g in pos:
            pairs.append((i, pos[g]))
    return pairs


def fold_folder(work, scheme, inner_split=""):
    """The per fold inputs of the fixed background (phase1/prepare_cvae_folds.py), checked against the split."""
    folder = os.path.join(work, f"cvae_folds_{scheme}")
    with open(os.path.join(folder, "report.json")) as f:
        made_from = json.load(f)["split"]
    split = os.path.basename(inner_split or f"splits_{scheme}_inner.csv")
    assert made_from == split, f"{folder} was made from {made_from}, not {split}"
    return folder


def fold_depth(work, scheme, fold, names, inner_split=""):
    """Each cell's depth factor against the fold's training cells' centers."""
    depth = pd.read_csv(os.path.join(fold_folder(work, scheme, inner_split), f"fold{fold}_depth.csv.gz"), index_col=0)
    depth.index = depth.index.astype(str)
    ell = depth.reindex(names)["ell"].to_numpy()
    assert np.isfinite(ell).all(), "cells without a depth factor"
    return ell


def load_inputs(work, scheme, inner_split="", fold=None, background="learned"):
    """What training reads from the work folder: the reference (ref_panel.h5ad), its proteins and genes,
    the inner validation split, each cell's depth factor, the backgrounds (fixed, from the fold's training
    cells, or the starting ones of the learned background), the pools and each cell's pool (an index into
    pools)."""
    import anndata as ad
    a = ad.read_h5ad(os.path.join(work, "ref_panel.h5ad"))
    proteins, genes = list(a.obsm["protein_counts"].columns), list(a.var_names)
    inner = pd.read_csv(inner_split or os.path.join(work, f"splits_{scheme}_inner.csv"))
    names = a.obs_names.astype(str)
    if background == "fixed":
        ell = fold_depth(work, scheme, fold, names, inner_split)
        bg_init = pd.read_csv(os.path.join(fold_folder(work, scheme, inner_split), f"fold{fold}_background.csv"),
                              index_col=0)
    else:
        depth = pd.read_csv(os.path.join(work, "cvae_depth.csv.gz"), index_col=0)
        depth.index = depth.index.astype(str)
        ell = depth.reindex(names)["ell"].to_numpy()
        assert np.isfinite(ell).all(), "cells without a depth factor"
        bg_init = pd.read_csv(os.path.join(work, "cvae_bg_init.csv"), index_col=0)
    bg_init.index = bg_init.index.astype(str)
    pools = list(bg_init.index)
    pool = a.obs["sequencing_pool"].astype(str).map({p: i for i, p in enumerate(pools)}).to_numpy()
    assert not np.isnan(pool.astype(float)).any(), "a pool without a starting background"
    return a, proteins, genes, inner, ell, bg_init, pools, pool


def prediction_adata(a, idx, proteins, p, ell):
    """train_fold.py's layout for the cells idx: X = measured CLR protein, the same obs and order, obsm with the
    predictions and count checks of cvae.predict (p), obs with the three log likelihood estimates and ell."""
    import anndata as ad
    q = a[idx]
    out = ad.AnnData(X=q.obsm["protein_clr"][proteins].to_numpy().astype(np.float32),
                     obs=q.obs[OBS].copy(), var=pd.DataFrame(index=pd.Index(proteins, name="protein")))
    for k, key in [("median", "cvae"), ("q05", "cvae_q05"), ("q95", "cvae_q95"), ("pit", "cvae_pit"),
                   ("in90", "cvae_in90"), ("width90", "cvae_width90"), ("crps", "cvae_crps")] + \
            ([("pit_null", "cvae_pit_null")] if "pit_null" in p else []):
        out.obsm[key] = pd.DataFrame(np.asarray(p[k], dtype=np.float32), index=out.obs_names, columns=proteins)
    for k in ["pred_ll", "elbo", "iw_ll"]:
        out.obs[f"cvae_{k}"] = np.asarray(p[k], dtype=np.float32)
    out.obs["cvae_ell"] = ell[idx].astype(np.float32)
    return out


def sha256(path):
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class StageB:
    """Stage B's round 1 in training (--simulate; notes/stage_b_simulator.md). data holds the training cells' rows
    (tr_rows, first) and the inner validation cells' (va_rows), no held out cell. The inner validation rows hold the
    stopping draw from construction on; before_epoch puts a fresh draw in the training rows; finish puts the full depth
    RNA back in both."""

    def __init__(self, args, X, A, ell, pool, sample_index, tr_idx, va_idx, cell_type, genes, dev):
        from synatlas import thin
        self.args = args
        self.profiles = [thin.load_stage_b_profile(p) for p in args.simulate]
        for p in self.profiles:
            assert p["genes"] == list(genes), f"stage B profile {p['name']}: not the reference's genes in its order"
        sub = np.concatenate([tr_idx, va_idx])
        self.X = X[sub]                                    # full depth counts; data copies them before any draw
        self.X.sum_duplicates()
        n_tr = len(tr_idx)
        self.split = int(self.X.indptr[n_tr])               # the training rows' entries come first
        self.tr_rows, self.va_rows = np.arange(n_tr), n_tr + np.arange(len(va_idx))
        self.data = cvae.Data(self.X, A[sub], ell[sub], pool[sub], dev, on_device=args.data_path == "device",
                              sample=None if sample_index is None else sample_index[sub])
        X_tr, X_va = self.X[:n_tr], self.X[n_tr:]
        self.eff = np.vstack([thin.stage_b_efficiency(p, X_tr, cell_type[tr_idx]) for p in self.profiles])
        seeds = {"stopping": args.seed + 1000 * args.fold + 1, "training": args.seed + 1000 * args.fold + 2}
        stop = thin.StageBDraw(X_va, cell_type[va_idx], self.profiles, self.eff, args.sim_sigma,
                               threads=args.sim_threads)
        kept, self.stop_report = stop.draw(np.random.default_rng(seeds["stopping"]))
        stop.close()
        self.data.set_counts(slice(self.split, None), kept)
        self.checks = [self.data.differences(self.data.check_batches)]
        self.draws = thin.EpochDraws(thin.StageBDraw(X_tr, cell_type[tr_idx], self.profiles, self.eff, args.sim_sigma,
                                                     threads=args.sim_threads), seeds["training"])
        self.reports = []
        self.info = {"profiles": [{"path": path, "name": p["name"], "sha256": sha256(path), "u": p["u"]}
                                  for path, p in zip(args.simulate, self.profiles)],
                     "sigma": args.sim_sigma, "seeds": seeds,
                     "efficiency_p5_p95": {p["name"]: [float(np.percentile(e, 5)), float(np.percentile(e, 95))]
                                           for p, e in zip(self.profiles, self.eff)},
                     "stopping_draw": self.stop_report}
        for p, e in zip(self.profiles, self.eff):
            log(f"stage B profile {p['name']}: u {p['u']:.4f}; efficiency within matched types (AMP side from the "
                f"fold's training cells) {np.percentile(e, 5):.2f} to {np.percentile(e, 95):.2f} of the median gene's "
                "(5th to 95th percentile)")
        log("stopping draw of the inner validation cells (fixed for the run): median kept total "
            + "; ".join(f"{s} {r['median_kept_all']:.0f} ({r['share_of_cells']:.1%} of cells)"
                        for s, r in self.stop_report["slides"].items())
            + f"; {self.stop_report['seconds']:.0f}s; batch check after it: {self.checks[0]} values differ")

    def before_epoch(self, epoch):
        kept, rep = self.draws.get(epoch)
        self.data.set_counts(slice(0, self.split), kept)
        if epoch == 0:
            self.checks.append(self.data.differences(self.data.check_batches))
        self.reports.append(rep)
        return {"draw_seconds": rep["seconds"], "draw_wait_seconds": rep["wait_seconds"],
                **{f"draw_median_kept_{s}": r["median_kept_all"] for s, r in rep["slides"].items()}}

    def finish(self, model, pairs):
        """Stops the draws; returns the share of negative own gene slopes on the stopping draw, then puts the full
        depth RNA back."""
        self.draws.close()
        share = cvae.own_slope_share(model, self.data, self.va_rows, pairs, seed=[self.args.seed, self.args.fold])
        self.data.set_counts(slice(0, None), self.X.data)
        sec = [r["seconds"] for r in self.reports]
        wait = [r["wait_seconds"] for r in self.reports]
        self.info.update({"training_draws": len(self.reports),
                          "first_training_draw": self.reports[0] if self.reports else None,
                          "median_draw_seconds": float(np.median(sec)) if sec else None,
                          "median_wait_seconds": float(np.median(wait)) if wait else None,
                          "batch_check_differences_after_draws": self.checks})
        return share


def write_without_held_out(args, run, out_dir, model, data, pairs, hist, donors, tr_idx, va_idx, te_idx, train_seconds,
                           dev, stage_b, fit_va):
    """--skip-held-out: gap.json without any held out number. The share of negative own gene slopes on the inner
    validation donors is taken as with held out predictions, at full depth, with the stopping draw's beside it under
    --simulate."""
    import torch
    model.eval()
    share_stop = stage_b.finish(model, pairs) if stage_b is not None else None
    inner_share = cvae.own_slope_share(model, data, fit_va, pairs, seed=[args.seed, args.fold])
    h = pd.DataFrame(hist)
    gap = {"fold": args.fold, "run": run, "held_out": "skipped (--skip-held-out)", "held_out_cells": int(len(te_idx)),
           "n_iw": args.n_iw, "train_cells": int(len(tr_idx)), "inner_val_cells": int(len(va_idx)),
           "train_donors": len(donors["train"]), "inner_val_donors": len(donors["val"]),
           "test_donors": len(donors["test"]), "epochs": len(hist),
           "best_epoch": (int(h.loc[h.epoch >= args.warmup - 1, f"val_{args.stop_on}"].idxmax()) if len(h) else None),
           "stop_on": args.stop_on, "train_seconds": round(train_seconds, 1),
           "inner_share_negative_own_slope": inner_share,
           **({"inner_share_negative_own_slope_stopping_draw": share_stop} if stage_b is not None else {}),
           "device": str(dev), "background": args.background, "data_path": "device" if data.on_device else "host",
           "data_check_differences": data.check_differences,
           **({"sample_term": True, "training_samples": model.n_samples, "tau": float(model.tau())} if model.n_samples else {}),
           **({"center_gamma": True} if model.center_gamma else {}),
           **({"simulate": stage_b.info} if stage_b is not None else {}),
           "versions": {"torch": str(torch.__version__), "device": str(dev)}}
    with open(os.path.join(out_dir, "gap.json"), "w") as f:
        json.dump(gap, f, indent=1)
    log(f"held out: skipped (--skip-held-out); inner validation negative own gene slopes {inner_share:.3f} at full "
        f"depth" + (f", {share_stop:.3f} on the stopping draw" if share_stop is not None else "")
        + f"; epoch kept {gap['best_epoch']}")
    log(f"wrote {out_dir}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", required=True)
    ap.add_argument("--scheme", default="donor_k5")
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--run-name", default="cvae")
    ap.add_argument("--d", type=int, default=16)
    ap.add_argument("--width", type=int, default=256)
    ap.add_argument("--dec-width", type=int, default=128)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--max-epochs", type=int, default=200)
    ap.add_argument("--warmup", type=int, default=20, help="epochs over which beta ramps from 0 to 1")
    ap.add_argument("--patience", type=int, default=15)
    ap.add_argument("--s-stop", type=int, default=32, help="prior draws per inner validation cell (logged)")
    ap.add_argument("--stop-on", choices=["iw_ll", "pred_ll"], default="iw_ll",
                    help="stopping criterion on the inner validation donors (default: importance weighted)")
    ap.add_argument("--s-pred", type=int, default=100, help="prior draws per held out cell for predictions")
    ap.add_argument("--n-iw", type=int, default=32,
                    help="helper draws (K) for the importance weighted log likelihood: stopping, and the "
                         "reference among the three estimates")
    ap.add_argument("--hybrid", type=float, default=None, metavar="ALPHA",
                    help="Sohn et al. hybrid objective, off by default; use only if the held out checks, which "
                         "draw from the prior (coverage, PIT), fall short of the training fit")
    ap.add_argument("--lambda-own", type=float, default=0.0, help="weight of L_own (0 = off)")
    ap.add_argument("--own-k", type=int, default=8, help="proteins per batch in L_own (scaled by 39 / k)")
    ap.add_argument("--seed", type=int, default=0, help="also sets the starting weights")
    ap.add_argument("--background", choices=["fixed", "learned"], default="fixed",
                    help="fixed: per fold depth and background from the training cells, held fixed (default); "
                         "learned: the earlier design, kept to repeat earlier runs")
    ap.add_argument("--sample-term", action="store_true",
                    help="the combined term (from 2026-10-30): mean ell bg + ell^beta_i gamma_s x, with a depth exponent "
                         "per protein and a scale per training sample, log gamma_s ~ N(0, tau^2), tau learned")
    ap.add_argument("--tau-init", type=float, default=0.1, help="tau's starting value (with --sample-term)")
    ap.add_argument("--center-gamma", action="store_true",
                    help="with --sample-term: center the training samples' log gamma on their mean (from 2026-10-30, "
                         "after d 20's inner checks), so x carries the level and tau the samples' spread")
    ap.add_argument("--device", default="auto", help="auto, cuda, mps or cpu (Mac runs are for debugging)")
    ap.add_argument("--data-path", choices=["device", "host"], default="device",
                    help="device: the reference copied to the device once and each batch built there (the default "
                         "since 2026-10-26); host: each batch built on the CPU, as every run before. Both give the "
                         "same bits, which each run checks at the start (cvae.Data)")
    ap.add_argument("--inner-split", default="", help="default: <work>/splits_<scheme>_inner.csv")
    ap.add_argument("--model-from", default="", help="load work/<scheme>_<this>/fold<k>/model.pt, no training")
    ap.add_argument("--thin-profile", default="", help="Xenium profile .npz: thin the held out RNA first")
    ap.add_argument("--simulate", nargs="+", default=[], metavar="PROFILE",
                    help="stage B's round 1: train on RNA degraded to these slides' stage B profiles "
                         "(xenium_profile.py --stage-b), a fresh draw every epoch; needs --skip-held-out")
    ap.add_argument("--sim-sigma", type=float, default=None,
                    help="the simulator's jitter SD on the log scale (default 0.22, notes/stage_b_simulator.md)")
    ap.add_argument("--sim-threads", type=int, default=4, help="threads for the simulator's scales (the same bits)")
    ap.add_argument("--skip-held-out", action="store_true",
                    help="predict no held out cell: model.pt, history.csv and gap.json only (stage B's round 1)")
    ap.add_argument("--subsample-train", type=float, default=1.0, help="debugging: keep this share of training cells")
    ap.add_argument("--max-test-cells", type=int, default=0, help="debugging: predict at most this many held out cells")
    ap.add_argument("--overwrite", action="store_true", help="replace a finished run in the same folder")
    args = ap.parse_args()
    args.inner_split, args.thin_profile = io.in_work(args.inner_split, args.work), io.in_work(args.thin_profile, args.work)
    if args.center_gamma and not args.sample_term:
        raise SystemExit("--center-gamma centers the per sample term's log gamma: give it with --sample-term")
    if args.simulate:
        from synatlas.thin import STAGE_B_SIGMA
        args.simulate = [io.in_work(p, args.work) for p in args.simulate]
        args.sim_sigma = STAGE_B_SIGMA if args.sim_sigma is None else args.sim_sigma
        if args.model_from or args.thin_profile:
            raise SystemExit("--simulate trains on degraded RNA: give it without --model-from and --thin-profile")
        if not args.skip_held_out:
            raise SystemExit("--simulate (stage B's round 1) predicts no held out cell (notes/stage_b_simulator.md): "
                             "give --skip-held-out")
    elif args.sim_sigma is not None:
        raise SystemExit("--sim-sigma sets the simulator's jitter: give it with --simulate")
    if args.skip_held_out and args.thin_profile:
        raise SystemExit("--thin-profile predicts the held out cells: it cannot skip them")

    import anndata as ad
    import torch
    torch.set_float32_matmul_precision("high")
    dev = pick_device(args.device)
    run = f"{args.scheme}_{args.run_name}"
    out_dir = os.path.join(args.work, run, f"fold{args.fold}")
    finished = ["predictions.h5ad"] + (["gap.json"] if args.skip_held_out else [])
    if any(os.path.exists(os.path.join(out_dir, f)) for f in finished) and not args.overwrite:
        raise SystemExit(f"{out_dir} already holds a finished run; give another --run-name, or --overwrite to replace it")
    os.makedirs(out_dir, exist_ok=True)
    log(f"torch {torch.__version__}, device {dev}; writing {out_dir}")

    if args.model_from:      # a loaded model keeps the background and depth factors it was trained with
        cfg = torch.load(os.path.join(args.work, f"{args.scheme}_{args.model_from}", f"fold{args.fold}", "model.pt"),
                         map_location="cpu", weights_only=False)["config"]
        args.background = "fixed" if cfg.get("fixed_bg") else "learned"
    a, proteins, genes, inner, ell, bg_init, pools, pool = load_inputs(args.work, args.scheme, args.inner_split,
                                                                        args.fold, args.background)
    log(f"background {args.background}" + (f" (per fold inputs: {fold_folder(args.work, args.scheme, args.inner_split)})"
                                           if args.background == "fixed" else ""))
    tr, va, te = inner_masks(a.obs["sample"], inner, args.fold)
    donors = {k: set(a.obs.loc[m, "donor"]) for k, m in [("train", tr), ("val", va), ("test", te)]}
    assert not (donors["train"] & donors["test"] or donors["val"] & donors["test"] or donors["train"] & donors["val"]), \
        "donor leak across train, inner validation and test"
    rng = np.random.default_rng(args.seed)
    tr_idx, va_idx, te_idx = (np.flatnonzero(m) for m in (tr, va, te))
    if args.subsample_train < 1:
        tr_idx = np.sort(rng.choice(tr_idx, int(len(tr_idx) * args.subsample_train), replace=False))
        va_idx = np.sort(rng.choice(va_idx, int(len(va_idx) * args.subsample_train), replace=False))
    if args.max_test_cells and len(te_idx) > args.max_test_cells:
        te_idx = np.sort(rng.choice(te_idx, args.max_test_cells, replace=False))
    log(f"fold {args.fold}: train {len(tr_idx):,} cells / {len(donors['train'])} donors; inner validation "
        f"{len(va_idx):,} / {len(donors['val'])}; held out {len(te_idx):,} / {len(donors['test'])}; "
        f"{len(genes)} genes, {len(proteins)} proteins, {len(pools)} pools")
    # the per sample term: one gamma per training sample; every other cell's sample is new to the model (-1)
    sample_name = a.obs["sample"].astype(str).to_numpy()
    train_samples = sorted(set(sample_name[tr_idx])) if args.sample_term and not args.model_from else []
    sample_index = (pd.Series(np.arange(len(train_samples)), index=train_samples).reindex(sample_name)
                    .fillna(-1).to_numpy(dtype=np.int64) if train_samples else None)

    X = a.X.tocsr().astype(np.float32)
    A = a.obsm["protein_counts"][proteins].to_numpy(dtype=np.float32)
    thin_report = None
    if args.thin_profile:
        # stress test: no training, so only the held out cells are kept, their RNA thinned
        assert args.model_from, "--thin-profile predicts with a trained model: give --model-from"
        from synatlas.thin import load_profile, thin_to_profile
        prof = load_profile(args.thin_profile)
        Xt, thin_report = thin_to_profile(X[te_idx], genes, prof, np.random.default_rng(args.seed + 1000 * args.fold))
        data = cvae.Data(Xt, A[te_idx], ell[te_idx], pool[te_idx], dev, on_device=args.data_path == "device")
        log(f"thinned held out RNA to {prof['name']}: median counts {thin_report['median_counts_before']:.0f} -> "
            f"{thin_report['median_counts_after']:.0f} (target {thin_report['target_median_counts']:.0f})")
    elif args.simulate:
        stage_b = StageB(args, X, A, ell, pool, sample_index, tr_idx, va_idx,
                         a.obs["cell_type"].astype(str).to_numpy(), genes, dev)
        data, X = stage_b.data, None                       # stage B keeps its own copy of the rows it needs
    else:
        data = cvae.Data(X, A, ell, pool, dev, on_device=args.data_path == "device", sample=sample_index)
    # the training and inner validation cells' rows in data: stage B's data holds only these, training rows first
    fit_tr, fit_va = (stage_b.tr_rows, stage_b.va_rows) if args.simulate else (tr_idx, va_idx)
    log(f"batches: {data.path()}")
    rows = np.arange(len(te_idx)) if args.thin_profile else te_idx      # held out cells' rows in data
    pairs = own_pairs(proteins, genes, dict(a.uns["encoding_gene"]))
    log(f"{len(pairs)} proteins with their own gene on the panel (L_own)")

    t0 = time.time()
    hist = []
    if args.model_from:
        model, ck = cvae.load(os.path.join(args.work, f"{args.scheme}_{args.model_from}", f"fold{args.fold}", "model.pt"))
        model = model.to(dev)
        log(f"model loaded from {args.model_from} (epoch {ck.get('best_epoch')})")
    else:
        bg0 = bg_init[proteins].to_numpy(dtype=np.float32)
        unit = cvae.protein_unit(A[tr_idx], ell[tr_idx], bg0[pool[tr_idx]])      # training cells only
        torch.manual_seed(args.seed)                                             # the starting weights
        model = cvae.CVAE(len(genes), len(proteins), len(pools), d=args.d, width=args.width,
                          dec_width=args.dec_width, dropout=args.dropout, bg_init=bg0, x_scale=unit,
                          fixed_bg=args.background == "fixed", n_samples=len(train_samples),
                          tau_init=args.tau_init, center_gamma=args.center_gamma).to(dev)
        log("protein units (95th percentile of background corrected counts): median "
            f"{np.median(unit):.1f}, range {unit.min():.1f} to {unit.max():.1f}")
        if train_samples:
            log(f"per sample term: {len(train_samples)} training samples, tau from {args.tau_init}"
                + ("; log gamma centered on the training samples" if args.center_gamma else ""))
        state, hist = cvae.fit(model, data, fit_tr, fit_va, lr=args.lr, batch_size=args.batch_size,
                               max_epochs=args.max_epochs, warmup=args.warmup, patience=args.patience,
                               s_stop=args.s_stop, n_iw=args.n_iw, stop_on=args.stop_on, hybrid=args.hybrid,
                               lambda_own=args.lambda_own, own_pairs=pairs, own_k=args.own_k, seed=args.seed,
                               log=log, before_epoch=stage_b.before_epoch if args.simulate else None)
        model.load_state_dict(state)
        # pools never seen in training keep the median background of the seen ones
        seen = np.unique(pool[tr_idx])
        unseen = np.setdiff1d(np.arange(len(pools)), seen)
        if len(unseen) and args.background == "learned":       # a fixed background is set for every pool
            with torch.no_grad():
                med = torch.nn.functional.softplus(model.bg_raw[seen]).median(0).values
                model.bg_raw[unseen] = cvae.inv_softplus(med).to(dev)
            log(f"pools unseen in training, given the median background: {[pools[i] for i in unseen]}")
        h = pd.DataFrame(hist)
        best_epoch = int(h.loc[h.epoch >= args.warmup - 1, f"val_{args.stop_on}"].idxmax()) if len(h) else -1
        cvae.save(model, os.path.join(out_dir, "model.pt"),
                  {"proteins": proteins, "genes": genes, "pools": pools, "best_epoch": best_epoch,
                   "args": vars(args), **({"samples": train_samples} if train_samples else {})})
        h.to_csv(os.path.join(out_dir, "history.csv"), index=False)
        if train_samples:
            obs_tr = a.obs.iloc[tr_idx]
            pd.DataFrame({"sample": train_samples,
                          "donor": obs_tr.groupby(obs_tr["sample"].astype(str), observed=True)["donor"].first()
                                   .astype(str).reindex(train_samples).to_numpy(),
                          "training_cells": pd.Series(sample_name[tr_idx]).value_counts().reindex(train_samples).to_numpy(),
                          "log_gamma": model.sample_log_gamma().detach().cpu().numpy()}).to_csv(
                os.path.join(out_dir, "sample_scale.csv"), index=False)
            pd.DataFrame({"protein": proteins, "ell_exponent": model.ell_exponent.detach().cpu().numpy()}).to_csv(
                os.path.join(out_dir, "ell_exponent.csv"), index=False)
            lg = model.sample_log_gamma().detach()
            log(f"per sample term: tau {float(model.tau()):.3f}; log gamma over the training samples "
                f"{float(lg.min()):+.3f} to {float(lg.max()):+.3f}"
                + (f" (centered; the raw g's mean {float(model.log_gamma.mean()):+.3f})" if model.center_gamma else "")
                + "; depth exponents median "
                f"{float(model.ell_exponent.median()):.3f}, range {float(model.ell_exponent.min()):.3f} to "
                f"{float(model.ell_exponent.max()):.3f}")
    train_seconds = time.time() - t0
    if args.skip_held_out:
        write_without_held_out(args, run, out_dir, model, data, pairs, hist, donors, tr_idx, va_idx, te_idx,
                               train_seconds, dev, stage_b if args.simulate else None, fit_va)
        return

    t1 = time.time()
    p = cvae.predict(model, data, rows, S=args.s_pred, seed=args.seed, n_iw=args.n_iw)
    log(f"predicted {len(te_idx):,} held out cells in {time.time() - t1:.0f}s")

    out = prediction_adata(a, te_idx, proteins, p, ell)

    # L_own check: the share of held out cells whose prediction from RNA alone falls as its own gene rises
    model.eval()
    sl = rows if len(rows) <= 20000 else np.sort(rng.choice(rows, 20000, replace=False))
    slopes = []
    for b in cvae.batches(sl, 2048):
        u = data.get(b)[0]
        slopes.append(model.own_slopes(u, pairs).detach().cpu().numpy())
    slopes = np.concatenate(slopes)
    own = pd.DataFrame({"protein": [proteins[i] for i, _ in pairs], "gene": [genes[g] for _, g in pairs],
                        "share_negative": (slopes < 0).mean(0), "median_slope": np.median(slopes, 0)})
    own.to_csv(os.path.join(out_dir, "own_slopes.csv"), index=False)
    # the same share on the inner validation donors, which choose lambda (the held out share is for reporting);
    # computed after everything above, so it changes no prediction or held out number, and with its own
    # generator, so phase1/inner_checks.py gives the same share from model.pt
    inner_share = (None if args.thin_profile else
                   cvae.own_slope_share(model, data, va_idx, pairs, seed=[args.seed, args.fold]))

    gap = {"fold": args.fold, "run": run, "held_out_cells": int(len(te_idx)),
           "held_out_pred_ll": float(np.mean(p["pred_ll"])), "held_out_elbo": float(np.mean(p["elbo"])),
           "held_out_iw_ll": float(np.mean(p["iw_ll"])), "s_pred": args.s_pred, "n_iw": args.n_iw,
           "train_cells": int(len(tr_idx)), "inner_val_cells": int(len(va_idx)),
           "train_donors": len(donors["train"]), "inner_val_donors": len(donors["val"]),
           "test_donors": len(donors["test"]), "epochs": len(hist),
           "best_epoch": (int(pd.DataFrame(hist).loc[lambda d: d.epoch >= args.warmup - 1, f"val_{args.stop_on}"].idxmax())
                          if hist else None), "stop_on": args.stop_on,
           "train_seconds": round(train_seconds, 1), "predict_seconds": round(time.time() - t1, 1),
           "share_negative_own_slope": float((slopes < 0).mean()), "inner_share_negative_own_slope": inner_share,
           "device": str(dev), "background": args.background, "data_path": "device" if data.on_device else "host",
           "data_check_differences": data.check_differences,
           **({"sample_term": True, "training_samples": model.n_samples, "tau": float(model.tau())} if model.n_samples else {}),
           **({"center_gamma": True} if model.center_gamma else {}),
           "coverage90": float(np.mean(p["in90"])), "mean_crps": float(np.mean(p["crps"]))}
    with open(os.path.join(out_dir, "gap.json"), "w") as f:
        json.dump(gap, f, indent=1)
    out.uns.update({"fold": args.fold, "scheme": args.scheme, "run": run, "args": json.dumps(vars(args)),
                    "versions": {"torch": str(torch.__version__), "anndata": str(ad.__version__), "device": str(dev)},
                    "gap": json.dumps(gap)})
    if thin_report is not None:
        out.uns["thinning"] = {k: (float(v) if isinstance(v, (int, float, np.floating, np.integer)) else str(v))
                               for k, v in thin_report.items()}
    out.write_h5ad(os.path.join(out_dir, "predictions.h5ad"))
    log(f"held out: prior predictive log likelihood {gap['held_out_pred_ll']:.2f}, ELBO {gap['held_out_elbo']:.2f}, "
        f"importance weighted {gap['held_out_iw_ll']:.2f}; 90% count coverage {gap['coverage90']:.3f}; "
        f"negative own gene slopes {gap['share_negative_own_slope']:.3f}"
        + (f" (inner validation {inner_share:.3f})" if inner_share is not None else ""))
    log(f"wrote {out_dir}")


if __name__ == "__main__":
    main()
