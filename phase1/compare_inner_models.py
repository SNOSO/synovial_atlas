"""Stage B's round 1 against stage A's model on the inner validation donors (notes/stage_b_simulator.md, "Scored on
the inner validation donors"; from 2026-11-24), from each fold's trained models (model.pt), with no retraining, no
held out donor and no totalVI.

    python phase1/compare_inner_models.py --work $WORK --run cvae_fixbg_combc_sim1_d24_w256_own0.1 \
        --reference cvae_fixbg_combc_d24_w256_own0.1 --profiles profile_100153F1S.npz profile_PSRGEN_051_023PA4.npz

For each fold, both runs' fold models predict the fold's inner validation donors (the runs' inner split) from RNA alone,
as train_cvae.py predicts (S prior draws from each model's seed). They predict at full depth, and thinned to each slide
with the stress test's recipe: synatlas/thin.py's thin_to_profile with stage A's profiles, each slide on its own
generator seeded seed + 1000 x fold + 3, one thinning per fold and slide, fed to both models.

Checks come first, and no score is computed unless they pass:
  - the run's gap.json in each fold: the sample term and its centering set, the training samples and tau reported, the
    simulator's block present, and no held out prediction (--skip-held-out, and no predictions.h5ad in the folder);
  - one simulator in every fold: each gap.json's stage B profiles (name and SHA256) and sigma are the same
    (simulator_settings; added on 2026-12-01 after the user's review);
  - the two runs' settings agree apart from the simulator's (model.pt's args);
  - the reference run's full depth predictions, made again by this code, equal its stored inner_predictions.h5ad entry
    by entry (the stored outputs and the three log likelihood estimates).
A failed gap.json or simulator check stops the script on every device; on cuda so does any other failed check. On
other devices (Mac debugging) the settings and the entry by entry check are reported, not enforced: the Mac's
arithmetic differs from Alpine's, and a debugging run's settings differ.

Then goal 1's statistic for the three comparisons, the run minus the reference on the same cells: per cell type, the
difference in median within cell type Spearman over the proteins expressed in the type on these cells (the type's mean
CLR at or above the protein's overall mean, as evaluate.py), and the median over the six types with its 90% donor
bootstrap interval (metrics.pooled_median_difference_bootstrap: 1,000 draws, donors resampled once per draw across
types, the same draws for the three comparisons). The folds' cells are pooled, so a donor inner in two folds is one
donor with both folds' cells. A comparison reads "above 0" when its interval's lower end is above 0, "below 0" when its
upper end is below 0, and "no clear difference" otherwise.

Writes, per fold, <work>/<scheme>_<run>/fold<k>/inner_compare.h5ad (X = measured CLR protein; obsm the six medians
<model>_<depth>), and to --out (results/phase1_cvae/inner_compare_<run>/): comparisons.csv (one row per comparison),
by_type.csv (the per type differences and intervals), thinning.csv (each fold and slide's thinning report),
checks.json (with the agreed simulator), summary.json (with stage A's profiles' paths and SHA256, and round 1's
simulator) and log.txt (labelled Mac debugging off cuda).
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
from synatlas import cvae, io  # noqa: E402
from synatlas import metrics as M  # noqa: E402
from synatlas.splits import inner_masks  # noqa: E402
from synatlas.thin import load_profile, thin_to_profile  # noqa: E402
import inner_checks as I  # noqa: E402
import train_cvae as T  # noqa: E402

STORED = [("median", "cvae"), ("q05", "cvae_q05"), ("q95", "cvae_q95"), ("pit", "cvae_pit"), ("in90", "cvae_in90"),
          ("width90", "cvae_width90"), ("crps", "cvae_crps")]
STORED_OBS = [("pred_ll", "cvae_pred_ll"), ("elbo", "cvae_elbo"), ("iw_ll", "cvae_iw_ll")]
# model.pt arguments that may differ between the run and the reference: the simulator's and where or how it ran
MAY_DIFFER = {"run_name", "simulate", "sim_sigma", "sim_threads", "skip_held_out", "device", "data_path", "overwrite",
              "work"}
lines = []


def log(s):
    T.log(s)
    lines.append(s)


def reproduce(p, stored):
    """Per stored output (obsm and the three log likelihoods in obs): its entries, how many come out identical, and
    the largest difference."""
    out = {}
    pairs = [(k, np.asarray(stored.obsm[key], dtype=np.float32)) for k, key in STORED] + \
        [(k, stored.obs[key].to_numpy(dtype=np.float32)) for k, key in STORED_OBS]
    for k, old in pairs:
        new = np.asarray(p[k], dtype=np.float32)
        same = (new == old) | (np.isnan(new) & np.isnan(old))
        diff = np.abs(new.astype(np.float64) - old)
        out[k] = {"entries": int(same.size), "identical": int(same.sum()),
                  "max_abs_diff": float(np.nanmax(diff)) if np.isfinite(diff).any() else 0.0}
    return out


def gap_problems(gap, fold_dir):
    """What the run's gap.json lacks for round 1's scoring (empty when nothing)."""
    out = []
    if not gap.get("sample_term"):
        out.append("the sample term is not set")
    if not gap.get("center_gamma"):
        out.append("the centering is not set")
    if not gap.get("training_samples"):
        out.append("no training samples reported")
    if gap.get("tau") is None:
        out.append("tau not reported")
    if "simulate" not in gap:
        out.append("no simulator block")
    if not str(gap.get("held_out", "")).startswith("skipped"):
        out.append("held out predictions were not skipped")
    if os.path.exists(os.path.join(fold_dir, "predictions.h5ad")):
        out.append("the folder holds a predictions.h5ad")
    return out


def simulator_settings(gaps):
    """Round 1's simulator as each fold's gap.json records it (its simulate block): the stage B profiles, by name and
    SHA256 in their order, and sigma must be the same in every fold. gaps: fold -> gap.json. Returns the agreed
    settings (None if they don't agree) and the problems. A fold without the block is left to gap_problems. The seeds
    are not compared: they differ by fold on purpose, and the run's seed is checked against stage A's with the other
    settings. Sigma is read from the runs, not fixed here, since the profile job recomputes its rule on Alpine."""
    found, problems = {}, []
    for k, gap in gaps.items():
        sim = gap.get("simulate")
        if not sim:
            continue
        profiles = tuple((p.get("name"), p.get("sha256")) for p in sim.get("profiles") or [])
        if sim.get("sigma") is None or not profiles or any(h is None for _, h in profiles):
            problems.append(f"fold {k}: the simulator block lacks sigma or a profile's sha256")
            continue
        found.setdefault((profiles, float(sim["sigma"])), []).append(k)
    if len(found) > 1:
        problems.append("the folds' simulators differ: " + "; ".join(
            f"fold {', '.join(map(str, ks))} with sigma {s:g} and profiles "
            + ", ".join(f"{n} {h[:12]}" for n, h in prof) for (prof, s), ks in found.items()))
    if problems or not found:
        return None, problems
    (profiles, sigma), ks = next(iter(found.items()))
    return {"profiles": [{"name": n, "sha256": h} for n, h in profiles], "sigma": sigma, "folds": ks}, []


def setting_differences(a, b):
    """model.pt arguments that differ between the run (a) and the reference (b), other than MAY_DIFFER."""
    defaults = {"simulate": [], "sim_sigma": None, "sim_threads": 4, "skip_held_out": False}
    keys = (set(a) | set(b)) - MAY_DIFFER
    return {k: [a.get(k, defaults.get(k)), b.get(k, defaults.get(k))] for k in sorted(keys)
            if a.get(k, defaults.get(k)) != b.get(k, defaults.get(k))}


def reading(lo, hi):
    return "above 0" if lo > 0 else ("below 0" if hi < 0 else "no clear difference")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", required=True)
    ap.add_argument("--scheme", default="donor_k5")
    ap.add_argument("--run", required=True,
                    help="stage B's round 1 run (work/<scheme>_<run>/), trained with --simulate")
    ap.add_argument("--reference", default="cvae_fixbg_combc_d24_w256_own0.1", help="stage A's run")
    ap.add_argument("--profiles", nargs="+", default=["profile_100153F1S.npz", "profile_PSRGEN_051_023PA4.npz"],
                    help="stage A's profiles, the stress test's (thin_to_profile)")
    ap.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--seed", type=int, default=0, help="the thinning's base: seed + 1000 x fold + 3")
    ap.add_argument("--s-pred", type=int, default=100, help="prior draws per cell, as for held out donors")
    ap.add_argument("--n-iw", type=int, default=32, help="helper draws of the reference's check, as inner_checks.py")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--min-cells", type=int, default=50)
    ap.add_argument("--device", default="auto", help="auto, cuda, mps or cpu (Mac runs are for debugging)")
    ap.add_argument("--data-path", choices=["device", "host"], default="device")
    ap.add_argument("--max-cells", type=int, default=0,
                    help="debugging: at most this many inner cells per fold (the reference's check then compares the "
                         "stored rows of those cells, whose draws differ)")
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    import anndata as ad
    import torch
    torch.set_float32_matmul_precision("high")
    dev = T.pick_device(args.device)
    strict = dev.type == "cuda"
    lines.append(("Alpine" if strict else "Mac debugging") + f": phase1/compare_inner_models.py, device {dev}; "
                 "inner validation donors only, no held out donor and no totalVI (notes/stage_b_simulator.md)")
    run_dir, ref_dir = (os.path.join(args.work, f"{args.scheme}_{r}") for r in (args.run, args.reference))
    out = args.out or os.path.join(os.path.dirname(HERE), "results", "phase1_cvae", f"inner_compare_{args.run}")
    os.makedirs(out, exist_ok=True)
    profile_paths = [io.in_work(p, args.work) for p in args.profiles]
    profiles = [load_profile(p) for p in profile_paths]
    slides = [p["name"] for p in profiles]

    # checks that need no prediction: gap.json, the simulator and the settings
    checks = {"strict": strict, "folds": {}}
    problems = []
    cks, gaps = {}, {}
    for k in args.folds:
        paths = {r: os.path.join(d, f"fold{k}", "model.pt") for r, d in [("run", run_dir), ("reference", ref_dir)]}
        missing = [p for p in paths.values() if not os.path.exists(p)]
        if missing:
            raise SystemExit(f"fold {k}: no model.pt at {missing}")
        cks[k] = {r: cvae.load(p) for r, p in paths.items()}
        with open(os.path.join(run_dir, f"fold{k}", "gap.json")) as f:
            gap = gaps[k] = json.load(f)
        gp = gap_problems(gap, os.path.join(run_dir, f"fold{k}"))
        sd = setting_differences(cks[k]["run"][1]["args"], cks[k]["reference"][1]["args"])
        checks["folds"][k] = {"gap_problems": gp, "setting_differences": sd, "best_epoch": gap.get("best_epoch"),
                              "tau": gap.get("tau"), "training_samples": gap.get("training_samples")}
        log(f"fold {k}: the run's gap.json " + ("as round 1 needs" if not gp else "LACKS: " + "; ".join(gp))
            + f" (epoch kept {gap.get('best_epoch')}, tau {gap.get('tau')}, {gap.get('training_samples')} training "
            "samples); settings " + ("the same apart from the simulator's" if not sd else f"DIFFER: {sd}"))
        problems += [f"fold {k}: {p}" for p in gp] + ([f"fold {k}: settings differ {sd}"] if sd and strict else [])
    simulator, sim_problems = simulator_settings(gaps)          # stops the script on every device, as gap.json's
    checks["simulator"] = simulator
    if simulator:
        log(f"round 1's simulator, the same in every fold: sigma {simulator['sigma']:g}; stage B profiles "
            + ", ".join(f"{p['name']} (SHA256 {p['sha256'][:12]})" for p in simulator["profiles"]))
    problems += sim_problems
    if problems:
        raise SystemExit("checks failed, nothing scored: " + "; ".join(problems))

    ck0 = cks[args.folds[0]]["reference"][1]
    split = ck0["args"].get("inner_split") or ""
    if split and not os.path.exists(split):
        split = io.in_work(os.path.basename(split), args.work)
    for k in args.folds:
        for r in ("run", "reference"):
            assert (cks[k][r][1]["args"].get("inner_split") or "") == (ck0["args"].get("inner_split") or ""), \
                f"fold {k}: the {r} run used another inner split"
    a, proteins, genes, inner, ell, _, pools, pool = T.load_inputs(args.work, args.scheme, split, args.folds[0],
                                                                    "fixed")
    X = a.X.tocsr().astype(np.float32)
    A = a.obsm["protein_counts"][proteins].to_numpy(dtype=np.float32)
    clr = a.obsm["protein_clr"][proteins].to_numpy().astype(np.float32)
    data = cvae.Data(X, A, ell, pool, dev, on_device=args.data_path == "device")
    log(f"{args.run} against {args.reference}: folds {args.folds}; batches: {data.path()}")

    names = [f"{m}_{d}" for m in ("run", "reference") for d in ["full"] + [f"thin_{s}" for s in slides]]
    parts, thin_rows = [], []
    for k in args.folds:
        t0 = time.time()
        models = {}
        for r in ("run", "reference"):
            model, ck = cks[k][r]
            assert (ck["proteins"], ck["genes"], ck["pools"]) == (proteins, genes, pools), \
                f"fold {k}: the {r} model was trained on other proteins, genes or pools than the work folder holds"
            assert ck["config"].get("fixed_bg"), f"fold {k}: the {r} model has no fixed background"
            models[r] = (model.to(dev).eval(), int(ck["args"].get("seed", 0)))
        ell = T.fold_depth(args.work, args.scheme, k, a.obs_names.astype(str), split)     # the fold's depth factors
        data.ell = ell.astype(np.float32)
        tr, va, te = inner_masks(a.obs["sample"], inner, k)
        va_idx = np.flatnonzero(va)
        assert not te[va_idx].any() and not tr[va_idx].any(), f"fold {k}: inner rows among other roles"
        stored = ad.read_h5ad(os.path.join(ref_dir, f"fold{k}", "inner_predictions.h5ad"))
        if args.max_cells and len(va_idx) > args.max_cells:
            va_idx = np.sort(np.random.default_rng([args.seed, k]).choice(va_idx, args.max_cells, replace=False))
            stored = stored[a.obs_names[va_idx].astype(str)]
        assert (stored.obs_names.astype(str) == a.obs_names[va_idx].astype(str)).all(), \
            f"fold {k}: the reference's inner_predictions.h5ad holds other cells"
        med = {}
        model, seed = models["reference"]
        p = cvae.predict(model, data, va_idx, S=args.s_pred, seed=seed, n_iw=args.n_iw)
        rep = reproduce(p, stored)
        same = sum(v["identical"] for v in rep.values()), sum(v["entries"] for v in rep.values())
        checks["folds"][k]["reference_full_depth"] = rep
        log(f"fold {k}: {len(va_idx):,} inner validation cells; the reference's full depth predictions made again: "
            f"identical in {same[0]:,} of {same[1]:,} stored entries"
            + "".join(f"; {o} {v['identical']:,} of {v['entries']:,} (largest difference {v['max_abs_diff']:.3g})"
                      for o, v in rep.items() if v["identical"] != v["entries"]))
        if strict and same[0] != same[1] and not args.max_cells:
            raise SystemExit(f"fold {k}: on cuda every stored entry of the reference's inner_predictions.h5ad must "
                             "come out identical; nothing scored")
        med["reference_full"] = p["median"]
        model, seed = models["run"]
        med["run_full"] = cvae.predict(model, data, va_idx, S=args.s_pred, seed=seed, calibrate=False)["median"]
        for prof in profiles:
            Xt, trep = thin_to_profile(X[va_idx], genes, prof, np.random.default_rng(args.seed + 1000 * k + 3))
            thin_rows.append({"fold": k, "slide": prof["name"], "seed": args.seed + 1000 * k + 3, **trep})
            dt = cvae.Data(Xt, A[va_idx], ell[va_idx], pool[va_idx], dev, on_device=args.data_path == "device")
            rows = np.arange(len(va_idx))
            for r in ("run", "reference"):
                model, seed = models[r]
                med[f"{r}_thin_{prof['name']}"] = cvae.predict(model, dt, rows, S=args.s_pred, seed=seed,
                                                               calibrate=False)["median"]
            log(f"fold {k}: thinned to {prof['name']}: median counts {trep['median_counts_before']:.0f} -> "
                f"{trep['median_counts_after']:.0f} (target {trep['target_median_counts']:.0f}), "
                f"{trep['frac_cells_capped']:.1%} of cells short of their target")
        obs = (a.obs.iloc[va_idx][["sample", "donor", "stratum", "cell_type"]].astype(str)
               .assign(fold=k, cell=a.obs_names[va_idx].astype(str)))
        fold_out = ad.AnnData(X=clr[va_idx], obs=obs.set_index(obs.cell.to_numpy() + f"-{k}"),
                              var=pd.DataFrame(index=pd.Index(proteins, name="protein")))
        for nm in names:
            fold_out.obsm[nm] = pd.DataFrame(np.asarray(med[nm], dtype=np.float32), index=fold_out.obs_names,
                                             columns=proteins)
        fold_out.uns.update({"fold": k, "run": f"{args.scheme}_{args.run}",
                             "reference": f"{args.scheme}_{args.reference}", "donors": "inner validation",
                             "s_pred": args.s_pred, "device": str(dev)})
        fold_out.write_h5ad(os.path.join(run_dir, f"fold{k}", "inner_compare.h5ad"))
        parts.append((obs, clr[va_idx], med))
        log(f"fold {k}: done in {time.time() - t0:.0f}s")

    obs = pd.concat([o for o, _, _ in parts], ignore_index=True)
    truth = np.concatenate([t for _, t, _ in parts]).astype(np.float64)
    preds = {nm: np.concatenate([np.asarray(m[nm], dtype=np.float64) for _, _, m in parts]) for nm in names}
    ct, donor = obs.cell_type.to_numpy(), obs.donor.to_numpy()
    expr = I.expressed_in_type(truth, ct, proteins)
    expressed = {(t, p) for t in expr.index for p in proteins if expr.loc[t, p]}
    log(f"pooled: {len(obs):,} cells, {obs[['donor', 'fold']].drop_duplicates().shape[0]} donor and fold entries from "
        f"{obs.donor.nunique()} donors; {len(expressed)} expressed pairs (cell type and protein) on these cells")
    rows, by_type = [], []
    for depth in [f"thin_{s}" for s in slides] + ["full"]:
        pooled, types = M.pooled_median_difference_bootstrap(
            truth, {"run": preds[f"run_{depth}"], "reference": preds[f"reference_{depth}"]}, ct, donor, proteins,
            expressed, "run", "reference", n_boot=args.n_boot, level=0.9, seed=0, min_cells=args.min_cells)
        rows.append({"comparison": depth, "run": args.run, "reference": args.reference, "point": pooled["point"],
                     "ci_lo": pooled["ci_lo"], "ci_hi": pooled["ci_hi"], "sd": pooled["sd"], "level": 0.9,
                     "n_boot": args.n_boot, "reading": reading(pooled["ci_lo"], pooled["ci_hi"]),
                     "cells": len(obs), "donors": int(obs.donor.nunique()), "folds": len(args.folds)})
        by_type.append(types.assign(comparison=depth))
        log(f"{depth}: run minus reference {pooled['point']:+.3f}, 90% interval {pooled['ci_lo']:+.3f} to "
            f"{pooled['ci_hi']:+.3f} ({rows[-1]['reading']}); by type "
            + ", ".join(f"{r.cell_type} {r.difference:+.3f}" for r in types.itertuples()))
    log("a lean: each model stopped on these donors, stage A on their full depth RNA and round 1 on its stopping draw, "
        "so each comparison leans a little toward the model that stopped on RNA like the RNA scored")
    pd.DataFrame(rows).to_csv(os.path.join(out, "comparisons.csv"), index=False)
    pd.concat(by_type, ignore_index=True).to_csv(os.path.join(out, "by_type.csv"), index=False)
    pd.DataFrame(thin_rows).to_csv(os.path.join(out, "thinning.csv"), index=False)
    with open(os.path.join(out, "checks.json"), "w") as f:
        json.dump(checks, f, indent=1, default=str)
    with open(os.path.join(out, "summary.json"), "w") as f:
        json.dump({"run": args.run, "reference": args.reference, "folds": args.folds, "device": str(dev),
                   "label": "Alpine" if strict else "Mac debugging",
                   "profiles": [{"path": p, "sha256": T.sha256(p)} for p in profile_paths],
                   "simulator": simulator,
                   "seeds": {"thinning": f"{args.seed} + 1000 x fold + 3", "bootstrap": 0}, "comparisons": rows,
                   "max_cells": args.max_cells, "s_pred": args.s_pred}, f, indent=1)
    with open(os.path.join(out, "log.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
