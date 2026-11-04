"""Conformal calibration of new donors' ranges (notes/conformal_calibration.md), from one run's trained models (no
retraining): split conformal on the randomized PIT under the model's own predictive distribution, with separate 5%
tails, one pair of cutoffs per cell type and protein, calibrated on the RA inner validation donors.

    python phase1/conformal_check.py --work work/phase1 --run cvae_fixbg_combc_d24_w256_own0.1 --stage contest
    python phase1/conformal_check.py --work work/phase1 --run cvae_fixbg_combc_d24_w256_own0.1 --stage heldout \
        --recorded <commit>

--stage contest reads only the inner validation donors. Per fold it predicts them again from RNA alone as
inner_checks.py did (the run's seed, S prior draws, the same batches), checks the stored outputs of
inner_predictions.h5ad entry by entry, and adds each cell and protein's exact randomized PIT (cvae.predict exact_pit,
under the predictive mixture of the same draws, so it reaches beyond the S count draws), also with every new sample's
tau scaled by the grid's factors. A pair calibrates on the RA inner donors with at least 20 cells of its type, as the
donor checks count them (OA donors are never test donors); every RA inner cell is scored. Each entry is calibrated on
all those donors but one and scored on the one left out, for every RA inner donor in turn:
    plain      cutoffs 0.05 and 0.95, no change
    pool       CDF pooling (Dunn, Wasserman and Ramdas, JASA 2023): per pair, the 5% and 95% quantiles of the
               calibration donors' PIT CDFs averaged with each donor weighted equally
    subsample  repeated subsampling (the same paper): per pair, B draws of one cell per calibration donor; a PIT is
               inside on each side when the conformal p-value averaged over the draws is at least 0.05, which comes to
               order statistics of the B draws' values pooled; it needs at least 20 calibration donors per 5% tail, and
               rounds with fewer are flagged
    tau        one factor c on tau for all pairs, cutoffs 0.05 and 0.95: the smallest c on the grid with the fewest
               expressed pairs below 85% over the calibration donors
Coverage is the share of a pair's exact PITs inside its cutoffs, over the cells pooled; a pair is expressed as in
inner_checks.py, from the RA inner cells' measured CLR (their number is reported). Items 1 to 4 per entry on the donors
left out: 1, expressed pairs below 85% (at most 10); 2, expressed pairs above 95% (at most 5); 3, unexpressed pairs
outside 85% to 95% (at most 4); 4, every fold's coverage within 85% to 95%. Beside them, for information: per pair
coverage weighted equally by donor (the left out donors with at least 20 cells of the type), each left out donor's
coverage over its expressed pairs, and plain under each measure (by interval, by exact PIT, by the stored PIT, and as
the recorded pass line scores it: items 1, 2 and 4 by interval, item 3 by the stored PIT) on the RA inner donors and on
all of them. Range widths, on --width-cells RA inner cells per cell type and fold: each entry's count interval, from
cutoffs calibrated on all RA inner donors, against plain's (cvae.mixture_quantile), the median ratio per pair. The
pick: among the entries that meet items 1 to 4, the narrowest median ratio over expressed pairs; if none meets them,
the fewest items failing, then the fewest expressed pairs outside 85% to 95%, then the width (so an entry that only
widens everything cannot win). Writes <out>/contest.csv (per entry and pair: coverage on the donors left out, the
shares below and above, donor weighted coverage, the width ratio), donors.csv (per entry and donor left out: coverage
over its expressed pairs), calibration.csv (each entry's cutoffs per pair from all RA inner donors) and summary.json
(the reproduction check, plain by measure, items per entry, the flags, the calibration donors per type counted by
entries, the rule, and by unique cells, the pick, tau's factors).

--stage heldout runs only with --recorded naming the commit that recorded the method, the pick and the held out pass
line: it must exist, be an ancestor of the code that runs, come after this note's commit (NOTE_COMMIT is its
ancestor) and add the line MARKER to README.md (asked of git; without git, as in Alpine's code pack, of
CODE_VERSION's conformal_records, the commits slurm/pack_code.sh finds the same way). Per fold, the held out donors
are predicted again as train_cvae.py predicted them, with the same check
against predictions.h5ad (values compared, no coverage), then the picked entry's cutoffs from <calibration>/
calibration.csv are applied to their exact PITs: per pair coverage, items 1 to 4 as above with expressed from the held
out cells' measured CLR (as goal3_report.py), plain's cutoffs under the same measure beside it, per pair coverage
weighted equally by donor, and each held out donor's coverage over its expressed pairs. Writes <out>/heldout.csv and
heldout_summary.json.
"""
import argparse
import json
import os
import subprocess
import sys
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
from synatlas import cvae, io  # noqa: E402
from synatlas.splits import inner_masks  # noqa: E402
import inner_checks as I  # noqa: E402
import train_cvae as T  # noqa: E402

LO, HI = 0.05, 0.95
TAU_GRID = (1.0, 1.2, 1.33, 1.5, 1.75, 2.0)
ENTRIES = ("plain", "pool", "subsample", "tau")
LIMITS = {"expressed_below_85": 10, "expressed_above_95": 5, "unexpressed_outside": 4}
MIN_CELLS = 20                                    # cells of a type for a donor to calibrate, as the donor checks
MIN_DONORS = 20                                   # calibration donors repeated subsampling needs per 5% tail
STORED = [("median", "cvae"), ("q05", "cvae_q05"), ("q95", "cvae_q95"), ("pit", "cvae_pit"), ("in90", "cvae_in90"),
          ("width90", "cvae_width90"), ("crps", "cvae_crps")]
TOP = 1 - 1e-12                                   # a cutoff at or above this leaves the upper side open
NOTE_COMMIT = "dcb9f55"                           # the commit of notes/conformal_calibration.md and this code
MARKER = "### Conformal calibration: recorded"    # the README.md line the recording commit adds (slurm/pack_code.sh too)
COLUMNS = ["entry", "cell_type", "protein", "expressed_in_type", "entries", "below", "above", "coverage"]


def recorded_commit(commit):
    """The held out stage's guard: the commit that recorded the method and the pass line exists, is an ancestor of the
    code that runs, comes after NOTE_COMMIT (an ancestor of it) and adds the line MARKER to README.md. git answers where
    the repository is (the Mac); in Alpine's code pack, which has no git, CODE_VERSION's conformal_records line does,
    the commits that slurm/pack_code.sh finds the same way (git log --ancestry-path NOTE_COMMIT..HEAD -- README.md,
    those whose README.md diff adds MARKER). Returns the full hash, or exits."""
    root = os.path.dirname(HERE)
    git = lambda *a: subprocess.run(["git", "-C", root, *a], capture_output=True, text=True)
    if not commit:
        raise SystemExit("--stage heldout runs once, after the method, the pick and the held out pass line are "
                         "recorded in the README: give that commit with --recorded")
    try:
        in_repo = git("rev-parse", "--is-inside-work-tree").returncode == 0
    except FileNotFoundError:
        in_repo = False
    if in_repo:
        r = git("rev-parse", "--verify", "--quiet", f"{commit}^{{commit}}")
        if r.returncode:
            raise SystemExit(f"--recorded {commit}: no such commit")
        full = r.stdout.strip()
        if git("merge-base", "--is-ancestor", full, "HEAD").returncode:
            raise SystemExit(f"--recorded {commit}: not an ancestor of HEAD")
        if git("merge-base", "--is-ancestor", NOTE_COMMIT, full).returncode:
            raise SystemExit(f"--recorded {commit}: it does not come after {NOTE_COMMIT}, the note's commit")
        if "README.md" not in git("show", "--name-only", "--format=", full).stdout.split("\n"):
            raise SystemExit(f"--recorded {commit}: it did not change README.md")
        added = git("show", "--format=", "--unified=0", full, "--", "README.md").stdout.split("\n")
        if "+" + MARKER not in added:
            raise SystemExit(f"--recorded {commit}: its README.md diff does not add the line {MARKER!r}")
        return full
    path = os.path.join(root, "CODE_VERSION")
    lines = open(path).read().splitlines() if os.path.exists(path) else []
    listed = next((ln.split()[1:] for ln in lines if ln.startswith("conformal_records")), None)
    if listed is None:
        raise SystemExit(f"--recorded {commit}: no git here and no conformal_records in {path}; repack the code with "
                         "slurm/pack_code.sh")
    match = [h for h in listed if h.startswith(commit)]
    if len(commit) < 7 or len(match) != 1:
        raise SystemExit(f"--recorded {commit}: not among the packed code's conformal records {listed}")
    return match[0]


def reproduce(p, stored):
    """Per stored output: its entries, how many come out identical, and the largest difference."""
    out = {}
    for k, key in STORED:
        new, old = np.asarray(p[k], dtype=np.float32), np.asarray(stored.obsm[key], dtype=np.float32)
        same = (new == old) | (np.isnan(new) & np.isnan(old))
        diff = np.abs(new.astype(np.float64) - old)
        out[k] = {"entries": int(same.size), "identical": int(same.sum()),
                  "max_abs_diff": float(np.nanmax(diff)) if np.isfinite(diff).any() else 0.0}
    return out


def cutoff_matrix(cal, col, cell_type, proteins):
    """A calibration.csv column per cell (its type's row) and protein: cells x proteins."""
    return cal[col].unstack().loc[np.asarray(cell_type), proteins].to_numpy(dtype=np.float64)


def pool_cutoffs(x, donor, lo=LO, hi=HI):
    """CDF pooling: the lo and hi quantiles of the donors' CDFs of x averaged with equal weights (donor: codes)."""
    _, inv, n = np.unique(donor, return_inverse=True, return_counts=True)
    o = np.argsort(x, kind="stable")
    xs, cw = x[o], np.cumsum((1.0 / (len(n) * n[inv]))[o])
    last = len(xs) - 1
    return xs[min(np.searchsorted(cw, lo), last)], xs[min(np.searchsorted(cw, hi), last)]


def subsample_cutoffs(x, donor, B, rng, side=LO):
    """Repeated subsampling: B draws of one value per donor. A level t is inside on the upper side when the conformal
    p-value (1 + #{draw's values >= t}) / (k + 1), averaged over the draws, is at least side, which holds for t up to
    the m-th largest of the B draws' values pooled, m = ceil(B (side (k + 1) - 1)); the lower side likewise. With
    k + 1 <= 1 / side every level is inside (infinite cutoffs)."""
    o = np.argsort(donor, kind="stable")
    _, start, n = np.unique(donor[o], return_index=True, return_counts=True)
    m = int(np.ceil(B * (side * (len(n) + 1) - 1) - 1e-9))
    if m <= 0:
        return -np.inf, np.inf
    pick = start[None, :] + np.floor(rng.random((B, len(n))) * n[None, :]).astype(np.int64)
    v = np.sort(x[o][pick].ravel())
    return v[m - 1], v[-m]


def pair_table(low, high, ct, types, proteins, expressed):
    """Per cell type and protein: entries, the shares below and above the cutoffs, coverage."""
    rows = []
    for t in types:
        m = ct == t
        for j, p in enumerate(proteins):
            b, a = float(low[m, j].mean()), float(high[m, j].mean())
            rows.append({"cell_type": t, "protein": p, "expressed_in_type": bool(expressed.loc[t, p]),
                         "entries": int(m.sum()), "below": b, "above": a, "coverage": 1.0 - b - a})
    return pd.DataFrame(rows)


def pass_items(tab, fold_coverage, tab3=None):
    """Items 1 to 4 (notes/conformal_calibration.md) from a pair table and each fold's coverage; tab3, when given,
    scores item 3 instead (the recorded pass line's stored PIT)."""
    e, cov = tab.expressed_in_type.to_numpy(dtype=bool), tab.coverage.to_numpy()
    t3 = tab if tab3 is None else tab3
    e3, cov3 = t3.expressed_in_type.to_numpy(dtype=bool), t3.coverage.to_numpy()
    n1, n2 = int((e & (cov < 0.85)).sum()), int((e & (cov > 0.95)).sum())
    n3 = int((~e3 & ((cov3 < 0.85) | (cov3 > 0.95))).sum())
    fc = np.asarray(list(fold_coverage.values()), dtype=np.float64)
    out = {"expressed_pairs": int(e.sum()), "expressed_below_85": n1, "expressed_above_95": n2,
           "unexpressed_pairs": int((~e3).sum()), "unexpressed_outside": n3, "fold_coverage": fold_coverage,
           "item1": n1 <= LIMITS["expressed_below_85"], "item2": n2 <= LIMITS["expressed_above_95"],
           "item3": n3 <= LIMITS["unexpressed_outside"], "item4": bool(((fc >= 0.85) & (fc <= 0.95)).all())}
    out["items_1_to_4"] = bool(out["item1"] and out["item2"] and out["item3"] and out["item4"])
    return out


def items_line(name, it):
    return (f"{name:<22} expressed below 85% {it['expressed_below_85']} of {it['expressed_pairs']} (at most 10), "
            f"above 95% {it['expressed_above_95']} (at most 5), unexpressed outside {it['unexpressed_outside']} of "
            f"{it['unexpressed_pairs']} (at most 4), folds {min(it['fold_coverage'].values()):.3f} to "
            f"{max(it['fold_coverage'].values()):.3f}; items 1 to 4 {'hold' if it['items_1_to_4'] else 'fail'}")


def by_donor(inside, ti, di, n_types, n_donors, expressed_rows, big):
    """From an inside indicator (entries x proteins): per pair coverage weighted equally over the donors with at least
    MIN_CELLS cells of the type (big: types x donors), and each donor's coverage over its expressed entries."""
    s = np.zeros((n_types, n_donors, inside.shape[1]))
    np.add.at(s, (ti, di), inside.astype(np.float64))
    n = np.zeros((n_types, n_donors))
    np.add.at(n, (ti, di), 1.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        per = s / n[..., None]
        weighted = np.nansum(np.where(big[..., None], per, 0.0), 1) / big.sum(1)[:, None]
    donor = np.array([inside[di == d][expressed_rows[di == d]].mean() for d in range(n_donors)])
    return weighted, donor


def spread(v):
    v = pd.Series(v).dropna()
    return {"donors": int(len(v)), "min": float(v.min()), "p10": float(v.quantile(0.1)), "median": float(v.median()),
            "share_below_0.80": float((v < 0.8).mean())}


def setup(args):
    import torch
    torch.set_float32_matmul_precision("high")
    dev = T.pick_device(args.device)
    run_dir = os.path.join(args.work, f"{args.scheme}_{args.run}")
    paths = {k: os.path.join(run_dir, f"fold{k}", "model.pt") for k in args.folds}
    missing = [k for k, p in paths.items() if not os.path.exists(p)]
    if missing:
        raise SystemExit(f"no model.pt for folds {missing} under {run_dir}")
    _, ck0 = cvae.load(paths[args.folds[0]])
    split = ck0["args"].get("inner_split") or ""
    if split and not os.path.exists(split):
        split = io.in_work(os.path.basename(split), args.work)
    fixed = bool(ck0["config"].get("fixed_bg"))
    a, proteins, genes, inner, ell, _, pools, pool = T.load_inputs(args.work, args.scheme, split, args.folds[0],
                                                                    "fixed" if fixed else "learned")
    data = cvae.Data(a.X.tocsr().astype(np.float32), a.obsm["protein_counts"][proteins].to_numpy(dtype=np.float32),
                     ell, pool, dev, on_device=args.data_path == "device")
    T.log(f"{args.run}: folds {args.folds}, device {dev}, split {split or 'default'}; batches: {data.path()}; "
          f"CDF threads {cvae.cdf_threads()}")
    return {"dev": dev, "run_dir": run_dir, "paths": paths, "split": split, "fixed": fixed, "a": a,
            "proteins": proteins, "genes": genes, "pools": pools, "inner": inner, "data": data}


def predict_fold(args, ctx, k, which, scales, width_cells=0):
    """One fold's inner (as inner_checks.py) or held out (as train_cvae.py) cells predicted again with exact PITs,
    checked against the stored file. Returns the obs, measured CLR, outputs, readout parts, theta, tau and the check."""
    import anndata as ad
    a, data = ctx["a"], ctx["data"]
    model, ck = cvae.load(ctx["paths"][k])
    model = model.to(ctx["dev"])
    assert (ck["proteins"], ck["genes"], ck["pools"]) == (ctx["proteins"], ctx["genes"], ctx["pools"]), \
        f"fold {k}: model.pt was trained on other proteins, genes or pools than the work folder holds"
    seed = int(ck["args"].get("seed", 0))
    if ctx["fixed"]:
        data.ell = T.fold_depth(args.work, args.scheme, k, a.obs_names.astype(str), ctx["split"]).astype(np.float32)
    tr, va, te = inner_masks(a.obs["sample"], ctx["inner"], k)
    if which == "inner":
        idx, S, name = np.flatnonzero(va), args.s_pred, "inner_predictions.h5ad"
    else:
        r = ck["args"]
        assert float(r.get("subsample_train", 1.0)) >= 1 and not r.get("max_test_cells") and not r.get("thin_profile"), \
            f"fold {k}: the held out cells were subsampled or thinned in training; this stage expects all of them"
        idx, S, name = np.flatnonzero(te), int(r.get("s_pred", 100)), "predictions.h5ad"
    stored = ad.read_h5ad(os.path.join(ctx["run_dir"], f"fold{k}", name))
    if args.max_cells and len(idx) > args.max_cells:          # debugging: the draws then differ from the stored ones
        idx = np.sort(np.random.default_rng([args.seed, k]).choice(idx, args.max_cells, replace=False))
        stored = stored[a.obs_names[idx].astype(str)]
    assert (stored.obs_names.astype(str) == a.obs_names[idx].astype(str)).all(), f"fold {k}: {name} holds other cells"
    obs = (a.obs.iloc[idx][["cell_type", "donor", "stratum", "sample"]].astype(str)
           .assign(fold=k, cell=a.obs_names[idx].astype(str)).reset_index(drop=True))
    mask = None
    if width_cells:
        rng = np.random.default_rng([args.seed, k, 7])
        mask = np.zeros(len(idx), dtype=bool)
        for t in sorted(set(obs.cell_type)):
            cand = np.flatnonzero((obs.cell_type.to_numpy() == t) & (obs.stratum.to_numpy() != "OA"))
            mask[rng.choice(cand, min(width_cells, len(cand)), replace=False)] = True
    t0 = time.time()
    p = cvae.predict(model, data, idx, S=S, seed=seed, n_iw=0, exact_pit=True, tau_scales=scales, parts_rows=mask)
    check = reproduce(p, stored)
    same = sum(v["identical"] for v in check.values()), sum(v["entries"] for v in check.values())
    T.log(f"fold {k}: {len(idx):,} {which} cells predicted again in {time.time() - t0:.0f}s; stored outputs identical in "
          f"{same[0]:,} of {same[1]:,} entries")
    theta, tau = model.theta().detach().cpu().numpy(), float(model.tau()) if model.n_samples else 0.0
    return obs, np.asarray(stored.X, dtype=np.float64), p, mask, theta, tau, check


def widths(parts, entries_levels, proteins):
    """Each entry's count interval on the width cells against plain's: per cell and protein the ratio of widths, from
    the predictive mixture's quantiles at the entry's levels (cvae.mixture_quantile). entries_levels: entry -> (tau
    factor, lower levels, upper levels), the levels cells x proteins."""
    bg, spec, g, theta, tau = parts["bg"], parts["spec"], parts["g"], parts["theta"], parts["tau"]

    def interval(c, lo, hi):
        mean = (bg[:, None, :] + spec * np.exp(c * tau[:, None] * g)[..., None]).transpose(1, 0, 2)
        lo_q = np.where(lo <= 0, 0.0, cvae.mixture_quantile(mean, theta, np.clip(lo, 0, TOP)))
        hi_q = cvae.mixture_quantile(mean, theta, np.where(hi >= TOP, HI, np.clip(hi, 0, TOP)))
        return np.where(hi >= TOP, np.inf, hi_q - lo_q)

    n = len(bg)
    plain = interval(1.0, np.full((n, len(proteins)), LO), np.full((n, len(proteins)), HI))
    return {e: interval(c, lo, hi) / np.maximum(plain, 1.0) for e, (c, lo, hi) in entries_levels.items()}


def plain_by_measure(obs, X, P0, SP, I90, proteins):
    """Plain (the model's own 90%) on all inner donors and on the RA ones, under each measure: by interval, by exact
    PIT, by the stored PIT, and on all of them as the recorded pass line scores it."""
    out = {}
    for pop, m in (("ra", obs.stratum.to_numpy() != "OA"), ("all", np.ones(len(obs), dtype=bool))):
        ct, fd = obs.cell_type.to_numpy()[m], obs.fold.to_numpy()[m]
        types, ex = sorted(set(ct)), I.expressed_in_type(X[m], ct, proteins)
        tabs, folds = {}, {}
        for name, inside, low, high in (("interval", I90[m], ~I90[m], np.zeros_like(I90[m])),
                                        ("exact_pit", None, P0[m] < LO, P0[m] > HI),
                                        ("stored_pit", None, SP[m] < LO, SP[m] > HI)):
            inside = ~low & ~high if inside is None else inside
            tabs[name] = pair_table(low, high, ct, types, proteins, ex)
            folds[name] = {int(k): float(inside[fd == k].mean()) for k in sorted(set(fd))}
        out[pop] = {name: pass_items(tabs[name], folds[name]) for name in tabs}
        if pop == "all":
            out[pop]["as_recorded"] = pass_items(tabs["interval"], folds["interval"], tab3=tabs["stored_pit"])
    return out


def contest(args, ctx):
    t_start = time.time()
    proteins, scales = ctx["proteins"], tuple(c for c in args.tau_grid if c != 1.0)
    parts, obs_l, X_l, P_l, check, taus = [], [], [], {c: [] for c in args.tau_grid}, {}, {}
    sp_l, i90_l = [], []
    for k in args.folds:
        obs, X, p, mask, theta, tau, check[k] = predict_fold(args, ctx, k, "inner", scales, args.width_cells)
        obs_l.append(obs), X_l.append(X), taus.update({k: tau})
        P_l[1.0].append(p["pit_exact"])
        for c in scales:
            P_l[c].append(p[f"pit_exact_c{c:g}"])
        sp_l.append(np.asarray(p["pit"], dtype=np.float64)), i90_l.append(np.asarray(p["in90"], dtype=bool))
        if mask is not None and mask.any():
            parts.append({"bg": p["parts_bg"].astype(np.float64), "spec": p["parts_spec"].astype(np.float64),
                          "g": p["parts_g"].astype(np.float64), "theta": np.broadcast_to(theta, p["parts_bg"].shape),
                          "tau": np.full(len(p["parts_bg"]), tau), "obs": obs[mask].reset_index(drop=True)})
    obs, X = pd.concat(obs_l, ignore_index=True), np.concatenate(X_l)
    P = {c: np.concatenate(v) for c, v in P_l.items()}
    SP, I90 = np.concatenate(sp_l), np.concatenate(i90_l)
    exact_vs_stored = {"pearson": float(np.corrcoef(P[1.0].ravel(), SP.ravel())[0, 1]),
                       "share_over_0.02": float((np.abs(P[1.0] - SP) > 0.02).mean())}
    plain_measures = plain_by_measure(obs, X, P[1.0], SP, I90, proteins)

    ra = obs.stratum.to_numpy() != "OA"
    ct, dn, fd = (obs[c].to_numpy()[ra] for c in ("cell_type", "donor", "fold"))
    Pr = {c: v[ra] for c, v in P.items()}
    P0 = Pr[1.0]
    expressed = I.expressed_in_type(X[ra], ct, proteins)
    types, donors = sorted(set(ct)), sorted(set(dn))
    ti, di = np.searchsorted(types, ct), np.searchsorted(donors, dn)
    E = expressed.loc[types, proteins].to_numpy(dtype=bool)
    cnt = np.zeros((len(types), len(donors)))
    np.add.at(cnt, (ti, di), 1.0)
    big = cnt >= args.min_cells                                       # the (type, donor) pairs that calibrate
    big_e = big[ti, di]
    uni = np.zeros_like(cnt)                                          # the same counted once per cell, for the log
    first = ~pd.Series(obs.cell.to_numpy()[ra]).duplicated().to_numpy()
    np.add.at(uni, (ti[first], di[first]), 1.0)
    counts = {"entries": dict(zip(types, big.sum(1).astype(int).tolist())),
              "unique_cells": dict(zip(types, (uni >= args.min_cells).sum(1).astype(int).tolist())),
              "only_through_two_folds": {types[t]: {donors[j]: {"entries": int(cnt[t, j]), "unique_cells": int(uni[t, j])}
                                                    for j in np.flatnonzero(big[t] & (uni[t] < args.min_cells))}
                                         for t in range(len(types)) if (big[t] & (uni[t] < args.min_cells)).any()}}
    T.log(f"{len(donors)} RA inner donors, {int(ra.sum()):,} entries, {int(E.sum())} expressed pairs (on the RA inner "
          f"cells); calibration donors with at least {args.min_cells} cells per type, by entries (the rule) "
          f"{counts['entries']}, by unique cells {counts['unique_cells']}; only through two folds "
          f"{counts['only_through_two_folds']}")

    # tau: per factor, the inside counts per cell type and donor, so any set of calibration donors scores at once
    inside_c = {}
    for c, Pc in Pr.items():
        s = np.zeros((len(types), len(donors), len(proteins)))
        np.add.at(s, (ti, di), ((Pc >= LO) & (Pc <= HI)).astype(np.float64))
        inside_c[c] = s

    def tau_pick(keep):
        w = big & keep[None, :]
        best = None
        for c in sorted(Pr):
            cov = (inside_c[c] * w[..., None]).sum(1) / (cnt * w).sum(1)[:, None]
            n_low = int((E & (cov < 0.85)).sum())
            if best is None or n_low < best[1]:
                best = (c, n_low)
        return best[0]

    rng = np.random.default_rng([args.seed, 11])
    low = {e: np.zeros(P0.shape, dtype=bool) for e in ENTRIES}
    high = {e: np.zeros(P0.shape, dtype=bool) for e in ENTRIES}
    choice, flags = {}, []
    for j, d in enumerate(donors):
        test = di == j
        keep = np.arange(len(donors)) != j
        k_t = (big & keep[None, :]).sum(1)
        flags += [{"donor_left_out": d, "cell_type": types[t], "calibration_donors": int(k_t[t])}
                  for t in range(len(types)) if k_t[t] < MIN_DONORS and (test & (ti == t)).any()]
        choice[d] = tau_pick(keep)
        low["plain"][test], high["plain"][test] = P0[test] < LO, P0[test] > HI
        Pc = Pr[choice[d]]
        low["tau"][test], high["tau"][test] = Pc[test] < LO, Pc[test] > HI
        for t in range(len(types)):
            mt, mc = test & (ti == t), ~test & (ti == t) & big_e
            if not mt.any():
                continue
            assert mc.any(), f"{types[t]}: no calibration donor with {args.min_cells} cells when {d} is left out"
            for q in range(len(proteins)):
                x, xt = P0[mc, q], P0[mt, q]
                for e, (lo, hi) in (("pool", pool_cutoffs(x, di[mc])), ("subsample", subsample_cutoffs(x, di[mc], args.B, rng))):
                    low[e][mt, q], high[e][mt, q] = xt < lo, xt > hi
    T.log(f"left one donor out at a time ({len(flags)} rounds and cell types under {MIN_DONORS} calibration donors); "
          "calibrating on all RA inner donors")

    rows = []
    for t in range(len(types)):
        m = (ti == t) & big_e
        for q, p in enumerate(proteins):
            x = P0[m, q]
            pl, pu = pool_cutoffs(x, di[m])
            sl, su = subsample_cutoffs(x, di[m], args.B, rng)
            rows.append({"cell_type": types[t], "protein": p, "expressed_in_type": bool(E[t, q]),
                         "donors": int(big[t].sum()), "donors_any": int((cnt[t] > 0).sum()), "entries": int(m.sum()),
                         "pool_lower": pl, "pool_upper": pu, "subsample_lower": sl, "subsample_upper": su})
    cal = pd.DataFrame(rows)
    c_all = tau_pick(np.ones(len(donors), dtype=bool))
    cal["tau_factor"] = c_all

    width_summary, ratio = {}, None
    if parts:
        wp = {k: np.concatenate([w[k] for w in parts]) for k in ("bg", "spec", "g", "theta", "tau")}
        wobs = pd.concat([w["obs"] for w in parts], ignore_index=True)
        look = cal.set_index(["cell_type", "protein"])
        lev = lambda col: cutoff_matrix(look, col, wobs.cell_type, proteins)
        n = len(wobs)
        full = lambda v: np.full((n, len(proteins)), v)
        levels = {"plain": (1.0, full(LO), full(HI)), "pool": (1.0, lev("pool_lower"), lev("pool_upper")),
                  "subsample": (1.0, lev("subsample_lower"), lev("subsample_upper")), "tau": (c_all, full(LO), full(HI))}
        ratio = widths(wp, levels, proteins)
        T.log(f"range widths on {n} RA inner cells")
        wt = wobs.cell_type.to_numpy()

    tables, items, info, donor_rows = [], {}, {}, []
    E_rows = E[ti]
    for e in ENTRIES:
        tab = pair_table(low[e], high[e], ct, types, proteins, expressed).assign(entry=e)
        inside = ~low[e] & ~high[e]
        weighted, dcov = by_donor(inside, ti, di, len(types), len(donors), E_rows, big)
        tab["coverage_donor_weighted"] = weighted.ravel()             # types then proteins, as pair_table's rows
        if ratio is not None:
            tab["width_ratio_median"] = [float(np.median(ratio[e][wt == r.cell_type, proteins.index(r.protein)]))
                                         if (wt == r.cell_type).any() else np.nan for r in tab.itertuples()]
            width_summary[e] = float(np.median(tab.loc[tab.expressed_in_type, "width_ratio_median"]))
        items[e] = pass_items(tab, {int(k): float(inside[fd == k].mean()) for k in sorted(set(fd))})
        ew = tab.expressed_in_type.to_numpy(dtype=bool)
        info[e] = {"donor_weighted_expressed_below_85": int((ew & (tab.coverage_donor_weighted < 0.85)).sum()),
                   "donor_weighted_expressed_above_95": int((ew & (tab.coverage_donor_weighted > 0.95)).sum()),
                   "donor_coverage_expressed": spread(dcov)}
        donor_rows += [{"entry": e, "donor": d, "entries": int((di == j).sum()), "coverage_expressed": float(dcov[j])}
                       for j, d in enumerate(donors)]
        tables.append(tab)
    extra = ["coverage_donor_weighted"] + (["width_ratio_median"] if ratio is not None else [])
    contest_t = pd.concat(tables, ignore_index=True)[COLUMNS + extra]
    ok = [e for e in ENTRIES if items[e]["items_1_to_4"]]
    w = lambda e: width_summary.get(e, np.inf)
    failing = lambda e: sum(not items[e][f"item{i}"] for i in range(1, 5))
    outside = lambda e: items[e]["expressed_below_85"] + items[e]["expressed_above_95"]
    pick = (min(ok, key=lambda e: (w(e), ENTRIES.index(e))) if ok else
            min(ENTRIES, key=lambda e: (failing(e), outside(e), w(e), ENTRIES.index(e))))

    os.makedirs(args.out, exist_ok=True)
    contest_t.to_csv(os.path.join(args.out, "contest.csv"), index=False)
    pd.DataFrame(donor_rows).to_csv(os.path.join(args.out, "donors.csv"), index=False)
    cal.to_csv(os.path.join(args.out, "calibration.csv"), index=False)
    summary = {"run": args.run, "stage": "contest", "folds": args.folds, "device": str(ctx["dev"]),
               "max_cells": args.max_cells, "B": args.B, "tau_grid": list(args.tau_grid), "width_cells": args.width_cells,
               "min_cells": args.min_cells, "reproduction": {str(k): v for k, v in check.items()},
               "exact_vs_stored_pit": exact_vs_stored, "plain_by_measure": plain_measures,
               "ra_inner_donors": len(donors), "ra_inner_entries": int(ra.sum()), "expressed_pairs": int(E.sum()),
               "calibration_donors_per_type": counts,
               "rounds_under_min_donors": flags, "items": items, "information": info,
               "width_ratio_median_expressed": width_summary, "pick": pick,
               "tau_factor_by_donor_left_out": choice, "tau_factor_all_donors": c_all, "fold_tau": taus,
               "seconds": round(time.time() - t_start)}
    with open(os.path.join(args.out, "summary.json"), "w") as f:
        json.dump(summary, f, indent=1)
    print(f"exact against stored PIT: Pearson {exact_vs_stored['pearson']:.4f}, |difference| over 0.02 in "
          f"{exact_vs_stored['share_over_0.02']:.2%} of entries (the stored PIT carries 100 count draws' noise)")
    for pop, d in plain_measures.items():
        for name, it in d.items():
            print(items_line(f"plain, {pop}, {name}", it))
    print(f"the contest, on the {len(donors)} RA inner donors left out one at a time ({int(E.sum())} expressed pairs):")
    for e in ENTRIES:
        dc = info[e]["donor_coverage_expressed"]
        print(items_line(e, items[e]) + (f"; median width ratio {width_summary[e]:.3f}" if e in width_summary else "")
              + f"\n{'':<23}information: donor weighted, expressed below 85% {info[e]['donor_weighted_expressed_below_85']}"
              f", above 95% {info[e]['donor_weighted_expressed_above_95']}; donors' coverage over expressed pairs "
              f"{dc['min']:.3f} to {dc['median']:.3f} (min to median), {dc['share_below_0.80']:.0%} below 0.80")
    print(f"rounds and cell types under {MIN_DONORS} calibration donors: {len(flags)}")
    print(f"tau's factor by donor left out: {pd.Series(choice).value_counts().sort_index().to_dict()}; on all RA inner "
          f"donors {c_all:g}")
    print(f"pick: {pick}; wrote {args.out}")


def heldout(args, ctx):
    full_commit = recorded_commit(args.recorded)
    T.log(f"recorded in {full_commit}")
    t_start = time.time()
    proteins = ctx["proteins"]
    with open(os.path.join(args.calibration, "summary.json")) as f:
        cs = json.load(f)
    cal = pd.read_csv(os.path.join(args.calibration, "calibration.csv")).set_index(["cell_type", "protein"])
    pick, c_all = cs["pick"], float(cs["tau_factor_all_donors"])
    scales = (c_all,) if pick == "tau" and c_all != 1.0 else ()
    obs_l, X_l, P0_l, Pp_l, check = [], [], [], [], {}
    for k in args.folds:
        obs, X, p, _, _, _, check[k] = predict_fold(args, ctx, k, "heldout", scales)
        obs_l.append(obs), X_l.append(X), P0_l.append(p["pit_exact"])
        Pp_l.append(p[f"pit_exact_c{c_all:g}"] if scales else p["pit_exact"])
    obs, X, P0, Pp = pd.concat(obs_l, ignore_index=True), np.concatenate(X_l), np.concatenate(P0_l), np.concatenate(Pp_l)
    assert (obs.stratum != "OA").all(), "held out donors outside RA"
    ct, dn, fd = (obs[c].to_numpy() for c in ("cell_type", "donor", "fold"))
    expressed = I.expressed_in_type(X, ct, proteins)
    types, donors = sorted(set(ct)), sorted(set(dn))
    ti, di = np.searchsorted(types, ct), np.searchsorted(donors, dn)
    E = expressed.loc[types, proteins].to_numpy(dtype=bool)
    cnt = np.zeros((len(types), len(donors)))
    np.add.at(cnt, (ti, di), 1.0)
    if pick in ("pool", "subsample"):
        lo, hi = (cutoff_matrix(cal, f"{pick}_{s}", ct, proteins) for s in ("lower", "upper"))
    else:
        lo, hi = np.full(P0.shape, LO), np.full(P0.shape, HI)
    out_rows, items, spreads = [], {}, {}
    for name, (Pm, l, h) in {pick: (Pp, lo, hi), "plain": (P0, LO, HI)}.items():
        low, high = Pm < l, Pm > h
        tab = pair_table(low, high, ct, types, proteins, expressed).assign(entry=name)
        inside = ~low & ~high
        weighted, dcov = by_donor(inside, ti, di, len(types), len(donors), E[ti], cnt >= args.min_cells)
        tab["coverage_donor_weighted"] = weighted.ravel()
        items[name] = pass_items(tab, {int(k): float(inside[fd == k].mean()) for k in sorted(set(fd))})
        spreads[name] = spread(dcov)
        out_rows.append(tab[COLUMNS + ["coverage_donor_weighted"]])
    os.makedirs(args.out, exist_ok=True)
    pd.concat(out_rows, ignore_index=True).to_csv(os.path.join(args.out, "heldout.csv"), index=False)
    summary = {"run": args.run, "stage": "heldout", "recorded": full_commit, "pick": pick, "tau_factor": c_all,
               "calibration": args.calibration, "folds": args.folds, "device": str(ctx["dev"]),
               "reproduction": {str(k): v for k, v in check.items()}, "heldout_donors": len(donors),
               "heldout_entries": int(len(ct)), "expressed_pairs": int(E.sum()), "items": items,
               "donor_coverage_expressed": spreads, "seconds": round(time.time() - t_start)}
    with open(os.path.join(args.out, "heldout_summary.json"), "w") as f:
        json.dump(summary, f, indent=1)
    for name, it in items.items():
        dc = spreads[name]
        print(items_line(name, it) + f"; donors' coverage over expressed pairs {dc['min']:.3f} to {dc['median']:.3f} "
              f"(min to median)")
    print(f"wrote {args.out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", required=True)
    ap.add_argument("--scheme", default="donor_k5")
    ap.add_argument("--run", required=True, help="a finished train_cvae.py run (work/<scheme>_<run>/)")
    ap.add_argument("--stage", choices=["contest", "heldout"], default="contest")
    ap.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--s-pred", type=int, default=100, help="prior draws per inner cell, as inner_checks.py")
    ap.add_argument("--B", type=int, default=100, help="repeated subsampling's draws")
    ap.add_argument("--tau-grid", type=float, nargs="+", default=list(TAU_GRID))
    ap.add_argument("--width-cells", type=int, default=20, help="RA inner cells per cell type and fold for range widths")
    ap.add_argument("--seed", type=int, default=0, help="subsampling draws and the width cells")
    ap.add_argument("--min-cells", type=int, default=MIN_CELLS,
                    help="cells of a type for a donor to calibrate: the rule is 20, as the donor checks; lower only to "
                         "debug on a few cells")
    ap.add_argument("--device", default="auto", help="auto, cuda, mps or cpu (Mac runs are for debugging)")
    ap.add_argument("--data-path", choices=["device", "host"], default="device")
    ap.add_argument("--max-cells", type=int, default=0,
                    help="debugging: at most this many cells per fold (the draws then differ from the stored ones)")
    ap.add_argument("--recorded", default="", help="heldout: the commit that recorded the method and the pass line")
    ap.add_argument("--calibration", default="", help="heldout: the contest's folder (default: --out's)")
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    args.out = args.out or os.path.join(os.path.dirname(HERE), "results", "phase1_cvae", f"conformal_{args.run}")
    args.calibration = args.calibration or args.out
    assert 1.0 in args.tau_grid, "the tau grid starts from 1 (no change)"
    if args.stage == "heldout":
        recorded_commit(args.recorded)                 # before anything loads
    ctx = setup(args)
    (contest if args.stage == "contest" else heldout)(args, ctx)


if __name__ == "__main__":
    main()
