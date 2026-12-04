"""How often a model tied with totalVI would fall below the proposed robustness check's guard by chance, bin by bin, the
way phase1/margin_noise.py set the main test's margin (notes/robustness_check_proposal.md, "Checking the −0.04 against
chance", planned on 2026-11-24 before it ran). Nothing is trained or predicted. On the Mac it is debugging; inside a
Slurm job (slurm/guard_noise.sbatch on Alpine) it gives the numbers goal 5's record reports (the user's decision of
2026-12-03), and its log and summary.json say which.

    python phase1/guard_noise.py --work work/phase1 --out <folder>

Data: the stress test's thinned predictions on the held out donors, Alpine's, copied into the work folder: stage A's
model (<run>_thin_<slide>) and totalVI on the same thinned RNA (inner_e1000_thin_<slide>, and phase 1's thin_<slide>).
Each cell's depth after thinning is rebuilt as phase1/stress_depth_bins.py rebuilds it, which checks it against the
thinning reports the model's thinned predictions carry.

Bins, per slide: the four depth bins (under 100, 100 to 249, 250 to 499, 500 and over); four mixing bins imitated by
putting each cell at random into one of four bins of equal size (stage A's RNA has no mixing); and, as a bracket, four
imitated mixing bins of the sizes of that slide's depth bins. A bin is tested when it holds at least 2,000 cells from at
least 10 donors (the proposal's rule).

Chance: 1,000 donor resamplings (seed 0, from all the held out donors), the same donors for every bin, slide and
baseline in a resampling. In each, every bin's statistic is recomputed as the stress test computes it
(metrics.pooled_median_difference_bootstrap's arithmetic: per cell type with at least 50 cells, the model minus totalVI
in median within type Spearman over the proteins expressed in the type on all held out cells; the median over the cell
types), and centered at its mean over the resamplings: a tied model's chance values, metrics.tied_pass_rate's reading.
For a family of tested bins: the share of resamplings in which a tied model falls below the guard in at least one bin,
and the limit a tied model clears in every bin 80% of the time (the 20th percentile of its lowest bin), rounded away from
zero to the next 0.005 as phase1/margin_noise.py rounds. Families: one slide's four depth bins, its eight with the equal
mixing bins and its eight with the bracket; both slides together, eight and sixteen bins. Against each baseline; the
noisier one (the lower 80% limit) decides, as phase1/margin_noise.py's rule takes the noisier pair.

Checks: each depth bin's difference equals depth_bins.csv's (results/phase1_cvae/depth_bins_<run>/), and for the depth
bins holding every held out donor the 90% interval does too (the same resamplings).

Writes bins.csv, families.csv, summary.json, draws.npz and log.txt to --out.
"""
import argparse
import json
import math
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
from synatlas import metrics as M  # noqa: E402
import evaluate as E  # noqa: E402
import stress_depth_bins as SB  # noqa: E402

GUARD, POWER, STEP = -0.04, 0.8, 0.005
MIXING = ["imitated mixing 1", "imitated mixing 2", "imitated mixing 3", "imitated mixing 4"]


def rounded_limit(x, step=STEP):
    """Away from zero to the next step, as phase1/margin_noise.py's choose_margin rounds."""
    return -math.ceil(round(-x / step, 6)) * step


def bin_types(truth, cell_type, donor, proteins, expressed, idx, min_cells):
    """A bin's cell types as metrics.pooled_median_difference_bootstrap keeps them: (columns, cells, cells by donor)."""
    out = []
    for ct in np.unique(cell_type[idx]):
        cols = [j for j, p in enumerate(proteins) if (ct, p) in expressed]
        sel = idx[cell_type[idx] == ct]
        if len(sel) >= min_cells and cols:
            d_sel = donor[sel]
            out.append((cols, sel, {d: sel[d_sel == d] for d in np.unique(d_sel)}))
    return out


def bin_value(truth, a, b, types, pick, min_cells):
    """One bin's statistic on the resampled donors pick (None: all cells), with the pooled bootstrap's arithmetic."""
    out = []
    for cols, sel, by_d in types:
        idx = sel if pick is None else np.concatenate([by_d[d] for d in pick if d in by_d] or [np.array([], int)])
        if len(idx) < min_cells:
            out.append(np.nan)
            continue
        T = truth[np.ix_(idx, cols)]
        out.append(np.nanmedian(M.spearman_cols(T, a[np.ix_(idx, cols)]))
                   - np.nanmedian(M.spearman_cols(T, b[np.ix_(idx, cols)])))
    return float(np.nanmedian(out)) if out else np.nan


def family_stats(draws, guard=GUARD, power=POWER):
    """draws: resamplings x bins. Each bin centered at its mean; the share of resamplings with a bin under the guard,
    and the limit cleared in every bin with the given chance."""
    d0 = draws - np.nanmean(draws, axis=0)
    low = np.nanmin(d0, axis=1)
    lim = float(np.nanpercentile(low, 100 * (1 - power)))
    return {"bins": int(draws.shape[1]), "fail_at_guard": float(np.mean(low < guard)),
            "pass_all_at_guard": float(np.mean(low >= guard)), "limit_80": lim, "limit_80_rounded": rounded_limit(lim)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", default="work/phase1")
    ap.add_argument("--scheme", default="donor_k5")
    ap.add_argument("--run", default="cvae_fixbg_combc_d24_w256_own0.1")
    ap.add_argument("--slides", nargs="+", default=["100153F1S", "PSRGEN_051_023PA4"])
    ap.add_argument("--baselines", nargs="+", default=["inner_e1000_thin", "thin"])
    ap.add_argument("--results", default="results/phase1_cvae")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--min-cells", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0, help="the thinning seed the runs used (seed + 1000 * fold)")
    ap.add_argument("--boot-seed", type=int, default=0, help="the resamplings' seed, as the pooled bootstrap's")
    ap.add_argument("--mix-seed", type=int, default=20261124, help="the imitated mixing bins' seed")
    ap.add_argument("--min-bin-cells", type=int, default=2000)
    ap.add_argument("--min-bin-donors", type=int, default=10)
    ap.add_argument("--threads", type=int, default=8, help="threads over resamplings (the same numbers)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    fh = open(os.path.join(args.out, "log.txt"), "w")
    alpine = bool(os.environ.get("SLURM_JOB_ID"))
    if alpine:
        fh.write("Alpine: computed from the stress test's thinned predictions in the work folder; nothing trained or "
                 "predicted. Planned in notes/robustness_check_proposal.md on 2026-11-24 before it first ran; run on "
                 "Alpine for goal 5's record (the user's decision of 2026-12-03).\n")
    else:
        fh.write("Mac debugging: computed on the Mac from Alpine's thinned predictions (the stress test's runs, copied "
                 "into the work folder); nothing trained or predicted. Planned in "
                 "notes/robustness_check_proposal.md on 2026-11-24 before it ran. Not a reported number.\n")
    log = lambda m: SB.log(m, fh)
    log(f"arguments: {vars(args)}")
    labels = {b: SB.BASELINES.get(b, b) for b in args.baselines}

    # cells, depths and bins per slide; one entry per slide and baseline
    sets, donors_all = [], set()
    for s_i, slide in enumerate(args.slides):
        b, b_folds = E.load(args.work, f"{args.scheme}_{args.run}_thin_{slide}")
        depth, checks = SB.rebuild_depth(args, slide, b_folds, fh)
        if not all(c["report_same"] for c in checks):
            raise SystemExit(f"{slide}: the rebuilt thinning differs from the stored reports")
        names = np.sort(depth.index.to_numpy().astype(str))
        dep = depth.reindex(names).to_numpy()
        n = len(names)
        dbin = pd.cut(dep, SB.EDGES, right=False, labels=SB.LABELS).astype(str)
        sizes = {"equal": [n // 4 + (1 if i < n % 4 else 0) for i in range(4)],
                 "bracket": [int((dbin == lab).sum()) for lab in SB.LABELS]}
        assign = {}
        for kind, size in sizes.items():
            perm = np.random.default_rng([args.mix_seed, s_i, 0 if kind == "equal" else 1]).permutation(n)
            lab = np.empty(n, dtype=object)
            lab[perm] = np.repeat(MIXING, size)
            assign[kind] = pd.Series(lab, index=names)
        dbin = pd.Series(dbin, index=names)
        log(f"{slide}: {n:,} cells; imitated mixing bins of " + "; ".join(
            f"{k} sizes {', '.join(f'{v:,}' for v in size)}" for k, size in sizes.items()))
        for base in args.baselines:
            a, _ = E.load(args.work, f"{args.scheme}_{base}_{slide}")
            common = a.obs_names.intersection(b.obs_names)
            a = a[common].copy()
            assert (b.obs["donor"].astype(str).reindex(a.obs_names) == a.obs["donor"].astype(str)).all()
            prots = list(a.var_names)
            truth = np.asarray(a.X, dtype=np.float64)
            model = pd.DataFrame(b.obsm["cvae"], index=b.obs_names).loc[a.obs_names].to_numpy(np.float64)
            tvi = a.obsm["totalvi"].to_numpy(dtype=np.float64)
            cell_type = a.obs["cell_type"].astype(str).to_numpy()
            donor = a.obs["donor"].astype(str).to_numpy()
            expr = E.expressed_mask(truth, cell_type, prots)
            expressed = set(expr[expr].index)
            cells = a.obs_names.astype(str)
            groups = [("depth", dbin.reindex(cells).to_numpy(), SB.LABELS),
                      ("equal mixing", assign["equal"].reindex(cells).to_numpy(), MIXING),
                      ("bracket mixing", assign["bracket"].reindex(cells).to_numpy(), MIXING)]
            assert all(pd.notna(g).all() for _, g, _ in groups), "a scored cell without a bin"
            for kind, g, labs in groups:
                for lab in labs:
                    idx = np.flatnonzero(g == lab)
                    n_d = len(set(donor[idx]))
                    sets.append({"slide": slide, "baseline": labels[base], "kind": kind, "bin": lab,
                                 "n_cells": len(idx), "n_donors": n_d,
                                 "tested": len(idx) >= args.min_bin_cells and n_d >= args.min_bin_donors,
                                 "types": bin_types(truth, cell_type, donor, prots, expressed, idx, args.min_cells),
                                 "data": (truth, model, tvi)})
            donors_all |= set(donor)
        del b
    uniq = np.unique(np.array(sorted(donors_all)))
    rng = np.random.default_rng(args.boot_seed)
    picks = [rng.choice(uniq, size=len(uniq), replace=True) for _ in range(args.n_boot)]
    log(f"{len(sets)} bins over {len(args.slides)} slides and {len(args.baselines)} baselines; {len(uniq)} donors; "
        f"{args.n_boot:,} resamplings on {args.threads} threads")

    def one(pick):
        return [bin_value(*s["data"], s["types"], pick, args.min_cells) for s in sets]

    t0 = time.time()
    points = np.array(one(None))
    draws = []
    with ThreadPoolExecutor(args.threads) as ex:
        for start in range(0, len(picks), 100):                   # blocks in order, so the draws keep their order
            draws += list(ex.map(one, picks[start:start + 100]))
            log(f"{len(draws):,} of {len(picks):,} resamplings, {time.time() - t0:.0f}s")
    draws = np.array(draws)

    rows = []
    for i, s in enumerate(sets):
        d = draws[:, i]
        d0 = d - np.nanmean(d)
        lo, hi = np.nanpercentile(d, [5, 95])
        rows.append({k: s[k] for k in ("slide", "baseline", "kind", "bin", "n_cells", "n_donors", "tested")}
                    | {"difference": points[i], "ci_lo": lo, "ci_hi": hi, "sd": float(np.nanstd(d)),
                       "nan_draws": int(np.isnan(d).sum()), "fail_at_guard_alone": float(np.mean(d0 < GUARD)),
                       "limit_80_alone": float(np.nanpercentile(d0, 100 * (1 - POWER)))})
    bins = pd.DataFrame(rows)

    # checks against the stress test by bin
    ref = pd.read_csv(os.path.join(args.results, f"depth_bins_{args.run}", "depth_bins.csv"), float_precision="round_trip")
    ref = ref.set_index(["slide", "baseline", "bin"])
    gaps, interval_checked = [], 0
    for r in bins[bins.kind == "depth"].itertuples():
        want = ref.loc[(r.slide, r.baseline, r.bin)]
        gaps.append(abs(r.difference - want.difference))
        if r.n_donors == len(uniq) and args.n_boot == 1000 and args.boot_seed == 0:   # depth_bins.csv's resamplings
            gaps += [abs(r.ci_lo - want.ci_lo), abs(r.ci_hi - want.ci_hi)]
            interval_checked += 1
    log(f"check against depth_bins.csv: largest difference {max(gaps):.2e} over the depth bins' differences and the "
        f"intervals of the {interval_checked} depth bins holding every donor")
    if max(gaps) > 1e-12:
        raise SystemExit("the depth bins do not reproduce depth_bins.csv; nothing read further")

    fam_rows = []
    families = []
    for slide in args.slides:
        families += [(slide, "four depth bins", ["depth"]), (slide, "eight, equal mixing", ["depth", "equal mixing"]),
                     (slide, "eight, bracket mixing", ["depth", "bracket mixing"])]
    families += [("both slides", "eight depth bins", ["depth"]),
                 ("both slides", "sixteen, equal mixing", ["depth", "equal mixing"]),
                 ("both slides", "sixteen, bracket mixing", ["depth", "bracket mixing"])]
    for base in labels.values():
        for where, name, kinds in families:
            sel = (bins.baseline == base) & bins.kind.isin(kinds) & bins.tested
            if where != "both slides":
                sel &= bins.slide == where
            st = family_stats(draws[:, np.flatnonzero(sel.to_numpy())])
            fam_rows.append({"baseline": base, "slides": where, "family": name, **st})
            log(f"{base}, {where}, {name} ({st['bins']} tested bins): a tied model falls below {GUARD} in at least one "
                f"bin in {st['fail_at_guard']:.1%} of resamplings; it clears every bin 80% of the time from "
                f"{st['limit_80']:+.4f} ({st['limit_80_rounded']:+.3f} rounded)")
    fam = pd.DataFrame(fam_rows)
    decide = (fam.groupby(["slides", "family"], sort=False)
              .apply(lambda g: g.loc[g.limit_80.idxmin(), ["baseline", "limit_80", "limit_80_rounded",
                                                            "fail_at_guard"]])
              .reset_index())
    for r in decide.itertuples():
        log(f"the noisier baseline, {r.slides}, {r.family}: {r.baseline}, 80% limit {r.limit_80:+.4f} "
            f"({r.limit_80_rounded:+.3f} rounded); a tied model fails somewhere at {GUARD} in {r.fail_at_guard:.1%}")
    bins.to_csv(os.path.join(args.out, "bins.csv"), index=False)
    fam.to_csv(os.path.join(args.out, "families.csv"), index=False)
    np.savez_compressed(os.path.join(args.out, "draws.npz"), draws=draws, points=points,
                        bins=np.array([f"{s['slide']}|{s['baseline']}|{s['kind']}|{s['bin']}" for s in sets]))
    with open(os.path.join(args.out, "summary.json"), "w") as f:
        json.dump({"guard": GUARD, "power": POWER, "step": STEP, "n_boot": args.n_boot, "donors": len(uniq),
                   "check_largest_difference": max(gaps), "intervals_checked": interval_checked,
                   "noisier_baseline_decides": decide.to_dict(orient="records"),
                   "label": "Alpine" if alpine else "Mac debugging"}, f, indent=1)
    log(f"wrote {args.out}")


if __name__ == "__main__":
    main()
