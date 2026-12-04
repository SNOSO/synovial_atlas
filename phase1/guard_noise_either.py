"""From phase1/guard_noise.py's saved resamplings (draws.npz), how often a model tied with both versions of totalVI
would fall below the robustness check's −0.04 guard in at least one tested bin against either version, and the limit
it clears in every bin against both versions 80% of the time, rounded away from zero to the next 0.005 as
phase1/margin_noise.py rounds (asked by the user on 2026-12-03, before goal 5's decision is recorded). Nothing is
trained, predicted or resampled again. On the Mac it is debugging; inside a Slurm job (slurm/guard_noise.sbatch on
Alpine, after guard_noise.py) it gives the numbers goal 5's record reports, and its log and summary.json say which.

    python phase1/guard_noise_either.py --out <folder> \
        --draws work/phase1/debug_guard_noise_cvae_fixbg_combc_d24_w256_own0.1

guard_noise.py drew each resampling's donors once and used them for every bin, slide and baseline, so each row of
draws.npz holds both versions' bins on the same donors. Each bin is centered at its own mean over the resamplings (a
tied model's chance values, as guard_noise.py reads them); a resampling fails a family when its lowest centered bin,
over the family's tested bins of both versions, is below the guard. Families as guard_noise.py's: one slide's four
depth bins, its eight with the equal or the bracket imitated mixing bins, and both slides' eight and sixteen.

One family decides the guard (the main README, goal 5's addition c, decided by the user on 2026-12-04 before Alpine's
numbers): both slides' sixteen bins with the bracket imitated mixing bins, read against either version. If a tied
model falls below the guard in at least one of its bins more than 20% of the time, every tested bin's guard becomes its
80% limit against both versions, rounded; otherwise the guard stays at −0.04. The other families are reported only.

Checks, before anything else is read: the deciding family is among the families, once; each version's families,
recomputed from draws.npz and bins.csv, equal families.csv exactly.

Writes families_either.csv (with the deciding family marked, and each family's guard_if_deciding, the guard the rule
would give if that family decided), summary.json and log.txt to --out.
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
import guard_noise as G  # noqa: E402

FAMILIES = [("four depth bins", ["depth"]), ("eight, equal mixing", ["depth", "equal mixing"]),
            ("eight, bracket mixing", ["depth", "bracket mixing"])]
BOTH = [("eight depth bins", ["depth"]), ("sixteen, equal mixing", ["depth", "equal mixing"]),
        ("sixteen, bracket mixing", ["depth", "bracket mixing"])]
DECIDES = ("both slides", "sixteen, bracket mixing")   # the main README, goal 5's addition c (the user, 2026-12-04)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--draws", required=True, help="guard_noise.py's output folder (draws.npz, bins.csv, families.csv)")
    ap.add_argument("--slides", nargs="+", default=["100153F1S", "PSRGEN_051_023PA4"])
    ap.add_argument("--over", type=float, default=0.2, help="the share of resamplings above which the guard is reset")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    alpine = bool(os.environ.get("SLURM_JOB_ID"))
    if alpine:
        lines = ["Alpine: computed from phase1/guard_noise.py's saved resamplings (draws.npz) in this job's checkout; "
                 "nothing trained, predicted or resampled again."]
    else:
        lines = ["Mac debugging: computed on the Mac from phase1/guard_noise.py's saved resamplings (draws.npz, from "
                 "Alpine's thinned predictions); nothing trained, predicted or resampled again. Not a reported number."]

    def log(m):
        print(m, flush=True)
        lines.append(m)

    z = np.load(os.path.join(args.draws, "draws.npz"), allow_pickle=False)
    draws, labels = z["draws"], [str(b) for b in z["bins"]]
    bins = pd.read_csv(os.path.join(args.draws, "bins.csv"))
    fam_ref = pd.read_csv(os.path.join(args.draws, "families.csv"), float_precision="round_trip")
    keys = [f"{r.slide}|{r.baseline}|{r.kind}|{r.bin}" for r in bins.itertuples()]
    if keys != labels or draws.shape[1] != len(bins):
        raise SystemExit("bins.csv and draws.npz don't list the same bins in the same order; nothing read further")
    versions = list(dict.fromkeys(bins.baseline))
    log(f"{draws.shape[0]:,} resamplings x {draws.shape[1]} bins; versions: {', '.join(versions)}")

    def select(base, where, kinds):
        sel = bins.kind.isin(kinds) & bins.tested
        if base is not None:
            sel &= bins.baseline == base
        if where != "both slides":
            sel &= bins.slide == where
        return np.flatnonzero(sel.to_numpy())

    families = [(s, n, k) for s in args.slides for n, k in FAMILIES] + [("both slides", n, k) for n, k in BOTH]
    if sum((where, name) == DECIDES for where, name, _ in families) != 1:
        raise SystemExit(f"the deciding family ({', '.join(DECIDES)}) isn't among the families once; nothing read "
                         "further")
    # the check: each version's families as families.csv holds them
    worst = 0.0
    for base in versions:
        for where, name, kinds in families:
            st = G.family_stats(draws[:, select(base, where, kinds)])
            ref = fam_ref[(fam_ref.baseline == base) & (fam_ref.slides == where) & (fam_ref.family == name)].iloc[0]
            for key in ("bins", "fail_at_guard", "limit_80", "limit_80_rounded"):
                worst = max(worst, abs(float(st[key]) - float(ref[key])))
    log(f"check: each version's {len(families)} families recomputed from draws.npz equal families.csv (largest "
        f"difference {worst:.1e})")
    if worst != 0.0:
        raise SystemExit("the saved draws don't reproduce families.csv; nothing read further")

    rows = []
    for where, name, kinds in families:
        cols = select(None, where, kinds)
        st = G.family_stats(draws[:, cols])
        over = st["fail_at_guard"] > args.over
        decides = (where, name) == DECIDES
        rows.append({"slides": where, "family": name, "decides": decides, "bins_both_versions": st["bins"],
                     "fail_at_guard_either": st["fail_at_guard"], "limit_80_both": st["limit_80"],
                     "limit_80_both_rounded": st["limit_80_rounded"], "over_20_percent": over,
                     "guard_if_deciding": st["limit_80_rounded"] if over else G.GUARD})
        found = (f"{where}, {name} ({st['bins']} tested bins over both versions): a tied model falls below "
                 f"{G.GUARD} in at least one bin against either version in {st['fail_at_guard']:.1%} of resamplings; "
                 f"it clears every bin against both 80% of the time from {st['limit_80']:+.4f} "
                 f"({st['limit_80_rounded']:+.3f} rounded)")
        if decides:
            log(found + "; the family that decides the guard (the main README, goal 5's addition c): "
                + (f"over 20%, so every tested bin's guard becomes {st['limit_80_rounded']:+.3f}" if over else
                   f"not over 20%, so the guard stays at {G.GUARD:+.2f}"))
        else:
            log(found + "; reported only")
    decision = next(r for r in rows if r["decides"])
    log(f"the guard for every tested bin, from {', '.join(DECIDES)}: {decision['guard_if_deciding']:+g}")
    os.makedirs(args.out, exist_ok=True)
    pd.DataFrame(rows).to_csv(os.path.join(args.out, "families_either.csv"), index=False)
    with open(os.path.join(args.out, "summary.json"), "w") as f:
        json.dump({"label": "Alpine" if alpine else "Mac debugging", "guard_tested": G.GUARD, "power": G.POWER,
                   "step": G.STEP, "over": args.over,
                   "resamplings": int(draws.shape[0]), "versions": versions, "check_largest_difference": worst,
                   "deciding_family": {"slides": DECIDES[0], "family": DECIDES[1]},
                   "guard_decided": decision["guard_if_deciding"],
                   "families": rows}, f, indent=1, default=bool)
    with open(os.path.join(args.out, "log.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")
    log(f"wrote {args.out}")


if __name__ == "__main__":
    main()
