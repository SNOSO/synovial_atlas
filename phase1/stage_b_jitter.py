"""Mac debugging for notes/stage_b_simulator.md (written 2026-11-23): the per gene efficiency within matched cell
types on both slides, how far it moves between the slides beyond sampling noise (round 1's jitter size), and the
depth of each label group on each slide. Reads each slide's cell_feature_matrix.h5 and final labels
(labels/final/<slide>/; the label columns only, no COMET file) and AMP's reference RNA (no protein). Nothing is trained
or predicted.

    python phase1/stage_b_jitter.py --out work/phase1/debug_stage_b_jitter

1. Stage A's profiles, rebuilt (whole slide against whole reference, as phase1/xenium_profile.py computes them by
   default) and compared with the copies of Alpine's profiles in the work folder: a check that the inputs are the same.
2. The efficiency within matched cell types (xenium_profile.py's --label-key arithmetic: per type shares, their log
   ratio, averaged with weights min(slide cells, reference cells) and centered at the median gene), on all reference
   cells as stage A's profiles use them.
3. The jitter size: delta_g, the difference between the slides in log efficiency; split halves of each slide's cells
   (seed 0) give its sampling noise, whose variance is a quarter of the halves' difference variance; sigma, the
   deviation of one slide from what the two share, is sqrt((robust SD of delta squared - noise) / 2), with the robust
   SD 1.4826 times the median absolute deviation, over all genes and over genes with at least 1,000 and 10,000
   transcripts on each slide.
4. Depth: each label group's cells and median transcripts per cell (cells with at least 10, as the profiles), the
   share under 100 transcripts, the Unassigned share u among matched and Unassigned cells, and the share of AMP cells
   that fall short of a target taken at their depth rank within their type.
5. How far the stress test's efficiency (stage A's profiles, whole slide) sits from the matched type efficiency of
   step 2, per slide: the robust SD of the difference in log efficiency, over all genes and over those with at least
   1,000 transcripts on each slide.
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, REPO)
sys.path.insert(0, HERE)
from synatlas import io  # noqa: E402
from xenium_profile import read_xenium_h5, shares  # noqa: E402

SLIDES = ["100153F1S", "PSRGEN_051_023PA4"]
# Xenium label (annotation-v1) to AMP cell type; labels with no AMP type, Proliferating and Unassigned are left out
MAP = {"B_cell": "B cell", "Plasma_cell": "B cell", "Endothelial": "Endothelial", "Lymphatic_endothelial": "Endothelial",
       "Stromal": "Fibroblast", "Pericyte_SMC": "Fibroblast", "Macrophage": "Myeloid", "Monocyte": "Myeloid",
       "Dendritic_cell": "Myeloid", "NK_cell": "NK", "T_cell": "T cell", "CD4_T_cell": "T cell", "CD8_T_cell": "T cell",
       "Treg": "T cell", "gamma_delta_T_cell": "T cell"}
lines = ["Mac debugging: computed on the Mac from the slides' cell_feature_matrix.h5 and final labels "
         "(labels/final/<slide>/, label columns only) and AMP's reference RNA (work/phase1/ref_panel.h5ad); nothing "
         "trained or predicted. For notes/stage_b_simulator.md (2026-11-23)."]


def log(s):
    print(s, flush=True)
    lines.append(s)


def rsd(x):
    x = np.asarray(x, float)
    return 1.4826 * np.median(np.abs(x - np.median(x)))


def within_type(Mx, xl, rs, rn):
    xs, xn = shares(Mx, xl)
    common = [t for t in sorted(xs) if t in rs]
    w = np.array([min(xn[t], rn[t]) for t in common], float)
    loge = sum(wt * (np.log(xs[t]) - np.log(rs[t])) for t, wt in zip(common, w)) / w.sum()
    return loge - np.median(loge), common, xn


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--work", default=os.path.join(REPO, "work", "phase1"))
    ap.add_argument("--labels", default=os.path.join(REPO, "labels", "final"))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    import anndata as ad
    ref = ad.read_h5ad(os.path.join(args.work, "ref_panel.h5ad"))
    rtype = ref.obs["cell_type"].astype(str).to_numpy()
    res, depth_rows, cap_rows = {}, [], []
    for s in SLIDES:
        M, xgenes, barcodes = read_xenium_h5(os.path.join(args.labels, s, "xenium", "cell_feature_matrix.h5"))
        rgenes, src, missing = io.match_panel(xgenes, ref.var_names)
        M = M[:, [xgenes.index(g) for g in src]]
        R = ref.X if list(rgenes) == list(ref.var_names) else ref[:, rgenes].X
        tot = np.asarray(M.sum(1)).ravel()
        keep = tot >= 10
        # 1. stage A's profile, rebuilt
        xs0, _ = shares(M[keep], np.zeros(keep.sum()))
        rs0, _ = shares(R, np.zeros(R.shape[0]))
        le0 = np.log(xs0[0]) - np.log(rs0[0])
        eff0 = np.exp(le0 - np.median(le0))
        z = np.load(os.path.join(args.work, f"profile_{s}.npz"), allow_pickle=False)
        same_genes = [str(g) for g in z["genes"]] == list(rgenes)
        same_totals = np.array_equal(np.sort(tot[keep]).astype(np.float32), np.sort(z["totals"]))
        log(f"{s}: {M.shape[0]:,} cells, {keep.sum():,} with at least 10 transcripts, {len(rgenes)} genes matched; "
            f"against Alpine's stage A profile: genes {'the same' if same_genes else 'DIFFER'}, efficiency largest "
            f"difference {np.max(np.abs(eff0 - z['efficiency'])):.1e}, transcripts per cell "
            f"{'the same' if same_totals else 'DIFFER'}")
        # 2. labels and their depth
        lab = pd.read_parquet(os.path.join(args.labels, s, "imputed_totalvi.parquet"),
                              columns=["cell_id", "xenium_cell_type"]).set_index("cell_id")["xenium_cell_type"]
        xlab = pd.Index(barcodes).map(lab.to_dict()).to_numpy().astype(object)
        xamp = np.array([MAP.get(v) if isinstance(v, str) else None for v in xlab], dtype=object)
        group = np.where(pd.notna(xamp), xamp, np.where(pd.isna(xlab), "no label row", xlab))
        for g in pd.unique(group[keep]):
            sel = keep & (group == g)
            depth_rows.append({"slide": s, "group": g, "matched": g in set(MAP.values()), "cells": int(sel.sum()),
                               "share": float(sel.sum() / keep.sum()), "median_transcripts": float(np.median(tot[sel])),
                               "share_under_100": float(np.mean(tot[sel] < 100))})
        ok = keep & pd.notna(xamp)
        un = keep & (group == "Unassigned")
        low = keep & (tot < 100)
        log(f"  cells without a label row: {int(pd.isna(xlab).sum()):,}; under 100 transcripts: {low.sum():,} of "
            f"{keep.sum():,} ({low.sum() / keep.sum():.1%}), {(low & un).sum() / low.sum():.1%} of them Unassigned; "
            f"Unassigned share u among matched and Unassigned cells {un.sum() / (un.sum() + ok.sum()):.4f}")
        # 3. efficiency within matched cell types, and split halves for its sampling noise
        rs, rn = shares(R, rtype)
        le, common, xn = within_type(M[ok], xamp[ok], rs, rn)
        half = np.random.default_rng(0).random(ok.sum()) < 0.5
        Mo, xo = M[ok], xamp[ok]
        la, _, _ = within_type(Mo[half], xo[half], rs, rn)
        lb, _, _ = within_type(Mo[~half], xo[~half], rs, rn)
        res[s] = {"genes": list(rgenes), "le": le, "half": la - lb, "counts": np.asarray(Mo.sum(0)).ravel(),
                  "le0": le0 - np.median(le0)}
        log(f"  matched types: {', '.join(f'{t} {xn[t]:,}' for t in common)}; within type efficiency 5th to 95th "
            f"percentile {np.exp(np.percentile(le, 5)):.2f} to {np.exp(np.percentile(le, 95)):.2f} of the median gene's")
        # 4. AMP cells short of a type matched target at their depth rank within type (all reference cells)
        wdepth = np.asarray(R @ np.exp(le)).ravel()
        reach = np.asarray(R.sum(1)).ravel()
        for t in common:
            rsel = np.flatnonzero(rtype == t)
            q = (np.argsort(np.argsort(wdepth[rsel], kind="stable"), kind="stable") + 0.5) / len(rsel)
            target = np.quantile(np.sort(tot[ok][xo == t]), q)
            cap_rows.append({"slide": s, "cell_type": t, "amp_cells": len(rsel),
                             "amp_median_counts": float(np.median(reach[rsel])),
                             "slide_median_transcripts": float(np.median(tot[ok][xo == t])),
                             "share_short_of_target": float(np.mean(reach[rsel] < target))})
    a, b = res[SLIDES[0]], res[SLIDES[1]]
    assert a["genes"] == b["genes"]
    delta, delta0 = a["le"] - b["le"], a["le0"] - b["le0"]
    both = np.minimum(a["counts"], b["counts"])
    rows = []
    for name, sel in [("all genes", np.ones(len(delta), bool)),
                      ("at least 1,000 transcripts on each slide", both >= 1000),
                      ("at least 10,000 transcripts on each slide", both >= 10000)]:
        sd_b, sd_a, sd_h = rsd(delta[sel]), rsd(a["half"][sel]), rsd(b["half"][sel])
        v = sd_a ** 2 / 4 + sd_h ** 2 / 4
        sigma = np.sqrt(max(sd_b ** 2 - v, 0) / 2)
        rows.append({"genes": name, "n_genes": int(sel.sum()), "robust_sd_between_slides": sd_b,
                     f"robust_sd_halves_{SLIDES[0]}": sd_a, f"robust_sd_halves_{SLIDES[1]}": sd_h,
                     "noise_variance_both_slides": v, "sigma_per_slide": sigma,
                     "robust_sd_between_slides_whole_slide_efficiency": rsd(delta0[sel])})
        log(f"{name} ({sel.sum():,}): between slides, robust SD of the log efficiency difference {sd_b:.3f} (whole "
            f"slide efficiency, as stage A's profiles: {rsd(delta0[sel]):.3f}); split halves {sd_a:.3f} and {sd_h:.3f}, "
            f"so sampling noise {v:.4f} in variance; sigma = sqrt((SD^2 - noise) / 2) = {sigma:.3f}")
    pd.DataFrame(rows).to_csv(os.path.join(args.out, "jitter_size.csv"), index=False)
    # 5. the stress test's efficiency against the matched type one
    rows5 = []
    for s in SLIDES:
        d = res[s]["le"] - res[s]["le0"]
        for name, sel in [("all genes", np.ones(len(d), bool)), ("at least 1,000 transcripts on each slide", both >= 1000)]:
            rows5.append({"slide": s, "genes": name, "n_genes": int(sel.sum()), "robust_sd": rsd(d[sel])})
            log(f"{s}, {name}: robust SD of log efficiency within matched types minus stage A's whole slide one "
                f"{rsd(d[sel]):.3f}")
    pd.DataFrame(rows5).to_csv(os.path.join(args.out, "efficiency_stress_vs_training.csv"), index=False)
    pd.DataFrame(depth_rows).sort_values(["slide", "matched", "cells"], ascending=[True, False, False]).to_csv(
        os.path.join(args.out, "depth_by_label.csv"), index=False)
    pd.DataFrame(cap_rows).to_csv(os.path.join(args.out, "short_of_target.csv"), index=False)
    pd.DataFrame({"gene": a["genes"], f"log_eff_{SLIDES[0]}": a["le"], f"log_eff_{SLIDES[1]}": b["le"],
                  f"transcripts_{SLIDES[0]}": a["counts"], f"transcripts_{SLIDES[1]}": b["counts"]}).to_csv(
        os.path.join(args.out, "efficiency_within_type.csv.gz"), index=False)
    with open(os.path.join(args.out, "log.txt"), "w") as fh:
        fh.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
