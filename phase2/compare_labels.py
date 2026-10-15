"""COMET AUC per protein under two label sets for one slide, drawn side by side: each protein's AUC
and 90% spatial block interval from two cite_vs_comet.py runs that differ only in --labels (e.g.
the current labels and phase2/reannotate_tnk.py's cluster first T / NK labels).

    python phase2/compare_labels.py --a 100153F1S/comet/cite_vs_comet_auc.csv --a-name "current labels" \
        --b labels_v2/100153F1S/cite_vs_comet_auc.csv --b-name "cluster first T / NK labels" \
        --title 100153F1S --out results/labels_v2/fig_auc_by_labels_100153F1S.png

Also writes the table beside the figure (same name, .csv): both AUCs, intervals and group sizes,
and the change. With --labels-a, --labels-b (the two label tables) and --comet (the slide's COMET
table), two more tables beside it:
    _groups.csv         for the proteins scored on a cell type (CD3, CD4, CD8a, CD20, CD56), under each
                        label set: expressing and other cells, T cells left out of both because their
                        CD4 / CD8 subset is unknown, cells in no scored lineage, median transcripts of
                        each group, and the COMET AUC three ways: all scored cells, only the cells
                        scored under both label sets, and only cells in one transcript band (--band)
    _amp_agreement.csv  among cells the second set relabeled (its xenium_label_source: subcluster,
                        cluster main type) with a confident AMP transfer (agree_cell_type at least
                        0.8), the share whose label names AMP's cell type under each set, and the share
                        with no comparable label (Proliferating, Unassigned)
"""
import argparse
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from synatlas.scoring import FINE, LINEAGES, PROTEINS, SLIDE_LINEAGE, mask_auc, slide_groups  # noqa: E402

INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
TYPE_TO_AMP = {**{t: "T cell" for t in ["T_cell", "CD4_T_cell", "CD8_T_cell", "Treg", "Th1", "Th17", "TRM",
                                         "gamma_delta_T_cell"]},
               "NK_cell": "NK", "B_cell": "B cell", "Plasma_cell": "B cell",
               **{t: "Myeloid" for t in ["Macrophage", "Monocyte", "Dendritic_cell", "Neutrophil", "Mast_cell",
                                         "Osteoclast"]},
               "Stromal": "Fibroblast", "Pericyte_SMC": "Fibroblast",          # AMP's mural cells are fibroblasts
               "Endothelial": "Endothelial", "Lymphatic_endothelial": "Endothelial"}
LABEL_COLS = ["cell_id", "xenium_cell_type", "xenium_lineage", "xenium_transcript_counts"]


def groups_table(la, lb, comet_path, names, band):
    """Group sizes and three COMET AUCs per cell type rule under each label set."""
    cols = [PROTEINS[p][1] for p in FINE]
    comet = pd.read_parquet(comet_path, columns=["cell_id"] + cols)
    sets = {}
    for name, lab in zip(names, (la, lb)):
        d = comet.merge(lab[LABEL_COLS], on="cell_id")
        sets[name] = d
    ids = sets[names[0]]["cell_id"]
    assert (ids.to_numpy() == sets[names[1]]["cell_id"].to_numpy()).all()
    rows = []
    for p in FINE:
        masks = {}
        for name, d in sets.items():
            lin = d["xenium_lineage"].astype(str).map(SLIDE_LINEAGE).to_numpy()
            typ = d["xenium_cell_type"].astype(str).to_numpy()
            pos, scored = slide_groups(p, lin, typ)
            masks[name] = (pos & scored, ~pos & scored, np.isin(lin, LINEAGES) & ~scored, ~np.isin(lin, LINEAGES))
        both = (masks[names[0]][0] | masks[names[0]][1]) & (masks[names[1]][0] | masks[names[1]][1])
        for name, d in sets.items():
            p_, n_, unknown, unscored = masks[name]
            v = np.log1p(np.clip(d[PROTEINS[p][1]].to_numpy(float), 0, None))
            tx = d["xenium_transcript_counts"].to_numpy(float)
            in_band = (tx >= band[0]) & (tx < band[1])
            rows.append({"protein": p, "labels": name, "n_expressing": int(p_.sum()), "n_rest": int(n_.sum()),
                         "n_left_out_subset_unknown": int(unknown.sum()), "n_no_scored_lineage": int(unscored.sum()),
                         "median_transcripts_expressing": float(np.median(tx[p_])),
                         "median_transcripts_rest": float(np.median(tx[n_])),
                         "auc_all": mask_auc(v, p_, n_)[0], "auc_cells_scored_under_both": mask_auc(v, p_ & both, n_ & both)[0],
                         "n_expressing_scored_under_both": int((p_ & both).sum()),
                         f"auc_{band[0]}_to_{band[1] - 1}_transcripts": mask_auc(v, p_ & in_band, n_ & in_band)[0],
                         "n_expressing_in_band": int((p_ & in_band).sum())})
    return pd.DataFrame(rows)


def amp_agreement(la, lb, names):
    """Agreement with a confident AMP transfer among the cells the second set relabeled."""
    d = la[["cell_id", "xenium_cell_type", "pred_cell_type", "agree_cell_type"]].merge(
        lb[["cell_id", "xenium_cell_type", "xenium_label_source"]], on="cell_id", suffixes=("_a", "_b"))
    d = d[d["agree_cell_type"] >= 0.8]
    rows = []
    for src, g in d.groupby("xenium_label_source"):
        if src == "unchanged":
            continue
        for name, col in zip(names, ("xenium_cell_type_a", "xenium_cell_type_b")):
            amp = g[col].astype(str).map(TYPE_TO_AMP)
            rows.append({"relabeled_by": src, "labels": name, "n_confident_cells": len(g),
                         "share_matching_amp": float((amp == g["pred_cell_type"].astype(str)).mean()),
                         "share_matching_amp_among_comparable": float((amp[amp.notna()] == g.loc[amp.notna(), "pred_cell_type"]
                                                                       .astype(str)).mean()),
                         "share_no_comparable_label": float(amp.isna().mean())})
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True, help="cite_vs_comet_auc.csv under the first label set")
    ap.add_argument("--b", required=True, help="cite_vs_comet_auc.csv under the second label set")
    ap.add_argument("--a-name", default="current labels")
    ap.add_argument("--b-name", default="new labels")
    ap.add_argument("--title", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--labels-a", default=None, help="label table of the first set (imputed_totalvi.parquet)")
    ap.add_argument("--labels-b", default=None, help="label table of the second set")
    ap.add_argument("--comet", default=None, help="the slide's COMET table, for the group sizes")
    ap.add_argument("--band", default="200,400", help="transcript band for the depth matched AUC, from (in) to (out)")
    args = ap.parse_args()
    keep = ["expressing", "auc_comet", "auc_comet_lo90", "auc_comet_hi90", "n_comet_expressing", "n_comet_other"]
    a = pd.read_csv(args.a).set_index("protein")[keep]
    b = pd.read_csv(args.b).set_index("protein")[keep]
    t = a.join(b, lsuffix="_a", rsuffix="_b")
    t["change"] = t["auc_comet_b"] - t["auc_comet_a"]
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    t.to_csv(os.path.splitext(args.out)[0] + ".csv")

    fig, ax = plt.subplots(figsize=(8.2, 0.48 * len(t) + 1.6))
    for i, (prot, r) in enumerate(t.iterrows()):
        ax.plot([r["auc_comet_a"], r["auc_comet_b"]], [i, i], color=GRID, lw=3, zorder=1)
        for k, color, dy in (("a", "#52514e", -0.12), ("b", "#2a78d6", 0.12)):
            ax.errorbar(r[f"auc_comet_{k}"], i + dy, xerr=[[r[f"auc_comet_{k}"] - r[f"auc_comet_lo90_{k}"]],
                                                           [r[f"auc_comet_hi90_{k}"] - r[f"auc_comet_{k}"]]],
                        fmt="o", color=color, ms=5.5, capsize=2.5, lw=1.3, zorder=2,
                        label=(args.a_name if k == "a" else args.b_name) if i == 0 else None)
        ax.text(1.005, i, f"{r['change']:+.3f}", transform=ax.get_yaxis_transform(), va="center", fontsize=9,
                color=INK if abs(r["change"]) >= 0.01 else INK2)
    ax.set_yticks(range(len(t)))
    ax.set_yticklabels([f"{p} ({r['expressing_b']})" for p, r in t.iterrows()], fontsize=9, color=INK)
    ax.invert_yaxis()
    ax.axvline(0.5, color=INK2, lw=0.8, ls=(0, (2, 2)))
    ax.set_xlim(0.45, 1.0)
    ax.set_xlabel("COMET AUC, expressing cells vs the rest (90% spatial block interval)", fontsize=9, color=INK2)
    ax.set_title(f"{args.title}: COMET AUC by label set" if args.title else "COMET AUC by label set",
                 fontsize=11, color=INK, loc="left")
    ax.legend(frameon=False, fontsize=9, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2)   # clear of the data
    ax.tick_params(labelsize=8.5, colors=INK2)
    ax.grid(color=GRID, lw=0.6, axis="x")
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    fig.tight_layout()
    fig.savefig(args.out, dpi=300)
    print(t[["auc_comet_a", "auc_comet_b", "change", "n_comet_expressing_a", "n_comet_expressing_b"]].round(3).to_string())
    print(f"wrote {args.out}")
    if args.labels_a and args.labels_b:
        names = (args.a_name, args.b_name)
        la = pd.read_parquet(args.labels_a, columns=LABEL_COLS + ["pred_cell_type", "agree_cell_type"])
        lb = pd.read_parquet(args.labels_b, columns=LABEL_COLS + ["xenium_label_source"])
        for lab in (la, lb):
            lab["cell_id"] = lab["cell_id"].astype(str)
        stem = os.path.splitext(args.out)[0]
        pd.set_option("display.width", 250)
        if args.comet:
            g = groups_table(la, lb, args.comet, names, tuple(int(x) for x in args.band.split(",")))
            g.to_csv(stem + "_groups.csv", index=False)
            print(g.round(3).to_string(index=False))
        ag = amp_agreement(la, lb, names)
        ag.to_csv(stem + "_amp_agreement.csv", index=False)
        print(ag.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
