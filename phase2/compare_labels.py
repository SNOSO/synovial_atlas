"""COMET AUC per protein under two label sets for one slide, drawn side by side: each protein's AUC
and 90% spatial block interval from two cite_vs_comet.py runs that differ only in --labels (e.g.
the current labels and phase2/reannotate.py's cluster first labels).

    python phase2/compare_labels.py --a 100153F1S/comet/cite_vs_comet_auc.csv --a-name "previous labels, per-cell scoring" \
        --b labels/final/100153F1S/cite_vs_comet_auc.csv --b-name "new labels, cluster-based" \
        --title 100153F1S --out labels/final/figures/fig_auc_by_labels_100153F1S.png

Also writes the table beside the figure (same name, .csv): both AUCs, intervals and group sizes,
the change, and each set's share of COMET cells labeled Unassigned (from cite_vs_comet.py's
comet_unassigned_share; the legend states it, since those cells are left out of every AUC).
--not-comparable names proteins whose two AUCs score different groups (PSRGEN's CD4, whose group
shrinks when the T cells of unknown subset leave it): the figure shows "not comparable" in place of
the change and states the group sizes under the title. With --labels-a, --labels-b (the two label
tables) and --comet (the slide's COMET table), two more tables beside it:
    _groups.csv         for every protein, under each label set: expressing and other cells, T cells
                        left out of both because their CD4 / CD8 subset is unknown (CD4, CD8a), cells
                        in no scored lineage, median transcripts of
                        each group, and the COMET AUC three ways: all scored cells, only the cells
                        scored under both label sets, and only cells in one transcript band (--band)
    _amp_agreement.csv  among cells the second set relabeled (its xenium_label_source: subcluster,
                        cluster main type) with a confident AMP transfer (agree_cell_type at least
                        0.8), the share whose label names AMP's cell type under each set (the overall
                        share, the one to quote), the share with no comparable label (Proliferating,
                        Unassigned, and types AMP lacks) and the share among comparable labels, which
                        can rise just by moving disagreeing cells into labels AMP has no match for
and, for the cell type rules of CD3, CD56 and CD20 (--shift), three on how their groups change:
    _group_sizes.csv    the expressing group under each set, on the whole slide and in the COMET area
    _group_shift.csv    COMET intensity of the cells kept in the group, dropped from it, added to it
                        and never in it (scored under both sets, in neither group): median, share above
                        the never set's 90th percentile (chance 10%), AUC against the never set and
                        against the kept set, and the share like the kept cells (group_shift); then the
                        dropped cells split by whether the AMP transfer calls them the group's type, and
                        by the label they went to, each also against the never cells with that label
    _group_shift_amp.csv  the AMP transfer's call (pred_cell_type, B cells in a plasma state split off)
                        for each set, all cells and the confident ones (agree_cell_type at least 0.8)
"""
import argparse
import os
import sys
import textwrap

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
    cols = [PROTEINS[p][1] for p in PROTEINS]
    comet = pd.read_parquet(comet_path, columns=["cell_id"] + cols)
    sets = {}
    for name, lab in zip(names, (la, lb)):
        d = comet.merge(lab[LABEL_COLS], on="cell_id")
        sets[name] = d
    ids = sets[names[0]]["cell_id"]
    assert (ids.to_numpy() == sets[names[1]]["cell_id"].to_numpy()).all()
    rows = []
    for p in PROTEINS:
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


def shift_sets(p, la, lb):
    """Masks over cells (rows of la and lb, aligned) for one protein's cell type rule: kept in the
    expressing group, dropped from it, added to it, never in it (scored under both sets)."""
    g = []
    for lab in (la, lb):
        lin = lab["xenium_lineage"].astype(str).map(SLIDE_LINEAGE).to_numpy()
        pos, scored = slide_groups(p, lin, lab["xenium_cell_type"].astype(str).to_numpy())
        g.append((pos & scored, scored))
    (pa, sa), (pb, sb) = g
    return {"kept": pa & pb, "dropped": pa & ~pb, "added": ~pa & pb, "never": sa & sb & ~pa & ~pb}


AMP_TYPE = {"CD3": "T cell", "CD56": "NK", "CD20": "B cell"}     # the AMP transfer's call matching each rule's group
AMP_PLASMA = ["B-6", "B-7", "B-8"]                                # AMP's plasma cell clusters


def amp_calls(lab):
    """The AMP transfer's cell type per cell (pred_cell_type), its B cells in a plasma state
    (pred_state B-6 to B-8) split off as "B cell, plasma state"."""
    call = lab["pred_cell_type"].astype(str)
    plasma = call.eq("B cell") & lab["pred_state"].astype(str).isin(AMP_PLASMA)
    return call.where(~plasma, "B cell, plasma state").to_numpy()


def group_shift(la, lb, comet_path, proteins):
    """Group sizes, COMET intensity per set (kept, dropped, added, never; the dropped cells by the
    AMP transfer's call and by the label they went to) and the AMP transfer's calls per set. la needs
    pred_cell_type, pred_state and agree_cell_type. Returns three tables.

    kept_like_share reads a set as a mix of cells like the kept ones and cells like the never ones:
    (AUC against never - 0.5) / (kept's AUC against never - 0.5). Signal spilling over from
    neighbors raises it, so for the dropped cells it is an upper bound on the share that carry the
    protein the way the kept cells do."""
    comet = pd.read_parquet(comet_path, columns=["cell_id"] + [PROTEINS[p][1] for p in proteins])
    d = comet.merge(la, on="cell_id").merge(lb, on="cell_id", suffixes=("", "_b"))
    new_all = lb.set_index("cell_id").reindex(la["cell_id"]).reset_index()
    calls = amp_calls(d)
    sure = d["agree_cell_type"].to_numpy(float) >= 0.8
    new = d["xenium_cell_type_b"].astype(str).to_numpy()
    sizes, rows, amp = [], [], []
    for p in proteins:
        whole = shift_sets(p, la, new_all)
        sets = shift_sets(p, d, pd.DataFrame({"xenium_cell_type": d["xenium_cell_type_b"],
                                              "xenium_lineage": d["xenium_lineage_b"]}))
        n_a = [int((w["kept"] | w["dropped"]).sum()) for w in (whole, sets)]
        n_b = [int((w["kept"] | w["added"]).sum()) for w in (whole, sets)]
        sizes.append({"protein": p, "group": FINE[p][0], "whole_slide_a": n_a[0], "whole_slide_b": n_b[0],
                      "whole_slide_change": n_b[0] / n_a[0] - 1, "comet_area_a": n_a[1], "comet_area_b": n_b[1],
                      "comet_area_change": n_b[1] / n_a[1] - 1})
        raw = d[PROTEINS[p][1]].to_numpy(float)
        v = np.log1p(np.clip(raw, 0, None))
        p90 = np.quantile(v[sets["never"]], 0.9)
        same_type = calls == AMP_TYPE[p]
        kept_auc = mask_auc(v, sets["kept"], sets["never"])[0]

        def row(name, m, went_to="", ref=None):
            auc = mask_auc(v, m, sets["never"])[0]
            return {"protein": p, "set": name, "went_to": went_to, "n": int(m.sum()),
                    "share_amp_calls_group_type": float(same_type[m].mean()) if m.any() else np.nan,
                    "median_comet": float(np.median(raw[m])) if m.any() else np.nan,
                    "share_above_never_p90": float((v[m] > p90).mean()) if m.any() else np.nan,
                    "auc_vs_never": auc, "auc_vs_kept": mask_auc(v, m, sets["kept"])[0] if name != "kept" else np.nan,
                    "kept_like_share": (auc - 0.5) / (kept_auc - 0.5) if name != "kept" else np.nan,
                    "auc_vs_never_same_label": mask_auc(v, m, ref)[0] if ref is not None else np.nan,
                    "n_never_same_label": int(ref.sum()) if ref is not None else np.nan}
        rows += [row(name, m) for name, m in sets.items()]
        rows += [row(f"dropped, AMP calls {AMP_TYPE[p]}", sets["dropped"] & same_type),
                 row("dropped, AMP calls another type", sets["dropped"] & ~same_type)]
        for t in pd.Series(new[sets["dropped"]]).value_counts().index:
            ref = sets["never"] & (new == t)
            if not ref.any():      # labels never scored (Unassigned, Proliferating): every cell with the label in neither group
                ref = (new == t) & ~(sets["kept"] | sets["dropped"] | sets["added"])
            rows.append(row("dropped", sets["dropped"] & (new == t), went_to=t, ref=ref))
        for name, m in sets.items():
            c_all = pd.Series(calls[m]).value_counts()
            c_sure = pd.Series(calls[m & sure]).value_counts()
            for call in c_all.index:
                amp.append({"protein": p, "set": name, "amp_call": call, "n": int(c_all[call]),
                            "share": c_all[call] / m.sum(), "n_confident": int(c_sure.get(call, 0)),
                            "share_of_confident": c_sure.get(call, 0) / max(int((m & sure).sum()), 1)})
    return pd.DataFrame(sizes), pd.DataFrame(rows), pd.DataFrame(amp)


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
    ap.add_argument("--shift", default="CD3,CD56,CD20", help="cell type rules for the group change tables ('' for none)")
    ap.add_argument("--not-comparable", default="", help="comma separated proteins whose two AUCs score different groups")
    args = ap.parse_args()
    keep = ["expressing", "auc_comet", "auc_comet_lo90", "auc_comet_hi90", "n_comet_expressing", "n_comet_other"]
    a = pd.read_csv(args.a).set_index("protein")
    b = pd.read_csv(args.b).set_index("protein")
    unassigned = [float(x["comet_unassigned_share"].iloc[0]) if "comet_unassigned_share" in x else np.nan for x in (a, b)]
    t = a[keep].join(b[keep], lsuffix="_a", rsuffix="_b")
    t["change"] = t["auc_comet_b"] - t["auc_comet_a"]
    t["unassigned_share_a"], t["unassigned_share_b"] = unassigned
    not_comparable = [p for p in args.not_comparable.split(",") if p]
    t["comparable"] = ~t.index.isin(not_comparable)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    t.to_csv(os.path.splitext(args.out)[0] + ".csv")
    names = (args.a_name, args.b_name)
    stem = os.path.splitext(args.out)[0]
    pd.set_option("display.width", 250)
    la = lb = g = None
    if args.labels_a and args.labels_b:
        la = pd.read_parquet(args.labels_a, columns=LABEL_COLS + ["pred_cell_type", "pred_state", "agree_cell_type"])
        lb = pd.read_parquet(args.labels_b, columns=LABEL_COLS + ["xenium_label_source"])
        for lab in (la, lb):
            lab["cell_id"] = lab["cell_id"].astype(str)
        if args.comet:
            g = groups_table(la, lb, args.comet, names, tuple(int(x) for x in args.band.split(",")))
            g.to_csv(stem + "_groups.csv", index=False)
            print(g.round(3).to_string(index=False))
    notes = []
    for p in not_comparable:
        note = f"{p}: not comparable, the expressing group goes from {t.loc[p, 'n_comet_expressing_a']:,} to " \
               f"{t.loc[p, 'n_comet_expressing_b']:,} COMET cells"
        if g is not None:
            unknown = g.set_index(["protein", "labels"]).loc[(p, args.b_name), "n_left_out_subset_unknown"]
            note += f", with {unknown:,} T cells of unknown subset left out"
        notes.append(note)

    legend = {k: name + (f" (Unassigned {u:.1%} of COMET cells)" if np.isfinite(u) else "")
              for k, name, u in zip("ab", names, unassigned)}
    lines = [f"{args.title}: COMET AUC by label set" if args.title else "COMET AUC by label set"]
    lines += [w for n in notes for w in textwrap.wrap(n, 95)]
    height = 0.48 * len(t) + 1.8 + 0.22 * (len(lines) - 1)
    fig, ax = plt.subplots(figsize=(8.2, height))
    for i, (prot, r) in enumerate(t.iterrows()):
        ax.plot([r["auc_comet_a"], r["auc_comet_b"]], [i, i], color=GRID, lw=3, zorder=1)
        for k, color, dy in (("a", "#52514e", -0.12), ("b", "#2a78d6", 0.12)):
            ax.errorbar(r[f"auc_comet_{k}"], i + dy, xerr=[[r[f"auc_comet_{k}"] - r[f"auc_comet_lo90_{k}"]],
                                                           [r[f"auc_comet_hi90_{k}"] - r[f"auc_comet_{k}"]]],
                        fmt="o", color=color, ms=5.5, capsize=2.5, lw=1.3, zorder=2,
                        label=legend[k] if i == 0 else None)
        ax.text(1.005, i, f"{r['change']:+.3f}" if r["comparable"] else "not comparable", transform=ax.get_yaxis_transform(),
                va="center", fontsize=9, color=INK if abs(r["change"]) >= 0.01 or not r["comparable"] else INK2)
    ax.set_yticks(range(len(t)))
    ax.set_yticklabels([f"{p} ({r['expressing_b']})" for p, r in t.iterrows()], fontsize=9, color=INK)
    ax.invert_yaxis()
    ax.axvline(0.5, color=INK2, lw=0.8, ls=(0, (2, 2)))
    ax.set_xlim(0.45, 1.0)
    ax.set_xlabel("COMET AUC, expressing cells vs the rest (90% spatial block interval)", fontsize=9, color=INK2)
    fig.suptitle("\n".join(lines), x=0.01, y=0.995, ha="left", va="top", fontsize=11, color=INK)
    ax.legend(frameon=False, fontsize=9, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=1)   # clear of the data
    ax.tick_params(labelsize=8.5, colors=INK2)
    ax.grid(color=GRID, lw=0.6, axis="x")
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    fig.tight_layout()                                   # makes room for the suptitle
    fig.savefig(args.out, dpi=300, bbox_inches="tight")
    print(t[["auc_comet_a", "auc_comet_b", "change", "n_comet_expressing_a", "n_comet_expressing_b"]].round(3).to_string())
    print(f"wrote {args.out}")
    if la is not None:
        if args.comet and args.shift:
            for tab, suffix in zip(group_shift(la, lb, args.comet, args.shift.split(",")),
                                   ("_group_sizes", "_group_shift", "_group_shift_amp")):
                tab.to_csv(stem + suffix + ".csv", index=False)
        ag = amp_agreement(la, lb, names)
        ag.to_csv(stem + "_amp_agreement.csv", index=False)
        print(ag.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
