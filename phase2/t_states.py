"""T cell states: a versioned state layer over the cluster first T cell labels, called from RNA and
kept apart from them. It never changes a lineage label and is never used in COMET scoring.

    python phase2/t_states.py --slide 100153F1S --version v2 \
        --labels labels/tnk_v2_bplasma_v1_myeloid_v1/100153F1S/imputed_totalvi.parquet \
        --out labels/tnk_v2_bplasma_v1_myeloid_v1/100153F1S/t_states_v2.parquet \
        --summary results/labels/tnk_v2_bplasma_v1_myeloid_v1/t_states_v2/100153F1S

Versions: v1 (0ea1b3f) as below; v2 (the default) makes the gamma delta flag need CD3E or CD3D with
TRDC (CD3D is not on the panel), since 62% to 79% of NK cells detect TRDC.

Rules (a gene counts when the cell detects at least one transcript):
    type 17, strict   IL17A or IL17F
    type 17, broad    two of RORC, CCR6, IL23R
    type 1            IFNG with TBX21 or CXCR3; or TBX21 and CXCR3
    TRM               two of ITGAE, ZNF683, CXCR6
    Tph/Tfh           CXCL13 with PDCD1 or ICOS; an addition, not one of the clustering step's types
    Treg flag         FOXP3, only on slides whose labels have no Treg subcluster
    gamma delta flag  TRDC (v2: with CD3E or CD3D), only on slides whose labels have no gamma delta
                      subcluster
Every T cell of the labels is scored, with its subset in its own column: CD4 (CD4_T_cell), Treg,
CD8 (CD8_T_cell), gamma delta (gamma_delta_T_cell) and unresolved (T_cell). Names follow the subset:
Th17 and Th1 for CD4 T cells only, type 17 and type 1 for the others; Tph/Tfh for CD4 T cells and
CXCL13+ for the others; TRM for all. A cell meeting both type 17 tiers is named by the strict one.

Background: a rule's rate in the slide's cells that aren't T cells (every other label except
Unassigned and Proliferating), as is and at the T cells' transcript depth (the rate within each
decile of their transcript counts, weighted by their share in it), since detection rises with
depth. The higher of the two is the background. A rule is clearly above background in a group of
T cells when its rate is at least 3 times the background (so background explains at most a third
of the calls), at least 20 cells meet it, and a one-sided binomial p is below 0.001. A state is
named on a slide only where its rule is clearly above background in all the slide's T cells, and
in a subset only where it is also clearly above background in that subset. Where a rule falls
short, its result stays in its rule_ column and no state is named. These are chosen settings, not
derived ones: the three cutoffs and the background were set before any rate was seen; the
requirement to clear background in all T cells was added after the first rates (it removed one
call, the strict type 17 tier in the Treg subcluster: 23 cells, 3.5 times background).

The clustering step's own per cell calls (Th17, Th1, TRM, Treg and gamma_delta_T_cell in the slide's
current labels, --current) are set against the rules as agreement, not confirmation: the rules use
the clustering step's genes.

Writes:
    <out>                     one row per T cell: cell_id, xenium_cell_type, t_subset, rule_<rule>
                              (met), state_<rule> (met and named for this slide and subset),
                              t_states (the named states, "; " joined) and states_version
    <summary>_rates.csv       per rule, for all T cells and each subset: cells, cells meeting the
                              rule, rate, background (as is, depth weighted, the higher), ratio,
                              share of the calls background explains, p, whether the rule is clearly
                              above background, whether the state is named and why not; then each
                              rule's rate in the main types that aren't T cells
    <summary>_lab_agreement.csv  per clustering step call: its cells, those among the T cells here,
                              the share of those meeting the matching rule, the share of the T cells
                              meeting the rule that the step called so, and where the calls outside
                              the T cells are now
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

VERSION = "v2"
VERSIONS = ["v1", "v2"]
GENES = ["IL17A", "IL17F", "RORC", "CCR6", "IL23R", "IFNG", "TBX21", "CXCR3", "ITGAE", "ZNF683", "CXCR6",
         "CXCL13", "PDCD1", "ICOS", "FOXP3", "TRDC", "CD3E", "CD3D"]           # CD3D is not on the panel
SUBSET = {"CD4_T_cell": "CD4", "Treg": "Treg", "CD8_T_cell": "CD8", "gamma_delta_T_cell": "gamma delta",
          "T_cell": "unresolved"}
NOT_SCORED = ["Unassigned", "Proliferating"]       # no single identity: neither T cells nor background
STATE_LABELS = ["Th17", "Th1", "TRM"]               # per cell state labels of the current labels
# rule: (name in CD4 T cells, name in the other subsets)
NAMES = {"type17_strict": ("Th17 (strict)", "type 17 (strict)"),
         "type17_broad": ("Th17 (broad)", "type 17 (broad)"),
         "type1": ("Th1", "type 1"),
         "trm": ("TRM", "TRM"),
         "tph_tfh": ("Tph/Tfh", "CXCL13+"),
         "foxp3": ("FOXP3+ (Treg flag)", "FOXP3+ (Treg flag)"),
         "trdc": ("TRDC+ (gamma delta flag)", "TRDC+ (gamma delta flag)")}
FLAGS = {"foxp3": "Treg", "trdc": "gamma_delta_T_cell"}     # flags only where the labels lack this subcluster
LAB = {"Th17": ["type17_strict", "type17_broad"], "Th1": ["type1"], "TRM": ["trm"], "Treg": ["foxp3"],
       "gamma_delta_T_cell": ["trdc"]}                      # clustering step call: the matching rules
MIN_RATIO, MIN_CELLS, MAX_P = 3.0, 20, 1e-3
BACKGROUND_TYPES = ["Plasma_cell", "B_cell", "Macrophage", "Dendritic_cell", "NK_cell", "Stromal", "Endothelial"]


def rules(c, version=VERSION):
    """Boolean rule columns from a cells x genes count table (genes missing from it count as 0)."""
    d = c.reindex(columns=GENES, fill_value=0) > 0
    return pd.DataFrame({
        "type17_strict": d["IL17A"] | d["IL17F"],
        "type17_broad": d[["RORC", "CCR6", "IL23R"]].sum(1) >= 2,
        "type1": (d["IFNG"] & (d["TBX21"] | d["CXCR3"])) | (d["TBX21"] & d["CXCR3"]),
        "trm": d[["ITGAE", "ZNF683", "CXCR6"]].sum(1) >= 2,
        "tph_tfh": d["CXCL13"] & (d["PDCD1"] | d["ICOS"]),
        "foxp3": d["FOXP3"],
        "trdc": d["TRDC"] & (d["CD3E"] | d["CD3D"]) if version != "v1" else d["TRDC"]}, index=c.index)


def depth_weighted_rate(met_bg, depth_bg, depth_t, bins=10):
    """The background rate at the T cells' depth: the rate within each decile of their transcript
    counts, weighted by their share in it (deciles without background cells are skipped)."""
    edges = np.unique(np.quantile(depth_t, np.linspace(0, 1, bins + 1)[1:-1]))
    bt, bb = np.searchsorted(edges, depth_t, side="right"), np.searchsorted(edges, depth_bg, side="right")
    keep = [k for k in np.unique(bt) if (bb == k).any()]
    return float(np.average([met_bg[bb == k].mean() for k in keep], weights=[(bt == k).mean() for k in keep]))


def against_background(k, n, background):
    """(ratio, share of the calls background explains, one-sided binomial p, named) for k of n cells
    meeting a rule whose background rate is given."""
    from scipy.stats import binomtest
    rate = k / n if n else np.nan
    if background <= 0:
        ratio, p = (np.inf, 0.0) if k else (np.nan, 1.0)
    else:
        ratio, p = rate / background, binomtest(k, n, background, alternative="greater").pvalue
    explained = min(1.0, background / rate) if k else np.nan
    return ratio, explained, p, bool(k >= MIN_CELLS and ratio >= MIN_RATIO and p < MAX_P)


def call_rates(r, types, depth):
    """Each rule's rate in all T cells and in each subset against the slide's background, and its
    rate in the main types that aren't T cells. r: rule table; types: the labels; depth: transcripts
    per cell. Returns (rates table, {(rule, subset): named})."""
    types = np.asarray(types, dtype=object)
    is_t = np.isin(types, list(SUBSET))
    bg = ~is_t & ~np.isin(types, NOT_SCORED)
    subset = pd.Series(types).map(SUBSET).to_numpy()
    present = set(types)
    groups = [("all T cells", is_t)] + [(s, subset == s) for s in SUBSET.values() if (subset == s).any()]
    rows, named = [], {}
    for k in NAMES:
        met = r[k].to_numpy(bool)
        as_is = float(met[bg].mean())
        skipped = k in FLAGS and FLAGS[k] in present
        for g, m in groups:                             # all T cells first
            n, hits = int(m.sum()), int(met[m].sum())
            weighted = depth_weighted_rate(met[bg], depth[bg], depth[m])
            background = max(as_is, weighted)
            ratio, explained, p, above = against_background(hits, n, background)
            if g == "all T cells":
                above_all = above
            short = [why for why, fails in (("not clearly above background", not (ratio >= MIN_RATIO and p < MAX_P)),
                                            (f"fewer than {MIN_CELLS} cells", hits < MIN_CELLS)) if fails]
            note = (f"the labels have a {FLAGS[k]} subcluster" if skipped else "; ".join(short) if short else
                    "" if above_all else "not clearly above background in all T cells")
            ok = above and above_all and not skipped
            rows.append({"rule": k, "cells": g, "n": n, "n_meeting": hits, "rate": hits / n,
                         "background_as_is": as_is, "background_depth_weighted": weighted, "background": background,
                         "ratio": ratio, "share_background_explains": explained, "p": p,
                         "clearly_above_background": above, "named": ok, "note": note})
            if g != "all T cells":
                named[(k, g)] = ok
        for t in BACKGROUND_TYPES:
            m = types == t
            if m.any():
                rows.append({"rule": k, "cells": f"background: {t}", "n": int(m.sum()), "n_meeting": int(met[m].sum()),
                             "rate": float(met[m].mean())})
    return pd.DataFrame(rows), named


def name_states(t):
    """The named states of each T cell, "; " joined. t: t_subset and state_<rule> columns."""
    parts = []
    for k, (cd4, other) in NAMES.items():
        on = t[f"state_{k}"].to_numpy(bool)
        if k == "type17_broad":
            on = on & ~t["state_type17_strict"].to_numpy(bool)
        parts.append(np.where(on, np.where(t["t_subset"].to_numpy() == "CD4", cd4, other), ""))
    return ["; ".join(x for x in z if x) for z in zip(*parts)]


def state_layer(lab, r, named, version=VERSION):
    """One row per T cell of the labels: subset, rules met, states named."""
    is_t = lab["xenium_cell_type"].isin(list(SUBSET)).to_numpy()
    t = lab.loc[is_t, ["cell_id", "xenium_cell_type"]].copy()
    t["t_subset"] = t["xenium_cell_type"].map(SUBSET)
    for k in NAMES:
        t[f"rule_{k}"] = r.loc[is_t, k].to_numpy(bool)
        t[f"state_{k}"] = t[f"rule_{k}"].to_numpy() & t["t_subset"].map(lambda s, k=k: named.get((k, s), False)).to_numpy(bool)
    t["t_states"] = name_states(t)
    t["states_version"] = version
    return t.reset_index(drop=True)


def lab_agreement(types, current, r):
    """The clustering step's per cell calls against the matching rules (agreement, not confirmation)."""
    types, current = np.asarray(types, dtype=object), np.asarray(current, dtype=object)
    is_t = np.isin(types, list(SUBSET))
    rows = []
    for call, ks in LAB.items():
        was = current == call
        met = r[ks].any(axis=1).to_numpy(bool)
        inside = was & is_t
        outside = pd.Series(types[was & ~is_t]).value_counts().head(4)
        rows.append({"clustering_step_call": call, "matching_rules": " or ".join(ks), "n_calls": int(was.sum()),
                     "n_among_t_cells_here": int(inside.sum()),
                     "share_meeting_rule": float(met[inside].mean()) if inside.any() else np.nan,
                     "n_t_cells_meeting_rule": int((met & is_t).sum()),
                     "share_of_rule_cells_called_so": float(was[met & is_t].mean()) if (met & is_t).any() else np.nan,
                     "calls_outside_t_cells_now": "; ".join(f"{k} {v:,}" for k, v in outside.items())})
    return pd.DataFrame(rows)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--slide", required=True, help="slide folder (xenium/cell_feature_matrix.h5)")
    ap.add_argument("--labels", required=True, help="the cluster first label table")
    ap.add_argument("--current", default=None,
                    help="the slide's current label table, for the clustering step's calls (default <slide>/imputed_totalvi.parquet)")
    ap.add_argument("--out", required=True, help="the state layer (parquet)")
    ap.add_argument("--summary", required=True, help="path prefix for the summary tables")
    ap.add_argument("--version", default=VERSION, choices=VERSIONS, help="rule version")
    args = ap.parse_args(argv)
    from comet_diagnostics import Slide
    lab = pd.read_parquet(args.labels, columns=["cell_id", "xenium_cell_type", "xenium_transcript_counts"])
    lab["cell_id"] = lab["cell_id"].astype(str)
    lab["xenium_cell_type"] = lab["xenium_cell_type"].astype(str)
    stray = sorted(set(lab["xenium_cell_type"]) & set(STATE_LABELS))
    if stray:
        raise SystemExit(f"{args.labels} has per cell state labels ({', '.join(stray)}): score the cluster first labels")
    counts = Slide(args.slide).counts(GENES, None).reindex(lab["cell_id"].to_numpy()).fillna(0)
    r = rules(counts, args.version)
    r.index = lab.index
    rates, named = call_rates(r, lab["xenium_cell_type"].to_numpy(), lab["xenium_transcript_counts"].to_numpy(float))
    layer = state_layer(lab, r, named, args.version)
    cur = pd.read_parquet(args.current or os.path.join(args.slide, "imputed_totalvi.parquet"), columns=["cell_id", "xenium_cell_type"])
    cur = cur.assign(cell_id=cur["cell_id"].astype(str)).set_index("cell_id")["xenium_cell_type"].astype(str)
    agree = lab_agreement(lab["xenium_cell_type"].to_numpy(), cur.reindex(lab["cell_id"]).to_numpy(), r)
    for path in (args.out, args.summary):
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    layer.to_parquet(args.out, index=False)
    rates.to_csv(f"{args.summary}_rates.csv", index=False)
    agree.to_csv(f"{args.summary}_lab_agreement.csv", index=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 200)
    main_rows = rates[~rates["cells"].str.startswith("background:")]
    print(main_rows[["rule", "cells", "n", "n_meeting", "rate", "background", "ratio", "p", "clearly_above_background",
                     "named", "note"]]
          .to_string(index=False, float_format=lambda x: f"{x:.4g}"))
    print(layer["t_states"].replace("", "(none)").value_counts().head(25).to_string())
    print(agree.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print(f"wrote {args.out}, {args.summary}_rates.csv and {args.summary}_lab_agreement.csv")


if __name__ == "__main__":
    main()
