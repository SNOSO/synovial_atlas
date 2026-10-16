"""Checks on the final annotation (tag annotation-v1), none of which changes a label: where the
Unassigned cells come from, the possible innate lymphoid cells, the remaining round at low depth,
the proliferating cells' lineage, pDC genes inside a CD4 T subcluster, the Treg subcluster's FOXP3 and
CXCL13 cells and their B cell neighborhood, the osteoclast like subcluster, and CD31 in plasma cells.
What would change a label is written as a proposal table, for review.

    python phase2/annotation_checks.py <check> --slide 100153F1S --slide PSRGEN_051_023PA4 \
        --out labels/final/figures/checks --amp ~/AMP_RA/amp_ra_synovium_citeseq_2023-03-12.h5ad

Inputs, as laid out in the repository: labels/final/<slide>/imputed_totalvi.parquet (the final labels
and the AMP transfer), <slide>/imputed_totalvi.parquet (the current labels), each round's subclusters
(labels/rounds/<round>/<slide>/<lineage>_subclusters.parquet and .csv), <slide>/xenium/
(cell_feature_matrix.h5, cells.parquet) and <slide>/comet/<slide>_comet_registered.parquet (the COMET
area). A cell's round and subcluster are those that gave its final label (xenium_label_source).

Checks (each writes CSVs into --out, with a slide column):
    unassigned     final Unassigned cells by round and subcluster, whole slide and COMET area, with the
                   rule that left them unnamed and the AMP transfer's calls; and the cells that left the T
                   group (the CD3 rule's T cells) for Unassigned, by round and subcluster, with COMET CD3
    ilc            the T / NK subclusters left Unassigned with KIT and KLRB1 (ILC_TARGETS): detection of
                   ILC, mast and NK genes against the slide's mast, NK and T cells and AMP's ILC states
                   (NK-12, NK-13), KIT by distance to the nearest mast cell and its company of other mast
                   genes (spillover test), and the AMP transfer's calls
    remaining      the remaining round's subclusters at low depth: each lineage set's detection against
                   what that lineage's own cells detect at the subcluster's depth (expected detection
                   after thinning the labeled cells to that many transcripts), the v1 levels as a share
                   of it, what a depth matched rule would name (remaining v2, a proposal: set on
                   100153F1S, applied unchanged to PSRGEN), marker genes against the same expectation,
                   and COMET (each protein's AUC against the final rule's rest group) with AMP agreement
    proliferating  each Proliferating cell's round and that round's lineage (--layer-out writes the layer
                   labels/final/<slide>/proliferating_lineage_v1.parquet for cite_vs_comet.py
                   --lineage-layer), by round and subcluster; the COMET CD3 AUC with the T / NK round's
                   proliferating cells counted as T cells (a sensitivity row)
    pdc            pDC genes inside the T / NK subclusters named CD4 T or T (PDC_TARGETS): cells with pDC
                   genes and no T cell genes, their COMET CD3 and the AMP transfer's calls
    treg           the Treg subcluster's FOXP3, CXCL13 and PDCD1 cells, and the clustering step's
                   neighborhood enrichment (its own function, --script) with Tregs split by FOXP3 and by
                   CXCL13; on slides without Tregs, CD4 T cells split by CXCL13
    osteoclast     the myeloid round's Osteoclast subclusters: osteoclast genes (CALCR among them)
                   against macrophages and AMP's myeloid states, distance to the tissue edge and to the
                   lining, bone and cartilage genes nearby, the AMP transfer's calls, and a map
    plasma_cd31    COMET CD31 in plasma cells against cells neither vascular nor plasma, split by the
                   distance to the nearest endothelial cell, with PECAM1 RNA split the same way, AMP's
                   PECAM1 RNA and CD31 protein by cell type, and v1's CD31 AUC with plasma cells left out
    proposals      the AUCs and Unassigned share if remaining v2 (from remaining_v2_proposal.csv in --out, so
                   run remaining first) and an ILC step for ILC_TARGETS were applied (a what if; no label
                   changes)
    mixed_review   the subclusters the review listed as mixed (MIXED_REVIEW) in the v2 mixed flag's table
                   (labels/final/figures/mixed_v2_proposal/<slide>_subclusters.csv): their highest foreign
                   set and whether v2 flags them at its level and at three quarters of it
"""
import argparse
import os
import sys
from functools import cached_property

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from synatlas.io import read_csr_columns, read_obs_var, read_xenium_genes  # noqa: E402
from synatlas.scoring import (AMP_PLASMA, FINE, PROTEINS, SLIDE_LINEAGE, block_bootstrap_auc, mask_auc,  # noqa: E402
                              slide_groups, spatial_blocks)
from reannotate import LINEAGE, MARKERS  # noqa: E402

ROUNDS = {"tnk": "tnk_v2", "bplasma": "bplasma_v1", "myeloid": "myeloid_v1", "stromal": "stromal_v2",
          "vascular": "vascular_v1", "remaining": "remaining_v1"}
T_TYPES = FINE["CD3"][2]
TYPE_TO_AMP = {**{t: "T cell" for t in T_TYPES}, "NK_cell": "NK", "B_cell": "B cell", "Plasma_cell": "B cell",
               **{t: "Myeloid" for t in ["Macrophage", "Monocyte", "Dendritic_cell", "Neutrophil", "Mast_cell", "Osteoclast"]},
               "Stromal": "Fibroblast", "Pericyte_SMC": "Fibroblast", "Endothelial": "Endothelial",
               "Lymphatic_endothelial": "Endothelial"}
ILC_TARGETS = {"100153F1S": [("tnk", "10.6")], "PSRGEN_051_023PA4": [("tnk", "11.1"), ("tnk", "11.3")]}
ILC_GENES = ["KIT", "KLRB1", "TCF7", "TOX", "IL2RA", "RORC", "GATA3", "HPGDS", "CD3E", "CD3G", "TRDC", "IL1R1",
             "IL23R", "NCR2", "AHR", "ZBTB16", "PTGDR2", "IL1RL1"]
MAST_ONLY = ["MS4A2", "HDC", "CTSG", "GATA2", "CMA1", "SIGLEC6", "FCER1A", "HPGD", "SLC18A2"]   # mast genes beyond KIT
NK_GENES = ["KLRF1", "NCR1", "SH2D1B", "NCAM1", "KLRD1", "FCGR3A", "PRF1", "GZMB"]
PDC_TARGETS = {"100153F1S": [("tnk", "15")], "PSRGEN_051_023PA4": [("tnk", "14")]}
PDC_GENES = ["LILRA4", "CLEC4C", "IL3RA", "GZMB", "TCF4", "IRF7", "IRF8", "NRP1", "CD4"]
T_GENES = ["CD3E", "CD3G", "CD5", "CD6", "CD28", "BCL11B", "CD2", "LCK", "CD7"]
TREG_GENES = ["FOXP3", "CXCL13", "PDCD1", "CTLA4", "IL2RA", "ICOS", "TOX", "MAF", "BCL6", "CXCR5"]
OSTEO_GENES = ["CALCR", "ACP5", "CTSK", "MMP9", "NFATC1", "TNFRSF11A", "ITGB3"]
BONE_GENES = ["RUNX2", "ALPL", "SOST", "PHEX", "TNFSF11", "TNFRSF11B", "COL2A1", "COMP", "CHAD", "COL10A1"]
# remaining v2 (a proposal): the lineage a set names, the set, and the types whose cells give its expected detection
LOW_DEPTH = {"T_cell": ("T", T_TYPES), "B_cell": ("B_genes", ["B_cell"]), "Plasma_cell": ("plasma_genes", ["Plasma_cell"]),
             "Macrophage": ("myeloid_lineage", ["Macrophage", "Monocyte"]), "Stromal": ("fibro_genes", ["Stromal"]),
             "Endothelial": ("vascular_lineage", ["Endothelial"])}
LOW_DEPTH_SHARE, LOW_DEPTH_CLEAR, MIN_TRANSCRIPTS = 0.5, 2.0, 50
REMAINING_MARKERS = {"1": ["PECAM1"], "2": ["CD68", "CD14"], "3": ["PRG4"], "5": ["THY1"], "6": ["CD14", "CSF1R"],
                     "7": ["MS4A1", "CD79A"], "8": ["CD3E", "CD2"], "9": ["CD3E", "CD2"], "10": ["MZB1", "CD79A"]}
MARKER_LINEAGE = {"PECAM1": "Endothelial", "CD68": "Macrophage", "CD14": "Macrophage", "CSF1R": "Macrophage",
                  "PRG4": "Stromal", "THY1": "Stromal", "MS4A1": "B_cell", "CD79A": "B_cell", "CD3E": "T_cell",
                  "CD2": "T_cell", "MZB1": "Plasma_cell"}
AMP_STATE_GENES = sorted(set(ILC_GENES + MAST_ONLY + NK_GENES + OSTEO_GENES + ["PECAM1", "SPP1"]))
# the lineage rounds' low test, set against its own lineage's cells at the subcluster's depth (remaining)
ROUND_LOW = {"tnk": ("T", T_TYPES), "bplasma": ("B_lineage", ["B_cell", "Plasma_cell"]),
             "myeloid": ("myeloid_lineage", ["Macrophage", "Monocyte"]), "stromal": ("stromal_lineage", ["Stromal"]),
             "vascular": ("vascular_lineage", ["Endothelial"])}
MIXED_REVIEW = {"100153F1S": [("tnk_v2", x) for x in ["5", "12", "0", "8", "16", "18", "3", "10.3", "10.4"]]
                + [("myeloid_v1", x) for x in ["4", "1", "15"]] + [("bplasma_v1", x) for x in ["9", "2", "8"]]
                + [("stromal_v2", "4"), ("stromal_v2", "17")],
                "PSRGEN_051_023PA4": [("tnk_v2", x) for x in ["6", "3", "10"]] + [("myeloid_v1", x) for x in ["6", "2", "11"]]
                + [("vascular_v1", "3"), ("stromal_v2", "0")]}


def write(df, out, name):
    path = os.path.join(out, name)
    df.to_csv(path, index=False)
    print(f"wrote {path}")
    return df


def all_genes():
    """Every gene any check reads (one pass over the counts per slide)."""
    sets = [g for k in ("T", "B_genes", "plasma_genes", "myeloid_lineage", "fibro_genes", "vascular_lineage",
                        "mural_genes", "stromal_lineage") for g in MARKERS[k]]
    extra = ILC_GENES + MAST_ONLY + NK_GENES + PDC_GENES + T_GENES + TREG_GENES + OSTEO_GENES + BONE_GENES
    extra += [g for v in REMAINING_MARKERS.values() for g in v] + ["MKI67", "TOP2A", "KIT", "SPP1"]
    return sorted(set(sets + extra))


class Slide:
    def __init__(self, name):
        self.name = name

    @cached_property
    def final(self):
        t = pd.read_parquet(f"labels/final/{self.name}/imputed_totalvi.parquet",
                            columns=["cell_id", "x", "y", "xenium_cell_type", "xenium_lineage", "xenium_transcript_counts",
                                     "xenium_label_source", "pred_cell_type", "agree_cell_type", "pred_state"])
        t["cell_id"] = t["cell_id"].astype(str)
        for c in ("xenium_cell_type", "xenium_lineage", "pred_cell_type", "pred_state"):
            t[c] = t[c].astype(str)
        t["round"] = t["xenium_label_source"].str.replace(" subcluster", "", regex=False)
        t["subcluster"] = ""
        for rnd in ROUNDS:
            cells = self.round_cells(rnd)
            if cells is None:
                continue
            m = t["round"].eq(rnd).to_numpy()
            t.loc[m, "subcluster"] = t.loc[m, "cell_id"].map(cells.set_index("cell_id")["subcluster"]).to_numpy()
        return t

    @cached_property
    def current(self):
        t = pd.read_parquet(f"{self.name}/imputed_totalvi.parquet", columns=["cell_id", "xenium_cell_type", "xenium_lineage"])
        t["cell_id"] = t["cell_id"].astype(str)
        return t.astype(str)

    def round_cells(self, rnd):
        path = f"labels/rounds/{ROUNDS[rnd]}/{self.name}/{rnd}_subclusters.parquet"
        if not os.path.exists(path):
            return None
        c = pd.read_parquet(path)
        return c.assign(cell_id=c["cell_id"].astype(str), subcluster=c["subcluster"].astype(str))

    def round_table(self, rnd):
        return pd.read_csv(f"labels/rounds/{ROUNDS[rnd]}/{self.name}/{rnd}_subclusters.csv",
                           dtype={"subcluster": str}).set_index("subcluster")

    @cached_property
    def comet(self):
        c = pd.read_parquet(f"{self.name}/comet/{self.name}_comet_registered.parquet",
                            columns=["cell_id", "x", "y"] + [col for _, col, _ in PROTEINS.values()])
        return c.assign(cell_id=c["cell_id"].astype(str))

    @cached_property
    def counts(self):
        counts, total = read_xenium_genes(f"{self.name}/xenium/cell_feature_matrix.h5", all_genes())
        return counts.reindex(self.final["cell_id"].to_numpy()).fillna(0).astype(np.int32).assign(
            total_counts=total.reindex(self.final["cell_id"].to_numpy()).fillna(0).to_numpy())

    @cached_property
    def xy(self):
        """Cell centroids (um) in the final table's order, from xenium/cells.parquet."""
        c = pd.read_parquet(f"{self.name}/xenium/cells.parquet", columns=["cell_id", "x_centroid", "y_centroid"])
        c = c.assign(cell_id=c["cell_id"].astype(str)).set_index("cell_id").reindex(self.final["cell_id"])
        return c[["x_centroid", "y_centroid"]].to_numpy(float)

    def comet_cells(self):
        """COMET cells with the final labels (and their counts row index)."""
        f = self.final.reset_index().rename(columns={"index": "row"}).drop(columns=["x", "y"])
        return self.comet.merge(f, on="cell_id")


def detect(counts, genes):
    """Per cell, whether it detects each gene (at least one count)."""
    return counts[[g for g in genes if g in counts.columns]] > 0


def share_table(det, groups):
    """Detection share of each gene in each named group (groups: name -> boolean mask)."""
    rows = []
    for name, m in groups.items():
        rows.append({"group": name, "n_cells": int(m.sum()), **det[m].mean().round(4).to_dict()})
    return pd.DataFrame(rows)


def amp_calls(t, m, top=4):
    """The AMP transfer's cell type shares and top states for the cells in m."""
    names = amp_state_names()
    calls = t.loc[m, "pred_cell_type"].value_counts(normalize=True)
    sure = (t["agree_cell_type"].to_numpy(float) >= 0.8) & m
    states = t.loc[m, "pred_state"].map(lambda s: names.get(s, s)).value_counts(normalize=True).head(top)
    return {"amp_calls": "; ".join(f"{k} {v:.0%}" for k, v in calls.items() if v >= 0.01),
            "amp_confident_share": float(sure.sum() / max(m.sum(), 1)),
            "amp_top_states": "; ".join(f"{k} {v:.0%}" for k, v in states.items())}


_AMP_NAMES = {}


def amp_state_names(path=None):
    if path:
        obs, _ = read_obs_var(path)
        names = obs["cluster_name"].astype(str).unique()
        _AMP_NAMES.update({n.split(":")[0]: n for n in names})
    return _AMP_NAMES


def amp_reference(path, genes):
    """AMP cells: cell_type, cluster code and name, and whether each detects each gene (full RNA)."""
    obs, var = read_obs_var(path)
    have = [g for g in genes if g in var]
    X = read_csr_columns(path, [var.get_loc(g) for g in have], verbose=False)
    det = pd.DataFrame((X > 0).toarray(), columns=have)
    det["cell_type"] = obs["cell_type"].astype(str).to_numpy()
    det["cluster_name"] = obs["cluster_name"].astype(str).to_numpy()
    det["cluster"] = det["cluster_name"].str.split(":").str[0]
    return det, obs


def auc_ci(v, pos, neg, blocks, W):
    a, n_pos, n_neg = mask_auc(v, pos, neg)
    if not np.isfinite(a):
        return a, np.nan, np.nan, n_pos, n_neg
    lo, hi = np.nanquantile(block_bootstrap_auc(v, pos, neg, blocks, W), [0.05, 0.95])
    return a, float(lo), float(hi), n_pos, n_neg


def boot_weights(xy, block_um=1000.0, n_boot=500, seed=0):
    blocks = spatial_blocks(xy, block_um)
    rng = np.random.default_rng(seed)
    nb = int(blocks.max() + 1)
    return blocks, np.stack([np.bincount(rng.integers(0, nb, nb), minlength=nb) for _ in range(n_boot)])


def log1p0(x):
    return np.log1p(np.clip(np.asarray(x, float), 0, None))


# ------------------------------------------------------------------------------------- unassigned

def reason(rule):
    if rule.startswith("median"):
        return "few transcripts (median under 50)"
    if rule.startswith("few") and "no other identity" in rule:
        return "lineage genes low, no other identity"
    return {"no clear identity": "no clear identity (remaining round)",
            "neither B nor plasma genes clear": "neither B nor plasma genes clear"}.get(rule, rule)


def unassigned(slides, out, **_):
    rows, summary, trows = [], [], []
    for s in slides:
        f, cur = s.final, s.current.set_index("cell_id").reindex(s.final["cell_id"])
        in_comet = f["cell_id"].isin(s.comet["cell_id"]).to_numpy()
        u = f["xenium_cell_type"].eq("Unassigned").to_numpy()
        for name, lab in (("current labels", cur["xenium_cell_type"].to_numpy()), ("final labels", f["xenium_cell_type"].to_numpy())):
            m = lab == "Unassigned"
            summary.append({"slide": s.name, "labels": name, "unassigned": int(m.sum()), "share": float(m.mean()),
                            "unassigned_comet_area": int((m & in_comet).sum()), "share_comet_area": float(m[in_comet].mean())})
        tables = {r: s.round_table(r) for r in ROUNDS if s.round_cells(r) is not None}
        for (rnd, sub), g in f[u].groupby(["round", "subcluster"]):
            tab = tables[rnd].loc[sub]
            m = u & f["round"].eq(rnd).to_numpy() & f["subcluster"].eq(sub).to_numpy()
            rows.append({"slide": s.name, "round": rnd, "subcluster": sub, "unassigned": int(m.sum()),
                         "unassigned_comet_area": int((m & in_comet).sum()), "subcluster_cells": int(tab["n_cells"]),
                         "median_transcripts": float(tab["median_transcripts"]), "rule": tab["rule"],
                         "reason": reason(tab["rule"]), **amp_calls(f, m)})
        # the CD3 rule's T cells that went to Unassigned
        was_t = np.isin(cur["xenium_cell_type"].to_numpy(), T_TYPES)
        d = s.comet_cells()
        c = cur.reindex(d["cell_id"])
        lin_a = c["xenium_lineage"].map(SLIDE_LINEAGE).to_numpy()
        lin_b = d["xenium_lineage"].map(SLIDE_LINEAGE).to_numpy()
        pa, sa = slide_groups("CD3", lin_a, c["xenium_cell_type"].to_numpy())
        pb, sb = slide_groups("CD3", lin_b, d["xenium_cell_type"].to_numpy())
        never, kept = sa & sb & ~pa & ~pb, pa & sa & pb & sb
        v = log1p0(d[PROTEINS["CD3"][1]])
        raw = d[PROTEINS["CD3"][1]].to_numpy(float)
        kept_auc = mask_auc(v, kept, never)[0]
        moved = np.isin(c["xenium_cell_type"].to_numpy(), T_TYPES) & d["xenium_cell_type"].eq("Unassigned").to_numpy()
        groups = [("all", moved)] + [(f"{r} {sc_}", moved & d["round"].eq(r).to_numpy() & d["subcluster"].eq(sc_).to_numpy())
                                     for r, sc_ in d.loc[moved, ["round", "subcluster"]].value_counts().index]
        for name, m in groups:
            if not m.any():
                continue
            auc = mask_auc(v, m, never)[0]
            rnd, sub = (name.split(" ") + [""])[:2] if name != "all" else ("all", "")
            tab = tables[rnd].loc[sub] if rnd in tables else None
            whole = was_t & u & (f["round"].eq(rnd).to_numpy() & f["subcluster"].eq(sub).to_numpy() if rnd in tables else True)
            trows.append({"slide": s.name, "round": rnd, "subcluster": sub, "n_whole_slide": int(whole.sum()),
                          "n_comet_area": int(m.sum()), "rule": tab["rule"] if tab is not None else "",
                          "median_transcripts": float(np.median(d.loc[m, "xenium_transcript_counts"])),
                          "share_amp_calls_t": float((d.loc[m, "pred_cell_type"] == "T cell").mean()),
                          "median_cd3": float(np.median(raw[m])), "cd3_auc_vs_never_t": auc,
                          "cd3_kept_like_share": (auc - 0.5) / (kept_auc - 0.5) if np.isfinite(auc) else np.nan,
                          "kept_t_cd3_auc_vs_never_t": kept_auc})
    write(pd.DataFrame(summary), out, "unassigned_summary.csv")
    t = pd.DataFrame(rows).sort_values(["slide", "unassigned"], ascending=[True, False])
    write(t, out, "unassigned_by_subcluster.csv")
    by = t.groupby(["slide", "round", "reason"])[["unassigned", "unassigned_comet_area"]].sum().reset_index()
    write(by, out, "unassigned_by_reason.csv")
    write(pd.DataFrame(trows), out, "t_to_unassigned.csv")
    pd.set_option("display.width", 250)
    pd.set_option("display.max_colwidth", 80)
    print(pd.DataFrame(summary).round(4).to_string(index=False))
    print(by.to_string(index=False))
    print(t.head(25).drop(columns=["amp_top_states"]).round(3).to_string(index=False))
    print(pd.DataFrame(trows).round(3).to_string(index=False))


# ------------------------------------------------------------------------------------------- ilc

def nearest_distance(xy_from, xy_to):
    from scipy.spatial import cKDTree
    if len(xy_to) == 0:
        return np.full(len(xy_from), np.inf)
    return cKDTree(xy_to).query(xy_from, workers=-1)[0]


def ilc(slides, out, amp=None, **_):
    genes = ILC_GENES + MAST_ONLY + NK_GENES
    rows, spill, calls = [], [], []
    for s in slides:
        f, det = s.final, detect(s.counts, genes)
        typ = f["xenium_cell_type"].to_numpy()
        groups = {}
        for rnd, sub in ILC_TARGETS.get(s.name, []):
            groups[f"{rnd} {sub}"] = (f["round"].eq(rnd) & f["subcluster"].eq(sub)).to_numpy()
        groups.update({"mast cells": typ == "Mast_cell", "NK cells": typ == "NK_cell", "T cells": np.isin(typ, T_TYPES)})
        t = share_table(det, groups)
        t.insert(0, "slide", s.name)
        t.insert(3, "median_transcripts", [float(np.median(f.loc[m, "xenium_transcript_counts"])) for m in groups.values()])
        rows.append(t)
        mast_xy = s.xy[typ == "Mast_cell"]
        dist = nearest_distance(s.xy, mast_xy)
        kit = det["KIT"].to_numpy()
        other_mast = det[[g for g in MAST_ONLY if g in det]].any(axis=1).to_numpy()
        for name, m in groups.items():
            if name == "mast cells":
                continue
            for band, b in (("under 10 um", dist < 10), ("10 to 30 um", (dist >= 10) & (dist <= 30)), ("over 30 um", dist > 30)):
                mm = m & b
                spill.append({"slide": s.name, "group": name, "distance_to_nearest_mast_cell": band, "n_cells": int(mm.sum()),
                              "share_kit": float(kit[mm].mean()) if mm.any() else np.nan,
                              "share_kit_with_other_mast_genes": float((kit & other_mast)[mm].mean()) if mm.any() else np.nan,
                              "share_other_mast_genes": float(other_mast[mm].mean()) if mm.any() else np.nan})
            spill.append({"slide": s.name, "group": name, "distance_to_nearest_mast_cell": "median (um)", "n_cells": int(m.sum()),
                          "share_kit": float(np.median(dist[m])), "share_kit_with_other_mast_genes": np.nan,
                          "share_other_mast_genes": np.nan})
        for name, m in groups.items():
            calls.append({"slide": s.name, "group": name, "n_cells": int(m.sum()), **amp_calls(f, m, top=5)})
    t = pd.concat(rows, ignore_index=True)
    if amp:
        ref, _ = amp_reference(amp, genes)
        groups = {"AMP NK-12: IL7R+ ILC": ref["cluster"].eq("NK-12"), "AMP NK-13: IL7R+CD161+ ILC": ref["cluster"].eq("NK-13"),
                  "AMP NK, other states": ref["cell_type"].eq("NK") & ~ref["cluster"].isin(["NK-12", "NK-13"]),
                  "AMP T cells": ref["cell_type"].eq("T cell")}
        a = share_table(ref[[g for g in genes if g in ref]], {k: v.to_numpy() for k, v in groups.items()})
        a.insert(0, "slide", "AMP reference")
        t = pd.concat([t, a], ignore_index=True)
    write(t, out, "ilc_detection.csv")
    write(pd.DataFrame(spill), out, "ilc_kit_spillover.csv")
    write(pd.DataFrame(calls), out, "ilc_amp_calls.csv")
    pd.set_option("display.width", 300)
    print(t[["slide", "group", "n_cells", "median_transcripts"] + [g for g in genes if g in t]].round(3).to_string(index=False))
    print(pd.DataFrame(spill).round(3).to_string(index=False))
    print(pd.DataFrame(calls).round(3).to_string(index=False))


# ------------------------------------------------------------------------------------- remaining

def expected_detection(counts, genes, ref, depths):
    """The share of genes a cell of the reference set (ref: boolean mask) detects when thinned to each
    depth: each cell with N >= n transcripts keeps each one with probability n / N, so a gene with c
    counts is still detected with probability 1 - (1 - n / N)^c. The mean over genes and cells."""
    tot = counts["total_counts"].to_numpy(float)
    c = counts[[g for g in genes if g in counts.columns]].to_numpy(float)
    out = []
    for n in depths:
        m = ref & (tot >= n)
        p = 1.0 - (1.0 - n / tot[m])[:, None] ** c[m]
        out.append(float(p.mean()) if m.any() else np.nan)
    return np.array(out)


EARLY_STEPS = {"Proliferating", "Mast_cell", "Adipocyte", "Schwann_cell", "Chondrocyte", "Dendritic_cell"}


def low_depth_call(ratios):
    """Remaining v2's lineage step (a proposal; it replaces v1's T, B and broad steps, after the same
    depth floor, proliferation, mast, fat, nerve, cartilage and dendritic steps): the lineage whose set
    reaches at least half its expected detection at the subcluster's depth while every other set stays
    under half of that share."""
    r = pd.Series(ratios).dropna().sort_values(ascending=False)
    if len(r) and r.iloc[0] >= LOW_DEPTH_SHARE and (len(r) == 1 or r.iloc[0] >= LOW_DEPTH_CLEAR * r.iloc[1]):
        return r.index[0]
    return "Unassigned"


def remaining(slides, out, **_):
    rows, markers, comet_rows, lowrows = [], [], [], []
    for s in slides:
        f, counts = s.final, s.counts
        typ = f["xenium_cell_type"].to_numpy()
        tab = s.round_table("remaining")
        cells = s.round_cells("remaining")
        tx = f.set_index("cell_id")["xenium_transcript_counts"]
        depth = cells.assign(tx=cells["cell_id"].map(tx)).groupby("subcluster")["tx"].median()
        grid = np.unique(np.clip(np.round(depth.to_numpy()), 1, None).astype(int))
        exp = {}
        for name, (key, types) in LOW_DEPTH.items():
            exp[name] = dict(zip(grid, expected_detection(counts, MARKERS[key], np.isin(typ, types), grid)))
        bg = {}
        for g in sorted({x for v in REMAINING_MARKERS.values() for x in v}):
            own = np.isin(typ, LOW_DEPTH[MARKER_LINEAGE[g]][1])
            rest = ~own & ~np.isin(typ, ["Unassigned", "Proliferating"])
            bg[g] = (dict(zip(grid, expected_detection(counts, [g], own, grid))), dict(zip(grid, expected_detection(counts, [g], rest, grid))))
        det_cells = detect(counts, sorted(bg)).set_index(f["cell_id"])
        for sub, r in tab.iterrows():
            n = int(np.clip(np.round(depth[sub]), 1, None))
            ratios = {name: r[key] / exp[name][n] for name, (key, _) in LOW_DEPTH.items()}
            depth_call = low_depth_call(ratios)
            early = r["label"] in EARLY_STEPS or float(r["median_transcripts"]) < MIN_TRANSCRIPTS
            call = r["label"] if early else depth_call
            v1_levels = {"T_cell": 0.2, "B_cell": 0.2, "Plasma_cell": 0.4, "Macrophage": 0.4, "Stromal": 0.4, "Endothelial": 0.4}
            rows.append({"slide": s.name, "subcluster": sub, "n_cells": int(r["n_cells"]), "median_transcripts": float(depth[sub]),
                         "label_v1": r["label"], "rule_v1": r["rule"], "label_v2_proposal": call,
                         "changed": call != r["label"], "depth_matched_call_ignoring_the_floor": depth_call,
                         **{f"{name}_set": round(float(r[LOW_DEPTH[name][0]]), 3) for name in LOW_DEPTH},
                         **{f"{name}_expected": round(exp[name][n], 3) for name in LOW_DEPTH},
                         **{f"{name}_ratio": round(ratios[name], 3) for name in LOW_DEPTH},
                         **{f"{name}_v1_level_over_expected": round(v1_levels[name] / exp[name][n], 3) for name in LOW_DEPTH}})
            for g in REMAINING_MARKERS.get(sub, []) if s.name == "100153F1S" else []:
                m = cells.loc[cells["subcluster"] == sub, "cell_id"]
                markers.append({"slide": s.name, "subcluster": sub, "gene": g, "lineage": MARKER_LINEAGE[g],
                                "detection": float(det_cells.loc[m, g].mean()), "expected_in_lineage_at_depth": bg[g][0][n],
                                "expected_in_other_labeled_cells_at_depth": bg[g][1][n]})
        # COMET: each protein's AUC of the subcluster's cells against the final rule's rest group
        d = s.comet_cells()
        lin = d["xenium_lineage"].map(SLIDE_LINEAGE).to_numpy()
        blocks, W = boot_weights(d[["x", "y"]].to_numpy(float))
        rem = d["round"].eq("remaining").to_numpy()
        for prot in ("CD3", "CD20", "CD14", "CD68", "CD31", "CD45", "HLA-DR"):
            v = log1p0(d[PROTEINS[prot][1]])
            pos, scored = slide_groups(prot, lin, d["xenium_cell_type"].to_numpy())
            rest = ~pos & scored
            expressing = mask_auc(v, pos & scored, rest)[0]
            for sub in tab.index:
                m = rem & d["subcluster"].eq(sub).to_numpy()
                if m.sum() < 20:
                    continue
                a, lo, hi, n_pos, _ = auc_ci(v, m, rest, blocks, W)
                proposed = rows[[i for i, x in enumerate(rows) if x["slide"] == s.name and x["subcluster"] == sub][0]]["label_v2_proposal"]
                amp_type = TYPE_TO_AMP.get(proposed)
                comet_rows.append({"slide": s.name, "subcluster": sub, "protein": prot, "n_comet": int(m.sum()),
                                   "auc_vs_rest": a, "auc_lo90": lo, "auc_hi90": hi, "expressing_group_auc_vs_rest": expressing,
                                   "expressing_like_share": (a - 0.5) / (expressing - 0.5) if np.isfinite(a) else np.nan,
                                   "label_v2_proposal": proposed,
                                   "share_amp_calls_proposed_type": float((d.loc[m, "pred_cell_type"] == amp_type).mean()) if amp_type else np.nan,
                                   "share_amp_calls_proposed_type_confident": float(
                                       ((d.loc[m, "pred_cell_type"] == amp_type) & (d.loc[m, "agree_cell_type"] >= 0.8)).sum()
                                       / max(int((m & (d["agree_cell_type"].to_numpy(float) >= 0.8)).sum()), 1)) if amp_type else np.nan,
                                   **amp_calls(d, m, top=3)})
        # the lineage rounds' subclusters left Unassigned for few lineage genes, against the same expectation
        for rnd, (key, types) in ROUND_LOW.items():
            if s.round_cells(rnd) is None:
                continue
            rt = s.round_table(rnd)
            if key not in rt:
                continue
            low = rt[(rt["label"] == "Unassigned") & rt["rule"].str.startswith(("few", "median"))]
            for sub, r in low.iterrows():
                n = int(np.clip(np.round(float(r["median_transcripts"])), 1, None))
                e = expected_detection(counts, MARKERS[key], np.isin(typ, types), [n])[0]
                lowrows.append({"slide": s.name, "round": rnd, "subcluster": sub, "n_cells": int(r["n_cells"]),
                                "median_transcripts": float(r["median_transcripts"]), "rule": r["rule"], "set": key,
                                "detection": float(r[key]), "expected_in_lineage_at_depth": e, "ratio": float(r[key]) / e,
                                "under_the_depth_floor": float(r["median_transcripts"]) < MIN_TRANSCRIPTS})
    t = pd.DataFrame(rows)
    write(t, out, "remaining_v2_proposal.csv")
    write(pd.DataFrame(lowrows), out, "remaining_lineage_rounds_low_depth.csv")
    write(pd.DataFrame(markers), out, "remaining_marker_genes.csv")
    write(pd.DataFrame(comet_rows), out, "remaining_comet.csv")
    pd.set_option("display.width", 320)
    cols = ["slide", "subcluster", "n_cells", "median_transcripts", "label_v1", "label_v2_proposal"] + \
           [f"{n}_ratio" for n in LOW_DEPTH] + [f"{n}_v1_level_over_expected" for n in ("T_cell", "B_cell", "Plasma_cell")]
    print(t[cols].to_string(index=False))
    print(pd.DataFrame(markers).round(3).to_string(index=False))
    print(pd.DataFrame(lowrows).round(3).to_string(index=False))
    c = pd.DataFrame(comet_rows)
    print(c[c["slide"].eq("100153F1S")].drop(columns=["amp_top_states"]).round(3).to_string(index=False))


# ---------------------------------------------------------------------------------- proliferating

def proliferating(slides, out, layer_out=False, **_):
    rows, auc_rows = [], []
    for s in slides:
        f = s.final
        m = f["xenium_cell_type"].eq("Proliferating").to_numpy()
        layer = f.loc[m, ["cell_id", "round", "subcluster"]].copy()
        layer["lineage"] = layer["round"].map(LINEAGE)
        layer["rule_version"] = "v1"
        if layer_out:
            path = f"labels/final/{s.name}/proliferating_lineage_v1.parquet"
            layer.to_parquet(path, index=False)
            print(f"wrote {path}")
        in_comet = layer["cell_id"].isin(s.comet["cell_id"])
        for (rnd, sub), g in layer.groupby(["round", "subcluster"]):
            rows.append({"slide": s.name, "round": rnd, "subcluster": sub, "lineage": LINEAGE.get(rnd) or "none (remaining round)",
                         "n_whole_slide": len(g), "n_comet_area": int(in_comet[g.index].sum())})
        # CD3 with the T / NK round's proliferating cells counted as T cells (a sensitivity row)
        d = s.comet_cells()
        blocks, W = boot_weights(d[["x", "y"]].to_numpy(float))
        v = log1p0(d[PROTEINS["CD3"][1]])
        typ = d["xenium_cell_type"].to_numpy()
        lin = d["xenium_lineage"].map(SLIDE_LINEAGE).to_numpy()
        prolif_tnk = (typ == "Proliferating") & d["round"].eq("tnk").to_numpy()
        pos, scored = slide_groups("CD3", lin, typ)
        base = auc_ci(v, pos & scored, ~pos & scored, blocks, W)
        alt = auc_ci(v, (pos & scored) | prolif_tnk, ~pos & scored, blocks, W)
        alone = auc_ci(v, prolif_tnk, ~pos & scored, blocks, W)
        for name, (a, lo, hi, n_pos, n_neg) in (("final labels", base), ("T / NK round's proliferating cells as T cells", alt),
                                                ("those proliferating cells alone, against the rest", alone)):
            auc_rows.append({"slide": s.name, "protein": "CD3", "scoring": name, "auc": a, "lo90": lo, "hi90": hi,
                             "n_expressing": n_pos, "n_rest": n_neg})
    write(pd.DataFrame(rows), out, "proliferating_by_round.csv")
    write(pd.DataFrame(auc_rows), out, "proliferating_cd3_sensitivity.csv")
    print(pd.DataFrame(rows).to_string(index=False))
    print(pd.DataFrame(auc_rows).round(4).to_string(index=False))


# ------------------------------------------------------------------------------------------- pdc

def pdc(slides, out, **_):
    rows, gene_rows = [], []
    for s in slides:
        f, counts = s.final, s.counts
        det = detect(counts, PDC_GENES + T_GENES)
        pdc_genes = det[["LILRA4", "CLEC4C"]].any(axis=1).to_numpy()
        t_any = det[[g for g in MARKERS["T"] if g in det]].any(axis=1).to_numpy()
        cd3 = det[["CD3E", "CD3G"]].any(axis=1).to_numpy()
        d = s.comet_cells()
        row_of = d["row"].to_numpy()
        v = log1p0(d[PROTEINS["CD3"][1]])
        lin = d["xenium_lineage"].map(SLIDE_LINEAGE).to_numpy()
        pos, scored = slide_groups("CD3", lin, d["xenium_cell_type"].to_numpy())
        others = ~pos & scored
        for rnd, sub in PDC_TARGETS.get(s.name, []):
            m = (f["round"].eq(rnd) & f["subcluster"].eq(sub)).to_numpy()
            label = f.loc[m, "xenium_cell_type"].iloc[0]
            groups = {"all cells": m, "pDC genes (LILRA4 or CLEC4C)": m & pdc_genes,
                      "pDC genes, no T cell genes (CD3E, CD3G, CD5, CD6, CD28, BCL11B)": m & pdc_genes & ~t_any,
                      "pDC genes, no CD3E or CD3G": m & pdc_genes & ~cd3, "T cell genes, no pDC genes": m & t_any & ~pdc_genes}
            for name, g in groups.items():
                mc = g[row_of]
                rows.append({"slide": s.name, "subcluster": f"{rnd} {sub}", "label": label, "cells": name,
                             "n_cells": int(g.sum()), "share_of_subcluster": float(g.sum() / m.sum()),
                             "n_comet": int(mc.sum()), "median_cd3": float(np.median(d.loc[mc, PROTEINS["CD3"][1]])) if mc.any() else np.nan,
                             "cd3_auc_vs_non_t": mask_auc(v, mc, others)[0], **amp_calls(f, g, top=3)})
            t = share_table(det, {f"{rnd} {sub} ({label})": m,
                                  "dendritic cells detecting pDC genes": (f["xenium_cell_type"].eq("Dendritic_cell")
                                                                         & pdc_genes).to_numpy(),
                                  "CD4 T cells": f["xenium_cell_type"].eq("CD4_T_cell").to_numpy()})
            t.insert(0, "slide", s.name)
            gene_rows.append(t)
        rows.append({"slide": s.name, "subcluster": "T cells (CD3 rule)", "label": "", "cells": "reference",
                     "n_cells": int(np.isin(f["xenium_cell_type"], T_TYPES).sum()), "n_comet": int((pos & scored).sum()),
                     "median_cd3": float(np.median(d.loc[pos & scored, PROTEINS["CD3"][1]])),
                     "cd3_auc_vs_non_t": mask_auc(v, pos & scored, others)[0]})
    write(pd.DataFrame(rows), out, "pdc_in_tnk.csv")
    write(pd.concat(gene_rows, ignore_index=True), out, "pdc_genes.csv")
    pd.set_option("display.width", 300)
    pd.set_option("display.max_colwidth", 70)
    print(pd.DataFrame(rows).drop(columns=["amp_top_states"], errors="ignore").round(3).to_string(index=False))
    print(pd.concat(gene_rows, ignore_index=True).round(3).to_string(index=False))


# ------------------------------------------------------------------------------------------ treg

def neighborhood(lab, s, cell_type, tmp):
    """The clustering step's neighborhood enrichment (log2 observed over expected) with the given cell
    type labels, from its own functions; Unassigned cells are left out of the types, as it does."""
    import anndata as ad
    from pathlib import Path
    a = ad.AnnData(obs=pd.DataFrame({"cell_type": pd.Categorical(cell_type)}, index=s.final["cell_id"].to_numpy()))
    a.obsm["spatial"] = s.xy
    keep = np.isfinite(s.xy).all(axis=1)
    a = a[keep].copy()
    a.obsp["spatial_connectivities"] = lab.build_spatial_connectivities(a, n_neighbors=lab.SPATIAL_NEIGHBORS)
    lab.plot_neighborhood_enrichment(a, "tmp", Path(tmp))
    return pd.read_csv(os.path.join(tmp, "tmp_neighborhood_enrichment_log2fc.csv"), index_col=0)


def treg(slides, out, script=None, **_):
    import tempfile
    import matplotlib
    matplotlib.use("Agg")
    from annotation_figures import LAB_SCRIPT, load_lab_module
    lab = load_lab_module(script or LAB_SCRIPT)
    rows, enr = [], []
    for s in slides:
        f = s.final
        det = detect(s.counts, TREG_GENES)
        typ = f["xenium_cell_type"].to_numpy().astype(object)
        foxp3, cxcl13, pdcd1 = (det[g].to_numpy() for g in ("FOXP3", "CXCL13", "PDCD1"))
        groups = {}
        treg_subs = f.loc[typ == "Treg", ["round", "subcluster"]].drop_duplicates().itertuples(index=False)
        for rnd, sub in treg_subs:
            groups[f"Treg, {rnd} {sub}"] = (f["round"].eq(rnd) & f["subcluster"].eq(sub)).to_numpy()
        groups["CD4 T cells"] = typ == "CD4_T_cell"
        for name, m in groups.items():
            rows.append({"slide": s.name, "group": name, "n_cells": int(m.sum()), **det[m].mean().round(4).to_dict(),
                         "FOXP3_and_CXCL13": float((foxp3 & cxcl13)[m].mean()), "CXCL13_not_FOXP3": float((cxcl13 & ~foxp3)[m].mean()),
                         "CXCL13_and_PDCD1": float((cxcl13 & pdcd1)[m].mean())})
        splits = []
        if (typ == "Treg").any():
            t = typ == "Treg"
            splits += [("Tregs as labeled", typ),
                       ("Tregs split by FOXP3", np.where(t, np.where(foxp3, "Treg FOXP3+", "Treg FOXP3-"), typ)),
                       ("Tregs split by CXCL13 and FOXP3", np.where(t, np.where(cxcl13 & ~foxp3, "Treg CXCL13+ FOXP3-", "Treg other"), typ))]
        c4 = typ == "CD4_T_cell"
        splits += [("CD4 T cells split by CXCL13", np.where(c4, np.where(cxcl13, "CD4 T CXCL13+", "CD4 T CXCL13-"), typ))]
        with tempfile.TemporaryDirectory() as tmp:
            for name, ct in splits:
                e = neighborhood(lab, s, ct, tmp)
                focus = [x for x in e.index if x.startswith(("Treg", "CD4 T", "CD4_T_cell"))]
                for x in focus:
                    for partner in ("B_cell", "Plasma_cell", "CD4_T_cell", "Macrophage", "Stromal"):
                        if partner in e.columns and partner != x:
                            enr.append({"slide": s.name, "labels": name, "cell_type": x, "neighbor": partner,
                                        "n_cells": int((ct == x).sum()), "log2_enrichment": float(e.loc[x, partner])})
    write(pd.DataFrame(rows), out, "treg_genes.csv")
    write(pd.DataFrame(enr), out, "treg_neighborhood.csv")
    pd.set_option("display.width", 250)
    print(pd.DataFrame(rows).round(3).to_string(index=False))
    e = pd.DataFrame(enr)
    print(e[e["neighbor"].isin(["B_cell", "Plasma_cell"])].round(3).to_string(index=False))


# ------------------------------------------------------------------------------------ osteoclast

def tissue_distance(xy, pixel_um=20.0, close_px=3):
    """Each cell's distance (um) to the tissue edge: a mask of pixel_um pixels holding at least one cell,
    closed by close_px pixels and with holes filled, then a distance transform inside it."""
    from scipy import ndimage
    ok = np.isfinite(xy).all(axis=1)
    lo = np.nanmin(xy, axis=0) - 5 * pixel_um
    ij = np.floor((xy[ok] - lo) / pixel_um).astype(int)
    shape = ij.max(axis=0) + 6
    mask = np.zeros(shape, bool)
    mask[ij[:, 0], ij[:, 1]] = True
    mask = ndimage.binary_closing(mask, structure=np.ones((3, 3)), iterations=close_px)
    mask = ndimage.binary_fill_holes(mask)
    dist = ndimage.distance_transform_edt(mask) * pixel_um
    out = np.full(len(xy), np.nan)
    out[ok] = dist[ij[:, 0], ij[:, 1]]
    return out


def osteoclast(slides, out, amp=None, **_):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy.spatial import cKDTree
    rows, place, calls, gene_rows = [], [], [], []
    for s in slides:
        f = s.final
        typ = f["xenium_cell_type"].to_numpy()
        if not (typ == "Osteoclast").any():
            print(f"{s.name}: no Osteoclast label")
            continue
        det = detect(s.counts, OSTEO_GENES + BONE_GENES + ["SPP1"])
        subs = f.loc[typ == "Osteoclast", ["round", "subcluster"]].drop_duplicates().itertuples(index=False)
        groups = {f"Osteoclast, {rnd} {sub}": (f["round"].eq(rnd) & f["subcluster"].eq(sub)).to_numpy() for rnd, sub in subs}
        groups["Macrophage"] = typ == "Macrophage"
        groups["Monocyte"] = typ == "Monocyte"
        t = share_table(det[OSTEO_GENES], groups)
        t.insert(0, "slide", s.name)
        gene_rows.append(t)
        edge = tissue_distance(s.xy)
        stromal = s.round_table("stromal")
        lining_subs = stromal.index[stromal["amp_top_states"].astype(str).str.split(";").str[0].str.contains("lining")]
        lining = (f["round"].eq("stromal") & f["subcluster"].isin(lining_subs) & f["xenium_cell_type"].eq("Stromal")).to_numpy()
        d_lining = nearest_distance(s.xy, s.xy[lining])
        bone = det[["RUNX2", "ALPL", "SOST", "PHEX"]].any(axis=1).to_numpy()
        cart = det[["COL2A1", "COMP", "CHAD", "COL10A1"]].any(axis=1).to_numpy()
        tree = cKDTree(s.xy)
        rng = np.random.default_rng(0)
        for name, m in list(groups.items()) + [("all cells", np.ones(len(f), bool))]:
            idx = np.flatnonzero(m)
            sample = idx if len(idx) <= 20000 else np.sort(rng.choice(idx, 20000, replace=False))   # neighbors: a sample
            near = tree.query_ball_point(s.xy[sample], r=50.0, workers=-1)
            nb = np.concatenate([np.asarray(x, int)[np.asarray(x, int) != i] for x, i in zip(near, sample)])
            place.append({"slide": s.name, "group": name, "n_cells": int(m.sum()),
                          "median_distance_to_tissue_edge_um": float(np.nanmedian(edge[m])),
                          "share_within_100um_of_edge": float(np.nanmean(edge[m] <= 100)),
                          "median_distance_to_lining_um": float(np.median(d_lining[m])),
                          "share_within_50um_of_lining": float(np.mean(d_lining[m] <= 50)),
                          "share_of_neighbors_within_50um_detecting_bone_genes": float(bone[nb].mean()) if len(nb) else np.nan,
                          "share_of_neighbors_within_50um_detecting_cartilage_genes": float(cart[nb].mean()) if len(nb) else np.nan,
                          **{f"share_{g}": float(det[g].to_numpy()[m].mean()) for g in ["RUNX2", "ALPL", "SOST", "PHEX", "TNFSF11"] if g in det}})
        for name, m in groups.items():
            calls.append({"slide": s.name, "group": name, "n_cells": int(m.sum()), **amp_calls(f, m, top=5)})
        fig, ax = plt.subplots(figsize=(10, 10))
        ax.scatter(s.xy[:, 0], s.xy[:, 1], s=0.05, c="#d9d9d9", lw=0, rasterized=True)
        ax.scatter(s.xy[lining, 0], s.xy[lining, 1], s=0.15, c="#f3c46b", lw=0, rasterized=True, label="lining fibroblasts")
        ost = np.zeros(len(f), bool)
        for k, m in groups.items():
            if k.startswith("Osteoclast"):
                ost |= m
        ax.scatter(s.xy[ost, 0], s.xy[ost, 1], s=4, c="#b5179e", lw=0, label=f"osteoclast like ({int(ost.sum()):,})")
        ax.invert_yaxis()
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        for side in ax.spines.values():
            side.set_visible(False)
        ax.set_title(f"{s.name}: osteoclast like cells and the lining", loc="left", fontsize=12)
        ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0), frameon=False, markerscale=6)
        fig.tight_layout()
        path = os.path.join(out, f"fig_osteoclast_like_{s.name}.png")
        fig.savefig(path, dpi=200)
        plt.close(fig)
        print(f"wrote {path}")
    g = pd.concat(gene_rows, ignore_index=True)
    if amp:
        ref, _ = amp_reference(amp, OSTEO_GENES + ["SPP1"])
        my = ref["cell_type"].eq("Myeloid")
        names = ref.loc[my].groupby("cluster")["cluster_name"].first()
        groups = {f"AMP {names[c]}": (my & ref["cluster"].eq(c)).to_numpy() for c in sorted(names.index, key=lambda x: int(x.split("-")[1]))}
        a = share_table(ref[OSTEO_GENES], groups)
        a.insert(0, "slide", "AMP reference")
        g = pd.concat([g, a], ignore_index=True)
    write(g, out, "osteoclast_genes.csv")
    write(pd.DataFrame(place), out, "osteoclast_location.csv")
    write(pd.DataFrame(calls), out, "osteoclast_amp_calls.csv")
    pd.set_option("display.width", 300)
    print(g.round(3).to_string(index=False))
    print(pd.DataFrame(place).round(3).to_string(index=False))
    print(pd.DataFrame(calls).round(3).to_string(index=False))


# ----------------------------------------------------------------------------------- plasma_cd31

def plasma_cd31(slides, out, amp=None, **_):
    rows = []
    for s in slides:
        f = s.final
        typ = f["xenium_cell_type"].to_numpy()
        endo = np.isin(typ, ["Endothelial"])
        dist = nearest_distance(s.xy, s.xy[endo])
        pecam = detect(s.counts, ["PECAM1"])["PECAM1"].to_numpy()
        d = s.comet_cells()
        r = d["row"].to_numpy()
        lin = d["xenium_lineage"].map(SLIDE_LINEAGE).to_numpy()
        dtyp = d["xenium_cell_type"].to_numpy()
        plasma = dtyp == "Plasma_cell"
        ref = np.isin(lin, ["T / NK", "B / plasma", "Myeloid", "Stromal"]) & ~plasma
        v = log1p0(d[PROTEINS["CD31"][1]])
        raw = d[PROTEINS["CD31"][1]].to_numpy(float)
        blocks, W = boot_weights(d[["x", "y"]].to_numpy(float))
        dd = dist[r]
        bands = {"all": np.ones(len(d), bool), "under 10 um": dd < 10, "10 to 30 um": (dd >= 10) & (dd <= 30), "over 30 um": dd > 30}
        for band, b in bands.items():
            a, lo, hi, n_pos, n_neg = auc_ci(v, plasma & b, ref & b, blocks, W)
            rows.append({"slide": s.name, "distance_to_nearest_endothelial_cell": band, "n_plasma": n_pos, "n_reference": n_neg,
                         "plasma_median_cd31": float(np.median(raw[plasma & b])) if (plasma & b).any() else np.nan,
                         "reference_median_cd31": float(np.median(raw[ref & b])) if (ref & b).any() else np.nan,
                         "auc_plasma_vs_reference": a, "lo90": lo, "hi90": hi,
                         "plasma_pecam1_rna": float(pecam[r][plasma & b].mean()) if (plasma & b).any() else np.nan,
                         "reference_pecam1_rna": float(pecam[r][ref & b].mean()) if (ref & b).any() else np.nan})
        # the reference by lineage, and endothelial cells, for scale
        for name, m in (("endothelial cells", dtyp == "Endothelial"), ("B cells", dtyp == "B_cell"),
                        ("macrophages", dtyp == "Macrophage"), ("T cells", np.isin(dtyp, T_TYPES)), ("stromal cells", dtyp == "Stromal")):
            rows.append({"slide": s.name, "distance_to_nearest_endothelial_cell": f"{name}, all", "n_plasma": int(m.sum()),
                         "plasma_median_cd31": float(np.median(raw[m])) if m.any() else np.nan,
                         "auc_plasma_vs_reference": mask_auc(v, m, ref & ~m)[0],
                         "plasma_pecam1_rna": float(pecam[r][m].mean()) if m.any() else np.nan})
        whole = typ == "Plasma_cell"
        rows.append({"slide": s.name, "distance_to_nearest_endothelial_cell": "whole slide plasma cells, PECAM1 RNA",
                     "n_plasma": int(whole.sum()), "plasma_pecam1_rna": float(pecam[whole].mean()),
                     "n_reference": int((~endo & ~whole & ~np.isin(typ, ["Unassigned", "Proliferating"])).sum()),
                     "reference_pecam1_rna": float(pecam[~endo & ~whole & ~np.isin(typ, ["Unassigned", "Proliferating"])].mean())})
        rows.append({"slide": s.name, "distance_to_nearest_endothelial_cell": "plasma cells in the CD31 rule's rest group (COMET area)",
                     "n_plasma": int((plasma & ~np.isin(lin, ["Vascular"]) & np.isin(lin, ["T / NK", "B / plasma", "Myeloid", "Stromal"])).sum())})
        pos, scored = slide_groups("CD31", lin, dtyp)
        rows.append({"slide": s.name, "distance_to_nearest_endothelial_cell": "v1 CD31 AUC, all cells (auc) and plasma cells left out (lo90 column)",
                     "auc_plasma_vs_reference": mask_auc(v, pos & scored, ~pos & scored)[0],
                     "lo90": mask_auc(v, pos & scored, ~pos & scored & ~plasma)[0]})
    t = pd.DataFrame(rows)
    write(t, out, "plasma_cd31.csv")
    pd.set_option("display.width", 300)
    print(t.round(3).to_string(index=False))
    if amp:
        ref, obs = amp_reference(amp, ["PECAM1"])
        from synatlas.io import read_obsm_frame
        clr = read_obsm_frame(amp, "protein_clr")["CD31"].to_numpy(float)
        typ = np.where(ref["cluster"].isin(AMP_PLASMA), "plasma cells (B-6 to B-8)", ref["cell_type"])
        a = pd.DataFrame({"type": typ, "pecam1": ref["PECAM1"].to_numpy(), "cd31": clr})
        g = a.groupby("type").agg(n=("pecam1", "size"), pecam1_rna_detection=("pecam1", "mean"),
                                  cd31_clr_median=("cd31", "median"), cd31_share_at_least_1=("cd31", lambda x: float((x >= 1).mean()))).reset_index()
        write(g, out, "plasma_cd31_amp.csv")
        print(g.round(3).to_string(index=False))


# ------------------------------------------------------------------------------------ proposals

def proposals(slides, out, **_):
    prop = pd.read_csv(os.path.join(out, "remaining_v2_proposal.csv"), dtype={"subcluster": str})
    lineage_of = {"T_cell": "T / NK lymphoid", "B_cell": "B / plasma", "Plasma_cell": "B / plasma", "Macrophage": "Myeloid",
                  "Stromal": "Stromal", "Endothelial": "Vascular"}
    rows = []
    for s in slides:
        f = s.final
        changes = {("remaining", r.subcluster): (r.label_v2_proposal, lineage_of[r.label_v2_proposal])
                   for r in prop[(prop["slide"] == s.name) & prop["changed"]].itertuples(index=False)}
        changes.update({key: ("ILC", "T / NK lymphoid") for key in ILC_TARGETS.get(s.name, [])})
        g = f.copy()
        for (rnd, sub), (t, lin) in changes.items():
            m = g["round"].eq(rnd) & g["subcluster"].eq(sub)
            g.loc[m, "xenium_cell_type"], g.loc[m, "xenium_lineage"] = t, lin
        for name, lab in (("final", f), ("with the proposals", g)):
            d = s.comet.merge(lab.drop(columns=["x", "y"]), on="cell_id")
            lin = d["xenium_lineage"].map(SLIDE_LINEAGE).to_numpy()
            for p, (_, col, _) in PROTEINS.items():
                v = log1p0(d[col])
                pos, sc = slide_groups(p, lin, d["xenium_cell_type"].to_numpy())
                a, n1, n0 = mask_auc(v, pos & sc, ~pos & sc)
                rows.append({"slide": s.name, "labels": name, "protein": p, "auc": a, "n_expressing": n1, "n_rest": n0,
                             "unassigned_share": float((d["xenium_cell_type"] == "Unassigned").mean()),
                             "changed_subclusters": "; ".join(f"{r} {x} -> {t}" for (r, x), (t, _) in changes.items())})
    t = pd.DataFrame(rows)
    write(t, out, "proposals_what_if_auc.csv")
    w = t.pivot_table(index=["slide", "protein"], columns="labels", values="auc")
    w["change"] = w["with the proposals"] - w["final"]
    print(w.round(4).to_string())
    print(t.groupby(["slide", "labels"])["unassigned_share"].first().round(4).to_string())


def mixed_review(slides, out, **_):
    import mixed_flags
    rows = []
    for s in slides:
        t = pd.read_csv(f"labels/final/figures/mixed_v2_proposal/{s.name}_subclusters.csv", dtype={"subcluster": str},
                        keep_default_na=False).set_index(["round", "subcluster"])
        for key in MIXED_REVIEW.get(s.name, []):
            r = t.loc[key]
            share = {k: float(r[k]) / level for k, (_, level, own) in mixed_flags.MIXED_SETS.items() if own != r["lineage"]}
            top = max(share, key=share.get)
            rows.append({"slide": s.name, "round": key[0], "subcluster": key[1], "label": r["label"],
                         "n_final_comet": int(r["n_final_comet"]), "highest_foreign_set": top, "its_detection": float(r[top]),
                         "share_of_level": round(share[top], 2), "flagged": r["foreign"] or "no", "flagged_at_0.75": r["foreign_low"] or "no"})
    t = pd.DataFrame(rows)
    write(t, "labels/final/figures/mixed_v2_proposal", "reviewer_list.csv")
    print(t.to_string(index=False))
    print("caught at the level:", int((t["flagged"] != "no").sum()), "of", len(t), "| at 0.75 of it:", int((t["flagged_at_0.75"] != "no").sum()))


CHECKS = {"unassigned": unassigned, "ilc": ilc, "remaining": remaining, "proliferating": proliferating, "pdc": pdc,
          "treg": treg, "osteoclast": osteoclast, "plasma_cd31": plasma_cd31, "proposals": proposals,
          "mixed_review": mixed_review}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("check", choices=list(CHECKS) + ["all"])
    ap.add_argument("--slide", action="append", required=True, help="slide name (repeatable)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--amp", default=None, help="the AMP h5ad (state names; ilc, osteoclast and plasma_cd31 references)")
    ap.add_argument("--layer-out", action="store_true", help="proliferating: write labels/final/<slide>/proliferating_lineage_v1.parquet")
    ap.add_argument("--script", default=None, help="treg: the clustering step's script (default annotation_figures.LAB_SCRIPT)")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    if args.amp:
        amp_state_names(os.path.expanduser(args.amp))
    slides = [Slide(os.path.basename(os.path.normpath(x))) for x in args.slide]
    for c in (list(CHECKS) if args.check == "all" else [args.check]):
        print(f"== {c}")
        CHECKS[c](slides, args.out, amp=os.path.expanduser(args.amp) if args.amp else None, layer_out=args.layer_out,
                  script=args.script)


if __name__ == "__main__":
    main()
