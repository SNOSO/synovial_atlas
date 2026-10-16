"""Diagnostics behind the CITE-seq against COMET comparison, per slide.

    python phase2/comet_diagnostics.py <analysis> --slide 100153F1S --slide PSRGEN_051_023PA4 \
        --out results/comet_diagnostics

Each --slide is a slide folder laid out as on the Mac:
    <slide>/comet/<slide>_comet_registered.parquet   comet_table.py output (also registration.json)
    <slide>/comet/<slide>_comet_registered_affit.parquet   comet_table.py --af-correction fitted (anchors, leaveout)
    <slide>/imputed_totalvi.parquet                   the slide's own labels (xenium_*) and the AMP transfer
    <slide>/xenium/                                   cell_feature_matrix.h5 and the boundary parquets
    <slide>/comet_level1/                             comet_fetch.py output (raw channels, manifest.json)

Analyses (each writes its CSVs into --out with a slide column; "all" runs every analysis except
the slow ones, autofluorescence and copy):
    zeros            share of cells at 0 after autofluorescence subtraction, per marker; raw against
                     subtracted --marker (default HLA-DR) in all, myeloid and non mast myeloid cells;
                     a map of where its zeros fall (500 um tiles)
    clipped          share of cells clipped to exactly 0 (autofluorescence subtracted, floored at 0) per
                     marker, slide and lineage (the slide's labels), with the median raw and
                     autofluorescence, so the zeros read as below detection rather than absent
    depth            COMET AUC per protein at transcript floors (0, 100, 200, 400), and each
                     protein's contrast (median of the expressing cells over the rest, minus 1) and the
                     share of expressing cells above the rest's 90th percentile
    labels           label agreement (the slide's lineage against a confident AMP transfer); COMET AUC
                     where the two agree and where they disagree, in one transcript band; and which
                     label COMET backs when they disagree (CD31 for vascular, CD14 for myeloid)
    mast             where mast cells sit in each scoring rule, their KIT / MS4A2 / HDC counts, their
                     rank across COMET channels (signal and autofluorescence), and every protein's AUC
                     with mast cells in the expressing group, among the other cells, or left out
                     (CD68's rule leaves them out: KP1 stains mast cell granules)
    vascular         vascular cells split at the valley between their two CD31 peaks, with endothelial,
                     mural, lymphatic and macrophage gene counts per group, and each group broken down
                     by the slide's label and by the AMP transfer
    cycle            for each marker, its imaging cycle and the median raw minus the subtracted
                     autofluorescence in its calibration anchor cells (negative lineage by the AMP
                     transfer, label agreement at least 0.8, at least 100 transcripts), plotted by cycle;
                     also in the slide's own negative cell types (the autofluorescence check's cells)
    raw              every COMET AUC three ways: autofluorescence subtracted and clipped at 0 (the
                     table's values), subtracted without clipping, and raw intensity
    affit            the autofluorescence correction fitted per marker and slide: a robust line of raw on
                     the interpolated autofluorescence in the anchor cells; AUC after subtracting the
                     fitted line, fitted on one half of the tissue (a checkerboard of 1000 um blocks)
                     and scored on the other, then swapped (comet_table.py --af-correction fitted);
                     intercepts, autofluorescence level and leftover in the anchors, and with two
                     slides the leftover's difference split into intercepts, slopes and that level
    anchors          each marker's anchor cells by their lineage (AMP transfer): median left after the
                     interpolated and after the fitted correction, autofluorescence level and slope per
                     lineage, and the spread across lineages under each (needs the _affit table too)
    leaveout         COMET AUC under the interpolated correction and each sensitivity version whose table
                     exists (fitted, weighted, end, start; unclipped) with each non-expressing lineage left
                     out in turn, and the end image version's decision rule
    endaf            the end background image (after the final elution) against the start one per filter,
                     overall and by lineage; a test for antibody left in the end image (HuC5 and the late
                     Cy5 markers, TRITC as the control); and the background each marker's cycle implies
                     (needs the _afstart table built with --af-columns, and comet_extra for HuC5)
    startauc         COMET AUC with the start background image subtracted (the _afstart table)
                     next to the interpolated correction, clipped and unclipped
    nkcd3            NK cells' COMET CD3 split by the T cell genes they detect (CD3E, CD3G; CD5, CD6,
                     CD8B) and by touching a T cell (Xenium outlines within 0.5 um), with the other
                     cells split the same way as the control, and a figure per slide; --amp adds the
                     same genes' detection in AMP's T and NK cells
    discordant       COMET AUC with and without the cells a cluster first round flagged discordant
                     (xenium_discordant in the label table), as a sensitivity check
    staining         contrast, share above the rest's 90th percentile and AUC on the corrected, raw and
                     autofluorescence columns (CD68, CD14, HLA-DR, CD45; CD45 also without plasma cells)
    crops            each slide's window richest in --crop-type cells: DAPI, the --crop-markers with
                     autofluorescence subtracted, and the autofluorescence subtracted from the first
    shift            registration centering: DAPI inside nuclei over the rest of the cell with the
                     transform shifted by a few um, in the densest band of tile rows
    autofluorescence raw marker against start and end autofluorescence in cells that should not express
                     it (remeasures every cell, a few minutes per slide)
    copy             copied channels against the original tiff (sizes, sampled tiles) and the pyramid
                     convention comet.convert_level assumes (needs the share)

Scoring rules are synatlas.scoring's, the same as cite_vs_comet.py.
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from synatlas import comet  # noqa: E402
from synatlas.scoring import (AMP_LINEAGE, LINEAGES, PROTEINS, SLIDE_LINEAGE, anchor_negatives,  # noqa: E402
                              describe, huber_fit, mask_auc, slide_groups)

LABEL_COLUMNS = ["cell_id", "xenium_lineage", "xenium_cell_type", "xenium_transcript_counts", "pred_cell_type",
                 "agree_cell_type"]
# cell types (the slide's own) that should not express each marker, for the autofluorescence model check
AF_NEGATIVE = {"CD3": ["Stromal", "Plasma_cell", "Endothelial", "Pericyte_SMC", "Macrophage"],
               "CD4": ["Stromal", "Plasma_cell", "Endothelial", "Pericyte_SMC"],
               "CD8a": ["Stromal", "Plasma_cell", "Endothelial", "Pericyte_SMC", "Macrophage"],
               "CD14": ["Stromal", "Plasma_cell", "Endothelial", "Pericyte_SMC"],
               "CD20": ["Stromal", "Endothelial", "Pericyte_SMC", "Macrophage"],
               "CD45": ["Stromal", "Endothelial", "Pericyte_SMC"],
               "CD56": ["Plasma_cell", "Endothelial", "Macrophage"],
               "CD68": ["Plasma_cell", "Endothelial", "Pericyte_SMC"],
               "HLA-DR": ["Plasma_cell", "Pericyte_SMC"],
               "CD31": ["Stromal", "Plasma_cell", "Pericyte_SMC", "Macrophage"]}
VASCULAR_GENES = ["PECAM1", "CDH5", "VWF", "PLVAP", "RGS5", "PDGFRB", "MYH11", "NOTCH3", "MCAM", "CSPG4", "KCNJ8",
                  "DES", "ACTA2", "TAGLN", "PROX1", "FLT4", "LYVE1", "CD163", "MRC1", "FOLR2"]
BREAKDOWN_GENES = ["PROX1", "FLT4", "LYVE1", "CD163", "MRC1", "FOLR2", "PECAM1", "CDH5"]
MAST_GENES = ["KIT", "MS4A2", "HDC", "TPSAB1", "CPA3"]


def log1p0(x):
    return np.log1p(np.clip(np.asarray(x, float), 0, None))


class Slide:
    def __init__(self, folder):
        self.dir = os.path.normpath(folder)
        self.name = os.path.basename(self.dir)
        self.comet_path = os.path.join(self.dir, "comet", f"{self.name}_comet_registered.parquet")
        self.affit_path = os.path.join(self.dir, "comet", f"{self.name}_comet_registered_affit.parquet")
        self.afstart_path = os.path.join(self.dir, "comet", f"{self.name}_comet_registered_afstart.parquet")
        self.extra_path = os.path.join(self.dir, "comet_extra", f"{self.name}_comet_registered.parquet")
        self.labels_path = os.path.join(self.dir, "imputed_totalvi.parquet")
        self.counts_path = os.path.join(self.dir, "xenium", "cell_feature_matrix.h5")
        self.raw_dir = os.path.join(self.dir, "comet_level1")
        self.xenium_dir = os.path.join(self.dir, "xenium")
        self.registration_path = os.path.join(self.dir, "comet", "registration.json")

    def variant_path(self, tag):
        """A sensitivity version of the table (comet_table.py --af-correction; tag affit, afend, ...)."""
        return os.path.join(self.dir, "comet", f"{self.name}_comet_registered_{tag}.parquet")

    def cells(self, genes=(), scored_only=False):
        """COMET cells with the slide's labels and the AMP transfer (lin, amp_lin added), optionally
        with gene counts; scored_only keeps the five lineages."""
        d = pd.read_parquet(self.comet_path).merge(pd.read_parquet(self.labels_path, columns=LABEL_COLUMNS),
                                                   on="cell_id")
        d["lin"] = d["xenium_lineage"].map(SLIDE_LINEAGE)
        d["amp_lin"] = d["pred_cell_type"].astype(str).map(AMP_LINEAGE)
        d["type"] = d["xenium_cell_type"].astype(str)
        if scored_only:
            d = d[d["lin"].isin(LINEAGES)]
        if genes:
            d = d.join(self.counts(genes, d["cell_id"].to_numpy()), on="cell_id")
        return d.reset_index(drop=True)

    def counts(self, genes, cell_ids):
        import h5py
        import scipy.sparse as sp
        with h5py.File(self.counts_path, "r") as f:
            g = f["matrix"]
            names = [x.decode() for x in g["features/name"][:]]
            bc = np.array([x.decode() for x in g["barcodes"][:]])
            X = sp.csc_matrix((g["data"][:], g["indices"][:], g["indptr"][:]), shape=tuple(g["shape"][:])).tocsr()
        have = [x for x in genes if x in names]
        return pd.DataFrame(X[[names.index(x) for x in have]].toarray().T, index=bc, columns=have)


def groups(d, prot):
    return slide_groups(prot, d["lin"].to_numpy(), d["type"].to_numpy())


def write(df, out, name):
    path = os.path.join(out, name)
    df.to_csv(path, index=False)
    print(f"wrote {path}")
    return df


# ------------------------------------------------------------------------------------- zeros

def zeros(slides, out, marker="HLA-DR", tile_um=500.0):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows, raw_rows, tiles = [], [], []
    col = PROTEINS[marker][1]
    for s in slides:
        d = s.cells()
        rows += [{"slide": s.name, "protein": p, "share_at_0": float((d[c] == 0).mean())}
                 for p, (_, c, _) in PROTEINS.items()]
        mye, mast = (d["xenium_lineage"] == "Myeloid").to_numpy(), (d["type"] == "Mast_cell").to_numpy()
        for name, m in (("all cells", np.ones(len(d), bool)), ("myeloid", mye), ("myeloid, no mast cells", mye & ~mast)):
            x = d[m]
            raw_rows.append({"slide": s.name, "marker": marker, "cells": name, "n": len(x),
                             "raw_median": x[f"{col}_raw"].median(), "autofluorescence_median": x[f"{col}_af"].median(),
                             "subtracted_median": x[col].median(), "share_at_0": float((x[col] == 0).mean())})
        d["zero"] = d[col] == 0
        d["excess"] = d[f"{col}_raw"] - d[f"{col}_af"]
        d["tx"], d["ty"] = (d["x"] // tile_um).astype(int), (d["y"] // tile_um).astype(int)
        g = d.groupby(["tx", "ty"]).agg(n=("zero", "size"), zero=("zero", "mean"), excess=("excess", "median"),
                                        af=(f"{col}_af", "median"), raw=(f"{col}_raw", "median")).reset_index()
        g = g[g["n"] >= 20]
        gm = d[mye].groupby(["tx", "ty"]).agg(n=("zero", "size"), zero=("zero", "mean")).reset_index()
        gm = gm[gm["n"] >= 20]
        tiles.append({"slide": s.name, "marker": marker, "tile_um": tile_um, "tiles": len(g),
                      "zero_share_p10": g["zero"].quantile(0.1), "zero_share_median": g["zero"].median(),
                      "zero_share_p90": g["zero"].quantile(0.9),
                      "spearman_zero_vs_autofluorescence": g[["zero", "af"]].corr("spearman").iloc[0, 1],
                      "spearman_zero_vs_raw": g[["zero", "raw"]].corr("spearman").iloc[0, 1],
                      "zero_share_upper_half": float(d[d["y"] < d["y"].median()]["zero"].mean()),
                      "zero_share_lower_half": float(d[d["y"] >= d["y"].median()]["zero"].mean())})
        fig, ax = plt.subplots(1, 3, figsize=(18, 6.2))
        for a, (frame, c, title, cmap, lims) in zip(ax, (
                (g, "zero", f"{marker}: share of all cells at 0", "magma", (0, 1)),
                (gm, "zero", f"{marker}: share of myeloid cells at 0", "magma", (0, 1)),
                (g, "excess", f"{marker} raw minus autofluorescence (median)", "RdBu_r", (-80, 80)))):
            sc = a.scatter(frame["tx"] * tile_um + tile_um / 2, frame["ty"] * tile_um + tile_um / 2, c=frame[c],
                           cmap=cmap, vmin=lims[0], vmax=lims[1], marker="s", s=70)
            a.invert_yaxis()
            a.set_aspect("equal")
            a.set_title(title, fontsize=11)
            a.set_xlabel("x (um)")
            a.set_ylabel("y (um)")
            plt.colorbar(sc, ax=a, fraction=0.046)
        fig.suptitle(f"{s.name}, {tile_um:.0f} um tiles with at least 20 cells", x=0.01, ha="left")
        fig.tight_layout()
        path = os.path.join(out, f"fig_{marker}_zeros_{s.name}.png")
        fig.savefig(path, dpi=150)
        plt.close(fig)
        print(f"wrote {path}")
    write(pd.DataFrame(rows).pivot(index="slide", columns="protein", values="share_at_0")[list(PROTEINS)].reset_index(),
          out, "zeros.csv")
    write(pd.DataFrame(raw_rows), out, f"{marker}_raw_vs_subtracted.csv")
    write(pd.DataFrame(tiles), out, f"{marker}_zero_tiles.csv")


def clipped(slides, out):
    rows = []
    for s in slides:
        d = s.cells()
        lin = d["xenium_lineage"].astype(str)
        for p, (_, c, _) in PROTEINS.items():
            for name, m in [("all cells", np.ones(len(d), bool))] + [(x, (lin == x).to_numpy()) for x in
                                                                     ["T / NK lymphoid", "B / plasma", "Myeloid", "Stromal",
                                                                      "Vascular", "Other", "Proliferating", "Unassigned"]]:
                if not m.any():
                    continue
                x = d[m]
                rows.append({"slide": s.name, "protein": p, "lineage": name, "n": int(m.sum()),
                             "share_clipped_to_0": float((x[c] == 0).mean()), "median_corrected": float(x[c].median()),
                             "median_raw": float(x[f"{c}_raw"].median()), "median_autofluorescence": float(x[f"{c}_af"].median())})
    write(pd.DataFrame(rows), out, "clipped_by_lineage.csv")


# ------------------------------------------------------------------------------------- depth

def depth(slides, out, floors=(0, 100, 200, 400)):
    rows, contrast = [], []
    for s in slides:
        d = s.cells(scored_only=True)
        tx = d["xenium_transcript_counts"].to_numpy()
        for prot, (_, col, _) in PROTEINS.items():
            v, raw = log1p0(d[col]), d[col].to_numpy(float)
            pos, scored = groups(d, prot)
            for f in floors:
                m = scored & (tx >= f)
                a, n_p, n_n = mask_auc(v, m & pos, m & ~pos)
                rows.append({"slide": s.name, "protein": prot, "scored_on": describe(prot), "min_transcripts": f,
                             "share_of_cells": float((tx >= f).mean()), "n_expressing": n_p, "n_rest": n_n, "auc": a})
            mp, mr = np.median(raw[scored & pos]), np.median(raw[scored & ~pos])
            contrast.append({"slide": s.name, "protein": prot, "scored_on": describe(prot),
                             "median_expressing": mp, "median_rest": mr, "contrast": mp / mr - 1 if mr > 0 else np.nan,
                             "share_expressing_above_rest_p90": float(np.mean(raw[scored & pos] > np.quantile(raw[scored & ~pos], 0.9))),
                             "median_transcripts": float(np.median(tx))})
    write(pd.DataFrame(rows), out, "depth.csv")
    write(pd.DataFrame(contrast), out, "contrast.csv")


# ------------------------------------------------------------------------------------ labels

def labels(slides, out, band=(200, 400), min_agreement=0.8):
    agree_rows, fixed_rows, verdict_rows = [], [], []
    for s in slides:
        d = s.cells(scored_only=True)
        same = (d["lin"] == d["amp_lin"]).to_numpy()
        conf = same & (d["agree_cell_type"].to_numpy() >= min_agreement)
        agree_rows.append({"slide": s.name, "n_scored_cells": len(d), "matches_confident_amp": conf.mean(),
                           "matches_low_confidence_amp": (same & ~conf).mean(), "disagrees": (~same).mean(),
                           "min_agreement": min_agreement})
        tx = d["xenium_transcript_counts"].to_numpy()
        in_band = (tx >= band[0]) & (tx < band[1])
        for prot, (_, col, _) in PROTEINS.items():
            v = log1p0(d[col])
            pos, scored = groups(d, prot)
            for name, sub in (("labels agree", in_band & conf), ("labels disagree", in_band & ~same)):
                m = sub & scored
                a, n_p, n_n = mask_auc(v, m & pos, m & ~pos)
                fixed_rows.append({"slide": s.name, "protein": prot, "band": f"{band[0]} to {band[1] - 1} transcripts",
                                   "subset": name, "n_expressing": n_p, "n_rest": n_n, "auc": a})
        # groups in every AUC come from the slide's labels; when the slide and the AMP transfer
        # disagree on a lineage, which one does the lineage's own marker back?
        for target, prot in (("Vascular", "CD31"), ("Myeloid", "CD14")):
            v = log1p0(d[PROTEINS[prot][1]])
            lin, amp = d["lin"].to_numpy(), d["amp_lin"].to_numpy()
            ref_pos, ref_neg = conf & (lin == target), conf & (lin != target)
            cand = np.unique(v[ref_pos | ref_neg])
            cand = cand[np.linspace(0, len(cand) - 1, 400).astype(int)]
            _, cut = max((np.mean(v[ref_pos] >= c) - np.mean(v[ref_neg] >= c), c) for c in cand)
            slide_only, amp_only = (lin == target) & (amp != target), (lin != target) & (amp == target)
            backs_amp = (np.sum(v[slide_only] < cut) + np.sum(v[amp_only] >= cut)) / (slide_only.sum() + amp_only.sum())
            verdict_rows.append({"slide": s.name, "lineage": target, "marker": prot, "cutoff_intensity": np.expm1(cut),
                                 "agreed_lineage_above": np.mean(v[ref_pos] >= cut),
                                 "agreed_other_above": np.mean(v[ref_neg] >= cut),
                                 "n_slide_only": int(slide_only.sum()), "slide_only_above": np.mean(v[slide_only] >= cut),
                                 "n_amp_only": int(amp_only.sum()), "amp_only_above": np.mean(v[amp_only] >= cut),
                                 "backs_amp_transfer": backs_amp})
    write(pd.DataFrame(agree_rows), out, "label_agreement.csv")
    write(pd.DataFrame(fixed_rows), out, "label_fixed_depth.csv")
    write(pd.DataFrame(verdict_rows), out, "label_verdict.csv")


# -------------------------------------------------------------------------------------- mast

def mast(slides, out, min_type_cells=200):
    g_rows, gene_rows, rank_rows, auc_rows = [], [], [], []
    for s in slides:
        d = s.cells(genes=MAST_GENES)
        is_mast = (d["type"] == "Mast_cell").to_numpy()
        genes = [g for g in MAST_GENES if g in d]
        for g in genes:
            gene_rows.append({"slide": s.name, "gene": g, "mean_mast": d.loc[is_mast, g].mean(),
                              "mean_other": d.loc[~is_mast, g].mean(), "share_mast": (d.loc[is_mast, g] > 0).mean(),
                              "share_other": (d.loc[~is_mast, g] > 0).mean()})
        gene_rows.append({"slide": s.name, "gene": "any of " + ", ".join(genes),
                          "share_mast": (d.loc[is_mast, genes].sum(1) > 0).mean(),
                          "share_other": (d.loc[~is_mast, genes].sum(1) > 0).mean()})
        big = d["type"].value_counts()
        big = big[big >= min_type_cells].index
        med = d[d["type"].isin(big)].groupby("type")
        for prot, (_, col, _) in PROTEINS.items():
            rank_rows.append({"slide": s.name, "protein": prot, "cell_types": len(big),
                              "mast_rank_signal": int(med[col].median().rank(ascending=False)["Mast_cell"]),
                              "mast_rank_autofluorescence": int(med[f"{col}_af"].median().rank(ascending=False)["Mast_cell"])})
            pos, scored = groups(d, prot)
            g_rows.append({"slide": s.name, "protein": prot, "scored_on": describe(prot),
                           "mast_in_expressing_group": int((is_mast & pos & scored).sum()),
                           "mast_in_rest": int((is_mast & ~pos & scored).sum())})
            v = log1p0(d[col])
            p_, n_ = pos & scored & ~is_mast, ~pos & scored & ~is_mast       # the groups without mast cells
            mast_ok = is_mast & np.isin(d["lin"].to_numpy(), LINEAGES)
            auc_rows.append({"slide": s.name, "protein": prot, "scored_on": describe(prot),
                             "auc_rule": mask_auc(v, pos & scored, ~pos & scored)[0],
                             "auc_mast_in_expressing_group": mask_auc(v, p_ | mast_ok, n_)[0],
                             "auc_mast_among_other_cells": mask_auc(v, p_, n_ | mast_ok)[0],
                             "auc_mast_left_out": mask_auc(v, p_, n_)[0], "n_mast": int(mast_ok.sum())})
    write(pd.DataFrame(g_rows), out, "mast_groups.csv")
    write(pd.DataFrame(gene_rows), out, "mast_genes.csv")
    write(pd.DataFrame(rank_rows), out, "mast_rank.csv")
    write(pd.DataFrame(auc_rows), out, "mast_auc.csv")


# ---------------------------------------------------------------------------------- vascular

def vascular(slides, out, lineage="Vascular", marker="CD31"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy.stats import gaussian_kde
    rows, breakdown, mix = [], [], []
    for s in slides:
        d = s.cells(genes=VASCULAR_GENES)
        v = d[d["lin"] == lineage].copy()
        x = log1p0(v[PROTEINS[marker][1]])
        grid = np.linspace(np.quantile(x, 0.001), np.quantile(x, 0.999), 600)
        sample = x[np.random.default_rng(0).choice(len(x), min(30000, len(x)), replace=False)]
        dens = gaussian_kde(sample)(grid)
        peaks = [i for i in range(1, len(grid) - 1) if dens[i] > dens[i - 1] and dens[i] >= dens[i + 1]]
        top2 = sorted(sorted(peaks, key=lambda i: -dens[i])[:2])
        if len(top2) < 2:
            print(f"{s.name}: {marker} in {lineage} cells has one peak; no split")
            continue
        valley = grid[top2[0] + np.argmin(dens[top2[0]:top2[1] + 1])]
        v["group"] = np.where(x < valley, f"low {marker}", f"high {marker}")
        genes = [g for g in VASCULAR_GENES if g in v]
        for grp, frame in v.groupby("group"):
            row = {"slide": s.name, "lineage": lineage, "group": grp, "n": len(frame),
                   "peak_intensity": float(np.expm1(grid[top2[0] if grp.startswith("low") else top2[1]])),
                   "valley_intensity": float(np.expm1(valley)),
                   "median_transcripts": frame["xenium_transcript_counts"].median(),
                   "slide_types": "; ".join(f"{k} {c / len(frame):.0%}" for k, c in frame["type"].value_counts().head(2).items()),
                   "amp_transfer": "; ".join(f"{k} {c / len(frame):.0%}" for k, c in
                                             frame["pred_cell_type"].astype(str).value_counts().head(3).items())}
            for g in genes:
                row[f"{g}_mean"], row[f"{g}_share"] = frame[g].mean(), (frame[g] > 0).mean()
            rows.append(row)
        for grp, frame in v.groupby("group"):
            for by, col in (("slide label", "type"), ("AMP transfer", "pred_cell_type")):
                for lab, sub in frame.groupby(frame[col].astype(str)):
                    if len(sub) < 50:
                        continue
                    r = {"slide": s.name, "group": grp, "split_by": by, "label": lab, "n": len(sub),
                         "share_of_group": len(sub) / len(frame)}
                    r.update({f"{g}_detected": (sub[g] > 0).mean() for g in BREAKDOWN_GENES if g in sub})
                    breakdown.append(r)
            for lab, sub in frame.groupby("type"):
                if len(sub) < 50 or not {"PROX1", "FLT4", "CD163", "FOLR2"} <= set(sub.columns):
                    continue
                lym = (sub[["PROX1", "FLT4"]].sum(1) > 0).to_numpy()
                mac = (sub[["CD163", "FOLR2"]].sum(1) > 0).to_numpy()
                mix.append({"slide": s.name, "group": grp, "slide_label": lab, "n": len(sub),
                            "lymphatic_gene_only": int((lym & ~mac).sum()),
                            "macrophage_gene_only": int((mac & ~lym).sum()),
                            "both": int((lym & mac).sum()), "neither": int((~lym & ~mac).sum()),
                            "median_transcripts": float(sub["xenium_transcript_counts"].median())})
        print(f"{s.name}: genes off the panel: {[g for g in VASCULAR_GENES if g not in v]}")
        fig, ax = plt.subplots(figsize=(6, 3.6))
        ax.plot(np.expm1(grid), dens, color="#2a78d6")
        ax.axvline(np.expm1(valley), color="#52514e", ls="--", lw=1)
        ax.set_xscale("log")
        ax.set_xlabel(f"COMET {marker}, mean intensity per cell (log scale)")
        ax.set_ylabel("density")
        ax.set_title(f"{s.name}, {lineage.lower()} cells; dashed: the split", fontsize=9, loc="left")
        fig.tight_layout()
        path = os.path.join(out, f"fig_{lineage.lower()}_{marker}_{s.name}.png")
        fig.savefig(path, dpi=150)
        plt.close(fig)
        print(f"wrote {path}")
    write(pd.DataFrame(rows), out, f"{lineage.lower()}_split.csv")
    write(pd.DataFrame(breakdown), out, f"{lineage.lower()}_split_by_label.csv")
    write(pd.DataFrame(mix), out, f"{lineage.lower()}_split_gene_mix.csv")


# ------------------------------------------------------------------------------ registration

def load_registration(path):
    r = json.load(open(path))
    field = np.array(r["field"]) if "field" in r else None
    return comet.Registration(np.array(r["affine"]), np.array(r["origin"]) if field is not None else None,
                              r.get("bin_um"), field), r["level"], r["report"]["um_per_px"]


def shift(slides, out, shifts=((0, 0), (1, 0), (-1, 0), (0, 1), (0, -1), (2, 0), (0, 2), (-2, 0), (0, -2)), rows=None,
          inner_um=1.0):
    res = []
    for s in slides:
        reg, level, um = load_registration(s.registration_path)
        man = json.load(open(os.path.join(s.raw_dir, "manifest.json")))
        e = man["channels"]["0"][str(level)]
        H, W = e["shape"]
        T = e["tile"][0]
        mm = comet.open_level(os.path.join(s.raw_dir, e["file"]), 0, (H, W), tuple(e["tile"]))
        cid, cum, cs, ce = comet.read_boundaries(os.path.join(s.xenium_dir, "cell_boundaries.parquet"))
        nid, num, ns, ne = comet.read_boundaries(os.path.join(s.xenium_dir, "nucleus_boundaries.parquet"))
        owner = pd.Series(np.arange(len(cid)), index=cid).reindex(nid).to_numpy().astype(int)
        cpx, npx = reg(cum), reg(num)
        cent = np.c_[np.add.reduceat(cpx[:, 0], cs) / (ce - cs), np.add.reduceat(cpx[:, 1], cs) / (ce - cs)]
        inside = (cent[:, 0] >= 0) & (cent[:, 0] < W) & (cent[:, 1] >= 0) & (cent[:, 1] < H)
        if rows is None:
            best = np.bincount(np.floor(cent[inside, 1] / T).astype(int)).argmax()
            rws = list(range(max(best - 2, 0), best + 2))
        else:
            rws = list(rows)
        band = inside & (cent[:, 1] >= rws[0] * T + 20) & (cent[:, 1] < (rws[-1] + 1) * T - 20)
        vc, vn = np.repeat(band, ce - cs), np.repeat(band[owner], ne - ns)
        lc, ln = (ce - cs)[band], (ne - ns)[band[owner]]
        ce2, ne2 = np.cumsum(lc), np.cumsum(ln)
        idx = np.full(len(cid), -1)
        idx[band] = np.arange(band.sum())
        y0 = rws[0] * T
        h = min((rws[-1] + 1) * T, H) - y0
        for dx, dy in shifts:
            sh = np.array([dx, dy], float) / um
            m = comet.measure(cpx[vc] + sh - [0, y0], (ce2 - lc, ce2), npx[vn] + sh - [0, y0], (ne2 - ln, ne2),
                              idx[owner[band[owner]]], int(band.sum()),
                              lambda ty: comet.tile_row(mm, ty + rws[0], W)[None], 1, h, W, T,
                              inner_px=inner_um / um, log=lambda msg: None)
            q = comet.compartment_means(m)
            with np.errstate(invalid="ignore", divide="ignore"):
                ratio = float(np.nanmedian(q["nucleus"][:, 0] / q["outer"][:, 0]))
            res.append({"slide": s.name, "tile_rows": f"{rws[0]} to {rws[-1]}", "n_cells": int(band.sum()),
                        "shift_x_um": dx, "shift_y_um": dy, "dapi_nucleus_over_rest": ratio})
            print(f"{s.name} shift ({dx:+g}, {dy:+g}) um: {ratio:.3f}")
    write(pd.DataFrame(res), out, "registration_shift.csv")


# -------------------------------------------------------------------------- autofluorescence

def autofluorescence(slides, out):
    """Per cell whole cell means of the four autofluorescence channels and the markers, then in cells
    that should not express a marker: raw ~ const + b_start * AF_start + b_end * AF_end, against the
    cycle interpolation comet_table.py subtracts."""
    res = []
    for s in slides:
        reg, level, um = load_registration(s.registration_path)
        man = json.load(open(os.path.join(s.raw_dir, "manifest.json")))
        chans = comet.jobfile_channels(os.path.join(s.raw_dir, "jobfile.xml"))
        _, af, markers = comet.pick_channels(chans, False)
        by_name = dict(zip(chans["name"], chans["channel"]))
        read = sorted(af["channel"]) + [by_name[n] for n in markers.values()]
        maps = {}
        for c in read:
            e = man["channels"][str(c)][str(level)]
            maps[c] = comet.open_level(os.path.join(s.raw_dir, e["file"]), 0, tuple(e["shape"]), tuple(e["tile"]))
        H, W = e["shape"]
        T = e["tile"][0]
        cid, cum, cs, ce = comet.read_boundaries(os.path.join(s.xenium_dir, "cell_boundaries.parquet"))
        nid, num, ns, ne = comet.read_boundaries(os.path.join(s.xenium_dir, "nucleus_boundaries.parquet"))
        owner = pd.Series(np.arange(len(cid)), index=cid).reindex(nid).to_numpy().astype(int)
        cpx, npx = reg(cum), reg(num)
        cent = np.c_[np.add.reduceat(cpx[:, 0], cs) / (ce - cs), np.add.reduceat(cpx[:, 1], cs) / (ce - cs)]
        inside = (cent[:, 0] >= 0) & (cent[:, 0] < W) & (cent[:, 1] >= 0) & (cent[:, 1] < H)
        vc, vn = np.repeat(inside, ce - cs), np.repeat(inside[owner], ne - ns)
        lc, ln = (ce - cs)[inside], (ne - ns)[inside[owner]]
        ce2, ne2 = np.cumsum(lc), np.cumsum(ln)
        idx = np.full(len(cid), -1)
        idx[inside] = np.arange(inside.sum())
        m = comet.measure(cpx[vc], (ce2 - lc, ce2), npx[vn], (ne2 - ln, ne2), idx[owner[inside[owner]]],
                          int(inside.sum()), lambda ty: np.stack([comet.tile_row(maps[c], ty, W) for c in read]),
                          len(read), H, W, T, inner_px=1.0 / um, log=lambda msg: None)
        means = comet.compartment_means(m)["cell"]
        cell = pd.DataFrame(means, columns=[f"c{c}" for c in read])
        cell["cell_id"] = cid[inside]
        lab = pd.read_parquet(s.labels_path, columns=["cell_id", "xenium_cell_type"])
        cell = cell.merge(lab, on="cell_id").dropna()
        for prot, cname in markers.items():
            c = by_name[cname]
            a0, a1, w = comet.af_for(chans, af, c)
            sub = cell[cell["xenium_cell_type"].isin(AF_NEGATIVE[prot.split("(")[0]])]
            y = sub[f"c{c}"].to_numpy()
            X = np.c_[np.ones(len(sub)), sub[f"c{a0}"], sub[f"c{a1}"]]
            coef, *_ = np.linalg.lstsq(X, y, rcond=None)
            interp = (1 - w) * sub[f"c{a0}"] + w * sub[f"c{a1}"]
            res.append({"slide": s.name, "protein": prot, "cycle": int(chans.set_index("channel").loc[c, "cycle"]),
                        "weight_end_used": w, "fit_const": coef[0], "fit_b_start": coef[1], "fit_b_end": coef[2],
                        "corr_raw_vs_interpolated": float(np.corrcoef(y, interp)[0, 1]),
                        "median_left_after": float(np.median(y - interp)), "n_cells": len(sub)})
            print(f"{s.name} {prot}: r {res[-1]['corr_raw_vs_interpolated']:.3f}")
    write(pd.DataFrame(res), out, "autofluorescence_model.csv")


# -------------------------------------------------------------------------------------- copy

def copy(slides, out, tiles_per_channel=12, seed=0, tiff=None):
    """Copied level against the tiff: file sizes and sampled tiles byte for byte; then the pyramid:
    level 0 binned 2x2 against level 1, and level 1 binned against level 2, on a DAPI tile with tissue."""
    rows, pyr = [], []
    tb = 512 * 512 * 2
    rng = np.random.default_rng(seed)
    for s in slides:
        man = json.load(open(os.path.join(s.raw_dir, "manifest.json")))
        src_path = tiff or man["tiff"]
        lv = next(k for k in man["channels"]["0"] if os.path.exists(os.path.join(s.raw_dir, man["channels"]["0"][k]["file"])))
        with open(src_path, "rb", buffering=0) as src:
            for c, levels in sorted(man["channels"].items(), key=lambda kv: int(kv[0])):
                e = levels[lv]
                path = os.path.join(s.raw_dir, e["file"])
                size_ok = os.path.getsize(path) == e["nbytes"]
                n = e["nbytes"] // tb
                picks = sorted(set(rng.choice(n, min(tiles_per_channel, n), replace=False).tolist()) | {0, n - 1})
                bad = 0
                with open(path, "rb") as f:
                    for k in picks:
                        f.seek(k * tb)
                        src.seek(e["offset"] + k * tb)
                        bad += f.read(tb) != src.read(tb)
                rows.append({"slide": s.name, "channel": int(c), "name": e.get("name", ""), "level": int(lv),
                             "size_ok": size_ok, "tiles_checked": len(picks), "mismatching_tiles": bad})
            # pyramid convention on DAPI
            lay = {k: (man["channels"]["0"][k]["offset"], tuple(man["channels"]["0"][k]["shape"]))
                   for k in man["channels"]["0"]}
            for k in ("0", "1", "2"):
                if k not in lay:
                    off, shape, _ = comet.level_layout(src_path, 0, int(k))
                    lay[k] = (off, shape)

            def tile(level, ty, tx):
                off, shape = lay[str(level)]
                k = ty * -(-shape[1] // 512) + tx
                src.seek(off + k * tb)
                return np.frombuffer(src.read(tb), "<u2").reshape(512, 512).astype(float)

            def bin2(a):
                return a.reshape(a.shape[0] // 2, 2, a.shape[1] // 2, 2).mean((1, 3))
            shape1 = lay["1"][1]
            ty1, tx1 = (-(-shape1[0] // 512)) // 2 // 2 * 2, (-(-shape1[1] // 512)) // 2 // 2 * 2
            l0 = np.block([[tile(0, 2 * ty1 + i, 2 * tx1 + j) for j in range(2)] for i in range(2)])
            l1 = tile(1, ty1, tx1)
            l1b = np.block([[tile(1, ty1 + i, tx1 + j) for j in range(2)] for i in range(2)])
            l2 = tile(2, ty1 // 2, tx1 // 2)
            for name, a, b in (("level 0 binned vs level 1", bin2(l0), l1), ("level 1 binned vs level 2", bin2(l1b), l2)):
                d_ = a - b
                pyr.append({"slide": s.name, "comparison": name, "max_abs_diff": float(np.abs(d_).max()),
                            "mean_diff": float(d_.mean()), "corr": float(np.corrcoef(a.ravel(), b.ravel())[0, 1])})
    write(pd.DataFrame(rows), out, "copy_check.csv")
    write(pd.DataFrame(pyr), out, "pyramid_check.csv")


# ------------------------------------------------------------------------------------- cycle

def cycle(slides, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows = []
    for s in slides:
        d = s.cells()
        own = d["type"].to_numpy()
        chans = comet.jobfile_channels(os.path.join(s.raw_dir, "jobfile.xml")).set_index("name")
        report = json.load(open(os.path.join(os.path.dirname(s.comet_path), "comet_report.json")))
        for prot, (_, col, _) in PROTEINS.items():
            key = col[len("comet_"):]
            m, neg = anchor_negatives(d, key)                   # synatlas.scoring: the calibration's anchors
            cname = report["autofluorescence"][key]["channel"]
            resid = (d[f"{col}_raw"] - d[f"{col}_af"]).to_numpy()[m]
            rows.append({"slide": s.name, "protein": prot, "channel": cname, "filter": chans.loc[cname, "filter"],
                         "cycle": int(chans.loc[cname, "cycle"]),
                         "weight_on_end_autofluorescence": report["autofluorescence"][key]["weight_end"],
                         "anchor_negative": ", ".join(neg), "n_anchor_cells": int(m.sum()),
                         "median_raw": float(np.median(d[f"{col}_raw"].to_numpy()[m])),
                         "median_autofluorescence": float(np.median(d[f"{col}_af"].to_numpy()[m])),
                         "median_raw_minus_autofluorescence": float(np.median(resid)),
                         "share_below_autofluorescence": float(np.mean(resid < 0)),
                         "slide_negative_types": ", ".join(AF_NEGATIVE[prot]),
                         "n_slide_negative": int(np.isin(own, AF_NEGATIVE[prot]).sum()),
                         "median_raw_minus_autofluorescence_slide_negative": float(np.median(
                             (d[f"{col}_raw"] - d[f"{col}_af"]).to_numpy()[np.isin(own, AF_NEGATIVE[prot])]))})
    df = write(pd.DataFrame(rows), out, "autofluorescence_by_cycle.csv")
    fig, ax = plt.subplots(figsize=(8.5, 5))
    colors = {sl: c for sl, c in zip(df["slide"].unique(), ["#2a78d6", "#d1603d", "#1baf7a"])}
    for (sl, filt), g in df.groupby(["slide", "filter"]):
        ax.scatter(g["cycle"], g["median_raw_minus_autofluorescence"], color=colors[sl],
                   marker="o" if filt == "TRITC" else "s", s=45, label=f"{sl}, {filt}", zorder=3)
        for _, r in g.iterrows():
            ax.annotate(r["protein"], (r["cycle"], r["median_raw_minus_autofluorescence"]), fontsize=7,
                        xytext=(4, 3), textcoords="offset points", color=colors[sl])
    ax.axhline(0, color="#52514e", lw=0.8)
    ax.set_xlabel("imaging cycle (autofluorescence imaged at 0 and 18)")
    ax.set_ylabel("median raw minus subtracted autofluorescence,\nanchor negative cells (intensity)")
    ax.legend(fontsize=7.5, frameon=False)
    ax.grid(color="#e4e3df", lw=0.6)
    ax.set_axisbelow(True)
    fig.tight_layout()
    path = os.path.join(out, "fig_autofluorescence_by_cycle.png")
    fig.savefig(path, dpi=200)
    plt.close(fig)
    print(f"wrote {path}")


# --------------------------------------------------------------------------------------- raw

def raw(slides, out):
    rows = []
    for s in slides:
        d = s.cells()
        for prot, (_, col, _) in PROTEINS.items():
            pos, scored = groups(d, prot)
            p_, n_ = pos & scored, ~pos & scored
            a_sub, n_p, n_n = mask_auc(log1p0(d[col]), p_, n_)
            a_unclip = mask_auc((d[f"{col}_raw"] - d[f"{col}_af"]).to_numpy(float), p_, n_)[0]
            a_raw = mask_auc(log1p0(d[f"{col}_raw"]), p_, n_)[0]
            rows.append({"slide": s.name, "protein": prot, "scored_on": describe(prot), "n_expressing": n_p,
                         "n_rest": n_n, "share_clipped": float((d[col].to_numpy()[p_ | n_] == 0).mean()),
                         "auc_subtracted_clipped": a_sub, "auc_subtracted_unclipped": a_unclip, "auc_raw": a_raw})
    write(pd.DataFrame(rows), out, "auc_raw_vs_subtracted.csv")


# ------------------------------------------------------------------------------------- affit

def affit(slides, out, block_um=1000.0):
    """Fit raw = a + b * interpolated autofluorescence in each marker's anchor cells (robust), and
    score the marker after subtracting the fitted line instead of the interpolation itself. Cross
    fitted: 1000 um blocks alternate between two halves of the tissue like a checkerboard; each half
    is corrected with the line fitted on the other (synatlas.comet.crossfit_line, as comet_table.py
    --af-correction fitted). Also each slide's median interpolated autofluorescence and leftover (raw
    minus it) in the anchor cells; with two slides, the leftover's difference between them split
    into the two lines' gap at a common autofluorescence (intercepts plus slopes), the part from
    each slide's own autofluorescence level, and the rest (how far the median sits off the line)."""
    rows = []
    for s in slides:
        d = s.cells()
        half = comet.checkerboard_half(d[["x", "y"]].to_numpy(float), block_um)
        chans = comet.jobfile_channels(os.path.join(s.raw_dir, "jobfile.xml")).set_index("name")
        report = json.load(open(os.path.join(os.path.dirname(s.comet_path), "comet_report.json")))
        for prot, (_, col, _) in PROTEINS.items():
            key = col[len("comet_"):]
            m, _ = anchor_negatives(d, key)
            raw, af = d[f"{col}_raw"].to_numpy(float), d[f"{col}_af"].to_numpy(float)
            a_all, b_all = huber_fit(af[m], raw[m])
            a_cell, b_cell, lines = comet.crossfit_line(af, raw, m, half)   # half h gets the other's line
            corrected = raw - (a_cell + b_cell * af)
            pos, scored = groups(d, prot)
            p_, n_ = pos & scored, ~pos & scored
            cname = report["autofluorescence"][key]["channel"]
            med_af = float(np.median(af[m]))
            rows.append({"slide": s.name, "protein": prot, "filter": chans.loc[cname, "filter"],
                         "cycle": int(chans.loc[cname, "cycle"]), "n_anchor_cells": int(m.sum()),
                         "intercept": a_all, "slope": b_all,
                         "slope_fitted_on_half_1": lines[0][1], "slope_fitted_on_half_0": lines[1][1],
                         "median_left_in_anchors_after_fit": float(np.median(corrected[m])),
                         "auc_interpolated_unclipped": mask_auc(raw - af, p_, n_)[0],
                         "auc_fitted_crossfit": mask_auc(corrected, p_, n_)[0],
                         "intercept_fitted_on_half_1": lines[0][0], "intercept_fitted_on_half_0": lines[1][0],
                         "median_autofluorescence_in_anchors": med_af,
                         "median_raw_minus_autofluorescence_in_anchors": float(np.median(raw[m] - af[m])),
                         "line_minus_autofluorescence_at_that_median": a_all + (b_all - 1) * med_af,
                         "halves_line_gap_at_that_median": (lines[0][0] + lines[0][1] * med_af)
                         - (lines[1][0] + lines[1][1] * med_af)})
    df = write(pd.DataFrame(rows), out, "autofluorescence_fit.csv")
    if df["slide"].nunique() == 2:
        first, second = df["slide"].unique()
        w = df.pivot(index="protein", columns="slide", values="slope")
        f = df.drop_duplicates("protein").set_index("protein")["filter"]
        for filt in ("TRITC", "Cy5"):
            pr = f[f == filt].index
            print(f"{filt}: slope on {second} minus {first}: "
                  + ", ".join(f"{p} {w.loc[p, second] - w.loc[p, first]:+.3f}" for p in pr))
        A, B = (df[df["slide"] == sl].set_index("protein").loc[list(PROTEINS)] for sl in (first, second))
        lev, left = "median_autofluorescence_in_anchors", "median_raw_minus_autofluorescence_in_anchors"
        x = (A[lev] + B[lev]) / 2

        def on_line(T, at):                                     # raw minus autofluorescence on a slide's line
            return T["intercept"] + (T["slope"] - 1) * at
        split = pd.DataFrame({
            "filter": A["filter"], "cycle": A["cycle"],
            f"leftover_{first}": A[left], f"leftover_{second}": B[left],
            "leftover_difference": A[left] - B[left],
            "common_autofluorescence": x,
            "lines_gap_at_common_autofluorescence": on_line(A, x) - on_line(B, x),
            "of_which_intercepts": A["intercept"] - B["intercept"],
            "of_which_slopes": (A["slope"] - B["slope"]) * x,
            "autofluorescence_level": (A["slope"] - 1) * (A[lev] - x) - (B["slope"] - 1) * (B[lev] - x),
            "median_off_the_line": (A[left] - on_line(A, A[lev])) - (B[left] - on_line(B, B[lev]))})
        write(split.reset_index(), out, "autofluorescence_fit_slide_split.csv")


# ----------------------------------------------------------------------------- anchors

def anchors(slides, out, min_cells=200):
    """Each marker's anchor cells (the calibration's confident negatives) by their lineage in the AMP
    transfer: median interpolated autofluorescence, the median left after the interpolated and after
    the fitted correction (raw minus each subtracted background, unclipped), and a robust slope of raw
    on autofluorescence inside the lineage; then the spread of those medians across the lineages with
    at least min_cells anchors, under each correction. Also every non-expressing cell by the slide's
    own lineage, under both corrections."""
    rows, own = [], []
    for s in slides:
        if not os.path.exists(s.affit_path):
            print(f"{s.name}: no fitted table at {s.affit_path}; skipped")
            continue
        d = s.cells()
        fit = pd.read_parquet(s.affit_path, columns=["cell_id"] + [f"{c}_af" for _, c, _ in PROTEINS.values()])
        fit = fit.set_index("cell_id").reindex(d["cell_id"])
        amp = d["pred_cell_type"].astype(str).to_numpy()
        for prot, (_, col, expressing) in PROTEINS.items():
            m, _ = anchor_negatives(d, col[len("comet_"):])
            raw, af = d[f"{col}_raw"].to_numpy(float), d[f"{col}_af"].to_numpy(float)
            left_i, left_f = raw - af, raw - fit[f"{col}_af"].to_numpy(float)
            for lin in sorted(pd.unique(amp[m])):
                k = m & (amp == lin)
                rows.append({"slide": s.name, "protein": prot, "lineage": lin, "n_anchor_cells": int(k.sum()),
                             "median_autofluorescence": float(np.median(af[k])),
                             "median_left_interpolated": float(np.median(left_i[k])),
                             "median_left_fitted": float(np.median(left_f[k])),
                             "slope_in_lineage": huber_fit(af[k], raw[k])[1] if k.sum() >= min_cells else np.nan})
            for lin in LINEAGES:
                k = (d["lin"] == lin).to_numpy()
                if lin not in expressing and k.sum() >= min_cells:
                    own.append({"slide": s.name, "protein": prot, "slide_lineage": lin, "n_cells": int(k.sum()),
                                "median_interpolated": float(np.median(left_i[k])),
                                "median_fitted": float(np.median(left_f[k]))})
    if not rows:
        return
    df = write(pd.DataFrame(rows), out, "anchors_by_lineage.csv")
    write(pd.DataFrame(own), out, "nonexpressing_by_slide_lineage.csv")
    spread = []
    for (sl, prot), g in df[df["n_anchor_cells"] >= min_cells].groupby(["slide", "protein"], sort=False):
        g = g.set_index("lineage")
        row = {"slide": sl, "protein": prot, "lineages": ", ".join(g.index)}
        for corr in ("interpolated", "fitted"):
            v = g[f"median_left_{corr}"]
            row.update({f"spread_{corr}": float(v.max() - v.min()), f"lowest_{corr}": f"{v.idxmin()} {v.min():.0f}",
                        f"highest_{corr}": f"{v.idxmax()} {v.max():.0f}"})
        a = g["median_autofluorescence"]
        row["autofluorescence"] = f"{a.idxmin()} {a.min():.0f} to {a.idxmax()} {a.max():.0f}"
        row["slopes"] = ", ".join(f"{k} {v:.2f}" for k, v in g["slope_in_lineage"].items())
        spread.append(row)
    sp = write(pd.DataFrame(spread), out, "anchors_by_lineage_spread.csv")
    print(sp[["slide", "protein", "spread_interpolated", "spread_fitted", "lowest_fitted", "highest_fitted"]]
          .round(0).to_string(index=False))


# ----------------------------------------------------------------------------- leaveout

VARIANTS = {"fitted": "affit", "weighted": "afweighted", "end": "afend", "start": "afstart", "elution": "afelution"}


def leaveout(slides, out, min_cells=100):
    """COMET AUC under the interpolated correction and under each sensitivity version whose table
    exists (comet_table.py --af-correction fitted, weighted, end, start, elution), all unclipped, with
    all the non-expressing cells and with each of their lineages (the slide's own) left out in turn. A
    gain that shrinks when one lineage is left out came from that lineage reading low. The end image
    version's decision rule, set before its results: it becomes the default if, on both slides, every
    marker's AUC is within 0.01 of the interpolated one or above it, with all the non-expressing cells
    and with each of their lineages left out. Also each marker's residual in its anchor cells under
    every version (anchor_residual_by_correction.csv): the median of raw minus the subtracted
    background in the calibration's anchors and, for HLA-DR, in the slide's plasma cells and
    pericytes too, with the median background for scale."""
    rows, residuals = [], []
    for s in slides:
        tables = {v: s.variant_path(t) for v, t in VARIANTS.items() if os.path.exists(s.variant_path(t))}
        if not tables:
            print(f"{s.name}: no sensitivity tables; skipped")
            continue
        d = s.cells()
        cols = [c for _, c, _ in PROTEINS.values()]
        alt, bg = {}, {"interpolated": {c: d[f"{c}_af"].to_numpy(float) for c in cols}}
        for v, path in tables.items():
            t = pd.read_parquet(path, columns=["cell_id"] + [f"{c}{x}" for c in cols for x in ("_raw", "_af")])
            t = t.set_index("cell_id").reindex(d["cell_id"])
            alt[v] = {c: (t[f"{c}_raw"] - t[f"{c}_af"]).to_numpy(float) for c in cols}
            bg[v] = {c: t[f"{c}_af"].to_numpy(float) for c in cols}
        for prot, (_, col, _) in PROTEINS.items():
            sets = [("calibration anchors", anchor_negatives(d, col[len("comet_"):])[0])]
            if prot == "HLA-DR":
                sets.append(("plasma cells and pericytes (slide labels)", np.isin(d["type"].to_numpy(), AF_NEGATIVE[prot])))
            for cells, m in sets:
                for v in bg:
                    left = (d[f"{col}_raw"].to_numpy(float) - bg[v][col])[m]
                    residuals.append({"slide": s.name, "protein": prot, "anchor_cells": cells, "n": int(m.sum()),
                                      "correction": v, "median_residual": float(np.nanmedian(left)),
                                      "median_background": float(np.nanmedian(bg[v][col][m]))})
        lin = d["lin"].to_numpy()
        for prot, (_, col, _) in PROTEINS.items():
            pos, scored = groups(d, prot)
            p_, n_ = pos & scored, ~pos & scored
            vi = (d[f"{col}_raw"] - d[f"{col}_af"]).to_numpy(float)
            for left in [None] + [g for g in LINEAGES if (n_ & (lin == g)).sum() >= min_cells]:
                nn = n_ & (lin != left) if left else n_
                ai = mask_auc(vi, p_, nn)[0]
                for v in alt:
                    av = mask_auc(alt[v][col], p_, nn)[0]
                    rows.append({"slide": s.name, "protein": prot, "scored_on": describe(prot), "variant": v,
                                 "left_out": left or "none", "n_expressing": int(p_.sum()), "n_rest": int(nn.sum()),
                                 "auc_interpolated": ai, "auc_variant": av, "gain": av - ai})
    if not rows:
        return
    res = write(pd.DataFrame(residuals), out, "anchor_residual_by_correction.csv")
    print(res[res["protein"] == "HLA-DR"].round(1).to_string(index=False))
    df = write(pd.DataFrame(rows), out, "auc_leave_one_lineage_out.csv")
    for (v, sl), g in df.groupby(["variant", "slide"], sort=False):
        base, worst = g[g["left_out"] == "none"], g.loc[g["gain"].idxmin()]
        print(f"{sl} {v}: gain {base['gain'].min():+.3f} to {base['gain'].max():+.3f} with all non-expressing cells; "
              f"lowest {worst['gain']:+.3f} ({worst['protein']}, {worst['left_out']} left out)")
    end = df[df["variant"] == "end"]
    if len(end) and end["slide"].nunique() == len(slides):
        worst = end.loc[end["gain"].idxmin()]
        print(f"end image decision rule (every AUC within 0.01 of the interpolated one or above, both slides, each "
              f"lineage left out): {'met' if (end['gain'] >= -0.01).all() else 'not met'}; lowest "
              f"{worst['gain']:+.3f} ({worst['slide']}, {worst['protein']}, {worst['left_out']} left out)")


# ------------------------------------------------------------------------------- endaf

LATE_CY5 = ["CD20", "CD8a", "CD3", "CD68"]               # the shared Cy5 markers, cycles 11 to 14


def endaf(slides, out):
    """The end background image (after the final elution and quenching) against the start one
    (before the first cycle). Per filter, the median ratio of end to start in each cell, overall and by
    the slide's own lineage. Then a test for antibody the elutions left behind in the end image: in
    Cy5, how the end image follows HuC5 (cycle 17, the last stain) and the start image, per cell and
    after removing what the start image predicts, with TRITC (where no Cy5 antibody can show) as the
    control; and for each late Cy5 marker, whether its expressing cells (the scoring rule's, e.g. B
    cells for CD20) are brighter in the end image than the start image predicts, compared with the
    other cells, in Cy5 against TRITC. Expressing cells come from the labels, not from the images:
    ranking cells by their signal over the start image picks out cells whose background rose more
    than the start image predicts instead (on PSRGEN, the same few tissue blocks for every marker).
    Needs the _afstart table built with --af-columns and, for HuC5,
    comet_extra/<slide>_comet_registered.parquet (comet_table.py --all-markers --only HuC5).
    Last, the background each marker's cycle implies: if the anchor cells read raw = a + b x the
    interpolated autofluorescence and their end image is r times their start, the background at
    cycle k has risen a share g = (b (1 + w (r - 1)) - 1) / (r - 1) of the way from start to end,
    against w = k / 18 for the straight line the correction assumes."""
    from scipy.stats import spearmanr
    ratios, corr, left, trajectory = [], [], [], []
    for s in slides:
        if not os.path.exists(s.afstart_path):
            print(f"{s.name}: no {s.afstart_path}; skipped")
            continue
        d = s.cells()
        st = pd.read_parquet(s.afstart_path, columns=["cell_id"] + [f"comet_{f}{e}" for f in ("TRITC", "Cy5")
                                                                    for e in ("_AF", "_End_AF")])
        st = st.set_index("cell_id").reindex(d["cell_id"])
        start = {f: st[f"comet_{f}_AF"].to_numpy(float) for f in ("TRITC", "Cy5")}
        end = {f: st[f"comet_{f}_End_AF"].to_numpy(float) for f in ("TRITC", "Cy5")}
        lin = d["lin"].to_numpy()
        for f in ("TRITC", "Cy5"):
            ratio = end[f] / start[f]
            for g in ["all cells"] + LINEAGES:
                m = np.ones(len(d), bool) if g == "all cells" else lin == g
                if m.sum() >= 100:
                    ratios.append({"slide": s.name, "filter": f, "cells": g, "n_cells": int(m.sum()),
                                   "median_start": float(np.median(start[f][m])), "median_end": float(np.median(end[f][m])),
                                   "median_end_over_start": float(np.median(ratio[m]))})
        resid = {}                                         # the end image less what the start image predicts
        for f in ("TRITC", "Cy5"):
            a, b = huber_fit(start[f], end[f])
            resid[f] = end[f] - (a + b * start[f])
        row = {"slide": s.name, "rho_TRITC_end_with_start": spearmanr(end["TRITC"], start["TRITC"])[0],
               "rho_Cy5_end_with_start": spearmanr(end["Cy5"], start["Cy5"])[0]}
        if os.path.exists(s.extra_path):
            c5 = pd.read_parquet(s.extra_path, columns=["cell_id", "comet_HuC5_raw"]).set_index("cell_id")
            c5 = c5.reindex(d["cell_id"])["comet_HuC5_raw"].to_numpy(float)
            ok = np.isfinite(c5)
            a, b = huber_fit(start["Cy5"][ok], c5[ok])
            c5_left = c5 - (a + b * start["Cy5"])
            row.update({"rho_Cy5_end_with_HuC5": spearmanr(end["Cy5"][ok], c5[ok])[0],
                        "rho_HuC5_with_Cy5_start": spearmanr(c5[ok], start["Cy5"][ok])[0],
                        "partial_Cy5_end_with_HuC5": spearmanr(resid["Cy5"][ok], c5_left[ok])[0],
                        "partial_TRITC_end_with_HuC5_control": spearmanr(resid["TRITC"][ok], c5_left[ok])[0]})
        else:
            print(f"{s.name}: no {s.extra_path}; HuC5 left out")
        corr.append(row)
        chans = comet.jobfile_channels(os.path.join(s.raw_dir, "jobfile.xml")).set_index("name")
        cycles = chans["cycle"]
        def implied(prot, m, cells):
            col = PROTEINS[prot][1]
            channel = comet.SHARED[col[len("comet_"):]]
            f, k = chans.loc[channel, "filter"], int(cycles[channel])
            b = huber_fit(d[f"{col}_af"].to_numpy(float)[m], d[f"{col}_raw"].to_numpy(float)[m])[1]
            r, w = float(np.median(end[f][m] / start[f][m])), k / 18
            trajectory.append({"slide": s.name, "protein": prot, "cells": cells, "filter": f, "cycle": k,
                               "straight_line_share": w, "slope": b, "anchor_end_over_start": r,
                               "implied_share_of_rise": (b * (1 + w * (r - 1)) - 1) / (r - 1)})
        for prot, (_, col, _) in PROTEINS.items():
            implied(prot, anchor_negatives(d, col[len("comet_"):])[0], "anchor cells")
        implied("HLA-DR", np.isin(d["type"].to_numpy(), AF_NEGATIVE["HLA-DR"]),   # a second set of negatives
                "plasma cells and pericytes (slide labels)")
        for m in LATE_CY5:
            col = PROTEINS[m][1]
            pos, scored = groups(d, m)
            p_, n_ = pos & scored, ~pos & scored
            sig = (d[f"{col}_raw"] - d[f"{col}_af"]).to_numpy(float)       # the table's signal
            dsig = float(np.median(sig[p_]) - np.median(sig[n_]))
            dc, dt = (float(np.median(resid[f][p_]) - np.median(resid[f][n_])) for f in ("Cy5", "TRITC"))
            left.append({"slide": s.name, "marker": m, "cycle": int(cycles[comet.SHARED[col[len("comet_"):]]]),
                         "expressing": describe(m), "n_expressing": int(p_.sum()), "n_rest": int(n_.sum()),
                         "signal_expressing_minus_rest": dsig, "end_excess_Cy5": dc, "end_excess_TRITC_control": dt,
                         "Cy5_minus_TRITC": dc - dt, "as_share_of_signal": (dc - dt) / dsig if dsig else np.nan})
    if not ratios:
        return
    write(pd.DataFrame(ratios), out, "end_over_start_autofluorescence.csv")
    write(pd.DataFrame(corr), out, "end_autofluorescence_correlation.csv")
    lf = write(pd.DataFrame(left), out, "end_autofluorescence_leftover.csv")
    print(lf.round(3).to_string(index=False))
    tr = write(pd.DataFrame(trajectory).sort_values(["slide", "filter", "cycle"]), out, "background_by_cycle.csv")
    print(tr.round(2).to_string(index=False))


# ----------------------------------------------------------------------------- startauc

def startauc(slides, out):
    """COMET AUC with the start background image subtracted (the COMET paper's baseline,
    comet_table.py --af-correction start) next to the interpolated correction: clipped at 0 as the
    tables store it, and unclipped."""
    rows = []
    for s in slides:
        if not os.path.exists(s.afstart_path):
            print(f"{s.name}: no {s.afstart_path}; skipped")
            continue
        d = s.cells()
        cols = [c for _, c, _ in PROTEINS.values()]
        st = pd.read_parquet(s.afstart_path, columns=["cell_id"] + [f"{c}{x}" for c in cols for x in ("", "_raw", "_af")])
        st = st.set_index("cell_id").reindex(d["cell_id"])
        for prot, (_, col, _) in PROTEINS.items():
            pos, scored = groups(d, prot)
            p_, n_ = pos & scored, ~pos & scored
            rows.append({"slide": s.name, "protein": prot, "scored_on": describe(prot),
                         "auc_interpolated": mask_auc(log1p0(d[col]), p_, n_)[0],
                         "auc_interpolated_unclipped": mask_auc((d[f"{col}_raw"] - d[f"{col}_af"]).to_numpy(float), p_, n_)[0],
                         "auc_start": mask_auc(log1p0(st[col]), p_, n_)[0],
                         "auc_start_unclipped": mask_auc((st[f"{col}_raw"] - st[f"{col}_af"]).to_numpy(float), p_, n_)[0],
                         "share_at_0_interpolated": float((d[col].to_numpy()[p_ | n_] == 0).mean()),
                         "share_at_0_start": float((st[col].to_numpy()[p_ | n_] == 0).mean())})
    if rows:
        write(pd.DataFrame(rows), out, "auc_start_image.csv")


# ------------------------------------------------------------------------------------- nkcd3

CD3_GENES = ["CD3E", "CD3G", "TRAC"]               # the CD3 genes and TCR alpha (those on the panel)
T_ONLY_GENES = ["CD3G", "CD5", "CD6", "CD8B"]      # T cell genes NK cells rarely make (the --amp check)
NK_GENES = ["NCAM1", "KLRD1", "GNLY", "KLRF1", "NCR1"]
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"


def boundary_points(b, step=0.5):
    """Points every step um along each cell outline of a boundary table (cell_boundaries.parquet:
    closed polygons, one block of rows per cell), and the label_id of each."""
    lid = b["label_id"].to_numpy()
    x, y = b["vertex_x"].to_numpy(float), b["vertex_y"].to_numpy(float)
    edge = lid[1:] == lid[:-1]                                    # consecutive vertices of one outline
    x0, y0, dx, dy = x[:-1][edge], y[:-1][edge], np.diff(x)[edge], np.diff(y)[edge]
    n = np.maximum(1, np.ceil(np.hypot(dx, dy) / step)).astype(int)
    e = np.repeat(np.arange(len(n)), n)
    t = (np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n)) / n[e]
    return np.column_stack([x0[e] + t * dx[e], y0[e] + t * dy[e]]), lid[:-1][edge][e]


def touching(boundaries, cell_ids, target_ids, touch_um=0.5):
    """For each of cell_ids, the number of target_ids cells whose outline comes within touch_um of
    its own. Nucleus expansion outlines of neighboring cells meet (on 100153F1S an NK cell's nearest
    neighbor is a median 0.1 um away, 95% within 0.2 um), so this counts the target cells it touches."""
    from scipy.spatial import cKDTree
    lid = boundaries.drop_duplicates("label_id").set_index("cell_id")["label_id"]
    tp, towner = boundary_points(boundaries[boundaries["label_id"].isin(lid.reindex(target_ids).dropna())])
    q = lid.reindex(cell_ids)
    qp, qowner = boundary_points(boundaries[boundaries["label_id"].isin(q.dropna())])
    dist, idx = cKDTree(tp).query(qp, distance_upper_bound=touch_um, workers=-1)
    hit = np.isfinite(dist)
    pairs = pd.DataFrame({"q": qowner[hit], "t": towner[idx[hit]]})
    n = pairs[pairs["q"] != pairs["t"]].groupby("q")["t"].nunique()
    return q.map(n).fillna(0).astype(int).to_numpy()


def block_share(hit, m, blocks, W):
    """The share of hit among the cells in m, and its 90% spatial block bootstrap interval (W: block
    weights per draw)."""
    nb = W.shape[1]
    tot = np.bincount(blocks[m], minlength=nb).astype(float)
    k = np.bincount(blocks[m], weights=hit[m].astype(float), minlength=nb)
    with np.errstate(invalid="ignore", divide="ignore"):
        lo, hi = np.nanquantile((W @ k) / (W @ tot), [0.05, 0.95])
    return float(hit[m].mean()), float(lo), float(hi)


def amp_detection(path, genes):
    """Whether each AMP cell detects each gene (raw RNA counts at least 1), with its cell type."""
    from synatlas.io import read_csr_columns, read_obs_var
    obs, var = read_obs_var(path)
    have = [g for g in genes if g in var]
    X = read_csr_columns(path, [var.get_loc(g) for g in have], verbose=False)
    det = pd.DataFrame((X > 0).toarray(), columns=have)
    det["cell_type"] = obs["cell_type"].astype(str).to_numpy()
    return det


def nkcd3(slides, out, amp=None, nk_type="NK_cell", touch_um=0.5, block_um=1000.0, n_boot=500, seed=0):
    """Where NK cells' COMET CD3 comes from. CD3 is scored on T cells against all other cells, NK
    cells among the others, since NK cells carry no CD3 on their surface; yet on 100153F1S a third of
    the NK cells sit above the midpoint between the T cells and the other cells. Three explanations:
    CD3 from T cells they touch, T cells labeled NK, and CD3 epsilon inside NK cells, which a stain on
    a cut section can reach (LN10 is specific for CD3 epsilon, raised against the molecule's
    C-terminal region, which sits inside the cell). Per slide:
      nk_cd3_genes.csv   share of T cells, NK cells and the other cells detecting each T cell gene
                         (CD3E, CD3G and TRAC, those on the panel; CD5, CD6 and CD8B, which NK cells
                         rarely make) and NK gene, also split by touching a T cell
      nk_cd3_split.csv   COMET CD3 (median; share above the midpoint between the T cells' and the
                         other cells' medians on the ln(1 + x) axis, with its 90% spatial block
                         bootstrap interval; AUC against all the other cells) in NK cells split by T
                         cell genes, by touching a T cell (outlines within touch_um, T cells anywhere
                         on the slide), both (CD3 genes, and the three gene groups, by contact), by
                         the number of T cells touched, and by the AMP transfer's call (NK, T cell or
                         another type, also crossed with the gene groups), with the other
                         cells split the same way as the control; for NK cells, each group's part of
                         the NK cells' excess over the other cells above the midpoint
      fig_nk_cd3_<slide>.png   the NK cells' CD3 by T cell genes, and each split's share above the midpoint
    amp (the AMP h5ad) adds amp_t_nk_gene_detection.csv: the same genes' detection in AMP's T and NK
    cells and the rest (raw RNA counts), what synovial NK cells make."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter
    from scipy.stats import gaussian_kde
    from synatlas.scoring import FINE, spatial_blocks
    genes = list(dict.fromkeys(CD3_GENES + T_ONLY_GENES + NK_GENES))
    gene_rows, split_rows = [], []
    for s in slides:
        d = s.cells(genes=genes)
        pos, scored = groups(d, "CD3")
        t = pos & scored
        nk = (d["type"] == nk_type).to_numpy() & scored
        other = scored & ~pos & ~nk
        if nk.sum() < 20:
            print(f"{s.name}: {int(nk.sum())} {nk_type} cells; skipped")
            continue
        cd3, tonly = [g for g in CD3_GENES if g in d], [g for g in T_ONLY_GENES if g in d]
        print(f"{s.name}: genes off the panel: {[g for g in genes if g not in d]}")
        b = pd.read_parquet(os.path.join(s.xenium_dir, "cell_boundaries.parquet"),
                            columns=["cell_id", "vertex_x", "vertex_y", "label_id"])
        lab = pd.read_parquet(s.labels_path, columns=["cell_id", "xenium_cell_type"])
        t_ids = lab.loc[lab["xenium_cell_type"].astype(str).isin(FINE["CD3"][2]), "cell_id"]
        n_t = np.zeros(len(d), int)
        n_t[nk | other] = touching(b, d.loc[nk | other, "cell_id"], t_ids, touch_um)
        touch = n_t > 0
        has_cd3 = d[cd3].sum(1).to_numpy() > 0
        has_e = (d["CD3E"] > 0).to_numpy()
        has_t = d[tonly].sum(1).to_numpy() > 0
        cd3_name, t_name = " or ".join(cd3), ", ".join(tonly[:-1]) + " or " + tonly[-1]
        amp_call = d["pred_cell_type"].astype(str).to_numpy()            # the AMP transfer's cell type

        for name, m in (("T cells", t), ("NK cells", nk), ("other cells", other),
                        ("NK cells touching a T cell", nk & touch), ("NK cells not touching one", nk & ~touch),
                        ("other cells touching a T cell", other & touch), ("other cells not touching one", other & ~touch)):
            r = {"slide": s.name, "cells": name, "n": int(m.sum()),
                 "median_transcripts": float(np.median(d.loc[m, "xenium_transcript_counts"]))}
            r.update({g: float((d.loc[m, g] > 0).mean()) for g in genes if g in d})
            r[f"any of {', '.join(cd3)}"] = float(has_cd3[m].mean())
            r[f"any of {', '.join(tonly)}"] = float(has_t[m].mean())
            gene_rows.append(r)

        v = log1p0(d[PROTEINS["CD3"][1]])
        mid = (np.median(v[t]) + np.median(v[other])) / 2
        above = v > mid
        blocks = spatial_blocks(d[["x", "y"]].to_numpy(float), block_um)
        nb = int(blocks.max() + 1)
        rng = np.random.default_rng(seed)
        W = np.stack([np.bincount(rng.integers(0, nb, nb), minlength=nb) for _ in range(n_boot)]).astype(float)
        base = above[other].mean()
        nk_excess = (above[nk].mean() - base) * nk.sum()

        def summary(cells, m, split, group):
            share, lo, hi = block_share(above, m, blocks, W)
            r = {"slide": s.name, "cells": cells, "split": split, "group": group, "n": int(m.sum()),
                 "median_intensity": float(np.expm1(np.median(v[m]))), "midpoint_intensity": float(np.expm1(mid)),
                 "share_above_midpoint": share, "share_lo90": lo, "share_hi90": hi,
                 "auc_vs_other_cells": mask_auc(v, m, other)[0],
                 "median_transcripts": float(np.median(d.loc[m, "xenium_transcript_counts"])),
                 "share_touching_t_cell": float(touch[m].mean()) if cells != "T cells" else np.nan}
            if cells == "NK cells":
                r["share_of_nk_excess"] = float((share - base) * m.sum() / nk_excess)
            return r

        split_rows.append(summary("T cells", t, "all", "all"))
        splits = [("all", [("all", np.ones(len(d), bool))]),
                  ("CD3 genes", [(f"{cd3_name} detected", has_cd3), ("neither", ~has_cd3)]),
                  ("T cell genes", [(t_name, has_t), ("CD3E only", has_e & ~has_t), ("no T cell gene", ~has_e & ~has_t)]),
                  ("T cell contact", [("touching a T cell", touch), ("not touching one", ~touch)]),
                  ("contact and CD3 genes", [(f"touching, {cd3_name}", touch & has_cd3), ("touching, neither", touch & ~has_cd3),
                                             (f"not touching, {cd3_name}", ~touch & has_cd3),
                                             ("not touching, neither", ~touch & ~has_cd3)]),
                  ("T cell genes and contact", [(f"{t_name}, touching", has_t & touch),
                                                (f"{t_name}, not touching", has_t & ~touch),
                                                ("CD3E only, touching", has_e & ~has_t & touch),
                                                ("CD3E only, not touching", has_e & ~has_t & ~touch),
                                                ("no T cell gene, touching", ~has_e & ~has_t & touch),
                                                ("no T cell gene, not touching", ~has_e & ~has_t & ~touch)]),
                  ("T cells touched", [("0", n_t == 0), ("1", n_t == 1), ("2", n_t == 2), ("3 or more", n_t >= 3)]),
                  ("AMP transfer", [("NK", amp_call == "NK"), ("T cell", amp_call == "T cell"),
                                    ("another type", ~np.isin(amp_call, ["NK", "T cell"]))]),
                  ("AMP transfer and T cell genes", [(f"{a}, {g}", (amp_call == a) & gm) for a in ("NK", "T cell")
                                                     for g, gm in ((t_name, has_t), ("CD3E only", has_e & ~has_t),
                                                                   ("no T cell gene", ~has_e & ~has_t))])]
        for cells, cm in (("NK cells", nk), ("other cells", other)):
            for split, parts in splits:
                split_rows += [summary(cells, cm & m, split, group) for group, m in parts if (cm & m).any()]

        fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 5.6), gridspec_kw={"width_ratios": [1.15, 1]})
        grid = np.linspace(*np.quantile(v[t | nk | other], [0.005, 0.995]), 400)
        pick = np.random.default_rng(seed)
        for name, m, color, ls in (("T cells", t, "#2a78d6", "-"), ("other cells", other, "#52514e", "-"),
                                   (f"NK, {t_name}", nk & has_t, "#b8371c", "-"),
                                   ("NK, CD3E only", nk & has_e & ~has_t, "#eb6834", "--"),
                                   ("NK, no T cell gene", nk & ~has_e & ~has_t, "#e8a33d", ":")):
            x = v[m] if m.sum() <= 20000 else pick.choice(v[m], 20000, replace=False)
            a1.plot(grid, gaussian_kde(x)(grid), color=color, ls=ls, lw=1.9,
                    label=f"{name} ({int(m.sum()):,}): {above[m].mean():.0%} above")
        a1.axvline(mid, color=INK2, lw=0.9, ls=(0, (2, 2)))
        a1.text(mid, 0.02, f" midpoint\n {np.expm1(mid):.0f} a.u.", transform=a1.get_xaxis_transform(),
                fontsize=8.5, color=INK2, va="bottom")
        a1.set_ylim(0, a1.get_ylim()[1] * 1.45)
        a1.legend(fontsize=9, loc="upper left", facecolor="white", edgecolor="none", framealpha=1)   # over the midpoint line
        a1.set_xlabel("CD3 level, ln(1 + intensity)\nafter the standard (interpolated) background correction",
                      fontsize=9, color=INK2)
        a1.set_ylabel("density", fontsize=9, color=INK2)
        a1.set_title("NK cells by the T cell genes they detect", fontsize=11, color=INK, loc="left")
        rows = [("T cells", t, "#2a78d6"), ("other cells", other, "#52514e"), ("NK cells", nk, "#eb6834"),
                ("NK: AMP transfer also NK", nk & (amp_call == "NK"), "#e8a33d"),
                ("NK: AMP transfer T cell", nk & (amp_call == "T cell"), "#b8371c"),
                (f"NK: {t_name}", nk & has_t, "#b8371c"), ("NK: CD3E only", nk & has_e & ~has_t, "#eb6834"),
                ("NK: no T cell gene", nk & ~has_e & ~has_t, "#e8a33d"),
                ("NK: touching a T cell", nk & touch, "#eb6834"), ("NK: not touching one", nk & ~touch, "#eb6834"),
                ("other: touching a T cell", other & touch, "#52514e"), ("other: not touching one", other & ~touch, "#52514e")]
        for i, (name, m, color) in enumerate(rows):
            share, lo, hi = block_share(above, m, blocks, W)
            a2.errorbar(share, i, xerr=[[share - lo], [hi - share]], fmt="o", color=color, ms=5.5, capsize=2.5, lw=1.4)
            a2.text(hi + 0.015, i, f"{share:.0%}  ({int(m.sum()):,})", va="center", fontsize=8.5, color=INK)
        for y in (2.5, 4.5, 7.5, 9.5):
            a2.axhline(y, color=GRID, lw=0.8)
        for ref, color in ((base, "#52514e"), (above[t].mean(), "#2a78d6")):
            a2.axvline(ref, color=color, lw=0.8, ls=(0, (2, 2)))
        a2.set_yticks(range(len(rows)))
        a2.set_yticklabels([r[0] for r in rows], fontsize=9, color=INK)
        a2.invert_yaxis()
        a2.set_xlim(0, 1)
        a2.xaxis.set_major_formatter(PercentFormatter(1.0))
        a2.set_xlabel("share above the midpoint (90% spatial block interval); cells in brackets", fontsize=9, color=INK2)
        a2.set_title("By the AMP transfer's call, T cell genes and T cell contact", fontsize=11, color=INK, loc="left")
        for ax in (a1, a2):
            ax.tick_params(labelsize=8.5, colors=INK2)
            ax.grid(color=GRID, lw=0.6, axis="x" if ax is a2 else "both")
            ax.set_axisbelow(True)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            for side in ("left", "bottom"):
                ax.spines[side].set_color(GRID)
        fig.suptitle(f"{s.name}: COMET CD3 in the cells the slide's own labels call NK",
                     x=0.01, ha="left", fontsize=12, color=INK)
        fig.tight_layout(rect=(0, 0, 1, 0.97))
        path = os.path.join(out, f"fig_nk_cd3_{s.name}.png")
        fig.savefig(path, dpi=300)
        plt.close(fig)
        print(f"wrote {path}")
    if not split_rows:
        return
    write(pd.DataFrame(gene_rows), out, "nk_cd3_genes.csv")
    sp_ = write(pd.DataFrame(split_rows), out, "nk_cd3_split.csv")
    print(sp_.drop(columns=["midpoint_intensity"]).round(3).to_string(index=False))
    if amp:
        det = amp_detection(amp, genes + ["CD3D"])
        have = [g for g in genes + ["CD3D"] if g in det]
        det["any of CD3E, CD3G"] = det[["CD3E", "CD3G"]].any(axis=1)
        det[f"any of {', '.join(T_ONLY_GENES)}"] = det[T_ONLY_GENES].any(axis=1)
        det["cells"] = np.where(det["cell_type"].isin(["T cell", "NK"]), det["cell_type"], "other cells")
        cols = have + ["any of CD3E, CD3G", f"any of {', '.join(T_ONLY_GENES)}"]
        a = det.groupby("cells")[cols].mean().reset_index()
        a.insert(1, "n", det.groupby("cells").size().reindex(a["cells"]).to_numpy())
        write(a, out, "amp_t_nk_gene_detection.csv")
        print(a.round(3).to_string(index=False))


# --------------------------------------------------------------------------------- discordant

def discordant(slides, out):
    """COMET AUC per protein with and without the cells a cluster first round flagged discordant
    (xenium_discordant in the slide's label table: a lineage's label outside that lineage's clusters,
    moved to its cluster's main type), left out of both groups; a sensitivity check."""
    import pyarrow.parquet as pq
    rows = []
    for s in slides:
        if "xenium_discordant" not in pq.read_schema(s.labels_path).names:
            print(f"{s.name}: no xenium_discordant column; skipped")
            continue
        flags = pd.read_parquet(s.labels_path, columns=["cell_id", "xenium_discordant"])
        d = s.cells()
        disc = flags.set_index("cell_id")["xenium_discordant"].reindex(d["cell_id"]).fillna(False).astype(bool).to_numpy()
        for prot, (_, col, _) in PROTEINS.items():
            pos, scored = groups(d, prot)
            v = log1p0(d[col])
            a_all, n_p, n_n = mask_auc(v, pos & scored, ~pos & scored)
            a_kept, k_p, k_n = mask_auc(v, pos & scored & ~disc, ~pos & scored & ~disc)
            rows.append({"slide": s.name, "protein": prot, "scored_on": describe(prot), "auc_all": a_all,
                         "auc_discordant_left_out": a_kept, "change": a_kept - a_all,
                         "discordant_expressing": int((pos & scored & disc).sum()), "discordant_rest": int((~pos & scored & disc).sum()),
                         "n_expressing": n_p, "n_rest": n_n})
    if rows:
        write(pd.DataFrame(rows), out, "auc_discordant_left_out.csv")


# ---------------------------------------------------------------------------------- staining

def staining(slides, out, proteins=("CD68", "CD14", "HLA-DR", "CD45")):
    """Whether a stain separates its expressing cells, on three columns of the COMET table: the
    corrected value (the table's, autofluorescence subtracted and clipped at 0), the raw intensity
    (_raw) and the subtracted autofluorescence (_af). Per protein and column: medians, contrast
    (median of the expressing cells over the rest's, minus 1), share of expressing cells above the
    rest's 90th percentile (chance 10%) and AUC; CD45 also with plasma cells, whose CD45 is low, left
    out of both groups."""
    rows = []
    for s in slides:
        d = s.cells(scored_only=True)
        plasma = d["type"].eq("Plasma_cell").to_numpy()
        for prot in proteins:
            col = PROTEINS[prot][1]
            pos, scored = groups(d, prot)
            for left_out, keep in [("", np.ones(len(d), bool))] + ([("plasma cells", ~plasma)] if prot == "CD45" else []):
                m = scored & keep
                for kind, c in (("corrected", col), ("raw", f"{col}_raw"), ("autofluorescence", f"{col}_af")):
                    v = d[c].to_numpy(float)
                    v = np.clip(v, 0, None) if kind == "corrected" else v
                    mp, mr = np.median(v[m & pos]), np.median(v[m & ~pos])
                    rows.append({"slide": s.name, "folder": s.dir, "protein": prot, "scored_on": describe(prot),
                                 "left_out": left_out, "column": kind, "median_expressing": mp, "median_rest": mr,
                                 "contrast": mp / mr - 1 if mr > 0 else np.nan,
                                 "share_expressing_above_rest_p90": float(np.mean(v[m & pos] > np.quantile(v[m & ~pos], 0.9))),
                                 "auc": mask_auc(v, m & pos, m & ~pos)[0], "n_expressing": int((m & pos).sum()),
                                 "n_rest": int((m & ~pos).sum())})
    write(pd.DataFrame(rows), out, "staining.csv")


def read_crop(mm, x0, x1, y0, y1, tile):
    """Pixels [y0:y1, x0:x1] of a memory mapped level (open_level)."""
    th, tw = tile
    ty = range(y0 // th, (y1 - 1) // th + 1)
    tx = range(x0 // tw, (x1 - 1) // tw + 1)
    block = np.concatenate([np.concatenate([np.asarray(mm[j, i]) for i in tx], axis=1) for j in ty], axis=0)
    return block[y0 - ty[0] * th:y1 - ty[0] * th, x0 - tx[0] * tw:x1 - tx[0] * tw].astype(float)


def crops(slides, out, markers=("CD68", "CD14"), cell_type="Macrophage", size_um=250.0):
    """Each slide's square window (size_um) holding the most cells of one type (the slide's own
    labels, fully imaged cells), drawn from the level the table was measured on: DAPI with that
    type's centroids, each marker with its autofluorescence subtracted (interpolated by cycle, as
    the table), and the autofluorescence subtracted from the first marker. Each panel is scaled to its
    own 99.5th percentile; the medians over that type's cells and the other cells in the window are
    printed beneath. Writes fig_crop_<markers>.png."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(len(slides), len(markers) + 2, figsize=(4.2 * (len(markers) + 2), 4.6 * len(slides)), squeeze=False)
    for row, s in zip(axes, slides):
        d = s.cells()
        full = d["frac_not_imaged"].to_numpy(float) <= 0
        x, y = d["x"].to_numpy(float), d["y"].to_numpy(float)
        is_t = d["type"].eq(cell_type).to_numpy()
        half = size_um / 2                              # windows of 2 x 2 half size bins
        gx, gy = ((x - x.min()) // half).astype(int), ((y - y.min()) // half).astype(int)

        def window_sums(m):
            h = np.zeros((gx.max() + 1, gy.max() + 1))
            np.add.at(h, (gx[m], gy[m]), 1)
            return h[:-1, :-1] + h[1:, :-1] + h[:-1, 1:] + h[1:, 1:]
        n_all, n_type, n_part = window_sums(np.ones(len(d), bool)), window_sums(is_t), window_sums(~full)
        score = np.where((n_all >= 50) & (n_part <= 0.01 * n_all), n_type, -1)
        i, j = np.unravel_index(np.argmax(score), score.shape)
        x0, y0, n_best = x.min() + i * half, y.min() + j * half, int(score[i, j])
        win = (x >= x0) & (x < x0 + size_um) & (y >= y0) & (y < y0 + size_um)
        reg, level, um = load_registration(s.registration_path)
        corners = reg(np.array([[x0, y0], [x0 + size_um, y0], [x0, y0 + size_um], [x0 + size_um, y0 + size_um]]))
        px0, py0 = np.floor(corners.min(0)).astype(int)
        px1, py1 = np.ceil(corners.max(0)).astype(int)
        man = json.load(open(os.path.join(s.raw_dir, "manifest.json")))
        chans = comet.jobfile_channels(os.path.join(s.raw_dir, "jobfile.xml"))
        af = chans[chans["name"].str.contains("_AF")]

        def image(channel):
            e = man["channels"][str(channel)][str(level)]
            mm = comet.open_level(os.path.join(s.raw_dir, e["file"]), 0, tuple(e["shape"]), tuple(e["tile"]))
            return read_crop(mm, px0, px1, py0, py1, tuple(e["tile"]))

        by_name = dict(zip(chans["name"], chans["channel"]))
        cpx = reg(np.c_[x[win], y[win]]) - [px0, py0]
        panels = [("DAPI", image(by_name["DAPI"]), None)]
        for k, prot in enumerate(markers):
            ch = by_name[comet.SHARED["CD45(2D1)" if prot == "CD45" else prot]]
            c0, c1, wt = comet.af_for(chans, af, ch)
            bg = (1 - wt) * image(c0) + wt * image(c1)
            panels.append((f"{prot}, autofluorescence subtracted", np.clip(image(ch) - bg, 0, None), PROTEINS[prot][1]))
            if k == 0:
                first_bg = (f"autofluorescence under {prot}", bg, f"{PROTEINS[prot][1]}_af")
        panels.append(first_bg)
        for ax, (title, img, col) in zip(row, panels):
            ax.imshow(img, cmap="gray" if title == "DAPI" else "magma", vmin=np.percentile(img, 1) if title == "DAPI" else 0,
                      vmax=np.percentile(img, 99.5), interpolation="nearest")
            if title == "DAPI":
                ax.scatter(cpx[is_t[win], 0], cpx[is_t[win], 1], s=6, facecolors="none", edgecolors="#2a78d6", lw=0.6)
                note = f"{cell_type.lower()}s (blue): {int(is_t[win].sum())} of {int(win.sum())} cells"
            else:
                v = np.clip(d.loc[win, col].to_numpy(float), 0, None) if "subtracted" in title else d.loc[win, col].to_numpy(float)
                note = f"median, {cell_type.lower()}s {np.median(v[is_t[win]]):.0f}; others {np.median(v[~is_t[win]]):.0f}"
            ax.set_title(f"{s.name}: {title}" if title == "DAPI" else title, fontsize=9, loc="left")
            ax.set_xlabel(note, fontsize=8)
            ax.set_xticks([])
            ax.set_yticks([])
        print(f"{s.name}: window at ({x0:.0f}, {y0:.0f}) um, {n_best} {cell_type} cells")
    fig.tight_layout()
    path = os.path.join(out, f"fig_crop_{'_'.join(markers)}.png")
    fig.savefig(path, dpi=200)
    print(f"wrote {path}")


ANALYSES = {"zeros": zeros, "clipped": clipped, "depth": depth, "labels": labels, "mast": mast, "vascular": vascular, "shift": shift,
            "autofluorescence": autofluorescence, "copy": copy, "cycle": cycle, "raw": raw, "affit": affit,
            "anchors": anchors, "leaveout": leaveout, "endaf": endaf, "startauc": startauc, "nkcd3": nkcd3,
            "discordant": discordant, "staining": staining, "crops": crops}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("analysis", choices=list(ANALYSES) + ["all"])
    ap.add_argument("--slide", action="append", required=True, help="slide folder (repeatable)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--marker", default="HLA-DR", help="zeros: the marker to compare raw with subtracted and map")
    ap.add_argument("--floors", default="0,100,200,400", help="depth: transcript floors")
    ap.add_argument("--band", default="200,400", help="labels: transcript band, from (included) to (excluded)")
    ap.add_argument("--shifts", default="0,0;1,0;-1,0;0,1;0,-1;2,0;0,2;-2,0;0,-2",
                    help="shift: x,y shifts in um, separated by semicolons")
    ap.add_argument("--rows", default=None, help="shift: first,last tile row (default: the densest four)")
    ap.add_argument("--tiff", default=None, help="copy: the original tiff (default: the manifest's path)")
    ap.add_argument("--amp", default=None, help="nkcd3: the AMP h5ad, for the same genes' detection in its T and NK cells")
    ap.add_argument("--crop-markers", default="CD68,CD14", help="crops: the markers to draw")
    ap.add_argument("--crop-type", default="Macrophage", help="crops: the cell type whose densest window is drawn")
    ap.add_argument("--crop-um", type=float, default=250.0, help="crops: window size")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    slides = [Slide(f) for f in args.slide]
    kw = {"zeros": {"marker": args.marker},
          "depth": {"floors": tuple(int(f) for f in args.floors.split(","))},
          "labels": {"band": tuple(int(b) for b in args.band.split(","))},
          "shift": {"shifts": tuple(tuple(float(v) for v in p.split(",")) for p in args.shifts.split(";")),
                    "rows": None if args.rows is None else range(int(args.rows.split(",")[0]), int(args.rows.split(",")[1]) + 1)},
          "copy": {"tiff": args.tiff},
          "nkcd3": {"amp": args.amp},
          "crops": {"markers": tuple(args.crop_markers.split(",")), "cell_type": args.crop_type, "size_um": args.crop_um}}
    todo = (["zeros", "depth", "labels", "mast", "vascular", "cycle", "raw", "affit", "anchors", "leaveout", "endaf",
             "startauc", "nkcd3", "shift"] if args.analysis == "all"
            else [args.analysis])
    for a in todo:
        print(f"== {a}")
        ANALYSES[a](slides, args.out, **kw.get(a, {}))


if __name__ == "__main__":
    main()
