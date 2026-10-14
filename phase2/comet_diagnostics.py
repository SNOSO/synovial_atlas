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
    depth            COMET AUC per protein at transcript floors (0, 100, 200, 400), and each
                     protein's contrast (median of the expressing cells over the rest)
    labels           label agreement (the slide's lineage against a confident AMP transfer); COMET AUC
                     where the two agree and where they disagree, in one transcript band; and which
                     label COMET backs when they disagree (CD31 for vascular, CD14 for myeloid)
    mast             where mast cells sit in each scoring rule, their KIT / MS4A2 / HDC counts, their
                     rank across COMET channels (signal and autofluorescence), AUC without them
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
            auc_rows.append({"slide": s.name, "protein": prot, "auc_with_mast": mask_auc(v, pos & scored, ~pos & scored)[0],
                             "auc_without_mast": mask_auc(v, pos & scored & ~is_mast, ~pos & scored & ~is_mast)[0]})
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

VARIANTS = {"fitted": "affit", "weighted": "afweighted", "end": "afend", "start": "afstart"}


def leaveout(slides, out, min_cells=100):
    """COMET AUC under the interpolated correction and under each sensitivity version whose table
    exists (comet_table.py --af-correction fitted, weighted, end, start), all unclipped, with all the
    non-expressing cells and with each of their lineages (the slide's own) left out in turn. A gain
    that shrinks when one lineage is left out came from that lineage reading low. The end image
    version's decision rule, set before its results: it becomes the default if, on both slides, every
    marker's AUC is within 0.01 of the interpolated one or above it, with all the non-expressing cells
    and with each of their lineages left out."""
    rows = []
    for s in slides:
        tables = {v: s.variant_path(t) for v, t in VARIANTS.items() if os.path.exists(s.variant_path(t))}
        if not tables:
            print(f"{s.name}: no sensitivity tables; skipped")
            continue
        d = s.cells()
        cols = [c for _, c, _ in PROTEINS.values()]
        alt = {}
        for v, path in tables.items():
            t = pd.read_parquet(path, columns=["cell_id"] + [f"{c}{x}" for c in cols for x in ("_raw", "_af")])
            t = t.set_index("cell_id").reindex(d["cell_id"])
            alt[v] = {c: (t[f"{c}_raw"] - t[f"{c}_af"]).to_numpy(float) for c in cols}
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


ANALYSES = {"zeros": zeros, "depth": depth, "labels": labels, "mast": mast, "vascular": vascular, "shift": shift,
            "autofluorescence": autofluorescence, "copy": copy, "cycle": cycle, "raw": raw, "affit": affit,
            "anchors": anchors, "leaveout": leaveout, "endaf": endaf, "startauc": startauc}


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
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    slides = [Slide(f) for f in args.slide]
    kw = {"zeros": {"marker": args.marker},
          "depth": {"floors": tuple(int(f) for f in args.floors.split(","))},
          "labels": {"band": tuple(int(b) for b in args.band.split(","))},
          "shift": {"shifts": tuple(tuple(float(v) for v in p.split(",")) for p in args.shifts.split(";")),
                    "rows": None if args.rows is None else range(int(args.rows.split(",")[0]), int(args.rows.split(",")[1]) + 1)},
          "copy": {"tiff": args.tiff}}
    todo = (["zeros", "depth", "labels", "mast", "vascular", "cycle", "raw", "affit", "anchors", "leaveout", "endaf",
             "startauc", "shift"] if args.analysis == "all"
            else [args.analysis])
    for a in todo:
        print(f"== {a}")
        ANALYSES[a](slides, args.out, **kw.get(a, {}))


if __name__ == "__main__":
    main()
