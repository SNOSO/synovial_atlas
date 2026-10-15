"""Draft: re-annotate one slide's T and NK cells by clustering first, beside its current labels.
The current labels score every cell for about 20 marker gene sets (sc.tl.score_genes) and take the
highest score above 0, cell by cell. Their NK set includes genes T cells also make (KLRB1, KLRD1,
NCR3, XCL2; FCGR3A in myeloid cells too), so a T cell whose few hundred transcripts miss its T
cell genes can come out NK.

    python phase2/reannotate_tnk.py --slide 100153F1S --out labels_v2 \
        --amp ~/AMP_RA/amp_ra_synovium_citeseq_2023-03-12.h5ad

The slide's Leiden clusters that hold its T and NK cells (xenium_leiden in <slide>/imputed.h5ad,
from the PsA clustering step; by default every cluster where most cells carry T / NK labels, which
is cluster 1 on 100153F1S and cluster 9 on PSRGEN_051_023PA4; --cluster names them instead) are
subclustered on their own: counts from
<slide>/xenium/cell_feature_matrix.h5, normalized per cell and log transformed, 2,000 highly
variable genes scaled, 30 principal components, 15 neighbors and Leiden (--resolution).
Subclusters with an NK signal (KLRF1, NCR1, SH2D1B at least --refine-nk) are subclustered once
more the same way (--refine-resolution), since NK cells and the T cells that share their genes
(gamma delta, CD161+, cytotoxic) fall together at the first pass. Each final subcluster is
labeled from the share of its cells detecting marker genes (MARKERS), in this order:
    few transcripts  median under --min-transcripts                          -> Unassigned
    proliferating    MKI67, TOP2A at least 0.25                               -> Proliferating
    T cell genes low the T cell set under half the first pass subclusters' median, then
      NK             KLRF1, NCR1, SH2D1B at least 0.2                          -> NK_cell
      other lineage  a plasma, B, myeloid, stromal, endothelial or mast set at least 0.4
                                                                               -> that type
      neither                                                                  -> Unassigned
    T cells          FOXP3 at least 0.25 -> Treg; CD8A, CD8B at least 0.2 and twice CD4, CD40LG
                     -> CD8_T_cell; the reverse -> CD4_T_cell; TRDC at least 0.3 -> gamma_delta_T_cell;
                     else T_cell (subset unresolved)
Each set's value is the mean over its genes of the share detecting the gene (at least one count).
The AMP transfer's calls are reported beside each subcluster, not used for the labels, and COMET
is not used at all, so it stays an independent check. The rules and thresholds were set on 100153F1S
and frozen at commit 4cdb430; other slides are labeled with them unchanged.

Writes <out>/<slide>/ and leaves the slide's own files untouched:
    imputed_totalvi.parquet  the slide's label table with xenium_cell_type and xenium_lineage
                             replaced: subclustered cells take their subcluster's label; cells in
                             other clusters that the current labels call T or NK take their
                             cluster's main cell type (the most common current label among its cells
                             not called T or NK) and are flagged discordant; every other cell keeps
                             its label. xenium_label_source says which (subcluster, cluster main
                             type, unchanged) and xenium_discordant flags the second
    comet, xenium, comet_level1  links to the slide's folders, so phase 2 scripts run unchanged on
                             --slide <out>/<slide>
    tnk_subclusters.parquet  cell_id, subcluster, label of each subclustered cell
    tnk_subclusters.csv      per subcluster: cells, median transcripts, label and the rule that gave
                             it, each marker set's detection, the AMP transfer's cell types and top states
    label_change.csv         cells by current label and new label
    label_cluster_concordance.csv  for every current cell type, its cells inside the clusters where
                             most cells share its lineage and elsewhere, by the lineage that holds
                             most of those other clusters: how far each lineage's labels stray from
                             its clusters, before that lineage is re-annotated
    fig_tnk_dotplot.png      marker genes by subcluster (dot size: share detecting; color: mean
                             expression, scaled per gene), labeled with each subcluster's call
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

MARKERS = {"T": ["CD3E", "CD3G", "CD5", "CD6", "CD28", "BCL11B"], "CD4": ["CD4", "CD40LG"],
           "CD8": ["CD8A", "CD8B"], "Treg": ["FOXP3"], "gd": ["TRDC"], "NK": ["KLRF1", "NCR1", "SH2D1B"],
           "prolif": ["MKI67", "TOP2A"], "Plasma_cell": ["MZB1", "XBP1", "PRDM1", "TNFRSF17"],
           "B_cell": ["MS4A1", "CD79A", "CD19", "PAX5"], "Macrophage": ["CD68", "CD14", "CD163", "CSF1R"],
           "Stromal": ["PDGFRA"], "Endothelial": ["PECAM1", "CDH5", "PLVAP"], "Mast_cell": ["KIT", "MS4A2"]}
OTHER = ["Plasma_cell", "B_cell", "Macrophage", "Stromal", "Endothelial", "Mast_cell"]
DOTPLOT = {"T": ["CD3E", "CD3G", "CD5", "CD6", "CD28", "BCL11B", "CD2", "LCK"],
           "CD4": ["CD4", "CD40LG", "TCF7", "CCR7"], "CD8": ["CD8A", "CD8B", "GZMK", "GZMB", "PRF1"],
           "Treg": ["FOXP3", "IL2RA", "CTLA4"], "Tfh/Tph": ["CXCL13", "PDCD1", "TOX"], "gd": ["TRDC"],
           "NK": ["KLRF1", "NCR1", "SH2D1B", "NCAM1", "FCGR3A", "KLRD1", "KLRB1", "XCL2"],
           "cycling": ["MKI67", "TOP2A"], "plasma, B": ["MZB1", "XBP1", "MS4A1", "CD79A"],
           "myeloid": ["CD68", "CD14", "CD163"], "other": ["PDGFRA", "PECAM1", "KIT"]}
T_TYPES = ["T_cell", "CD4_T_cell", "CD8_T_cell", "Treg", "Th1", "Th17", "TRM", "gamma_delta_T_cell", "NK_cell"]


def leiden_clusters(a, resolution, seed):
    """2,000 highly variable genes scaled, 30 principal components, 15 neighbors and Leiden on a
    (log normalized X); the cluster of each cell."""
    import scanpy as sc
    sc.pp.highly_variable_genes(a, n_top_genes=2000)
    h = a[:, a.var["highly_variable"]].copy()
    sc.pp.scale(h, max_value=10)
    sc.pp.pca(h, n_comps=30, random_state=seed)
    a.obsm["X_pca"] = h.obsm["X_pca"]
    sc.pp.neighbors(a, n_neighbors=15, use_rep="X_pca", method="gauss", transformer="sklearn", random_state=seed)
    sc.tl.leiden(a, resolution=resolution, flavor="igraph", n_iterations=2, random_state=seed, key_added="leiden_sub")
    return a.obs["leiden_sub"].astype(str).to_numpy()


def label_subclusters(det, tx, min_transcripts, t_ref):
    """Label and rule per subcluster from det (subclusters x marker sets, mean detection), tx
    (median transcripts per subcluster) and t_ref (the T cell set's median over the first pass)."""
    rows = []
    for sc_id, r in det.iterrows():
        low_t = r["T"] < 0.5 * t_ref
        other = r[OTHER].astype(float)
        if tx[sc_id] < min_transcripts:
            lab, why = "Unassigned", f"median {tx[sc_id]:.0f} transcripts"
        elif r["prolif"] >= 0.25:
            lab, why = "Proliferating", "MKI67, TOP2A"
        elif low_t and r["NK"] >= 0.2:
            lab, why = "NK_cell", "NK genes, few T cell genes"
        elif low_t and other.max() >= 0.4:
            lab, why = other.idxmax(), f"{other.idxmax()} genes, few T cell genes"
        elif low_t:
            lab, why = "Unassigned", "few T cell genes, no other identity"
        elif r["Treg"] >= 0.25:
            lab, why = "Treg", "FOXP3"
        elif r["CD8"] >= 0.2 and r["CD8"] >= 2 * r["CD4"]:
            lab, why = "CD8_T_cell", "CD8A, CD8B"
        elif r["CD4"] >= 0.2 and r["CD4"] >= 2 * r["CD8"]:
            lab, why = "CD4_T_cell", "CD4, CD40LG"
        elif r["gd"] >= 0.3:
            lab, why = "gamma_delta_T_cell", "TRDC"
        else:
            lab, why = "T_cell", "T cell genes, subset unresolved"
        rows.append({"subcluster": sc_id, "label": lab, "rule": why})
    return pd.DataFrame(rows).set_index("subcluster")


def amp_state_names(path):
    """AMP state code (e.g. T-22) -> cluster name (T-22: Vdelta1)."""
    import anndata as ad
    a = ad.read_h5ad(path, backed="r")
    names = a.obs["cluster_name"].astype(str).unique()
    a.file.close()
    return {n.split(":")[0]: n for n in names}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--slide", required=True, help="slide folder (imputed.h5ad, imputed_totalvi.parquet, xenium/)")
    ap.add_argument("--cluster", default="auto",
                    help="comma separated xenium_leiden clusters holding the T and NK cells (auto: every "
                         "cluster where most cells carry T / NK labels)")
    ap.add_argument("--out", required=True, help="parent folder; writes <out>/<slide>/")
    ap.add_argument("--resolution", type=float, default=1.0)
    ap.add_argument("--refine-nk", type=float, default=0.1,
                    help="subcluster again the subclusters whose NK set detection reaches this")
    ap.add_argument("--refine-resolution", type=float, default=1.0)
    ap.add_argument("--min-transcripts", type=float, default=50)
    ap.add_argument("--amp", default=None, help="AMP h5ad, to name the AMP transfer's states")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    import anndata as ad
    import matplotlib
    matplotlib.use("Agg")
    import scanpy as sc

    slide = os.path.normpath(args.slide)
    name = os.path.basename(slide)
    out = os.path.join(args.out, name)
    os.makedirs(out, exist_ok=True)

    meta = ad.read_h5ad(os.path.join(slide, "imputed.h5ad"), backed="r")
    obs = meta.obs
    ids = obs["cell_id"].astype(str).to_numpy() if "cell_id" in obs else obs.index.astype(str).to_numpy()
    leiden = pd.Series(obs["xenium_leiden"].astype(str).to_numpy(), index=ids)
    meta.file.close()
    lab = pd.read_parquet(os.path.join(slide, "imputed_totalvi.parquet"))
    lab["cell_id"] = lab["cell_id"].astype(str)
    cur = lab.set_index("cell_id")
    lin_of_cell = cur["xenium_lineage"].astype(str).reindex(leiden.index)
    by_cluster = pd.crosstab(leiden, lin_of_cell, normalize="index")
    majority = by_cluster.idxmax(axis=1).where(by_cluster.max(axis=1) > 0.5, "no majority")
    if args.cluster == "auto":
        clusters = sorted(majority.index[majority == "T / NK lymphoid"], key=int)
    else:
        clusters = [c.strip() for c in args.cluster.split(",")]
    print("share of each cluster's cells with T / NK labels: " + ", ".join(
        f"{c} {v:.0%}" for c, v in by_cluster.get("T / NK lymphoid", pd.Series(dtype=float)).sort_values(ascending=False).head(4).items()))
    keep = leiden.index[leiden.isin(clusters)]
    print(f"{name}: {len(keep):,} cells in Leiden cluster(s) {', '.join(clusters)}")

    a = sc.read_10x_h5(os.path.join(slide, "xenium", "cell_feature_matrix.h5"))
    a.var_names_make_unique()
    a = a[a.obs_names.isin(keep)].copy()
    sc.pp.filter_genes(a, min_cells=10)
    a.layers["counts"] = a.X.copy()
    sc.pp.normalize_total(a)
    sc.pp.log1p(a)
    sub = pd.Series(leiden_clusters(a, args.resolution, args.seed), index=a.obs_names)
    print(f"{sub.nunique()} subclusters at resolution {args.resolution}")

    genes = sorted({g for v in MARKERS.values() for g in v} & set(a.var_names))
    det_cells = pd.DataFrame((a[:, genes].layers["counts"] > 0).toarray(), index=a.obs_names, columns=genes)

    def detection(groups):
        share = det_cells.groupby(groups).mean()
        return pd.DataFrame({k: share[[g for g in v if g in share]].mean(axis=1) for k, v in MARKERS.items()})

    first = detection(sub.to_numpy())
    t_ref = float(first["T"].median())
    for s in first.index[first["NK"] >= args.refine_nk]:        # part NK cells from the T cells beside them
        m = (sub == s).to_numpy()
        inner = leiden_clusters(a[m].copy(), args.refine_resolution, args.seed)
        sub.loc[m] = [f"{s}.{x}" for x in inner]
        print(f"subcluster {s} ({int(m.sum()):,} cells, NK set {first.loc[s, 'NK']:.2f}) split into {len(set(inner))}")
    det = detection(sub.to_numpy())
    tx = cur.reindex(a.obs_names)["xenium_transcript_counts"].groupby(sub.to_numpy()).median()
    calls = label_subclusters(det, tx, args.min_transcripts, t_ref)

    names = amp_state_names(args.amp) if args.amp else {}
    amp_type = cur.reindex(a.obs_names)["pred_cell_type"].astype(str)
    amp_state = cur.reindex(a.obs_names)["pred_state"].astype(str).map(lambda s: names.get(s, s))
    table = calls.join(det.round(3))
    table.insert(0, "n_cells", sub.value_counts())
    table.insert(1, "median_transcripts", tx)
    comp = pd.crosstab(sub.to_numpy(), amp_type.to_numpy(), normalize="index").round(3)
    table = table.join(comp.add_prefix("amp_"))
    table["amp_top_states"] = [
        "; ".join(f"{k} {v:.0%}" for k, v in amp_state[sub.to_numpy() == s].value_counts(normalize=True).head(3).items())
        for s in table.index]
    table["current_labels"] = [
        "; ".join(f"{k} {v:.0%}" for k, v in cur.reindex(a.obs_names[sub.to_numpy() == s])["xenium_cell_type"]
                  .astype(str).value_counts(normalize=True).head(3).items()) for s in table.index]
    table = table.sort_values("n_cells", ascending=False)
    table.index.name = "subcluster"
    table.to_csv(os.path.join(out, "tnk_subclusters.csv"))
    new_sub = pd.DataFrame({"cell_id": a.obs_names, "subcluster": sub.to_numpy(),
                            "label": calls.loc[sub.to_numpy(), "label"].to_numpy()})
    new_sub.to_parquet(os.path.join(out, "tnk_subclusters.parquet"), index=False)
    pd.set_option("display.width", 250)
    print(table[["n_cells", "median_transcripts", "label", "rule", "T", "NK", "CD4", "CD8", "Treg", "gd", "prolif",
                 "amp_T cell", "amp_NK", "amp_top_states", "current_labels"]].to_string())

    # the new label table: subclustered cells take their subcluster's label; T / NK labels in other
    # clusters take their cluster's main cell type, flagged discordant (the method labels by cluster)
    lineage_of = lab.groupby("xenium_cell_type")["xenium_lineage"].agg(lambda s: s.astype(str).mode()[0]).to_dict()
    lineage_of.update({"Unassigned": "Unassigned", "Proliferating": "Proliferating", "NK_cell": "T / NK lymphoid",
                       "gamma_delta_T_cell": "T / NK lymphoid"})
    new = lab.copy()
    for col in ("xenium_cell_type", "xenium_lineage"):
        new[col] = new[col].astype(str)
    in_sub = new["cell_id"].isin(new_sub["cell_id"]).to_numpy()
    new_label = new["cell_id"].map(new_sub.set_index("cell_id")["label"])
    new.loc[in_sub, "xenium_cell_type"] = new_label[in_sub]
    elsewhere = ~in_sub & new["xenium_cell_type"].isin(T_TYPES).to_numpy()
    not_tnk = lab[~lab["xenium_cell_type"].astype(str).isin(T_TYPES)]
    main_type = not_tnk.groupby(not_tnk["cell_id"].map(leiden))["xenium_cell_type"].agg(
        lambda s: s.astype(str).mode()[0])
    new.loc[elsewhere, "xenium_cell_type"] = new.loc[elsewhere, "cell_id"].map(leiden).map(main_type).fillna(
        "Unassigned").to_numpy()
    new["xenium_label_source"] = np.select([in_sub, elsewhere], ["subcluster", "cluster main type"], "unchanged")
    new["xenium_discordant"] = elsewhere
    changed = in_sub | elsewhere
    new.loc[changed, "xenium_lineage"] = new.loc[changed, "xenium_cell_type"].map(lineage_of).fillna("Unassigned")
    new.to_parquet(os.path.join(out, "imputed_totalvi.parquet"), index=False)
    change = pd.crosstab(lab["xenium_cell_type"].astype(str), new["xenium_cell_type"].astype(str))
    change.index.name, change.columns.name = "current", "new"
    long = change.stack().rename("n_cells").reset_index()
    long[long["n_cells"] > 0].sort_values("n_cells", ascending=False).to_csv(os.path.join(out, "label_change.csv"), index=False)
    print(f"{int(elsewhere.sum()):,} T or NK labeled cells outside the cluster(s) take their cluster's main type "
          f"(discordant): " + "; ".join(f"{k} {v:,}" for k, v in new.loc[elsewhere, "xenium_cell_type"].value_counts().head(5).items()))
    # how far each lineage's labels stray from its clusters (clusters where most cells share the lineage)
    rows = []
    cell_cl = lab["cell_id"].map(leiden)
    cell_major = cell_cl.map(majority).fillna("no cluster")
    for ct, g in lab.groupby(lab["xenium_cell_type"].astype(str)):
        lin = str(g["xenium_lineage"].astype(str).mode()[0])
        maj = cell_major.loc[g.index]
        away = maj[maj != lin].value_counts()
        rows.append({"cell_type": ct, "lineage": lin, "n_cells": len(g), "in_own_lineage_clusters": int((maj == lin).sum()),
                     "elsewhere": int((maj != lin).sum()), "share_elsewhere": round(float((maj != lin).mean()), 3),
                     "elsewhere_by_cluster_majority": "; ".join(f"{k} {v:,}" for k, v in away.items())})
    write_rows = pd.DataFrame(rows).sort_values("n_cells", ascending=False)
    write_rows.to_csv(os.path.join(out, "label_cluster_concordance.csv"), index=False)
    for d in ("comet", "xenium", "comet_level1"):
        link = os.path.join(out, d)
        if not os.path.lexists(link) and os.path.exists(os.path.join(slide, d)):
            os.symlink(os.path.relpath(os.path.join(slide, d), out), link)

    order = table.sort_values(["label", "n_cells"], ascending=[True, False]).index
    a.obs["group"] = pd.Categorical([f"{s}: {calls.loc[s, 'label']}" for s in sub],
                                    categories=[f"{s}: {calls.loc[s, 'label']}" for s in order])
    var = {k: [g for g in v if g in a.var_names] for k, v in DOTPLOT.items()}
    dp = sc.pl.dotplot(a, var, groupby="group", layer=None, standard_scale="var", return_fig=True, show=False,
                       title=f"{name}: Leiden cluster {', '.join(clusters)} subclustered ({len(keep):,} cells)")
    dp.savefig(os.path.join(out, "fig_tnk_dotplot.png"), dpi=200, bbox_inches="tight")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
