"""Which cells should express each shared protein, on AMP CITE-seq and on a COMET slide, and the
rank based scores (AUC) used to compare the platforms.

Most proteins are scored on lineages: the lineages that express the protein against the other four.
CD3, CD4, CD8a, CD20 and CD56 are scored on their own cell type against all other cells: CD3 on T
cells, since the NK cells inside T / NK lack it, and the others because the mix of cell types inside
T / NK and B / plasma differs between AMP and the slides (plasma cells are 30% of AMP's B cells but
89% of 100153F1S's B / plasma). For CD4 and CD8a, T cells without a CD4 or CD8
label are left out of both groups on both platforms.

Slide labels are the slide's own annotation (xenium_lineage, xenium_cell_type); AMP labels are its
cell_type and cluster_name.

Anchor cells (anchor_negatives) are the calibration's confident negatives for a protein, chosen by
the AMP transfer; the fitted autofluorescence correction (comet_table.py) is fitted on them.
"""
import json
import os

import numpy as np

PHASE2 = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "phase2")

LINEAGES = ["T / NK", "B / plasma", "Myeloid", "Stromal", "Vascular"]
AMP_LINEAGE = {"T cell": "T / NK", "NK": "T / NK", "B cell": "B / plasma", "Myeloid": "Myeloid",
               "Fibroblast": "Stromal", "Endothelial": "Vascular"}
SLIDE_LINEAGE = {"T / NK lymphoid": "T / NK", "B / plasma": "B / plasma", "Myeloid": "Myeloid",
                 "Stromal": "Stromal", "Vascular": "Vascular"}

# protein: (AMP CITE-seq antibody, COMET table column, lineages that express it)
PROTEINS = {
    "CD3": ("CD3", "comet_CD3", ["T / NK"]),
    "CD4": ("CD4", "comet_CD4", ["T / NK"]),
    "CD8a": ("CD8a", "comet_CD8a", ["T / NK"]),
    "CD14": ("CD14", "comet_CD14", ["Myeloid"]),
    "CD20": ("CD20", "comet_CD20", ["B / plasma"]),
    "CD45": ("CD45(2D1)", "comet_CD45(2D1)", ["T / NK", "B / plasma", "Myeloid"]),
    "CD56": ("CD56/NCAM", "comet_CD56", ["T / NK"]),
    "CD68": ("CD68", "comet_CD68", ["Myeloid"]),
    "HLA-DR": ("HLA-DR", "comet_HLA-DR", ["Myeloid"]),
    "CD31": ("CD31", "comet_CD31", ["Vascular"]),
}

T_SUBSET = ["CD4+", "CD8+", "Vdelta"]                      # AMP T clusters with a known subset


def amp_t_unknown(o):
    """AMP T cells whose cluster names no CD4, CD8 or gamma delta subset."""
    known = np.zeros(len(o), bool)
    for tag in T_SUBSET:                                   # literal match: "CD4+" must not hit "CD45"
        known |= o["cluster_name"].str.contains(tag, regex=False).to_numpy()
    return (o["cell_type"] == "T cell").to_numpy() & ~known


# Scored on the cell type itself: (label, AMP cells of that type, the slide's own types, AMP cells and
# slide types left out of both groups because their CD4 or CD8 status is unknown)
FINE = {
    "CD3": ("T cells", lambda o: o["cell_type"] == "T cell",
            ["T_cell", "CD4_T_cell", "CD8_T_cell", "Treg", "Th1", "Th17", "TRM", "gamma_delta_T_cell"], None, []),
    "CD4": ("CD4 T cells, Tregs included",
            lambda o: (o["cell_type"] == "T cell") & o["cluster_name"].str.contains("CD4+", regex=False),
            ["CD4_T_cell", "Treg", "Th1", "Th17"], amp_t_unknown, ["T_cell", "TRM"]),
    "CD8a": ("CD8 T cells",
             lambda o: (o["cell_type"] == "T cell") & o["cluster_name"].str.contains("CD8+", regex=False),
             ["CD8_T_cell"], amp_t_unknown, ["T_cell", "TRM"]),
    "CD20": ("B cells, not plasma",
             lambda o: (o["cell_type"] == "B cell") & ~o["cluster_name"].str.contains("plasma", case=False),
             ["B_cell"], None, []),
    "CD56": ("NK cells", lambda o: o["cell_type"] == "NK", ["NK_cell"], None, []),
}


# slide cell types left out of a lineage rule's groups: mast cells for CD68, whose COMET clone (KP1)
# stains mast cell granules, so they belong in neither the myeloid group nor the rest (AMP has no mast cells)
LEFT_OUT = {"CD68": ["Mast_cell"]}


def describe(prot):
    """The scoring rule in words, as the AUC figure labels it."""
    if prot in FINE:
        return f"{FINE[prot][0]} vs all other cells"
    rule = " + ".join(PROTEINS[prot][2]) + " vs other lineages"
    return rule + (", " + " and ".join(t.replace("_", " ").lower() + "s" for t in LEFT_OUT[prot]) + " left out"
                   if prot in LEFT_OUT else "")


def amp_groups(prot, amp_obs, amp_lin):
    """(expressing, scored) masks over AMP cells. amp_obs: cell_type and cluster_name as str;
    amp_lin: each cell's lineage (AMP_LINEAGE applied to cell_type)."""
    if prot in FINE:
        _, amp_mask, _, amp_unknown, _ = FINE[prot]
        pos = amp_mask(amp_obs).to_numpy()
        return pos, (~amp_unknown(amp_obs) if amp_unknown else np.ones(len(pos), bool))
    return np.isin(amp_lin, PROTEINS[prot][2]), np.isin(amp_lin, LINEAGES)


def slide_groups(prot, slide_lin, slide_type):
    """(expressing, scored) masks over slide cells. slide_lin: SLIDE_LINEAGE applied to the slide's
    lineage (Proliferating and Unassigned map to nothing and are not scored); slide_type: its cell types."""
    scored = np.isin(slide_lin, LINEAGES)
    if prot in FINE:
        _, _, types, _, unknown = FINE[prot]
        return np.isin(slide_type, types), scored & ~np.isin(slide_type, unknown)
    return np.isin(slide_lin, PROTEINS[prot][2]), scored & ~np.isin(slide_type, LEFT_OUT.get(prot, []))


ANCHOR_COLUMNS = ["pred_cell_type", "agree_cell_type", "xenium_transcript_counts"]   # the AMP transfer


def negative_types(key, markers_path=None, negatives_path=None):
    """AMP cell types that should not express a protein (key: its name in the COMET table, e.g.
    CD45(2D1)), as the calibration chooses them: phase2/comet_markers.json's override, else
    phase2/negative_lineages.json. Empty when neither lists the protein."""
    markers = json.load(open(markers_path or os.path.join(PHASE2, "comet_markers.json")))
    negs = json.load(open(negatives_path or os.path.join(PHASE2, "negative_lineages.json")))
    return list(markers.get(key, {}).get("negative") or negs.get(key, {}).get("negative") or [])


def anchor_negatives(cells, key, min_agreement=0.8, min_transcripts=100):
    """The calibration's anchor cells for one protein: a negative cell type by the AMP transfer
    (pred_cell_type), label agreement (agree_cell_type) at least min_agreement and at least
    min_transcripts transcripts (xenium_transcript_counts). Returns (mask, negative types)."""
    neg = negative_types(key)
    m = (cells["pred_cell_type"].astype(str).isin(neg) & (cells["agree_cell_type"] >= min_agreement)
         & (cells["xenium_transcript_counts"] >= min_transcripts)).to_numpy()
    return m, neg


def asinh_cofactor(values, anchors):
    """asinh cofactor for one marker on one slide: the robust SD (MAD x 1.4826) of its anchor cells'
    values, so asinh(value / cofactor) is linear within the negative cells' noise and logarithmic above."""
    v = np.asarray(values, float)[anchors]
    v = v[np.isfinite(v)]
    return float(1.4826 * np.median(np.abs(v - np.median(v))))


def mask_auc(v, pos, neg):
    """AUC of cells in pos against cells in neg (ties count half): (auc, n pos, n neg)."""
    from scipy.stats import mannwhitneyu
    if pos.sum() < 20 or neg.sum() < 20:
        return np.nan, int(pos.sum()), int(neg.sum())
    return float(mannwhitneyu(v[pos], v[neg]).statistic / (pos.sum() * neg.sum())), int(pos.sum()), int(neg.sum())


def lineage_auc(v, lin, expressing):
    """AUC of the expressing lineages against the other lineages (ties count half)."""
    ok = np.isin(lin, LINEAGES)
    return mask_auc(v, ok & np.isin(lin, expressing), ok & ~np.isin(lin, expressing))


def block_bootstrap_auc(v, pos, neg, blocks, W, chunk=100):
    """AUC of pos against neg under each block resampling draw. W: (draws, blocks) multiplicities;
    each cell counts as many times as its block was drawn. Exact, with ties counted half."""
    vp, vn, bp, bn = v[pos], v[neg], blocks[pos], blocks[neg]
    nb = W.shape[1]
    M = np.zeros((len(vp), nb), np.float32)             # negatives below each positive, per block
    for b in np.unique(bn):
        sv = np.sort(vn[bn == b])
        M[:, b] = (np.searchsorted(sv, vp, "left") + np.searchsorted(sv, vp, "right")) / 2.0
    n_pos_b = np.bincount(bp, minlength=nb).astype(float)
    n_neg_b = np.bincount(bn, minlength=nb).astype(float)
    out = []
    for k in range(0, len(W), chunk):
        w = W[k:k + chunk].astype(np.float32)
        C = M @ w.T                                     # (positives, draws)
        num = (w[:, bp].T * C).sum(0)
        out.append(num / ((w @ n_pos_b) * (w @ n_neg_b)))
    return np.concatenate(out)


def huber_fit(x, y, k=1.345, iters=50):
    """Robust straight line y = a + b x (Huber weights by iterative reweighting, scale from the
    residuals' MAD). Returns (a, b). Cells that do express the marker after all get down weighted."""
    X = np.c_[np.ones(len(x)), np.asarray(x, float)]
    y = np.asarray(y, float)
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    for _ in range(iters):
        r = y - X @ beta
        scale = np.median(np.abs(r - np.median(r))) * 1.4826 + 1e-12
        w = np.sqrt(np.minimum(1.0, k * scale / np.maximum(np.abs(r), 1e-12)))
        new = np.linalg.lstsq(X * w[:, None], y * w, rcond=None)[0]
        done = np.allclose(new, beta, rtol=0, atol=1e-9)
        beta = new
        if done:
            break
    return float(beta[0]), float(beta[1])


def spatial_blocks(xy_um, block_um):
    """Index of each cell's block on a block_um grid."""
    b = np.floor(np.asarray(xy_um, float) / block_um).astype(np.int64)
    return np.unique(b[:, 0] * 1_000_003 + b[:, 1], return_inverse=True)[1]
