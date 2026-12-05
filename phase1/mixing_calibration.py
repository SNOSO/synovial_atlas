"""Step 1 of stage B's round 2 (notes/stage_b_simulator.md, "Round 2's design", order step 1): one slide's calibration
of the mixed share, its neighbor frequencies and round 2's efficiencies, from the slide's own files and AMP's
reference. Nothing is trained or predicted. On the Mac it is debugging; inside a Slurm job
(slurm/mixing_calibration.sbatch on Alpine) it gives the numbers the note records, and its log and summary.json say
which.

    python phase1/mixing_calibration.py --name 100153F1S --xenium <the slide's Xenium output folder> \
        --labels labels/final/100153F1S/imputed_totalvi.parquet --ref work/phase1/ref_panel.h5ad \
        --profile <the slide's stage B profile .npz> --sigma-profiles <both slides' stage B profiles .npz> \
        --out <folder>

Inputs
- The slide's transcripts.parquet, cells.parquet, cell_boundaries.parquet and cell_feature_matrix.h5 (only its gene
  names, for the panel) in its Xenium output folder.
- The final label table (cell_id, xenium_cell_type), grouped as the stage B profiles group it
  (phase1/xenium_profile.py): the matched types by synatlas/thin.py's STAGE_B_MAP, Unassigned, and the rest left out
  (labels with no AMP type, Proliferating and cells without a label row).
- AMP's reference (ref_panel.h5ad): its genes are the model's 5,009, matched to the panel by synatlas/io.py's
  match_panel as the profiles match them; its counts and cell types, all reference cells, give AMP's side, and its
  cell states (cluster_name) split the fibroblasts into lining (LINING) and sublining partner groups.
- The lineage gene sets: phase2/mixed_flags.py's MIXED_SETS, the annotation rounds' lineage marker sets (T, plasma, B,
  myeloid, fibroblast and endothelial genes, each with the lineage it names). They are defined beside the v2 flag, but
  they are the rounds' lineage marker sets, and using them here doesn't adopt v2's flag rule (the note's flag is v1).
- The slide's stage B profile (.npz, with the .json beside it for the check of the matched cells), and both slides'
  profiles for σ.

Transcripts: one row group at a time (cell_id and feature_name read dictionary encoded), kept with qv >= 20 and is_gene
and assigned to a cell, as Xenium counts them (cells.parquet's transcript_counts). Each cell's kept transcripts are
added up by compartment (over the nucleus by overlaps_nucleus; in the ring by nucleus_distance in 1 µm bins, the last
holding 4 µm and beyond) and by gene group (the model's genes; each of the six sets), and its whole cell counts of each
of the 45 set genes.

Touching: each cell's boundary (cell_boundaries.parquet) is densified to points STEP µm apart, and two cells touch when
points of their boundaries lie within the tolerance: 1 µm, with 0.5 and 2 µm reported beside it (my choice,
2026-12-04). A cell's contact is the number of cells it touches, of any group.

Decided by me on 2026-12-04, after the Mac debugging numbers, before the Alpine run and before b (the note's
"Decided after the Mac debugging numbers"):
- Other lineage genes, from AMP alone: a set gene leaves type T's other lineage set when its share in T's AMP cells
  (pooled, as the profiles compute shares) is at least CUT (10%) of its share in its marker type's AMP cells.
- Round 2's efficiencies: a type counts toward gene g's efficiency only if its AMP share of g is at least CUT of g's
  highest type's, with round 1's weights (min(slide cells, reference cells)) among those types; σ by σ's rule under
  them.
- The whole cell estimate, per tolerance, matched type T and contact stratum c (the cells touching no cell, then
  contact 1, 2, 3, and 4 or more), over T's cells with at least 10 transcripts on the model's genes:
      F = (s_slide - s_amp) / (s_partner - s_amp)
  s_slide: the share of T's other lineage genes among the stratum's whole cell transcripts on the model's genes;
  s_amp: the same share in AMP's T cells drawn to the slide with round 2's efficiencies and no mixing: round 1's draw
    (each cell's depth target at its rank within its matched type, each count kept with chance min(1, s_c e_g)) taken
    at its expected counts, without the jitter, so the share carries no draw noise, and leaving out the draw's
    Unassigned branch (targets from the slide's Unassigned cells with chance u);
  s_partner: the same share in AMP's cells of the partner groups, drawn the same way, weighted by the type's partner
    mix (below), the same for all of the type's strata.
  Each stratum's F is spread across its cells by ring geometry with equal bin weights: f_i proportional to the cell's
  share of its transcripts in the ring, scaled so that the stratum's mean f is F, and capped at that ring share (the
  cell's nuclear transcripts taken as its own). Since f_i / r_i is F over the stratum's mean ring share, the cap binds
  every cell of a stratum whose F exceeds that mean, and no cell of the others.

The partner mix, from each type's excess (the note's lineage state version, adopted by me on 2026-12-04 after its
preview, with the change made after it): per matched type T, over T's other lineage genes, the excess e_g is the
slide's whole cell share of gene g in T's cells (pooled over them) less AMP's T cells' expected share. It is fitted by
non-negative least squares on the partner groups' AMP expected shares less T's, e_g ≈ Σ_k c_k (a_k,g - a_T,g),
unweighted over the genes, and the mix is w_k = c_k / Σ_k c_k.
- The partner groups (PARTNERS) are the matched types other than T, with fibroblasts split into lining and sublining
  by AMP's cell states.
- A group takes part only if its AMP expected share of T's other lineage genes is at least GUARD times T's own, and
  above it (the guard, per group).
- A group above WEIGHT_LINE (10%) of the mix whose own lineage's genes (PARTNER_SETS) carry under LINEAGE_LINE (5%) of
  T's excess is dropped from the fit and the fit redone, until no group is (the change made after the preview).
- Each fit's R² (gene by gene, 1 - the residual sum of squares over the excess's) is reported beside R2_LINE (0.7).

Rules: MIN_CELLS and GUARD were written on 2026-12-04 before the first run; their use here, and the rest, were approved
by me the same day:
- MIN_CELLS: a stratum with fewer cells is pooled into the next higher one (4 or more into 3), and so on until every
  stratum has enough or all are one.
- GUARD: an estimate is used when s_partner >= GUARD x s_amp, with s_partner above s_amp. Otherwise the type's strata
  are pooled into one estimate; if that fails too, the type takes the slide's F, the mean of the estimates that pass,
  weighted by their cells.
- F below 0 is set to 0 and above 1 to 1, and f_i above the cell's ring share to it (in place of the cap at 1,
  replaced on 2026-12-04); the number of each, and the strata the cap binds, are reported.

Checks, before anything is written:
- every cell of the label table and of cell_boundaries.parquet is in cells.parquet, and each cell's boundary rows are
  together;
- every gene of the six sets is among the model's genes, and no gene is in two sets;
- AMP's fibroblasts carry both lining states;
- the profile holds the reference's genes in its order, and both profiles hold the same genes;
- every transcript's cell is in cells.parquet or UNASSIGNED;
- per cell, the transcripts kept equal cells.parquet's transcript_counts, and its nucleus and ring bins add up to them;
  its whole cell counts of each set equal the set's compartment counts summed;
- every nuclear transcript (overlaps_nucleus) has nucleus_distance 0. Transcripts off the nucleus at distance 0 (on
  its edge) are counted, reported and placed in the first ring bin;
- each matched type's cells, and the Unassigned cells, with at least 10 transcripts on the model's genes equal the
  stage B profile's;
- touching is symmetric and no cell touches itself.

The neighbor frequencies (neighbors.csv: per type, the share of each group among the cells touching its cells) are
reported as information; the partner mix replaced them in the draw.

Writes cells.parquet, neighbors.csv, calibration.csv, partner_mix.csv, f_distribution.csv, other_lineage_genes.csv,
efficiency.csv, checks.json, summary.json and log.txt to --out.
"""
import argparse
import hashlib
import json
import os
import sys
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "phase2"))
from synatlas import io, thin  # noqa: E402
from synatlas.thin import STAGE_B_MAP, UNASSIGNED  # noqa: E402
from mixed_flags import MIXED_SETS  # noqa: E402

MIN_CELLS, GUARD = 500, 1.5                         # the rules written on 2026-12-04 before the first run
CUT = 0.10                                          # AMP's expression cut, decided after the Mac debugging numbers
STEP, TOLERANCES, TOLERANCE = 0.5, (0.5, 1.0, 2.0), 1.0   # µm; my tolerance, with the others reported
LINING = ("F-0: PRG4+ CLIC5+ lining", "F-1: PRG4+ lining")   # AMP's lining fibroblast states; the rest are sublining
PARTNERS = ["B cell", "Endothelial", "Fibroblast lining", "Fibroblast sublining", "Myeloid", "NK", "T cell"]
PARTNER_TYPE = {g: ("Fibroblast" if g.startswith("Fibroblast") else g) for g in PARTNERS}
PARTNER_SETS = {"B cell": ("B", "plasma"), "Endothelial": ("endothelial",), "Fibroblast lining": ("fibroblast",),
                "Fibroblast sublining": ("fibroblast",), "Myeloid": ("myeloid",), "NK": ("T",), "T cell": ("T",)}
R2_LINE, WEIGHT_LINE, LINEAGE_LINE = 0.7, 0.10, 0.05   # the note's lines, written before the lineage state preview
MIN_COUNTS = 10                                     # the stage B profiles' cells: at least 10 transcripts
RING_BINS = 5                                       # (0, 1], (1, 2], (2, 3], (3, 4] and beyond 4 µm
COMPARTMENTS = ["nucleus"] + [f"ring{d}" for d in range(1, RING_BINS + 1)]
SETS = list(MIXED_SETS)                             # T, plasma, B, myeloid, fibroblast, endothelial
GROUPS = ["model"] + SETS                           # the model's genes, then each set
SET_GENES = [g for s in SETS for g in MIXED_SETS[s][0]]
TYPE_LINEAGE = {"B cell": "B / plasma", "Endothelial": "Vascular", "Fibroblast": "Stromal", "Myeloid": "Myeloid",
                "NK": "T / NK lymphoid", "T cell": "T / NK lymphoid"}
MARKER_TYPE = {"T": "T cell", "plasma": "B cell", "B": "B cell", "myeloid": "Myeloid", "fibroblast": "Fibroblast",
               "endothelial": "Endothelial"}
TYPES = sorted(TYPE_LINEAGE)
LEFT_OUT = "left out"
NEIGHBOR_GROUPS = TYPES + [UNASSIGNED, LEFT_OUT]
TOUCH_STRATA = [1, 2, 3, 4]                         # contact 1, 2, 3, and 4 or more
STRATA = [0] + TOUCH_STRATA                         # the cells touching none, then the touching strata
COLS = ["cell_id", "feature_name", "overlaps_nucleus", "nucleus_distance", "qv", "is_gene"]
TILE = 400.0                                        # µm, the touching search's tiles


def sha256(path, block=1 << 24):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(block), b""):
            h.update(b)
    return h.hexdigest()


def panel_genes(xenium):
    """The panel's gene names, from cell_feature_matrix.h5's features as phase1/xenium_profile.py reads them."""
    import h5py
    with h5py.File(os.path.join(xenium, "cell_feature_matrix.h5"), "r") as f:
        names = [x.decode() for x in f["matrix/features/name"][:]]
        ftype = [x.decode() for x in f["matrix/features/feature_type"][:]]
    return [n for n, t in zip(names, ftype) if t == "Gene Expression"]


def amp_side(ref, panel):
    """AMP's reference: its counts (cells x the reference's genes), cell types and pooled shares per type, and the panel
    names of its genes, matched as phase1/xenium_profile.py matches them."""
    import anndata as ad
    import scipy.sparse as sp
    a = ad.read_h5ad(ref)
    var_names = list(a.var_names)
    rgenes, src, missing = io.match_panel(panel, var_names)
    if set(rgenes) != set(var_names):
        raise SystemExit(f"the panel covers {len(set(rgenes))} of the reference's {len(var_names)} genes; nothing "
                         "read further")
    X = sp.csr_matrix(a.X, dtype=np.float32)
    X.sort_indices()
    types = a.obs["cell_type"].astype(str).to_numpy()
    rs, rn = thin.group_shares(X, types)
    panel_of = dict(zip(rgenes, src))
    return X, types, rs, rn, var_names, [panel_of[g] for g in var_names]


def amp_partner_groups(ref, types):
    """Each AMP reference cell's partner group: its cell type, with fibroblasts split by cluster_name into lining (the
    LINING states) and sublining (every other fibroblast state); with the fibroblast states' cell counts."""
    import anndata as ad
    obs = ad.read_h5ad(ref, backed="r").obs
    if "cluster_name" not in obs or not (obs["cell_type"].astype(str).to_numpy() == types).all():
        raise SystemExit("ref_panel.h5ad: no cluster_name, or its cell types differ from the counts' order")
    state = obs["cluster_name"].astype(str).to_numpy()
    groups = types.astype(object).copy()
    fib = types == "Fibroblast"
    groups[fib] = np.where(np.isin(state[fib], LINING), "Fibroblast lining", "Fibroblast sublining")
    states = pd.Series(state[fib]).value_counts().sort_index()
    return groups.astype(str), {str(k): int(v) for k, v in states.items()}


def label_groups(path, cell_ids):
    """Each cell's group as the stage B profiles group it: its matched type, Unassigned, or left out (labels with no
    AMP type, Proliferating, and cells without a label row)."""
    lab = pd.read_parquet(path, columns=["cell_id", "xenium_cell_type"]).set_index("cell_id")["xenium_cell_type"]
    outside = int((~lab.index.isin(cell_ids)).sum())
    xlab = pd.Index(cell_ids).map(lab.to_dict()).to_numpy().astype(object)
    group = np.array([STAGE_B_MAP.get(v) if isinstance(v, str) else None for v in xlab], dtype=object)
    group[pd.isna(group) & (xlab == UNASSIGNED)] = UNASSIGNED
    group[pd.isna(group)] = LEFT_OUT
    return group.astype(str), outside, int(pd.isna(xlab).sum())


def gene_classes(features, model, sets):
    """Per feature name: whether the model reads it, its set's index (-1 for none) and its index among the 45 set
    genes (-1 for none)."""
    is_model = np.isin(features, model)
    set_of = np.full(len(features), -1, np.int64)
    for i, s in enumerate(SETS):
        set_of[np.isin(features, sets[s])] = i
    gene45 = pd.Index(SET_GENES).get_indexer(features)
    return is_model, set_of, gene45


def read_transcripts(path, cells, model, sets, log):
    """Per cell, the kept transcripts by compartment (all genes), by compartment and gene group (the model's genes, then
    each set), and the whole cell counts of each set gene, read one row group at a time; with the counts the checks
    need."""
    import pyarrow.parquet as pq
    n, nc, ng, n45 = len(cells), len(COMPARTMENTS), len(GROUPS), len(SET_GENES)
    by_comp = np.zeros(n * nc, np.int64)
    by_group = np.zeros(n * nc * ng, np.int64)
    by_gene = np.zeros(n * n45, np.int64)
    kept = np.zeros(n, np.int64)
    tally = dict(rows=0, kept=0, unassigned=0, unknown_cells=0, nuclear_off_zero=0, edge=0, beyond_5um=0)
    pf = pq.ParquetFile(path, read_dictionary=["cell_id", "feature_name"])
    t0 = time.time()
    for g in range(pf.num_row_groups):
        t = pf.read_row_group(g, columns=COLS).unify_dictionaries().combine_chunks()
        tally["rows"] += t.num_rows
        cid, fid = t.column("cell_id").chunk(0), t.column("feature_name").chunk(0)
        cdict = np.asarray(cid.dictionary.to_pylist(), dtype=object)
        cmap = cells.get_indexer(cdict)
        ua = cdict == "UNASSIGNED"
        cidx = cid.indices.to_numpy(zero_copy_only=False)
        cell = cmap[cidx]
        is_model, set_of, gene45 = gene_classes(np.asarray(fid.dictionary.to_pylist(), dtype=object), model, sets)
        fidx = fid.indices.to_numpy(zero_copy_only=False)
        col = lambda name: t.column(name).chunk(0).to_numpy(zero_copy_only=False)  # noqa: E731
        qv = col("qv")
        isg = col("is_gene")
        keep = (qv >= 20) & isg
        tally["unassigned"] += int((keep & ua[cidx]).sum())
        tally["unknown_cells"] += int((keep & (cell < 0) & ~ua[cidx]).sum())
        keep &= cell >= 0
        c = cell[keep].astype(np.int64)
        nuc = col("overlaps_nucleus")[keep] == 1
        d = col("nucleus_distance")[keep]
        tally["nuclear_off_zero"] += int((nuc & (d != 0)).sum())
        tally["edge"] += int((~nuc & (d == 0)).sum())
        tally["beyond_5um"] += int((~nuc & (d > 5)).sum())
        comp = np.where(nuc, 0, np.minimum(np.maximum(np.ceil(d), 1), RING_BINS)).astype(np.int64)
        kept += np.bincount(c, minlength=n)
        cc = c * nc + comp
        by_comp += np.bincount(cc, minlength=n * nc)
        fk = fidx[keep]
        m = is_model[fk]
        by_group += np.bincount(cc[m] * ng, minlength=n * nc * ng)
        s = set_of[fk]
        k = s >= 0
        by_group += np.bincount(cc[k] * ng + 1 + s[k], minlength=n * nc * ng)
        g45 = gene45[fk]
        k45 = g45 >= 0
        by_gene += np.bincount(c[k45] * n45 + g45[k45], minlength=n * n45)
        tally["kept"] += int(keep.sum())
        if (g + 1) % 20 == 0 or g + 1 == pf.num_row_groups:
            log(f"  row group {g + 1} of {pf.num_row_groups}: {tally['rows']:,} rows read, {tally['kept']:,} kept, "
                f"{time.time() - t0:.0f} s")
    return (by_comp.reshape(n, nc), by_group.reshape(n, nc, ng), by_gene.reshape(n, n45), kept, tally)


def boundary_points(path, cells, step=STEP):
    """Every cell's boundary as points at most step µm apart (each edge split evenly), with the owning cell."""
    b = pd.read_parquet(path, columns=["cell_id", "vertex_x", "vertex_y"])
    idx = cells.get_indexer(b["cell_id"])
    unknown = int((idx < 0).sum())
    starts = np.r_[0, np.flatnonzero(idx[1:] != idx[:-1]) + 1]
    runs_ok = len(starts) == len(np.unique(idx))
    known = idx >= 0
    idx = idx[known]
    starts = np.r_[0, np.flatnonzero(idx[1:] != idx[:-1]) + 1]
    x, y = b["vertex_x"].to_numpy(np.float64)[known], b["vertex_y"].to_numpy(np.float64)[known]
    same = idx[1:] == idx[:-1]
    px, py, qx, qy, owner = x[:-1][same], y[:-1][same], x[1:][same], y[1:][same], idx[:-1][same]
    n = np.maximum(1, np.ceil(np.hypot(qx - px, qy - py) / step)).astype(np.int64)
    rep = np.repeat(np.arange(len(n)), n)
    frac = (np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n)) / np.repeat(n, n)
    X, Y, O = px[rep] + (qx - px)[rep] * frac, py[rep] + (qy - py)[rep] * frac, owner[rep]
    lone = np.setdiff1d(np.unique(idx), np.unique(owner))           # a cell with one vertex row: that point
    if len(lone):
        first = starts[np.isin(idx[starts], lone)]
        X, Y, O = np.r_[X, x[first]], np.r_[Y, y[first]], np.r_[O, idx[first]]
    return X, Y, O.astype(np.int64), dict(unknown=unknown, runs_ok=bool(runs_ok),
                                          cells_with_boundary=int(len(np.unique(idx))))


def least_per_pair(lo, hi, d):
    """Each cell pair once, with its least distance."""
    o = np.lexsort((d, hi, lo))
    lo, hi, d = lo[o], hi[o], d[o]
    first = np.r_[True, (lo[1:] != lo[:-1]) | (hi[1:] != hi[:-1])] if len(lo) else np.zeros(0, bool)
    return lo[first], hi[first], d[first]


def touching_pairs(x, y, owner, reach, tile=TILE):
    """Every pair of cells whose boundary points lie within reach µm, with their least distance; searched tile by tile
    against the tile and its neighbors."""
    from scipy.spatial import cKDTree
    big = 1 << 22
    tx, ty = np.floor(x / tile).astype(np.int64), np.floor(y / tile).astype(np.int64)
    key = tx * big + ty
    order = np.argsort(key, kind="stable")
    ks = key[order]
    uniq, start = np.unique(ks, return_index=True)
    end = np.r_[start[1:], len(order)]
    where = {k: (s, e) for k, s, e in zip(uniq.tolist(), start.tolist(), end.tolist())}
    lo_all, hi_all, d_all = [], [], []
    for k, s, e in zip(uniq.tolist(), start.tolist(), end.tolist()):
        i, j = divmod(k, big)
        core = order[s:e]
        near = [order[where[q][0]:where[q][1]] for q in ((i + a) * big + (j + b) for a in (-1, 0, 1)
                                                         for b in (-1, 0, 1)) if q in where]
        cand = np.concatenate(near)
        x0, x1, y0, y1 = i * tile - reach, (i + 1) * tile + reach, j * tile - reach, (j + 1) * tile + reach
        cand = cand[(x[cand] >= x0) & (x[cand] <= x1) & (y[cand] >= y0) & (y[cand] <= y1)]
        sd = cKDTree(np.c_[x[core], y[core]]).sparse_distance_matrix(cKDTree(np.c_[x[cand], y[cand]]), reach,
                                                                        output_type="ndarray")
        a, b, d = owner[core[sd["i"]]], owner[cand[sd["j"]]], sd["v"]
        sel = a != b
        lo, hi, dd = least_per_pair(np.minimum(a[sel], b[sel]), np.maximum(a[sel], b[sel]), d[sel])
        lo_all.append(lo)
        hi_all.append(hi)
        d_all.append(dd)
    return least_per_pair(np.concatenate(lo_all), np.concatenate(hi_all), np.concatenate(d_all))


def merge_strata(counts, minimum, strata=STRATA):
    """Strata after pooling: a stratum with fewer than minimum cells goes into the next higher one (the highest into the
    one below), until every stratum has enough or all are one. Returns lists of raw strata."""
    groups = [[s] for s in strata]
    size = [counts.get(s, 0) for s in strata]
    while len(groups) > 1:
        small = [i for i, z in enumerate(size) if z < minimum]
        if not small:
            break
        i = small[0]
        j = i + 1 if i + 1 < len(groups) else i - 1
        a, b = sorted((i, j))
        groups[a:b + 1] = [groups[a] + groups[b]]
        size[a:b + 1] = [size[a] + size[b]]
    return groups


def stratum_label(g):
    return f"{g[0]}+" if g[-1] == 4 and len(g) > 1 else ("4+" if g == [4] else
                                                         str(g[0]) if len(g) == 1 else f"{g[0]}-{g[-1]}")


def expressing(rs, cut=CUT):
    """Types x genes: whether the type's AMP share of the gene is at least cut of the gene's highest type's."""
    R = np.vstack([rs[t] for t in TYPES])
    return R >= cut * R.max(0)


def other_lineage_genes(rs, ref_index, cut=CUT):
    """Per type, its other lineage genes (indices into SET_GENES) after AMP's cut, and the genes that leave."""
    keep, rows = {}, []
    for T in TYPES:
        keep[T] = []
        for s in SETS:
            if MIXED_SETS[s][2] == TYPE_LINEAGE[T]:
                continue
            for g in MIXED_SETS[s][0]:
                i = ref_index[g]
                ratio = rs[T][i] / rs[MARKER_TYPE[s]][i]
                leaves = bool(ratio >= cut)
                rows.append({"type": T, "set": s, "gene": g, "marker_type": MARKER_TYPE[s],
                             "share_in_type": rs[T][i], "share_in_marker_type": rs[MARKER_TYPE[s]][i],
                             "ratio": ratio, "leaves": leaves})
                if not leaves:
                    keep[T].append(SET_GENES.index(g))
    return keep, pd.DataFrame(rows)


def round2_log_efficiency(xs, xn, rs, rn, mask):
    """Round 2's log efficiency, centered at the median gene: round 1's arithmetic (thin.log_efficiency) with a type
    counting toward gene g only where mask says it expresses g."""
    num, den = 0.0, 0.0
    for k, t in enumerate(TYPES):
        w = min(xn[t], rn[t]) * mask[k]
        num = num + w * (np.log(xs[t]) - np.log(rs[t]))
        den = den + w
    le = num / den
    return le - np.median(le)


def sigma_round2(profiles, rs, rn, mask):
    """σ's rule (phase1/xenium_profile.py --sigma-check) under round 2's efficiencies."""
    from xenium_profile import robust_sd
    a, b = profiles
    le = []
    for p in (a, b):
        whole = round2_log_efficiency(p["shares"], p["cells"], rs, rn, mask)
        h = [round2_log_efficiency(*p["halves"][k], rs, rn, mask) for k in (0, 1)]
        le.append((whole, h[0] - h[1]))
    (la, ha), (lb, hb) = le
    delta, both = la - lb, np.minimum(a["gene_counts"], b["gene_counts"])
    rows = []
    for name, sel in [("all genes", np.ones(len(delta), bool)),
                      ("at least 1,000 transcripts on each slide", both >= 1000),
                      ("at least 10,000 transcripts on each slide", both >= 10000)]:
        sd_b, sd_a, sd_h = robust_sd(delta[sel]), robust_sd(ha[sel]), robust_sd(hb[sel])
        v = sd_a ** 2 / 4 + sd_h ** 2 / 4
        rows.append({"genes": name, "n_genes": int(sel.sum()), "robust_sd_between_slides": sd_b,
                     "noise_variance_both_slides": v, "sigma_per_slide": float(np.sqrt(max(sd_b ** 2 - v, 0) / 2))})
    return rows


def amp_expected_shares(X, types, prof, eff, block=20000, groups=None):
    """AMP's cells drawn to the slide with no mixing, at the draw's expected counts without the jitter: each cell's
    depth target at its rank within its matched type (thin.StageBDraw's type targets), each count kept with chance
    min(1, s_c e_g) with s_c from thin.solve_scale. Returns each type's pooled gene shares of the expected kept counts
    and the cells short of their target (expected total under 0.95 of it). With groups (a label per cell), the groups
    that aren't types are summed in the same pass and returned with the types."""
    extra = sorted(set(groups) - set(TYPES)) if groups is not None else []
    n = X.shape[0]
    depth = np.asarray(X @ eff).ravel()
    target = np.empty(n)
    for t in TYPES:
        sel = np.flatnonzero(types == t)
        q = (np.argsort(np.argsort(depth[sel], kind="stable"), kind="stable") + 0.5) / len(sel)
        target[sel] = thin.chunked_quantile(prof["totals"][t], q)
    sums = {t: np.zeros(X.shape[1]) for t in TYPES + extra}
    short = 0
    for r0 in range(0, n, block):
        r1 = min(n, r0 + block)
        sub = X[r0:r1]
        rows = np.repeat(np.arange(r1 - r0), np.diff(sub.indptr))
        eg = eff[sub.indices]
        x = sub.data.astype(np.float64)
        s = thin.solve_scale(x, eg, rows, r1 - r0, target[r0:r1])
        kept = x * np.minimum(1.0, s[rows] * eg)
        short += int((np.bincount(rows, weights=kept, minlength=r1 - r0) < 0.95 * target[r0:r1]).sum())
        tt = types[r0:r1][rows]
        for t in TYPES:
            e = tt == t
            if e.any():
                sums[t] += np.bincount(sub.indices[e], weights=kept[e], minlength=X.shape[1])
        if extra:
            gg = groups[r0:r1][rows]
            for g in extra:
                e = gg == g
                if e.any():
                    sums[g] += np.bincount(sub.indices[e], weights=kept[e], minlength=X.shape[1])
    return {t: sums[t] / sums[t].sum() for t in TYPES + extra}, short


def partner_mix(e, A, names, gene_sets):
    """The partner mix from a type's excess: e (over the type's other lineage genes) fitted by non-negative least
    squares on the candidate groups' AMP expected shares less the type's (A, genes x the groups in names). A group above
    WEIGHT_LINE of the mix whose own lineage's genes (PARTNER_SETS) carry under LINEAGE_LINE of the excess is dropped
    and the fit redone, until no group is. Returns the weights by group (0 for the dropped), the fit's sum of
    coefficients, its R² (gene by gene, 1 - residual over the excess's sum of squares), the first fit's R² and the
    groups dropped with the round that dropped each."""
    from scipy.optimize import nnls
    share = {g: e[np.isin(gene_sets, PARTNER_SETS[g])].sum() / e.sum() for g in names}
    keep, dropped, first, rnd = list(names), [], None, 0
    while keep:
        rnd += 1
        c, rnorm = nnls(A[:, [names.index(g) for g in keep]], e)
        r2 = float(1 - rnorm ** 2 / (e ** 2).sum())
        first = r2 if first is None else first
        w = c / c.sum() if c.sum() > 0 else np.zeros(len(keep))
        bad = [g for g, wk in zip(keep, w) if wk > WEIGHT_LINE and share[g] < LINEAGE_LINE]
        if not bad:
            return {g: (float(w[keep.index(g)]) if g in keep else 0.0) for g in names}, float(c.sum()), r2, first, \
                dropped
        dropped += [(g, rnd) for g in bad]
        keep = [g for g in keep if g not in bad]
    return {g: 0.0 for g in names}, 0.0, np.nan, first, dropped


def type_excess(group, eligible, by_gene, N_tot, keep45, amp45, T):
    """Type T's excess over its other lineage genes: the slide's whole cell share of each gene in T's cells (pooled
    over them) less AMP's T cells' expected share. None when T has no cells or no transcripts."""
    sel = eligible & (group == T)
    N = N_tot[sel].sum()
    if N <= 0:
        return None
    return by_gene[sel][:, keep45[T]].sum(0) / N - amp45[T][keep45[T]]


def whole_cell(group, eligible, contact, by_gene, N_tot, ring_share, keep45, amp45, s_partner_of, min_cells, guard):
    """The whole cell estimate at one tolerance: per type and stratum s_slide, s_amp, s_partner (the type's, from its
    partner mix), the guard, F and the F its cells use; each eligible cell's f (NaN for the others)."""
    n = len(group)
    raw = np.minimum(contact, 4)
    rows, f, plan, passing = [], np.full(n, np.nan), {}, []
    for T in TYPES:
        cols = keep45[T]
        O = by_gene[:, cols].sum(1).astype(np.float64)                   # T's other lineage genes, whole cell
        s_amp = amp45[T][cols].sum()
        s_partner = s_partner_of[T]
        cells_T = eligible & (group == T)
        counts = pd.Series(raw[cells_T]).value_counts().to_dict()
        merged = merge_strata(counts, min_cells)

        def estimate(sel, label, level):
            s_slide = O[sel].sum() / N_tot[sel].sum() if N_tot[sel].sum() > 0 else np.nan
            contrast = s_partner - s_amp
            ok = bool(np.isfinite(contrast) and np.isfinite(s_slide) and contrast > 0 and s_partner >= guard * s_amp)
            F_raw = (s_slide - s_amp) / contrast if np.isfinite(contrast) and contrast != 0 else np.nan
            e = dict(type=T, level=level, stratum=label, cells=int(sel.sum()), s_slide=s_slide, s_amp=s_amp,
                     s_partner=s_partner, contrast=contrast, guard_pass=ok, F_raw=F_raw,
                     F=float(np.clip(F_raw, 0, 1)) if np.isfinite(F_raw) else np.nan)
            if ok and level == "stratum":
                passing.append(e)
            return e

        pooled = estimate(cells_T, "all", "type")
        own = [(g, estimate(cells_T & np.isin(raw, g), stratum_label(g), "stratum")) for g in merged]
        plan[T] = (pooled, own, cells_T)
        rows += [pooled] + [e for _, e in own]
    cells_pass = sum(e["cells"] for e in passing)
    slide_F = sum(e["F"] * e["cells"] for e in passing) / cells_pass if cells_pass else np.nan
    capped, capped_strata = 0, []
    for T in TYPES:
        pooled, own, cells_T = plan[T]
        for g, e in own:
            if e["guard_pass"]:
                F, source = e["F"], "own"
            elif pooled["guard_pass"]:
                F, source = pooled["F"], "type"
            else:
                F, source = slide_F, "slide"
            e["source"], e["F_used"] = source, F
            sel = cells_T & np.isin(raw, g)
            mean_g = ring_share[sel].mean() if sel.any() else np.nan
            # f_i = F r_i / mean r, capped at r_i: the cap binds every cell of the stratum when F > mean r, else none
            binds = bool(mean_g > 0 and F > mean_g)
            f[sel] = ring_share[sel] * (1.0 if binds else F / mean_g) if mean_g > 0 else 0.0
            e["cells_capped"] = int(sel.sum()) if binds else 0
            e["mean_f"] = float(f[sel].mean()) if sel.any() else np.nan
            if binds:
                capped += int(sel.sum())
                capped_strata.append(f"{T} {e['stratum']}")
        pooled["source"], pooled["F_used"] = "", pooled["F"]
    return rows, slide_F, f, capped, capped_strata


def f_summary(f, group, contact, eligible, tol):
    out = []
    for T in TYPES:
        sel = eligible & (group == T)
        v = f[sel]
        q = np.quantile(v, [0.05, 0.25, 0.5, 0.75, 0.95]) if len(v) else [np.nan] * 5
        out.append({"tolerance_um": tol, "type": T, "cells": int(sel.sum()),
                    "isolated_cells": int((sel & (contact == 0)).sum()), "mean": float(v.mean()) if len(v) else np.nan,
                    "q05": q[0], "q25": q[1], "median": q[2], "q75": q[3], "q95": q[4],
                    "share_none": float((v == 0).mean()) if len(v) else np.nan,
                    "share_up_to_10": float(((v > 0) & (v <= 0.10)).mean()) if len(v) else np.nan,
                    "share_10_to_25": float(((v > 0.10) & (v <= 0.25)).mean()) if len(v) else np.nan,
                    "share_over_25": float((v > 0.25).mean()) if len(v) else np.nan})
    return out


def neighbor_table(group, edges, contact, eligible, tol):
    """Per type (and per contact stratum), the share of each group among the cells touching its cells."""
    a, b = np.r_[edges[0], edges[1]], np.r_[edges[1], edges[0]]
    out = []
    raw = np.minimum(contact, 4)
    for T in TYPES:
        from_T = eligible[a] & (group[a] == T)
        for label, sel in ([("all", from_T)] +
                           [(str(s) if s < 4 else "4+", from_T & (raw[a] == s)) for s in TOUCH_STRATA]):
            ng = pd.Series(group[b[sel]]).value_counts()
            total = int(sel.sum())
            row = {"tolerance_um": tol, "type": T, "stratum": label,
                   "cells": int(len(np.unique(a[sel]))), "touching_pairs": total}
            for G in NEIGHBOR_GROUPS:
                row[f"n_{G}"] = int(ng.get(G, 0))
                row[f"share_{G}"] = float(ng.get(G, 0) / total) if total else np.nan
            out.append(row)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True)
    ap.add_argument("--xenium", required=True, help="the slide's Xenium output folder")
    ap.add_argument("--labels", required=True, help="the slide's final label table (imputed_totalvi.parquet)")
    ap.add_argument("--ref", required=True, help="ref_panel.h5ad (its genes are the model's; AMP's side)")
    ap.add_argument("--profile", required=True, help="the slide's stage B profile .npz (its .json beside it)")
    ap.add_argument("--sigma-profiles", nargs=2, required=True, help="both slides' stage B profiles .npz, for σ")
    ap.add_argument("--out", required=True)
    ap.add_argument("--min-cells", type=int, default=MIN_CELLS)
    ap.add_argument("--guard", type=float, default=GUARD)
    args = ap.parse_args(argv)
    alpine = bool(os.environ.get("SLURM_JOB_ID"))
    lines = [("Alpine: computed from the slide's Xenium files, final labels and AMP's reference; nothing trained or "
              "predicted.") if alpine else
             ("Mac debugging: computed on the Mac from the slide's Xenium files, final labels and AMP's reference; "
              "nothing trained or predicted. Not a reported number.")]

    def log(m):
        print(m, flush=True)
        lines.append(m)

    t_start = time.time()
    log(f"arguments: {vars(args)}")
    files = {k: os.path.join(args.xenium, k) for k in ("transcripts.parquet", "cells.parquet",
                                                        "cell_boundaries.parquet", "cell_feature_matrix.h5")}
    profile_json = os.path.splitext(args.profile)[0] + ".json"
    files.update(labels=args.labels, profile=args.profile, profile_json=profile_json, ref=args.ref)
    digests = {k: sha256(p) for k, p in files.items()}
    log("inputs: " + "; ".join(f"{k} {v[:12]}…" for k, v in digests.items()))
    cells_t = pd.read_parquet(files["cells.parquet"], columns=["cell_id", "transcript_counts"])
    cells = pd.Index(cells_t["cell_id"].astype(str))
    n = len(cells)
    group, outside, no_label = label_groups(args.labels, cells)
    X_amp, amp_types, rs, rn, var_names, panel_names = amp_side(args.ref, panel_genes(args.xenium))
    amp_groups, fib_states = amp_partner_groups(args.ref, amp_types)
    model = panel_names
    ref_index = {p: i for i, p in enumerate(panel_names)}
    sets = {s: list(MIXED_SETS[s][0]) for s in SETS}
    checks = {}
    missing = sorted(set(SET_GENES) - set(model))
    twice = sorted({g for g in SET_GENES if SET_GENES.count(g) > 1})
    lineages_ok = set(TYPE_LINEAGE.values()) <= {MIXED_SETS[s][2] for s in SETS}
    prof = thin.load_stage_b_profile(args.profile)
    sig = [thin.load_stage_b_profile(p) for p in args.sigma_profiles]
    checks["labels_in_cells"] = dict(outside=outside, ok=outside == 0)
    checks["set_genes"] = dict(missing=missing, in_two_sets=twice, lineages_named=lineages_ok,
                               ok=not missing and not twice and lineages_ok)
    checks["profile_genes"] = dict(profile_is_reference_order=prof["genes"] == var_names,
                                   sigma_profiles_same_genes=sig[0]["genes"] == sig[1]["genes"] == var_names,
                                   amp_types=sorted(np.unique(amp_types).tolist()),
                                   ok=prof["genes"] == var_names and sig[0]["genes"] == sig[1]["genes"] == var_names
                                   and sorted(np.unique(amp_types).tolist()) == TYPES)
    checks["fibroblast_states"] = dict(states=fib_states, lining_present=[s for s in LINING if s in fib_states],
                                       ok=all(s in fib_states for s in LINING))
    log(f"{n:,} cells; {len(model):,} model genes; {X_amp.shape[0]:,} AMP cells; groups: " +
        ", ".join(f"{g} {int((group == g).sum()):,}" for g in NEIGHBOR_GROUPS) + f" ({no_label} without a label row)")

    log("transcripts, by row group:")
    by_comp, by_group, by_gene, kept, tally = read_transcripts(files["transcripts.parquet"], cells, model, sets, log)
    tc = cells_t["transcript_counts"].to_numpy()
    checks["transcript_cells"] = dict(unknown_cells=tally["unknown_cells"], ok=tally["unknown_cells"] == 0)
    checks["kept_equal_transcript_counts"] = dict(cells_differing=int((kept != tc).sum()),
                                                  kept=int(kept.sum()), transcript_counts=int(tc.sum()),
                                                  ok=bool((kept == tc).all()))
    set_from_genes = np.stack([by_gene[:, [i for i, g in enumerate(SET_GENES) if g in sets[s]]].sum(1)
                               for s in SETS], 1)
    checks["compartments_add_up"] = dict(cells_differing=int((by_comp.sum(1) != kept).sum()),
                                         set_genes_differing=int((set_from_genes != by_group[:, :, 1:].sum(1)).sum()),
                                         ok=bool((by_comp.sum(1) == kept).all()
                                                 and (set_from_genes == by_group[:, :, 1:].sum(1)).all()))
    checks["nucleus_distance"] = dict(nuclear_off_zero=tally["nuclear_off_zero"],
                                      edge_off_nucleus_at_zero=tally["edge"],
                                      edge_share=tally["edge"] / max(tally["kept"], 1),
                                      beyond_5um=tally["beyond_5um"], ok=tally["nuclear_off_zero"] == 0)
    log(f"transcripts: {tally['rows']:,} rows, {tally['kept']:,} kept, {tally['unassigned']:,} unassigned; off the "
        f"nucleus at distance 0: {tally['edge']:,} ({checks['nucleus_distance']['edge_share']:.2e}), placed in ring1; "
        f"beyond 5 µm: {tally['beyond_5um']:,}")

    N_comp = by_group[:, :, 0].astype(np.float64)
    N_tot = N_comp.sum(1)
    eligible = np.isin(group, TYPES + [UNASSIGNED]) & (N_tot >= MIN_COUNTS)
    theirs_json = json.load(open(profile_json))["groups"]
    mine = {G: int((eligible & (group == G)).sum()) for G in TYPES + [UNASSIGNED]}
    theirs = {G: int(theirs_json[G]["cells"]) for G in TYPES + [UNASSIGNED]}
    checks["profile_cells"] = dict(mine=mine, profile=theirs, ok=mine == theirs)
    eligible &= group != UNASSIGNED                                      # the calibration's cells: matched types
    problems = [k for k, v in checks.items() if not v["ok"]]
    if problems:
        print(json.dumps(checks, indent=1, default=str))
        raise SystemExit(f"checks failed: {', '.join(problems)}; nothing written")

    log("touching:")
    t0 = time.time()
    x, y, owner, binfo = boundary_points(files["cell_boundaries.parquet"], cells)
    lo, hi, dist = touching_pairs(x, y, owner, max(TOLERANCES))
    checks["boundaries"] = dict(binfo, ok=binfo["unknown"] == 0 and binfo["runs_ok"])
    checks["touching"] = dict(pairs=int(len(lo)), self_pairs=int((lo == hi).sum()),
                              ordered=bool((lo < hi).all()), ok=bool((lo < hi).all()))
    log(f"  {len(x):,} boundary points; {len(lo):,} cell pairs within {max(TOLERANCES)} µm; {time.time() - t0:.0f} s")
    problems = [k for k, v in checks.items() if not v["ok"]]
    if problems:
        print(json.dumps(checks, indent=1, default=str))
        raise SystemExit(f"checks failed: {', '.join(problems)}; nothing written")
    log("checks passed: " + ", ".join(checks))

    # AMP's side: the other lineage genes, round 2's efficiencies and σ, AMP's expected shares on the slide
    t0 = time.time()
    keep45, leaving = other_lineage_genes(rs, ref_index)
    mask = expressing(rs)
    eff2 = np.exp(round2_log_efficiency(prof["shares"], prof["cells"], rs, rn, mask))
    eff1, _ = thin.log_efficiency(prof["shares"], prof["cells"], rs, rn)
    sigma_rows = sigma_round2(sig, rs, rn, mask)
    amp_shares, short = amp_expected_shares(X_amp, amp_types, prof, eff2, groups=amp_groups)
    set_ref = [ref_index[g] for g in SET_GENES]
    amp45 = {t: amp_shares[t][set_ref] for t in TYPES}
    amp45g = {g: amp_shares[g][set_ref] for g in PARTNERS}
    log(f"AMP's side: {int(leaving.leaves.sum())} genes leave a type's other lineage set; round 2's efficiency drops a "
        f"type for {int((mask.sum(0) < len(TYPES)).sum()):,} genes; σ under it {sigma_rows[1]['sigma_per_slide']:.4f} "
        f"(genes with 1,000 transcripts on each slide); AMP cells short of their target {short:,}; fibroblast groups "
        f"{int((amp_groups == 'Fibroblast lining').sum()):,} lining and "
        f"{int((amp_groups == 'Fibroblast sublining').sum()):,} sublining cells; {time.time() - t0:.0f} s")

    # the partner mix from each type's excess: the lineage state groups, the guard per group, the weight line's drops
    set_of = np.array([s for s in SETS for _ in MIXED_SETS[s][0]])
    s_partner_of, mix_rows = {}, []
    for T in TYPES:
        keep = keep45[T]
        s_amp = amp45[T][keep].sum()
        e = type_excess(group, eligible, by_gene, N_tot, keep45, amp45, T)
        s_g = {g: amp45g[g][keep].sum() for g in PARTNERS if PARTNER_TYPE[g] != T}
        cand = [g for g in s_g if s_g[g] >= args.guard * s_amp and s_g[g] > s_amp]
        row = {"type": T, "cells": int((eligible & (group == T)).sum()), "s_amp": s_amp,
               "guard_left_out": ", ".join(g for g in s_g if g not in cand)}
        if e is None or e.sum() <= 0 or not cand:
            s_partner_of[T] = np.nan
            mix_rows.append({**row, "status": "no excess to fit" if e is None or e.sum() <= 0 else "no candidate"})
            continue
        A = np.stack([amp45g[g][keep] - amp45[T][keep] for g in cand], 1)
        w, fit_sum, r2, r2_first, dropped = partner_mix(e, A, cand, set_of[keep])
        s_partner_of[T] = float(np.array([w[g] for g in cand]) @ np.array([s_g[g] for g in cand])) if fit_sum > 0 \
            else np.nan
        mix_rows.append({**row, "status": "fitted" if fit_sum > 0 else "every candidate dropped",
                         "excess": float(e.sum()), "r2_first_fit": r2_first, "r2": r2,
                         "r2_line_met": bool(r2 >= R2_LINE),
                         "dropped": ", ".join(f"{g} (round {k})" for g, k in dropped), "fit_sum": fit_sum,
                         "s_partner": s_partner_of[T],
                         **{f"excess_part_{s}": float(e[set_of[keep] == s].sum() / e.sum()) for s in SETS},
                         **{f"w_{g}": w.get(g, 0.0) for g in PARTNERS}})
        log(f"partner mix, {T}: R² {r2:.3f}" + (f" (first fit {r2_first:.3f}; dropped by the weight line: "
                                                 f"{mix_rows[-1]['dropped']})" if dropped else "") +
            "; " + ", ".join(f"{g} {w[g]:.2f}" for g in cand if w[g] > 0) +
            (f"; left out by the guard: {row['guard_left_out']}" if row["guard_left_out"] else ""))
    ring_share = np.where(N_tot > 0, 1 - N_comp[:, 0] / np.maximum(N_tot, 1), 0.0)

    calib, fdist, neigh, summary_tol, contacts = [], [], [], {}, {}
    f_main = None
    for tol in TOLERANCES:
        sel = dist <= tol
        edges = (lo[sel], hi[sel])
        contact = np.bincount(edges[0], minlength=n) + np.bincount(edges[1], minlength=n)
        contacts[tol] = contact
        rows, slide_F, f, capped, capped_strata = whole_cell(group, eligible, contact, by_gene, N_tot, ring_share,
                                                             keep45, amp45, s_partner_of, args.min_cells, args.guard)
        for e in rows:
            calib.append({"tolerance_um": tol, **e})
        calib.append({"tolerance_um": tol, "type": "all", "level": "slide", "stratum": "all", "F": slide_F,
                      "F_used": slide_F})
        fdist += f_summary(f, group, contact, eligible, tol)
        neigh += neighbor_table(group, edges, contact, eligible, tol)
        F_all = np.array([e["F_raw"] for e in rows], float)
        summary_tol[str(tol)] = dict(
            pairs=int(sel.sum()), isolated_matched=int((eligible & (contact == 0)).sum()), estimates=len(rows),
            F_below_0=int((F_all < 0).sum()), F_above_1=int((F_all > 1).sum()), F_values=int(np.isfinite(F_all).sum()),
            f_capped=capped, f_capped_strata=capped_strata,
            guard_failed=[f"{e['type']} {e['stratum']}" for e in rows if not e["guard_pass"]],
            sources={f"{e['type']} {e['stratum']}": e["source"] for e in rows if e["level"] == "stratum"},
            slide_F=slide_F)
        if tol == TOLERANCE:
            f_main = f
        st = summary_tol[str(tol)]
        log(f"tolerance {tol} µm: {int(sel.sum()):,} touching pairs; F below 0 in {st['F_below_0']} and above 1 in "
            f"{st['F_above_1']} of {st['F_values']} estimates (set to 0 and 1); f capped at the ring share for "
            f"{capped} cells in {len(capped_strata)} strata; guard failed: {', '.join(st['guard_failed']) or 'none'}")

    os.makedirs(args.out, exist_ok=True)
    per_cell = pd.DataFrame({"cell_id": cells, "group": group, "kept": kept, "model_genes": N_tot,
                             "eligible": eligible, "ring_share": ring_share})
    for ci, cname in enumerate(COMPARTMENTS):
        for gi, gname in enumerate(GROUPS):
            per_cell[f"{cname}_{gname}"] = by_group[:, ci, gi].astype(np.int32)
    for gi, g in enumerate(SET_GENES):
        per_cell[f"cell_{g}"] = by_gene[:, gi].astype(np.int32)
    for tol in TOLERANCES:
        per_cell[f"contact_{tol:g}um"] = contacts[tol].astype(np.int32)
    per_cell["f"] = f_main
    per_cell.to_parquet(os.path.join(args.out, "cells.parquet"), index=False)
    pd.DataFrame(neigh).to_csv(os.path.join(args.out, "neighbors.csv"), index=False)
    pd.DataFrame(calib).to_csv(os.path.join(args.out, "calibration.csv"), index=False)
    pd.DataFrame(mix_rows).to_csv(os.path.join(args.out, "partner_mix.csv"), index=False)
    pd.DataFrame(fdist).to_csv(os.path.join(args.out, "f_distribution.csv"), index=False)
    leaving.to_csv(os.path.join(args.out, "other_lineage_genes.csv"), index=False)
    pd.DataFrame({"gene": var_names, "panel_name": panel_names, "log_eff_round1": eff1,
                  "log_eff_round2": np.log(eff2), "types_counted_round2": mask.sum(0)}).to_csv(
        os.path.join(args.out, "efficiency.csv"), index=False)
    with open(os.path.join(args.out, "checks.json"), "w") as fh:
        json.dump(checks, fh, indent=1, default=str)
    with open(os.path.join(args.out, "summary.json"), "w") as fh:
        json.dump({"label": "Alpine" if alpine else "Mac debugging", "name": args.name,
                   "rules": dict(min_cells=args.min_cells, guard=args.guard, cut=CUT, step_um=STEP,
                                 tolerances_um=TOLERANCES, tolerance_um=TOLERANCE, min_counts=MIN_COUNTS,
                                 bin_weights="equal", f_cap="ring share", lining_states=LINING, partners=PARTNERS,
                                 r2_line=R2_LINE, weight_line=WEIGHT_LINE, lineage_line=LINEAGE_LINE),
                   "inputs": {k: dict(path=files[k], sha256=v) for k, v in digests.items()},
                   "transcripts": tally, "sigma_round2": sigma_rows, "amp_cells_short_of_target": short,
                   "amp_fibroblast_states": fib_states,
                   "amp_other_lineage_share": {t: float(amp45[t][keep45[t]].sum()) for t in TYPES},
                   "partner_mix": {r["type"]: {k: r[k] for k in ("status", "r2", "dropped", "guard_left_out",
                                                                 "s_partner") if k in r} for r in mix_rows},
                   "by_tolerance": summary_tol, "seconds": round(time.time() - t_start)}, fh, indent=1, default=str)
    log(f"wrote {args.out} in {time.time() - t_start:.0f} s")
    with open(os.path.join(args.out, "log.txt"), "w") as fh:
        fh.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
