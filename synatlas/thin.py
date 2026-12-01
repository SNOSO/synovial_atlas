"""Thin CITE-seq RNA counts to look like a Xenium slide.

A profile (built by phase1/xenium_profile.py) holds, for one slide:
    genes        reference gene names covered by the slide's panel
    efficiency   relative detection efficiency per gene, Xenium versus the reference
                 (median 1; only ratios between genes matter)
    totals       sorted transcripts per cell on the slide, over those genes
    median_genes median genes detected per cell on the slide

Each held out cell keeps its rank in depth: a cell at the 30th percentile of
efficiency weighted reference depth gets the slide's 30th percentile transcript count.
Each count is then kept with probability min(1, s_c * e_g), with s_c solved per cell so
the expected total, counting genes whose probability is capped at 1, matches the
target. Cells already shallower than their target keep all their counts (reported as
capped). Segmentation mixing between neighboring cells is not
modeled.

Stage B's round 1 (notes/stage_b_simulator.md, from 2026-11-24) adds the training draw, StageBDraw: both slides,
depth ranked within matched cell types, the Unassigned cells' targets with each slide's share u, the efficiency within
matched types and a fresh jitter of each gene's efficiency per draw, from a stage B profile per slide
(phase1/xenium_profile.py --stage-b). thin_to_profile is unchanged.
"""
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import scipy.sparse as sp


def load_profile(path):
    z = np.load(path, allow_pickle=False)
    return {"name": str(z["name"]), "genes": [str(g) for g in z["genes"]], "efficiency": z["efficiency"],
            "totals": np.sort(z["totals"]), "median_genes": float(z["median_genes"])}


def solve_scale(x, eg, rows, n_cells, target, iters=40):
    """Per cell scale s with sum_g x_g * min(1, s * e_g) = target, by bisection in log space.
    Genes whose keep probability reaches 1 stop contributing more, so ignoring that cap
    would leave cells short of their target. Cells that cannot reach it get the scale
    that keeps every count with nonzero efficiency."""
    pos = eg > 0
    reach = np.bincount(rows, weights=x * pos, minlength=n_cells)          # most a cell can keep
    smax = np.ones(n_cells)
    np.maximum.at(smax, rows[pos], 1.0 / eg[pos])                           # every count kept
    lo = np.full(n_cells, 1e-12)
    hi = smax.copy()
    goal = np.minimum(target, reach)
    for _ in range(iters):
        mid = np.sqrt(lo * hi)
        got = np.bincount(rows, weights=x * np.minimum(1.0, mid[rows] * eg), minlength=n_cells)
        low = got < goal
        lo = np.where(low, mid, lo)
        hi = np.where(low, hi, mid)
    return np.where(target >= reach, smax, np.sqrt(lo * hi))


def thin_to_profile(X, var_names, prof, rng):
    """Return (thinned CSR matrix, report dict). X is cells x genes raw counts."""
    X = sp.csr_matrix(X, dtype=np.float32)
    pos = {g: i for i, g in enumerate(prof["genes"])}
    e = np.array([prof["efficiency"][pos[g]] if g in pos else 0.0 for g in var_names], dtype=np.float64)
    before_counts = np.asarray(X.sum(1)).ravel()
    before_genes = np.diff(X.indptr)

    depth = np.asarray(X @ e).ravel()  # efficiency weighted depth
    q = (np.argsort(np.argsort(depth, kind="stable"), kind="stable") + 0.5) / len(depth)
    target = np.quantile(prof["totals"], q)

    rows = np.repeat(np.arange(X.shape[0]), np.diff(X.indptr))
    s = solve_scale(X.data, e[X.indices], rows, X.shape[0], target)
    p = np.minimum(1.0, s[rows] * e[X.indices])
    kept = rng.binomial(np.round(X.data).astype(np.int64), p).astype(np.float32)
    Y = sp.csr_matrix((kept, X.indices.copy(), X.indptr.copy()), shape=X.shape)
    Y.eliminate_zeros()

    expected = np.bincount(rows, weights=X.data * p, minlength=X.shape[0])
    after_counts = np.asarray(Y.sum(1)).ravel()
    after_genes = np.diff(Y.indptr)
    report = {
        "profile": prof["name"],
        "median_counts_before": float(np.median(before_counts)),
        "median_counts_after": float(np.median(after_counts)),
        "target_median_counts": float(np.median(prof["totals"])),
        "median_genes_before": float(np.median(before_genes)),
        "median_genes_after": float(np.median(after_genes)),
        "target_median_genes": prof["median_genes"],
        "frac_cells_capped": float(np.mean(expected < 0.95 * target)),
        "frac_genes_without_efficiency": float(np.mean(e == 0)),
    }
    return Y, report


# Stage B, round 1: the training draw (notes/stage_b_simulator.md; its first draft's decisions taken on 2026-11-23,
# the revision agreed on 2026-11-24). Nothing above changes: thin_to_profile serves the held out stress test and the
# inner scoring, solve_scale serves both and this draw.

# Xenium label (annotation-v1) to AMP cell type, the note's matched types. Left out: labels with no AMP type
# (Mast_cell, Osteoclast, Adipocyte, Schwann_cell), Proliferating (mixed lineages) and cells without a label row.
STAGE_B_MAP = {"B_cell": "B cell", "Plasma_cell": "B cell", "Endothelial": "Endothelial",
               "Lymphatic_endothelial": "Endothelial", "Stromal": "Fibroblast", "Pericyte_SMC": "Fibroblast",
               "Macrophage": "Myeloid", "Monocyte": "Myeloid", "Dendritic_cell": "Myeloid", "NK_cell": "NK",
               "T_cell": "T cell", "CD4_T_cell": "T cell", "CD8_T_cell": "T cell", "Treg": "T cell",
               "gamma_delta_T_cell": "T cell"}
UNASSIGNED = "Unassigned"
STAGE_B_SIGMA = 0.22        # the jitter's SD on the log scale, settled in the note (the genes with 1,000 transcripts)


def group_shares(M, groups):
    """Per group pseudobulk share of each gene, with a half count pseudocount, and the group's cells: the arithmetic of
    phase1/xenium_profile.py's shares(). M: cells x genes counts; groups: a label per cell."""
    groups = np.asarray(groups)
    out, sizes = {}, {}
    for g in np.unique(groups):
        rows = np.flatnonzero(groups == g)
        s = np.asarray(M[rows].sum(0)).ravel().astype(float)
        out[g] = (s + 0.5) / (s.sum() + 0.5 * len(s))
        sizes[g] = len(rows)
    return out, sizes


def log_efficiency(xs, xn, rs, rn):
    """Each gene's log efficiency within matched cell types, centered at the median gene: per type, the slide's share
    (xs, from xn cells) over the reference's (rs, from rn cells), the log ratio averaged over the types both hold with
    weights min(slide cells, reference cells), the types in sorted order (phase1/xenium_profile.py --label-key's
    arithmetic, as phase1/stage_b_jitter.py computes it). Returns the centered log efficiency and the types used."""
    common = [t for t in sorted(xs) if t in rs]
    w = np.array([min(xn[t], rn[t]) for t in common], float)
    loge = sum(wt * (np.log(xs[t]) - np.log(rs[t])) for t, wt in zip(common, w)) / w.sum()
    return loge - np.median(loge), common


def chunked_quantile(a, q, chunk=8192):
    """np.quantile(a, q) asked in chunks of q: each value is its own, so the bits are one call's, but numpy 1.26 takes
    minutes for one call with some 90,000 levels (a type's training cells) and well under a second in chunks."""
    q = np.asarray(q)
    if len(q) <= chunk:
        return np.quantile(a, q)
    return np.concatenate([np.quantile(a, q[i:i + chunk]) for i in range(0, len(q), chunk)])


def load_stage_b_profile(path):
    """A slide's stage B profile (phase1/xenium_profile.py --stage-b): its genes (the reference's, in its order), the
    matched types' shares and cells (the slide's side of the efficiency within types) and their split halves' (for the
    jitter size's check), the transcripts of each gene over the matched cells, each group's sorted transcripts per cell
    (the matched types and Unassigned), and u, the Unassigned cells' share among matched and Unassigned cells."""
    z = np.load(path, allow_pickle=False)
    types, groups = [str(t) for t in z["types"]], [str(g) for g in z["groups"]]
    ptr = z["totals_ptr"]
    by_type = lambda m: {t: m[i] for i, t in enumerate(types)}
    return {"name": str(z["name"]), "genes": [str(g) for g in z["genes"]], "types": types,
            "shares": by_type(z["shares"]), "cells": {t: int(c) for t, c in by_type(z["type_cells"]).items()},
            "halves": [(by_type(z["shares_half"][h]), {t: int(c) for t, c in by_type(z["cells_half"][h]).items()})
                       for h in range(2)],
            "gene_counts": z["gene_counts"], "u": float(z["u"]),
            "totals": {g: np.sort(z["totals"][ptr[i]:ptr[i + 1]]) for i, g in enumerate(groups)}}


def stage_b_efficiency(prof, R, ref_type):
    """A slide's efficiency within matched types for the training draw, before the jitter: the profile's slide side
    against the reference side from R (raw counts, cells x the profile's genes) and those cells' AMP cell types, the
    fold's training cells (as the depth factors are the fold's training cells'). The median gene's is 1."""
    rs, rn = group_shares(R, ref_type)
    le, common = log_efficiency(prof["shares"], prof["cells"], rs, rn)
    missing = sorted(set(prof["types"]) - set(common))
    assert not missing, f"{prof['name']}: no reference cells of the matched types {missing}"
    return np.exp(le)


class StageBDraw:
    """Round 1's draw of degraded RNA for a fixed set of cells (notes/stage_b_simulator.md, round 1's steps 1 to 4).

    X holds the cells' raw counts (cells x the profiles' genes, a canonical CSR), cell_type each cell's AMP cell type,
    profiles the slides' stage B profiles (load_stage_b_profile) and efficiency each slide's efficiency within matched
    types before the jitter (slides x genes, stage_b_efficiency). Fixed at construction, for each slide: each cell's
    depth weighted with that efficiency, its rank among the given cells of its type, q = (rank + 1/2) / cells, and its
    two targets at quantile q (np.quantile, as thin_to_profile maps ranks, asked in chunks), one among the transcripts
    per cell of the slide's cells in the matched type and one among its Unassigned cells'.

    Each draw(rng) takes from rng, in this order: a slide per cell, each with chance 1/2; whether the cell's target is
    the Unassigned one, with the slide's chance u; a jitter per slide and gene from N(0, sigma^2), shared by the cells
    that drew the slide; and the kept counts, Binomial(count, min(1, s_c e_g exp(jitter_g))) entry by entry in the
    matrix's order, with s_c from solve_scale so the cell's expected total meets its target (a cell shallower than its
    target keeps all its counts). The scales are solved in blocks of cells, on threads if asked: each cell's solve is
    its own and keeps its sums' order, and the binomials are drawn block after block from the one stream, so the bits
    do not depend on the threads or the blocks."""

    def __init__(self, X, cell_type, profiles, efficiency, sigma=STAGE_B_SIGMA, threads=1, block=16384):
        X = sp.csr_matrix(X, dtype=np.float32)
        assert X.has_canonical_format, "the draw needs a canonical CSR (sorted indices, no duplicate entries)"
        self.n = X.shape[0]
        self.indptr, self.indices, self.x = X.indptr.astype(np.int64), X.indices, X.data
        self.counts = np.round(X.data).astype(np.int32)
        self.names = [p["name"] for p in profiles]
        self.eff = np.asarray(efficiency, dtype=np.float64)
        assert self.eff.shape == (len(profiles), X.shape[1]), "one efficiency per slide and gene"
        self.u, self.sigma = np.array([p["u"] for p in profiles], dtype=np.float64), float(sigma)
        self.types = np.asarray(cell_type).astype(str)
        self.target_type = np.empty((len(profiles), self.n))
        self.target_unassigned = np.empty((len(profiles), self.n))
        for k, prof in enumerate(profiles):
            depth = np.asarray(X @ self.eff[k]).ravel()
            for t in np.unique(self.types):
                assert t in prof["totals"], f"{prof['name']}: no matched type {t}"
                sel = np.flatnonzero(self.types == t)
                q = (np.argsort(np.argsort(depth[sel], kind="stable"), kind="stable") + 0.5) / len(sel)
                self.target_type[k, sel] = chunked_quantile(prof["totals"][t], q)
                self.target_unassigned[k, sel] = chunked_quantile(prof["totals"][UNASSIGNED], q)
        cuts = np.r_[np.arange(0, self.n, block), self.n] if self.n else np.array([0])
        self.blocks = list(zip(cuts[:-1].tolist(), cuts[1:].tolist()))
        self._pool = ThreadPoolExecutor(threads) if threads > 1 else None

    def _rows(self, r0, r1):
        return np.repeat(np.arange(r1 - r0), np.diff(self.indptr[r0:r1 + 1]))

    def draw(self, rng):
        """One draw: (counts, report). counts: the kept counts, float32, one per stored entry of X in its order (a count
        drawn to 0 stays a stored 0). report: per slide, its share of the cells, the share with an Unassigned target,
        the jitter's SD over genes, the share of cells short of their target (expected total under 0.95 of it, as
        thin_to_profile reports), and the median target and kept total over its cells, per matched type (type targets)
        and for the Unassigned targets."""
        t0 = time.time()
        n, cells = self.n, np.arange(self.n)
        slide = rng.integers(0, len(self.u), size=n)
        unassigned = rng.random(n) < self.u[slide]
        jitter = rng.normal(0.0, self.sigma, size=self.eff.shape)
        e = self.eff * np.exp(jitter)
        target = np.where(unassigned, self.target_unassigned[slide, cells], self.target_type[slide, cells])
        p, expected = np.empty(len(self.x)), np.empty(n)

        def solve(block):
            r0, r1 = block
            a, b = self.indptr[r0], self.indptr[r1]
            rows = self._rows(r0, r1)
            eg = e[slide[r0:r1][rows], self.indices[a:b]]
            s = solve_scale(self.x[a:b], eg, rows, r1 - r0, target[r0:r1])
            p[a:b] = np.minimum(1.0, s[rows] * eg)
            expected[r0:r1] = np.bincount(rows, weights=self.x[a:b] * p[a:b], minlength=r1 - r0)

        if self._pool is not None:
            list(self._pool.map(solve, self.blocks))
        else:
            for block in self.blocks:
                solve(block)
        kept, total = np.empty(len(self.x), dtype=np.float32), np.empty(n)
        for r0, r1 in self.blocks:                       # one stream, block after block in the matrix's order
            a, b = self.indptr[r0], self.indptr[r1]
            kept[a:b] = rng.binomial(self.counts[a:b], p[a:b])
            total[r0:r1] = np.bincount(self._rows(r0, r1), weights=kept[a:b], minlength=r1 - r0)
        report = {"cells": int(n), "sigma": self.sigma, "seconds": round(time.time() - t0, 2), "slides": {}}
        for k, name in enumerate(self.names):
            m = slide == k
            r = {"share_of_cells": float(m.mean()) if n else 0.0,
                 "unassigned_share": float(unassigned[m].mean()) if m.any() else 0.0,
                 "jitter_sd": float(jitter[k].std()),
                 "short_of_target": float(np.mean(expected[m] < 0.95 * target[m])) if m.any() else 0.0,
                 "median_target_all": float(np.median(target[m])) if m.any() else 0.0,
                 "median_kept_all": float(np.median(total[m])) if m.any() else 0.0,
                 "median_target": {}, "median_kept": {}}
            for t, sel in [(t, m & ~unassigned & (self.types == t)) for t in np.unique(self.types)] + \
                    [(UNASSIGNED, m & unassigned)]:
                if sel.any():
                    r["median_target"][t] = float(np.median(target[sel]))
                    r["median_kept"][t] = float(np.median(total[sel]))
            report["slides"][name] = r
        return kept, report

    def close(self):
        if self._pool is not None:
            self._pool.shutdown(wait=True)


class EpochDraws:
    """A StageBDraw's draws for epochs 0, 1, 2, ..., in that order from one generator seeded with seed, each made on a
    worker thread while the epoch before trains: get(epoch) returns that epoch's draw, waiting for it if it is not
    ready, and starts the next. Only the worker draws from the generator, one draw after another, so the draws are the
    same whatever the timing, and the same as without the worker (prefetch=False)."""

    def __init__(self, sim, seed, prefetch=True):
        self.sim, self.rng = sim, np.random.default_rng(seed)
        self._pool = ThreadPoolExecutor(1) if prefetch else None
        self._next, self._future = 0, None

    def get(self, epoch):
        assert epoch == self._next, f"draws come in epoch order: epoch {self._next} is next, not {epoch}"
        t0 = time.time()
        kept, report = self._future.result() if self._future is not None else self.sim.draw(self.rng)
        wait = time.time() - t0
        self._next += 1
        if self._pool is not None:
            self._future = self._pool.submit(self.sim.draw, self.rng)
        return kept, {**report, "wait_seconds": round(wait, 2)}

    def close(self):
        if self._pool is not None:
            self._pool.shutdown(wait=True)
        self.sim.close()
