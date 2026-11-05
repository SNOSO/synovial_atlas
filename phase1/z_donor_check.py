"""Mac debugging, not reported: how donors shape the model's latent z (the PI's suggestion, 2026-10-29), before the retrain
with a per sample term, and to be rerun after it.

    python phase1/z_donor_check.py --work work/phase1 --run cvae_fixbg_d24_w256_own0.1 --folds 0 --figures --out <folder>
    python phase1/z_donor_check.py --work work/phase1 --run cvae_fixbg_d24_w256_own0.1 --donors <probe>/donors.csv --out <folder>
    python phase1/z_donor_check.py --work work/phase1 --run cvae_fixbg_d24_w256_own0.1 --folds 0 1 2 3 4 --views \\
        --donors <probe>/donors.csv --out <folder>

Per fold, from the fold's model.pt, for the fold's inner validation cells and a seeded sample of its training cells: the
prior's mean m_p (RNA alone) and the helper's mean m_q (RNA and the cell's ADT, log1p(a / l_c), as in training), and as a
null the helper's mean on the model's own counts in place of the measured ones (one prior draw per cell, decoded, counts
NB(l_c (bg + x), theta)), which carry no donor effect beyond the RNA's. With the per sample term (the combined term,
2026-10-30) the null's counts are NB(l_c bg + l_c^beta gamma x, theta), with one log gamma per inner validation sample
drawn from N(0, tau^2) and shared by its cells, and each training sample's own fitted gamma, so the null carries the
sample effect the model itself has. Prints:
  - per cell type, the share of z's total variance (the dimensions' variances summed) that lies between donors, for m_p,
    m_q and the null's m_q, over cells of donors with at least --min-cells of the type; beside it, the share a random
    grouping of the same sizes would give;
  - per inner donor, the norm of its cells' mean m_q - m_p (and the null's), and the same difference read through the
    decoder: the mean over its cells of log x(m_q) / x(m_p) over the proteins its cell's type expresses (the inner checks'
    flags); across the inner donors of the folds run, their Spearman correlations with the donor's mean PIT shift on
    expressed proteins and its median log l_c (--donors, phase1/calibration_probe.py's per donor table, or
    phase1/inner_checks.py's donors_inner.csv, which has the mean PIT shift and no log l_c).
Beside the donor shares of m_p: the share of m_p's variance that a line in the cell's log RNA depth (its counts on the
panel, which the RNA network reads without library size normalization) explains, over cells and over donors' means (each
donor's median depth), with a random line's expected share over the donors. With --figures: for each cell type (--types,
every type by default), PCA and UMAP of m_p and m_q, fitted on both together and drawn side by side, one row per fold that
holds one of the --highlight donors among its inner donors, each drawn in the fold where it is an inner donor, every other
cell in gray. With --views (--donors gives the donors' mean PIT shift, which orders them): the same PCA and UMAP with each
of the fold's inner donors in its own color over its training sample in gray, both halves of an embedding on the same
axes, per cell type in those folds and for all cells, every type embedded together, in every fold run; for one of those
folds (--view-fold, else the first), per cell type the UMAP once per training donor with at least --min-cells cells of the
type in the sample and the UMAP colored by log RNA depth and by log l_c, and for all cells the UMAP colored by cell type,
log RNA depth and log l_c and once per donor, inner and training (the inner donors' cells drawn at the training sample's
rate); and for every fold run, each dimension's share of its variance within cell type that lies between the inner donors
(m_p, m_q and the null, pooled over types), above each inner donor's mean m_q - m_p along it, measured and null. The
figures' titles name the model as --name gives it (the run by default).
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
from synatlas import cvae, io  # noqa: E402
from synatlas.splits import inner_masks  # noqa: E402
import train_cvae as T  # noqa: E402

COLORS = ["#E69F00", "#56B4E9", "#009E73", "#CC79A7"]          # Okabe-Ito, distinguishable with color vision deficiency
DONOR_COLORS = ["#000000", "#E69F00", "#56B4E9", "#009E73", "#0072B2", "#D55E00", "#CC79A7"]   # Okabe-Ito without yellow
BARS = [("mp", "prior mean, RNA alone", "#E69F00"), ("mq", "encoder mean, RNA and protein", "#0072B2"),
        ("mq_null", "null: encoder mean on the model's own counts", "#A6A6A6")]
TYPE_COLORS = DONOR_COLORS[1:]                                  # the cell types in alphabetical order
BLUES = ["#DCE9F5", "#6BAED6", "#2171B5", "#08306B"]
SCALES = [("log_depth", "RNA depth", "RNA depth, counts on the panel (log scale)", [100, 200, 500, 1000, 2000, 5000, 10000]),
          ("log_ell", "ℓ", "depth factor ℓ (log scale)", [0.25, 0.5, 1, 2, 4])]
INK, GRAY = "#1A1A1A", "#BDBDBD"
CAPTION =("Each fold's model has its own z axes, and donor separation is expected to some degree from biology and depth; "
           "the donor shares against the null are the reference.")


def between_share(z, groups):
    """The share of z's total variance (summed over dimensions) between the groups' means."""
    total = float(((z - z.mean(0)) ** 2).sum())
    means = pd.DataFrame(z).groupby(np.asarray(groups)).transform("mean").to_numpy()
    return float(((means - z.mean(0)) ** 2).sum()) / total if total > 0 else np.nan


def chance_share(groups):
    """A random grouping's expected share of the variance between group means: (groups - 1) / (cells - 1)."""
    g = np.asarray(groups)
    return (len(set(g)) - 1) / (len(g) - 1)


def latent(model, data, idx, theta, gen, rng, log_gamma=None):
    """m_p, m_q, the null's m_q, and the decoded x at m_p and at m_q, for the cells idx; log_gamma, with the per sample
    term, each cell's log gamma for the null's counts."""
    import torch
    out = {k: [] for k in ("mp", "mq", "mq_null", "xp", "xq")}
    with torch.no_grad():
        start = 0
        for b in cvae.batches(idx, 2048):
            u, a, ell, pool = data.get(b)
            mu_p, ls_p = model.prior(model.summary(u))
            mu_q, _ = model.posterior(u, torch.log1p(a / ell[:, None]))
            z1 = mu_p + torch.exp(ls_p) * torch.randn(tuple(mu_p.shape), generator=gen)
            g = None if log_gamma is None else torch.from_numpy(np.ascontiguousarray(log_gamma[start:start + len(b)]))
            start += len(b)
            mean = model.mean(model.decode(z1), ell, pool, g).numpy().astype(np.float64)
            a1 = rng.negative_binomial(theta[None] * np.ones_like(mean), theta[None] / (theta[None] + mean)).astype(np.float32)
            mu_q1, _ = model.posterior(u, torch.log1p(torch.from_numpy(a1) / ell[:, None]))
            for k, v in (("mp", mu_p), ("mq", mu_q), ("mq_null", mu_q1), ("xp", model.decode(mu_p)), ("xq", model.decode(mu_q))):
                out[k].append(v.numpy().astype(np.float64))
    return {k: np.concatenate(v) for k, v in out.items()}


def r2_on(y, x):
    """The share of y's total variance (summed over its columns) that a straight line in x explains."""
    X = np.column_stack([np.ones(len(x)), x])
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    total = float(((y - y.mean(0)) ** 2).sum())
    return 1 - float(((y - X @ beta) ** 2).sum()) / total if total > 0 else np.nan


def cells(t, start=True):
    """The cells of type t in a title ('T cells', 'myeloid cells' within a sentence); t None is all cells."""
    s = "all cells" if t is None else (t + "s" if t.endswith(" cell") else t + " cells")
    s = s if s[:2].isupper() else s[0].lower() + s[1:]
    return s[0].upper() + s[1:] if start else s


def slug(t):
    return t.lower().replace(" ", "_") if t else "all_cells"


def embed(row, t, cache):
    """The cells of type t in a fold's row (every cell for t None, its types embedded together), and PCA and UMAP of their
    m_p and m_q stacked (m_p's cells first), fitted once per fold and type and reused by every figure."""
    if (row["fold"], t) not in cache:
        from sklearn.decomposition import PCA
        sys.modules["tensorflow"] = None                 # umap's optional TensorFlow import hangs on this Mac
        import umap
        m = row["ct"] == t if t else np.ones(len(row["ct"]), dtype=bool)
        stacked = np.vstack([row["mp"][m], row["mq"][m]])
        cache[row["fold"], t] = (m, PCA(2, random_state=0).fit_transform(stacked),
                                 umap.UMAP(n_neighbors=30, min_dist=0.3, random_state=0).fit_transform(stacked))
    return cache[row["fold"], t]


def figures(rows, types, highlight, out, cache):
    """Per cell type, one row per fold that holds a highlighted donor among its inner donors: PCA and UMAP of m_p and m_q,
    fitted on both together, over that fold's inner validation cells and its sample of training cells; each highlighted
    donor is drawn in its own color in the fold where it is an inner donor, every other cell in gray."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    color = dict(zip(highlight, COLORS))
    for t in types:
        fig, axes = plt.subplots(len(rows), 4, figsize=(18, 4.4 * len(rows)), facecolor="white", squeeze=False)
        handles = {}
        for r, row in enumerate(rows):
            m, pca, um = embed(row, t, cache)
            n = int(m.sum())
            d = row["donor"][m]
            mine = [dn for dn in row["inner_flagged"] if (d == dn).any()]
            panels = [(pca[:n], "Prior mean, RNA alone: PCA"), (pca[n:], "Encoder mean, RNA and protein: PCA"),
                      (um[:n], "Prior mean, RNA alone: UMAP"), (um[n:], "Encoder mean, RNA and protein: UMAP")]
            for c, (part, label) in enumerate(panels):
                ax = axes[r, c]
                grey = ~np.isin(d, mine)
                ax.scatter(part[grey, 0], part[grey, 1], s=2, c="#BDBDBD", alpha=0.35, linewidths=0, rasterized=True)
                for dn in mine:
                    h = d == dn
                    sc = ax.scatter(part[h, 0], part[h, 1], s=9, c=color[dn], linewidths=0.3, edgecolors="white")
                    handles[dn] = (sc, f"{dn} (inner in fold {row['fold']}, {int(h.sum())} cells)")
                if r == 0:
                    ax.set_title(label, fontsize=11, loc="left")
                ax.set_xticks([]), ax.set_yticks([])
                for side in ("top", "right"):
                    ax.spines[side].set_visible(False)
            axes[r, 0].set_ylabel(f"fold {row['fold']}: {', '.join(mine)} inner", fontsize=11)
        order = [dn for dn in highlight if dn in handles]
        hs = [handles[dn][0] for dn in order] + [plt.Line2D([], [], marker="o", ls="", color="#BDBDBD", markersize=4)]
        ls = [handles[dn][1] for dn in order] + ["the fold's other inner donors and a sample of its training cells"]
        fig.legend(hs, ls, loc="upper center", ncol=3, frameon=False, fontsize=9.5, markerscale=1.6, bbox_to_anchor=(0.5, 0.965))
        fig.suptitle(f"{cells(t)}: the latent z from RNA alone and from RNA and protein ({rows[0]['name']}), each highlighted "
                     f"donor in the fold where it is an inner donor", fontsize=12, x=0.01, ha="left", y=0.998)
        fig.tight_layout(rect=(0, 0, 1, 0.92))
        path = os.path.join(out, f"z_donors_{slug(t)}.png")
        fig.savefig(path, dpi=140)
        plt.close(fig)
        print(f"wrote {path}")


def ordered(donors, shift):
    """Donors in order of their mean PIT shift, largest first; any without one last, by name."""
    return sorted(donors, key=lambda d: (d not in shift, -shift.get(d, 0.0), d))


def tag(d, shift, highlight):
    return f"{d}{' *' if d in highlight else ''}" + (f"   PIT shift {shift[d]:+.2f}" if d in shift else "")


def header(fig, lines, room=0.0):
    """The title lines and the caption at the top of fig, in near black; returns the figure fraction left under them, less
    room (inches) for the titles of the top row of panels."""
    h = fig.get_figheight()
    y = 1 - 0.12 / h
    for i, text in enumerate(list(lines) + [CAPTION]):
        size = 12.5 if i == 0 else 10.5
        fig.text(0.012, y, text, ha="left", va="top", fontsize=size, color=INK)
        y -= size / 72 * 1.5 / h
    return y - (0.12 + room) / h


def frame(ax, emb):
    """An embedding's panel on the limits of the whole embedding, so that its m_p and m_q halves share axes; no ticks."""
    lo, hi = emb.min(0), emb.max(0)
    pad = 0.03 * (hi - lo)
    ax.set_xlim(lo[0] - pad[0], hi[0] + pad[0])
    ax.set_ylim(lo[1] - pad[1], hi[1] + pad[1])
    ax.set_xticks([]), ax.set_yticks([])
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def save(fig, out, name):
    import matplotlib.pyplot as plt
    path = os.path.join(out, name)
    fig.savefig(path, dpi=140, facecolor="white")
    plt.close(fig)
    print(f"wrote {path}")


def type_labels(ax, part, ct, size):
    """Each cell type's name on the cell of the type nearest its cells' median, in one half of an embedding of all cells
    (after frame); a name is kept inside the panel, and one that would cover a name already placed moves down a line."""
    from matplotlib import patheffects
    box, fig = ax.get_position(), ax.get_figure()
    placed = []
    for t in sorted(set(ct)):
        p = part[ct == t]
        x, y = ax.transLimits.transform(p[np.argmin(((p - np.median(p, 0)) ** 2).sum(1))])
        w = len(t) * size * 0.62 / 72 / (box.width * fig.get_figwidth())          # the name's size in axes fractions
        h = size * 1.4 / 72 / (box.height * fig.get_figheight())
        x0 = min(max(x - w / 2, 0.0), 1 - w)
        for _ in range(len(placed) + 1):
            if not any(abs(y - b) < h and x0 < a + c and a < x0 + w for a, b, c in placed):
                break
            y -= h
        placed.append((x0, y, w))
        ax.text(x0, y, t, transform=ax.transAxes, fontsize=size, color=INK, ha="left", va="center", fontweight="bold",
                path_effects=[patheffects.withStroke(linewidth=2.5, foreground="white")])


def donor_views(rows, types, shift, highlight, out, cache):
    """Per cell type (None: all cells, embedded together), one row per fold in rows: PCA and UMAP of m_p and m_q (embed),
    each of the fold's inner donors in its own color, in order of mean PIT shift, over the fold's sample of training cells
    in gray."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    for t in types:
        fig, axes = plt.subplots(len(rows), 4, figsize=(20, 4.2 * len(rows) + 1.0), facecolor="white", squeeze=False)
        for r, row in enumerate(rows):
            m, pca, um = embed(row, t, cache)
            n = int(m.sum())
            d, inner = row["donor"][m], row["inner"][m]
            order = ordered(row["inner_donors"], shift)
            color = dict(zip(order, DONOR_COLORS))
            draw = np.random.default_rng(0).permutation(np.flatnonzero(inner))
            panels = [(pca, 0, "Prior mean, RNA alone: PCA"), (pca, 1, "Encoder mean, RNA and protein: PCA"),
                      (um, 0, "Prior mean, RNA alone: UMAP"), (um, 1, "Encoder mean, RNA and protein: UMAP")]
            for c, (emb, half, label) in enumerate(panels):
                ax, part = axes[r, c], emb[half * n:(half + 1) * n]
                ax.scatter(part[~inner, 0], part[~inner, 1], s=2, c=GRAY, alpha=0.35, linewidths=0, rasterized=True)
                ax.scatter(part[draw, 0], part[draw, 1], s=4, c=[color[x] for x in d[draw]], alpha=0.85, linewidths=0,
                           rasterized=True)
                frame(ax, emb)
                if t is None:
                    type_labels(ax, part, row["ct"], 9)
                if r == 0:
                    ax.set_title(label, fontsize=11, loc="left", color=INK)
            axes[r, 0].set_ylabel(f"fold {row['fold']}", fontsize=11, color=INK)
            hs = [plt.Line2D([], [], marker="o", ls="", color=color[dn], markersize=6) for dn in order]
            ls = [f"{tag(dn, shift, highlight)}, {int((d == dn).sum())} cells" for dn in order]
            hs.append(plt.Line2D([], [], marker="o", ls="", color=GRAY, markersize=6))
            ls.append(f"training cells (sample), {int((~inner).sum())} cells")
            leg = axes[r, 3].legend(hs, ls, loc="center left", bbox_to_anchor=(1.03, 0.5), frameon=False, fontsize=9.5,
                                    title=f"fold {row['fold']} inner donors", title_fontsize=10, alignment="left")
            for text, dn in zip(leg.get_texts(), order):
                text.set_fontweight("bold" if dn in highlight else "normal")
        lines = [f"{cells(t)}: the latent z from RNA alone and from RNA and protein ({rows[0]['name']}), each fold's inner "
                 f"donors in their own colors over a sample of its training cells in gray",
                 "Inner donors in order of their mean PIT shift on expressed proteins (the donor's median PIT minus "
                 "0.5; positive: counts above the model's prediction); * the four largest shifts, either sign"]
        if t is None:
            lines.append("Every cell type embedded together, in each fold's own embedding; each type's name sits on its "
                         "cells' center")
        top = header(fig, lines, room=0.3)
        fig.subplots_adjust(left=0.025, right=0.80, top=top, bottom=0.01, wspace=0.06, hspace=0.08)
        save(fig, out, f"z_inner_donors_{slug(t)}.png")


def train_multiples(row, types, out, cache, min_cells, per_row=6):
    """Per cell type, the fold's UMAP (embed) once per training donor with at least min_cells cells of the type in the
    sample: a pair of small panels, m_p and m_q, the donor's cells in color over the fold's other cells of the type in gray."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    for t in types:
        m, _, um = embed(row, t, cache)
        n = int(m.sum())
        d, inner = row["donor"][m], row["inner"][m]
        count = pd.Series(d[~inner]).value_counts()
        donors = sorted(count.index[count >= min_cells])
        nr = -(-len(donors) // per_row)
        fig = plt.figure(figsize=(per_row * 2.55, 1.36 * nr + 1.0), facecolor="white")
        gs = fig.add_gridspec(nr, 3 * per_row - 1, width_ratios=([1, 1, 0.22] * per_row)[:-1], wspace=0.05, hspace=0.3)
        for i, dn in enumerate(donors):
            h = (d == dn) & ~inner
            for j in (0, 1):
                ax = fig.add_subplot(gs[i // per_row, 3 * (i % per_row) + j])
                part = um[j * n:(j + 1) * n]
                ax.scatter(part[~h, 0], part[~h, 1], s=0.5, c=GRAY, alpha=0.3, linewidths=0, rasterized=True)
                ax.scatter(part[h, 0], part[h, 1], s=1.6, c="#D55E00", linewidths=0, rasterized=True)
                frame(ax, um)
                if j == 0:
                    ax.set_title(f"{dn}, {int(count[dn])} cells", loc="left", fontsize=8, color=INK, pad=2)
        top = header(fig, [f"{cells(t)}, fold {row['fold']}: each training donor's cells in color over the fold's other "
                           f"{cells(t, False)} in gray, on the UMAP of z ({row['name']})",
                           f"In each pair, left the prior mean (RNA alone), right the encoder mean (RNA and protein); training "
                           f"donors with at least {min_cells} of these cells in the fold's sample of {row['train_n']:,} training cells"],
                     room=0.15)
        fig.subplots_adjust(left=0.01, right=0.99, top=top, bottom=0.01)
        save(fig, out, f"z_training_donors_{slug(t)}_fold{row['fold']}.png")


def all_donor_multiples(row, shift, highlight, out, cache, min_cells, per_row=8):
    """The fold's UMAP of all cells (embed with t None) as pairs of small panels, m_p and m_q: first colored by cell type,
    then once per inner donor (in order of mean PIT shift) and once per training donor with at least min_cells cells in the
    sample, the donor's cells in color over the fold's other cells in gray. Each inner donor's cells are a seeded draw at
    the training sample's rate, so that every panel shows the same share of its donor's cells."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    m, _, um = embed(row, None, cache)
    n = int(m.sum())
    d, inner, ct = row["donor"], row["inner"], row["ct"]
    rate = row["train_n"] / row["train_total"]
    rng = np.random.default_rng(0)
    order = ordered(row["inner_donors"], shift)
    count = pd.Series(d[~inner]).value_counts()
    training = sorted(count.index[count >= min_cells])
    cells_of = {}
    for dn in order:
        mine = np.flatnonzero((d == dn) & inner)
        cells_of[dn] = np.sort(rng.choice(mine, int(round(rate * len(mine))), replace=False))
    cells_of.update({dn: np.flatnonzero((d == dn) & ~inner) for dn in training})
    slots = [None] + order
    slots += [""] * (-len(slots) % per_row) + training             # the training donors start on a row of their own
    nr = -(-len(slots) // per_row)
    tc = dict(zip(sorted(set(ct)), TYPE_COLORS))
    fig = plt.figure(figsize=(per_row * 2.55, 1.36 * nr + 1.3), facecolor="white")
    gs = fig.add_gridspec(nr, 3 * per_row - 1, width_ratios=([1, 1, 0.22] * per_row)[:-1], wspace=0.05, hspace=0.3)
    for i, dn in enumerate(slots):
        if dn == "":
            continue
        h = np.zeros(n, dtype=bool)
        if dn is not None:
            h[cells_of[dn]] = True
        for j in (0, 1):
            ax = fig.add_subplot(gs[i // per_row, 3 * (i % per_row) + j])
            part = um[j * n:(j + 1) * n]
            if dn is None:
                draw = np.random.default_rng(0).permutation(n)
                ax.scatter(part[draw, 0], part[draw, 1], s=0.5, c=[tc[x] for x in ct[draw]], linewidths=0, rasterized=True)
                frame(ax, um)
                type_labels(ax, part, ct, 5.5)
            else:
                ax.scatter(part[~h, 0], part[~h, 1], s=0.5, c=GRAY, alpha=0.3, linewidths=0, rasterized=True)
                ax.scatter(part[h, 0], part[h, 1], s=1.6, c="#D55E00", linewidths=0, rasterized=True)
                frame(ax, um)
            if j == 0:
                if dn is None:
                    title = "cell types"
                elif dn in order:
                    title = f"{dn}{' *' if dn in highlight else ''}, {int(h.sum())} of {int(((d == dn) & inner).sum()):,} cells"
                else:
                    title = f"{dn}, {int(h.sum())} cells"
                ax.set_title(title, loc="left", fontsize=8, color=INK, pad=2,
                             fontweight="bold" if dn in order and dn in highlight else "normal")
    top = header(fig, [f"All cells, fold {row['fold']}: each donor's cells in color over the fold's other cells in gray, on "
                       f"the UMAP of z with every cell type embedded together ({row['name']})",
                       f"In each pair, left the prior mean (RNA alone), right the encoder mean (RNA and protein). First row: "
                       f"the cell types, then the fold's {len(order)} inner donors in order of their mean PIT shift (* the four "
                       f"largest shifts).",
                       f"Each inner donor's cells are drawn at the training sample's rate (1 in {1 / rate:.1f}), so every panel "
                       f"shows the same share of its donor's cells. Below: the training donors with at least {min_cells} cells "
                       f"in the fold's sample of {row['train_n']:,} training cells."], room=0.15)
    fig.subplots_adjust(left=0.01, right=0.99, top=top, bottom=0.01)
    save(fig, out, f"z_all_donors_all_cells_fold{row['fold']}.png")


def log_colorbar(fig, sc, cax, lo, hi, ticks, label):
    """A colorbar for a log scale, its ticks labeled in the original units."""
    cb = fig.colorbar(sc, cax=cax, extend="both")
    shown = [x for x in ticks if lo <= np.log(x) <= hi]
    cb.set_ticks(np.log(shown))
    cb.set_ticklabels([f"{x:g}" for x in shown])
    cb.set_label(label, color=INK)


def depth_views(row, types, out, cache):
    """The fold's UMAP (embed) of each cell type's m_p and m_q, colored by the cell's log RNA depth (its counts on the panel)
    and by its log l_c, each color scale from the 1st to the 99th percentile of the cells shown."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("blues", BLUES)
    sel = np.isin(row["ct"], types)
    fig = plt.figure(figsize=(19, 5.2 * len(types)), facecolor="white")
    gs = fig.add_gridspec(len(types), 7, width_ratios=[1, 1, 0.05, 0.3, 1, 1, 0.05], wspace=0.06, hspace=0.12)
    for r, t in enumerate(types):
        m, _, um = embed(row, t, cache)
        n = int(m.sum())
        draw = np.random.default_rng(0).permutation(n)
        for b, (key, short, label, ticks) in enumerate(SCALES):
            lo, hi = np.percentile(row[key][sel], [1, 99])
            v = row[key][m]
            for j, name in enumerate(("prior mean, RNA alone", "encoder mean, RNA and protein")):
                ax = fig.add_subplot(gs[r, 4 * b + j])
                part = um[j * n:(j + 1) * n]
                sc = ax.scatter(part[draw, 0], part[draw, 1], s=2.5, c=v[draw], cmap=cmap, vmin=lo, vmax=hi, linewidths=0,
                                rasterized=True)
                frame(ax, um)
                ax.set_title(f"{t}, {name}: {short}", fontsize=10.5, loc="left", color=INK)
            log_colorbar(fig, sc, fig.add_subplot(gs[r, 4 * b + 2]), lo, hi, ticks, label)
    top = header(fig, [f"Fold {row['fold']}: the UMAP of z for each cell type, embedded on its own (the fold's inner donors and "
                       f"its training sample, {row['name']}), colored by RNA depth and by the depth factor ℓ",
                       "RNA depth: the cell's counts on the panel genes, which the RNA network reads without library size "
                       "normalization; ℓ: the cell's antibody depth factor; colors from the 1st to the 99th percentile"], room=0.3)
    fig.subplots_adjust(left=0.01, right=0.97, top=top, bottom=0.01)
    save(fig, out, f"z_depth_fold{row['fold']}.png")


def all_cells_view(row, out, cache):
    """The fold's UMAP of all cells' m_p and m_q, every type embedded together (embed with t None), colored by cell type, by
    log RNA depth and by log l_c, each color scale from the 1st to the 99th percentile of the cells shown."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("blues", BLUES)
    m, _, um = embed(row, None, cache)
    n = int(m.sum())
    ct = row["ct"]
    types = sorted(set(ct))
    tc = dict(zip(types, TYPE_COLORS))
    draw = np.random.default_rng(0).permutation(n)
    halves = ("Prior mean, RNA alone", "Encoder mean, RNA and protein")
    fig = plt.figure(figsize=(15.5, 19.6), facecolor="white")
    gs = fig.add_gridspec(3, 3, width_ratios=[1, 1, 0.04], wspace=0.06, hspace=0.1)
    for j, name in enumerate(halves):
        ax = fig.add_subplot(gs[0, j])
        part = um[j * n:(j + 1) * n]
        ax.scatter(part[draw, 0], part[draw, 1], s=1.5, c=[tc[x] for x in ct[draw]], linewidths=0, rasterized=True)
        frame(ax, um)
        type_labels(ax, part, ct, 9.5)
        ax.set_title(f"{name}: cell type", fontsize=10.5, loc="left", color=INK)
    hs = [plt.Line2D([], [], marker="o", ls="", color=tc[t], markersize=6) for t in types]
    ax.legend(hs, [f"{t}, {int((ct == t).sum()):,} cells" for t in types], loc="upper left", bbox_to_anchor=(1.02, 1.0),
              frameon=False, fontsize=9.5)
    for r, (key, short, label, ticks) in enumerate(SCALES, start=1):
        lo, hi = np.percentile(row[key], [1, 99])
        for j, name in enumerate(halves):
            ax = fig.add_subplot(gs[r, j])
            part = um[j * n:(j + 1) * n]
            sc = ax.scatter(part[draw, 0], part[draw, 1], s=1.5, c=row[key][draw], cmap=cmap, vmin=lo, vmax=hi, linewidths=0,
                            rasterized=True)
            frame(ax, um)
            ax.set_title(f"{name}: {short}", fontsize=10.5, loc="left", color=INK)
        log_colorbar(fig, sc, fig.add_subplot(gs[r, 2]), lo, hi, ticks, label)
    top = header(fig, [f"All cells, fold {row['fold']}: the UMAP of z with every cell type embedded together ({row['name']})",
                       "The fold's inner donors and its training sample, colored by cell type, by RNA depth and by the depth "
                       "factor ℓ; each type's name sits on its cells' center",
                       "RNA depth: the cell's counts on the panel genes, which the RNA network reads without library size "
                       "normalization; ℓ: the cell's antibody depth factor",
                       "Colors from the 1st to the 99th percentile of the cells shown"], room=0.3)
    fig.subplots_adjust(left=0.01, right=0.87, top=top, bottom=0.01)
    save(fig, out, f"z_all_cells_fold{row['fold']}.png")


def per_dimension(z, ct, dn, min_cells):
    """Per dimension of z, the share of its variance within cell type that lies between donors, pooled over the types with
    at least two donors of min_cells cells of the type; and a random grouping's expected share from the same variances."""
    between, total, chance = (np.zeros(z.shape[1]) for _ in range(3))
    for t in sorted(set(ct)):
        m = ct == t
        size = pd.Series(dn[m]).map(pd.Series(dn[m]).value_counts()).to_numpy()
        keep = size >= min_cells
        g = dn[m][keep]
        if len(set(g)) < 2:
            continue
        x = z[m][keep] - z[m][keep].mean(0)
        ss = (x ** 2).sum(0)
        between += (pd.DataFrame(x).groupby(g).transform("mean").to_numpy() ** 2).sum(0)
        total += ss
        chance += (len(set(g)) - 1) / (len(g) - 1) * ss
    return between / total, chance / total


def dimension_views(rows, shift, highlight, out, min_cells):
    """Per fold: each dimension's donor share (per_dimension) for m_p, m_q and the null over the inner validation cells, with
    a random grouping's share, dimensions in order of m_q's share; under it each inner donor's mean m_q - m_p along each
    dimension and the null's, donors in order of mean PIT shift, on one color scale for all folds. Writes both tables, the
    shares for the training sample too."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("purple_green", ["#762A83", "#C2A5CF", "#F2F2F2", "#A6DBA0", "#1B7837"])
    shares, heat = [], []
    for row in rows:
        dims = np.arange(1, row["mp"].shape[1] + 1)
        for name, sel in (("inner validation cells", row["inner"]), ("training cells (sample)", ~row["inner"])):
            res = {v: per_dimension(row[v][sel], row["ct"][sel], row["donor"][sel], min_cells) for v in ("mp", "mq", "mq_null")}
            shares.append(pd.DataFrame({"fold": row["fold"], "cells": name, "dimension": dims,
                                        **{f"share {v}": res[v][0] for v in res},
                                        **{f"random grouping {v}": res[v][1] for v in res}}))
        sel = row["inner"]
        diff = {v: pd.DataFrame(row[v][sel] - row["mp"][sel], columns=dims).groupby(row["donor"][sel]).mean() for v in ("mq", "mq_null")}
        for dn in diff["mq"].index:
            heat.append(pd.DataFrame({"fold": row["fold"], "donor": dn, "dimension": dims, "mean mq - mp": diff["mq"].loc[dn].to_numpy(),
                                      "null mean mq - mp": diff["mq_null"].loc[dn].to_numpy()}))
    shares, heat = pd.concat(shares, ignore_index=True), pd.concat(heat, ignore_index=True)
    shares.to_csv(os.path.join(out, "donor_share_by_dimension.csv"), index=False)
    heat.to_csv(os.path.join(out, "donors_by_dimension.csv"), index=False)
    vmax = float(np.percentile(np.abs(heat[["mean mq - mp", "null mean mq - mp"]].to_numpy()), 99))
    print(f"\nper dimension, inner validation cells (heatmap colors saturate at |{vmax:.3f}|, the 99th percentile; largest "
          f"{heat[['mean mq - mp', 'null mean mq - mp']].abs().to_numpy().max():.3f})")
    for row in rows:
        k = row["fold"]
        s = shares[(shares.fold == k) & (shares.cells == "inner validation cells")].set_index("dimension")
        dims = s["share mq"].sort_values(ascending=False).index.to_numpy()
        top = s.loc[dims[0]]
        print(f"  fold {k}: m_q's share above the null's on {int((s['share mq'] > s['share mq_null']).sum())} of {len(s)} "
              f"dimensions, m_p's on {int((s['share mp'] > s['share mq_null']).sum())}; largest m_q share {top['share mq']:.3f} "
              f"on dimension {dims[0]} (m_p {top['share mp']:.3f}, null {top['share mq_null']:.3f}, random "
              f"{top['random grouping mq']:.4f})")
        order = ordered(row["inner_donors"], shift)
        h = heat[heat.fold == k]
        x, hr = np.arange(len(dims)), 0.34 * len(order)
        fig = plt.figure(figsize=(14, 3.0 + 2 * hr + 2.9), facecolor="white")
        gs = fig.add_gridspec(3, 2, height_ratios=[3.0, hr, hr], width_ratios=[1, 0.012], hspace=0.42, wspace=0.02)
        ax = fig.add_subplot(gs[0, 0])
        for i, (v, label, color) in enumerate(BARS):
            ax.bar(x + (i - 1) * 0.28, s.loc[dims, f"share {v}"].to_numpy(), width=0.28, color=color, edgecolor="white",
                   linewidth=0.5, label=label)
        ax.hlines(s.loc[dims, "random grouping mq"].to_numpy(), x - 0.44, x + 0.44, colors=INK, linestyles=(0, (2, 1.5)),
                  linewidth=0.9, label=f"random grouping, about {s['random grouping mq'].median():.3f}")
        ax.set_xlim(-0.5, len(dims) - 0.5)
        ax.set_xticks(x)
        ax.set_xticklabels(dims, fontsize=8.5)
        ax.set_ylabel("share between donors", color=INK)
        ax.grid(axis="y", color="#E6E6E6", linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        hs, ls = ax.get_legend_handles_labels()
        ax.legend(hs[1:] + hs[:1], ls[1:] + ls[:1], ncol=4, loc="lower left", bbox_to_anchor=(0, 1.0), frameon=False, fontsize=9.5)
        for r, (col, label) in enumerate((("mean mq - mp", "Measured: each inner donor's mean of the encoder mean minus the prior mean"),
                                          ("null mean mq - mp", "Null: the same, with the encoder reading the model's own counts"))):
            ax2 = fig.add_subplot(gs[1 + r, 0])
            grid = h.pivot(index="donor", columns="dimension", values=col).reindex(index=order, columns=dims).to_numpy()
            im = ax2.imshow(grid, aspect="auto", cmap=cmap, vmin=-vmax, vmax=vmax, interpolation="nearest",
                            extent=(-0.5, len(dims) - 0.5, len(order) - 0.5, -0.5))
            ax2.set_yticks(range(len(order)))
            ax2.set_yticklabels([tag(dn, shift, highlight).replace("   PIT shift ", "  ") for dn in order], fontsize=9)
            for text, dn in zip(ax2.get_yticklabels(), order):
                text.set_fontweight("bold" if dn in highlight else "normal")
            ax2.set_xticks(x)
            ax2.set_xticklabels(dims, fontsize=8.5)
            ax2.set_xticks(np.arange(-0.5, len(dims)), minor=True)
            ax2.set_yticks(np.arange(-0.5, len(order)), minor=True)
            ax2.grid(which="minor", color="white", linewidth=1.2)
            ax2.tick_params(which="minor", length=0)
            for sp in ax2.spines.values():
                sp.set_visible(False)
            ax2.set_title(label, loc="left", fontsize=10.5, color=INK)
            ax2.set_ylabel("inner donor, PIT shift", fontsize=9.5, color=INK)
        ax2.set_xlabel("z dimension of this fold's model, in order of the encoder mean's donor share", color=INK)
        cb = fig.colorbar(im, cax=fig.add_subplot(gs[1:, 1]), extend="both")
        cb.set_label("mean shift along the dimension (z units)", color=INK)
        top = header(fig, [f"Fold {k}: each dimension of z among the fold's {len(order)} inner donors ({row['name']})",
                           "Top: the share of each dimension's variance within cell type that lies between the inner donors "
                           f"(cells of donors with at least {min_cells} of the type, pooled over types)",
                           "Bottom: donors in order of their mean PIT shift on expressed proteins (median PIT minus 0.5); "
                           "* the four largest shifts, either sign"])
        fig.subplots_adjust(left=0.13, right=0.94, top=top - 0.035, bottom=0.07)
        save(fig, out, f"z_dimensions_fold{k}.png")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", required=True)
    ap.add_argument("--scheme", default="donor_k5")
    ap.add_argument("--run", required=True)
    ap.add_argument("--folds", type=int, nargs="+", default=[0])
    ap.add_argument("--train-cells", type=int, default=30000, help="seeded sample of the fold's training cells")
    ap.add_argument("--min-cells", type=int, default=20)
    ap.add_argument("--donors", default="", help="phase1/calibration_probe.py's donors.csv (mean_shift, median_log_ell) "
                                                 "or phase1/inner_checks.py's donors_inner.csv (mean_shift)")
    ap.add_argument("--highlight", nargs="*", default=["300-0221", "301-1468", "300-2660", "300-0469"])
    ap.add_argument("--figures", action="store_true")
    ap.add_argument("--views", action="store_true", help="the inner donor, training donor, depth and dimension views")
    ap.add_argument("--view-fold", type=int, default=None, help="the fold of the training donor and depth views")
    ap.add_argument("--types", nargs="*", default=None, help="the cell types of the per type figures (default: every type)")
    ap.add_argument("--name", default="", help="the model's name in the figures' titles (default: the run)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    import torch
    torch.set_float32_matmul_precision("high")
    os.makedirs(args.out, exist_ok=True)
    calib = pd.read_csv(os.path.join(os.path.dirname(HERE), "results", "phase1_cvae", f"inner_{args.run}", "calibration_inner.csv"))
    expressed = calib.pivot(index="cell_type", columns="protein", values="expressed_in_type")
    per_donor, shares, rows = [], [], []
    for k in args.folds:
        model, ck = cvae.load(os.path.join(args.work, f"{args.scheme}_{args.run}", f"fold{k}", "model.pt"))
        model.eval()
        split = ck["args"].get("inner_split") or ""
        if split and not os.path.exists(split):
            split = io.in_work(os.path.basename(split), args.work)
        a, proteins, genes, inner, ell, _, pools, pool = T.load_inputs(args.work, args.scheme, split, k, "fixed")
        data = cvae.Data(a.X.tocsr().astype(np.float32), a.obsm["protein_counts"][proteins].to_numpy(dtype=np.float32),
                         ell, pool, torch.device("cpu"), on_device=False)
        data.ell = T.fold_depth(args.work, args.scheme, k, a.obs_names.astype(str), split).astype(np.float32)
        ct_all, donor_all = a.obs["cell_type"].astype(str).to_numpy(), a.obs["donor"].astype(str).to_numpy()
        log_depth = np.log(np.maximum(np.asarray(a.X.sum(1)).ravel(), 1))            # RNA counts per cell on the panel
        tr, va, te = inner_masks(a.obs["sample"], inner, k)
        seed = int(ck["args"].get("seed", 0))
        rng = np.random.default_rng([seed, 7000 + k])
        tr_idx = np.sort(rng.choice(np.flatnonzero(tr), min(args.train_cells, int(tr.sum())), replace=False))
        groups = {"inner validation cells": np.flatnonzero(va), "training cells (sample)": tr_idx}
        theta = model.theta().detach().numpy().astype(np.float64)
        gen = torch.Generator().manual_seed(seed + 61)
        lg = {}
        if model.n_samples:              # the per sample term: a new sample draws one log gamma, a training one keeps its own
            sample_all = a.obs["sample"].astype(str).to_numpy()
            lg["inner validation cells"] = cvae.draw_log_gamma(model, sample_all[groups["inner validation cells"]], seed + 62)
            fitted = pd.Series(model.sample_log_gamma().detach().numpy(), index=ck["samples"])
            lg["training cells (sample)"] = fitted.reindex(sample_all[tr_idx]).to_numpy(dtype=np.float32)
        lat = {name: latent(model, data, idx, theta, gen, rng, lg.get(name)) for name, idx in groups.items()}
        for name in ("inner validation cells", "training cells (sample)"):
            idx = groups[name]
            ct, dn = ct_all[idx], donor_all[idx]
            for t in sorted(set(ct)):
                m = ct == t
                size = pd.Series(dn[m]).map(pd.Series(dn[m]).value_counts()).to_numpy()
                keep = size >= args.min_cells
                if len(set(dn[m][keep])) < 2:
                    continue
                g = dn[m][keep]
                mp, ld = lat[name]["mp"][m][keep], log_depth[idx][m][keep]
                dm = pd.DataFrame(mp).groupby(g).mean()
                dd = pd.Series(ld).groupby(g).median().reindex(dm.index)
                shares.append({"fold": k, "cells": name, "cell_type": t, "donors": len(set(g)), "n": int(keep.sum()),
                               **{f"share {v}": between_share(lat[name][v][m][keep], g) for v in ("mp", "mq", "mq_null")},
                               "share, random grouping": chance_share(g),
                               "mp on log RNA depth, cells": r2_on(mp, ld),
                               "donor mean mp on donor median log RNA depth": r2_on(dm.to_numpy(), dd.to_numpy()),
                               "same, chance 1/(donors - 1)": 1 / (len(dm) - 1)})
        # per inner donor: the norm of its mean m_q - m_p (and the null's), and the decoded log ratio on expressed proteins
        L = lat["inner validation cells"]
        idx = groups["inner validation cells"]
        ct, dn = ct_all[idx], donor_all[idx]
        e = expressed.reindex(index=ct, columns=proteins).to_numpy(dtype=bool)
        logratio = np.where(e, np.log(np.maximum(L["xq"], 1e-6) / np.maximum(L["xp"], 1e-6)), np.nan)
        cell_lr = np.nanmean(logratio, 1)
        for d in sorted(set(dn)):
            m = dn == d
            per_donor.append({"fold": k, "donor": d, "inner_cells": int(m.sum()),
                              "norm_mean_mq_minus_mp": float(np.linalg.norm((L["mq"][m] - L["mp"][m]).mean(0))),
                              "norm_null": float(np.linalg.norm((L["mq_null"][m] - L["mp"][m]).mean(0))),
                              "decoded_log_ratio_expressed": float(np.nanmean(cell_lr[m]))})
        flagged = [d_ for d_ in args.highlight if d_ in set(donor_all[groups["inner validation cells"]])]
        if args.figures or args.views:
            both = np.concatenate([groups["inner validation cells"], groups["training cells (sample)"]])
            rows.append({"fold": k, "name": args.name or args.run, "inner_flagged": flagged, "ct": ct_all[both],
                         "donor": donor_all[both],
                         "inner": np.arange(len(both)) < len(groups["inner validation cells"]), "train_n": len(tr_idx),
                         "train_total": int(tr.sum()), "inner_donors": sorted(set(donor_all[groups["inner validation cells"]])),
                         "log_depth": log_depth[both], "log_ell": np.log(data.ell[both]).astype(np.float64),
                         **{v: np.vstack([lat["inner validation cells"][v], lat["training cells (sample)"][v]])
                            for v in ("mp", "mq", "mq_null")}})
    cache, shown = {}, [r for r in rows if r["inner_flagged"]]
    types = (args.types or sorted(set(np.concatenate([r["ct"] for r in rows])))) if rows else []
    if args.figures and shown:
        figures(shown, types, args.highlight, args.out, cache)
    if args.views:
        shift = pd.read_csv(args.donors, index_col=0).mean_shift.to_dict() if args.donors else {}
        if shown:
            donor_views(shown, types, shift, args.highlight, args.out, cache)
        donor_views(rows, [None], shift, args.highlight, args.out, cache)
        one = next((r for r in rows if r["fold"] == args.view_fold), (shown or rows)[0])
        train_multiples(one, types, args.out, cache, args.min_cells)
        depth_views(one, types, args.out, cache)
        all_cells_view(one, args.out, cache)
        all_donor_multiples(one, shift, args.highlight, args.out, cache, args.min_cells)
        dimension_views(rows, shift, args.highlight, args.out, args.min_cells)
    s = pd.DataFrame(shares)
    s.to_csv(os.path.join(args.out, "donor_share_of_z.csv"), index=False)
    print("\nshare of z's total variance between donors, per cell type (m_p: RNA alone; m_q: RNA and protein; null: m_q on the "
          "model's own counts)")
    print(s.round(3).to_string(index=False))
    pdn = pd.DataFrame(per_donor)
    pdn.to_csv(os.path.join(args.out, "donors_z.csv"), index=False)
    if args.donors:
        from scipy.stats import spearmanr
        dd = pd.read_csv(args.donors, index_col=0)
        g = pdn.groupby("donor")[["norm_mean_mq_minus_mp", "norm_null", "decoded_log_ratio_expressed"]].mean().join(
            dd[[c for c in ("mean_shift", "median_log_ell") if c in dd]], how="inner")     # donors_inner.csv: no log l
        print(f"\nper inner donor ({len(g)} donors, folds {args.folds}): Spearman correlations")
        for col in ("norm_mean_mq_minus_mp", "decoded_log_ratio_expressed"):
            print(f"  {col}: with the mean PIT shift {spearmanr(g[col], g.mean_shift).statistic:.3f}, "
                  f"with |mean shift| {spearmanr(g[col], g.mean_shift.abs()).statistic:.3f}"
                  + (f", with median log l {spearmanr(g[col], g.median_log_ell).statistic:.3f}" if "median_log_ell" in g else ""))
        print(f"  norm of the mean m_q - m_p against the null's: median {g.norm_mean_mq_minus_mp.median():.3f} against "
              f"{g.norm_null.median():.3f}")
        show = [d for d in args.highlight if d in g.index]
        print(g.loc[show].round(3).to_string())
        g.to_csv(os.path.join(args.out, "donors_z_with_shift.csv"))


if __name__ == "__main__":
    main()
