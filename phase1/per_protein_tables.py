"""Step 3 of the per protein work: the tables and figures of the rule recorded in results/phase1_cvae/README.md
(2026-12-02), made on the Mac from Alpine's committed outputs. Nothing is trained, predicted or scored here: every
Spearman and donor interval is read from the comparisons stage A's scoring jobs wrote on Alpine (phase1/evaluate.py,
2026-11-13), and each pair's reliability, ceiling and group from the reliability job (phase1/protein_reliability.py,
job 36734622).

At full depth and thinned to each slide, within each cell type, over the held out cells:
  * the model: compare_<run>/ at full depth and compare_thin_<slide>/ thinned (method cvae);
  * phase 1's totalVI: the same folders (method totalvi; thinned, totalVI's runs thinned to the same slide);
  * inner_e1000, totalVI stopped on the same inner validation donors: compare_inner_<run>/ and
    compare_inner_thin_<slide>/ (method totalvi);
  * own gene RNA: compare_<run>/ and compare_thin_<slide>/ (method rna) and, at full depth, for the five proteins whose
    genes the Xenium panel lacks, protein_reliability/own_gene_full.csv, from AMP's full transcriptome (no interval).
Each with its interval from the same folder's bootstrap_ci.csv: the 95% percentile interval over the held out donors,
resampled within each cell type, 200 draws (evaluate.py's defaults; synatlas.metrics.donor_bootstrap).

pairs.csv, one row per cell type and protein pair (276): the flags (expressed_in_type, comet_overlap,
mostly_intracellular, own_gene_on_panel and where the own gene RNA comes from), the reliability job's floored and
plain reliability (seed 0), ceiling, stable and group, then per depth the four methods' Spearman with their intervals
and the model's Spearman as a share of the ceiling.
proteins.csv, one row per protein (46): the types where the pair is meaningful and stable and their number, and per
depth the median over those types of the model's Spearman and of its share of the ceiling, beside the model's
Spearman across all held out cells, which pools the cell types and so can sit above or below the medians within type.
Figures, for a reader new to the project (the talk figures' words and colors): the model's Spearman per cell type and
protein with the meaningful and stable pairs ("judged") outlined and the rest gray, the model minus inner_e1000 the
same way, each at the three depths, and the model's Spearman against each pair's ceiling ("the best possible"). The
tables and log.txt go to results/phase1_cvae/per_protein_<run>/, the figures to figures/per_protein_<run>/.

The checks stop the script before anything is written: each comparison holds the 276 pairs for each of its 7
methods; the model's and own gene RNA's Spearman are the same in a comparison and its inner comparison; the flags and
cell counts are the same in all six folders and, for the expressed flags and counts, in reliability.csv; own gene RNA
is missing at full depth exactly for the five proteins off the panel and the two isoforms, and own_gene_full.csv
fills the five.

    python phase1/per_protein_tables.py     # results/phase1_cvae/per_protein_<run>/ and figures/per_protein_<run>/
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
KEY = ["cell_type", "protein"]
FLAGS = ["expressed_in_type", "comet_overlap", "mostly_intracellular"]
METHODS = 7                                             # cvae, totalvi, rna and the four other baselines
GROUPS = ["meaningful and stable", "expressed, not stable", "stable, not expressed", "neither"]
MS = GROUPS[0]
# The figures are for a reader new to the project, in the talk figures' words and colors (figures/talk_figures.py):
# the model green and the pairs the rule doesn't judge light gray. Where totalVI does better, purple (ColorBrewer
# PRGn's), which stays apart from the model's green for color blind readers too (Machado 2009 in OKLab: ends 15.5
# apart or more for each kind, half tones 7.4 or more); the talk figures' raspberry would merge with it for
# deuteranopes (0.7).
INK, GREY, MUTED, GRID = "#1f2328", "#57606a", "#8c959f", "#eaeef2"
MODEL = ("#2e7a4f", "#e3f1e8")
OTHER = ("#762a83", "#b690bd")                       # where totalVI does better; its half tone
NOT_JUDGED = "#e4e7eb"
THIN_LOGS = "synatlas_p1_cvae_3561676[01]_[0-4].out"   # the model's thinned runs, as figures/talk_figures.py reads them
SLIDE_NAMES = {"100153F1S": "Xenium slide 1", "PSRGEN_051_023PA4": "Xenium slide 2"}
SHOWN = {"FR-beta": "FRβ", "CD27(LG.3A10)": "CD27", "CD38(HIT2)": "CD38", "CD45(2D1)": "CD45"}   # names on the figures
JUDGED_NOTE = ("Judged pairs: the cell type's mean measured protein is at or above the protein's mean over all cells, "
               "and the protein's split half reliability in the type is at least 0.5 (the rule of 2 December 2026 in "
               "results/phase1_cvae/README.md).")
THIN_NOTE = ("Sparser RNA: the held out donors' RNA thinned to each Xenium slide's RNA counts per cell; full depth is "
             "their RNA as measured.")
LIMIT_NOTE = ("Best possible: each cell's antibody counts are split at random into two halves; how well the halves "
              "agree within the cell type, corrected to full counts, is the protein's reliability, and its square root "
              "is the best possible Spearman ρ, an upper bound.")
TOTALVI_NOTE = "totalVI here is inner_e1000 (results/phase1_cvae/compare_inner_<run>/)."
CLONES_NOTE = "CD27, CD38 and CD45 are the antibodies CD27(LG.3A10), CD38(HIT2) and CD45(2D1)."
SOURCE = ("Made on the Mac from Alpine's committed outputs, with no new runs: stage A's comparisons of 13 November "
          "2026 and the reliability job 36734622; every number is in results/phase1_cvae/per_protein_<run>/.")
LABEL = ("Computed on the Mac from Alpine's committed outputs, with no new runs: nothing was trained, predicted or "
         "scored on the Mac. The Spearman and intervals are stage A's comparisons' (Alpine, 2026-11-13); each pair's "
         "reliability, ceiling and group the reliability job's (Alpine, 36734622).")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def depths(run, slides):
    """(name, title, comparison, inner comparison) per depth."""
    out = [("full", "Full depth", f"compare_{run}", f"compare_inner_{run}")]
    out += [(f"thin_{s}", f"Thinned to {s}", f"compare_thin_{s}", f"compare_inner_thin_{s}") for s in slides]
    return out


def read_csv(path, inputs, results):
    inputs[os.path.relpath(path, results)] = sha256(path)
    return pd.read_csv(path, float_precision="round_trip")


def method_columns(sbt, ci, m, name):
    """One method's Spearman and interval per pair, as the columns name, name_lo and name_hi."""
    s = sbt[sbt.method == m].set_index(KEY).spearman.rename(name)
    c = ci[(ci.method == m) & (ci.kind == "value")].set_index(KEY)[["ci_lo", "ci_hi"]]
    c.columns = [name + "_lo", name + "_hi"]
    if s.index.duplicated().any() or c.index.duplicated().any():
        raise SystemExit(f"duplicate pairs for {m}")
    return pd.concat([s, c.reindex(s.index)], axis=1)


def same(a, b):
    """Equal values, missing in the same places."""
    b = b.reindex(a.index)
    return bool(((a == b) | (a.isna() & b.isna())).all())


def build(results, run, slides):
    inputs, problems, notes = {}, [], []
    rel = read_csv(os.path.join(results, "protein_reliability", "reliability.csv"), inputs, results).set_index(KEY)
    own = read_csv(os.path.join(results, "protein_reliability", "own_gene_full.csv"), inputs, results).set_index(KEY)
    pairs = rel[["n_cells", "expressed_in_type", "own_gene_off_panel", "reliability_floored_seed0",
                 "reliability_plain_seed0", "ceiling", "stable", "group"]].copy()
    flags, blocks, overall = None, [], {}
    for name, _, comp, inner in depths(run, slides):
        sbt = read_csv(os.path.join(results, comp, "spearman_by_type.csv"), inputs, results)
        ci = read_csv(os.path.join(results, comp, "bootstrap_ci.csv"), inputs, results)
        ov = read_csv(os.path.join(results, comp, "spearman_overall.csv"), inputs, results)
        sbt_i = read_csv(os.path.join(results, inner, "spearman_by_type.csv"), inputs, results)
        ci_i = read_csv(os.path.join(results, inner, "bootstrap_ci.csv"), inputs, results)
        for folder, s in [(comp, sbt), (inner, sbt_i)]:
            counts = s.groupby("method").size()
            if len(counts) != METHODS or (counts != len(rel)).any():
                problems.append(f"{folder}: not {len(rel)} pairs for each of {METHODS} methods")
            for m, g in s.groupby("method"):
                f = g.set_index(KEY)[FLAGS + ["n_cells"]].sort_index()
                if flags is None:
                    flags = f
                elif not f.equals(flags.reindex(f.index)):
                    problems.append(f"{folder}: the flags or cell counts of {m} differ from the first comparison's")
        for m in ("cvae", "rna"):
            a = sbt[sbt.method == m].set_index(KEY).spearman
            b = sbt_i[sbt_i.method == m].set_index(KEY).spearman
            if not same(a, b):
                problems.append(f"{m} differs between {comp} and {inner}")
        block = pd.concat([method_columns(sbt, ci, "cvae", f"model_{name}"),
                           method_columns(sbt, ci, "totalvi", f"totalvi_{name}"),
                           method_columns(sbt_i, ci_i, "totalvi", f"inner_e1000_{name}"),
                           method_columns(sbt, ci, "rna", f"own_gene_rna_{name}")], axis=1)
        blocks.append((name, block))
        o = ov[ov.method == "cvae"].set_index("protein")
        if (o.n_cells != rel.n_cells.groupby(level="protein").sum().reindex(o.index)).any():
            problems.append(f"{comp}: spearman_overall's cells differ from the pairs' sum")
        overall[name] = o.spearman
    flags = flags.reindex(pairs.index)
    if not (flags.expressed_in_type == pairs.expressed_in_type).all():
        problems.append("the expressed flags differ between the comparisons and reliability.csv")
    if not (flags.n_cells == pairs.n_cells).all():
        problems.append("the cell counts differ between the comparisons and reliability.csv")
    pairs[["comet_overlap", "mostly_intracellular"]] = flags[["comet_overlap", "mostly_intracellular"]]
    for name, block in blocks:
        pairs = pairs.join(block)
    # own gene RNA: on the panel where the comparisons have it; from AMP's full transcriptome for the five off it
    on_panel = pairs.own_gene_rna_full.notna()
    off = pairs.own_gene_off_panel.astype(bool)
    proteins_missing = sorted(pairs.index[~on_panel].get_level_values("protein").unique())
    off_proteins = sorted(pairs.index[off].get_level_values("protein").unique())
    if (on_panel & off).any() or len(off_proteins) != 5 or len(proteins_missing) != 7:
        problems.append(f"own gene RNA missing at full depth for {proteins_missing}, off the panel {off_proteins}")
    if set(own.index) != set(pairs.index[off]):
        problems.append("own_gene_full.csv doesn't cover exactly the pairs off the panel")
    pairs.loc[off, "own_gene_rna_full"] = own.spearman.reindex(pairs.index[off])
    pairs["own_gene_on_panel"] = on_panel
    pairs["own_gene_rna_from"] = np.select([on_panel, off], ["Xenium panel", "AMP's full transcriptome"],
                                           "none (an isoform)")
    for name, _, _, _ in depths(run, slides):
        if name != "full":
            extra = pairs.index[on_panel & pairs[f"own_gene_rna_{name}"].isna()]
            if len(extra):
                notes.append(f"own gene RNA missing thinned to {name[5:]} though on the panel: "
                             + ", ".join(f"{t} {p}" for t, p in extra))
        c = pairs.ceiling.where(pairs.ceiling > 0)
        pairs[f"model_share_of_ceiling_{name}"] = pairs[f"model_{name}"] / c
    lead = ["group", "expressed_in_type", "stable", "comet_overlap", "mostly_intracellular", "own_gene_on_panel",
            "own_gene_rna_from", "n_cells", "reliability_floored_seed0", "reliability_plain_seed0", "ceiling"]
    cols = []
    for name, _, _, _ in depths(run, slides):
        for m in ("model", "totalvi", "inner_e1000", "own_gene_rna"):
            cols += [f"{m}_{name}", f"{m}_{name}_lo", f"{m}_{name}_hi"]
            if m == "model":
                cols.append(f"model_share_of_ceiling_{name}")
    pairs = pairs[lead + cols].sort_index().reset_index()
    # one row per protein: the medians over the types where the pair is meaningful and stable
    ms = pairs[pairs.group == MS]
    prot = pd.DataFrame(index=pd.Index(sorted(pairs.protein.unique()), name="protein"))
    prot["n_types_meaningful_and_stable"] = ms.groupby("protein").size().reindex(prot.index).fillna(0).astype(int)
    prot["types_meaningful_and_stable"] = ms.groupby("protein").cell_type.agg("; ".join).reindex(prot.index)
    for name, _, _, _ in depths(run, slides):
        prot[f"model_median_{name}"] = ms.groupby("protein")[f"model_{name}"].median().reindex(prot.index)
        prot[f"model_share_of_ceiling_median_{name}"] = (ms.groupby("protein")[f"model_share_of_ceiling_{name}"]
                                                         .median().reindex(prot.index))
        prot[f"model_all_cells_{name}"] = overall[name].reindex(prot.index)
    prot = prot.sort_values(["model_median_full", "n_types_meaningful_and_stable"], ascending=False,
                            na_position="last").reset_index()
    return pairs, prot, inputs, problems, notes


def fmt(v, n=2, sign=False):
    """v rounded once, half away from zero, from its stored value, with a true minus sign (figures/talk_figures.py)."""
    from decimal import ROUND_HALF_UP, Decimal
    s = str(Decimal(repr(float(v))).quantize(Decimal(10) ** -n, rounding=ROUND_HALF_UP))
    if sign and not s.startswith("-"):
        s = "+" + s
    return s.replace("-", "−")


def depth_titles(results, slides):
    """Each depth's name for the reader, and the median RNA counts per cell behind it by fold, from the model's thinned
    runs' committed logs (before and after thinning); the name alone if those logs aren't there."""
    import glob
    import re
    med = {}
    for f in sorted(glob.glob(os.path.join(results, "logs", THIN_LOGS))):
        for m in re.finditer(r"thinned held out RNA to (\S+): median counts (\d+) -> (\d+)", open(f).read()):
            med.setdefault(m.group(1), []).append((int(m.group(2)), int(m.group(3))))
    span = lambda v: f"{min(v):,}" if min(v) == max(v) else f"{min(v):,} to {max(v):,}"
    full = [b for s in slides for b, _ in med.get(s, [])]
    out = {"full": ("Full RNA depth", (f"fold medians {span(full)}" if len(set(full)) > 1 else f"median {span(full)}")
                    + " RNA counts per cell" if full else "")}
    for s in slides:
        after = [a for _, a in med.get(s, [])]
        out[f"thin_{s}"] = (f"RNA as sparse as on {SLIDE_NAMES.get(s, s)}",
                            f"{s}: median {span(after)} RNA counts per cell" if after else s)
    return out


def protein_groups(pairs, zeros, types):
    """Proteins grouped by the judged cell type in which the most cells carry them (the fewest at 0 in AMP's values,
    ties to the first type), the model's best first within each group at full depth; any protein judged in no type
    last."""
    ms = pairs[pairs.group == MS].copy()
    ms["at0"] = zeros.reindex(pd.MultiIndex.from_frame(ms[KEY])).to_numpy()
    ms["rank"] = ms.cell_type.map({t: i for i, t in enumerate(types)})
    home = ms.sort_values(["at0", "rank"], kind="stable").drop_duplicates("protein").set_index("protein")
    order, groups = [], []
    for t in types:
        ps = home[home.cell_type == t].sort_values("model_full", ascending=False, kind="stable").index.tolist()
        if ps:
            groups.append((t, len(order), len(order) + len(ps)))
            order += ps
    return order + sorted(set(pairs.protein) - set(order)), groups


def tick_label(t, signed=False):
    """A scale's tick: 0 plain, else one decimal where it is enough, two otherwise."""
    if abs(t) < 1e-12:
        return "0"
    return fmt(t, 1 if abs(round(t, 1) - t) < 1e-9 else 2, sign=signed)


def grid_figure(pairs, value, order, groups, dl, titles, scale, ends, cbar_label, summary, title, sub, note, path):
    """Cell types by proteins at each depth, for a reader new to the project: the judged pairs colored and outlined,
    the others light gray, square cells with gaps between the groups of proteins, and each panel's summary on its
    right. scale is (colormap, norm, ticks, signed ticks, extend). Positions in inches from the figure's bottom."""
    import textwrap
    import matplotlib.pyplot as plt
    from matplotlib.cm import ScalarMappable
    from matplotlib.patches import Rectangle
    cmap, norm, ticks, signed, extend = scale
    types = sorted(pairs.cell_type.unique())
    judged = (pairs.assign(j=pairs.group == MS).pivot(index="cell_type", columns="protein", values="j")
              .reindex(index=types, columns=order).fillna(False).to_numpy(dtype=bool))
    group_of = np.full(len(order), len(groups))
    for g, (_, a, b) in enumerate(groups):
        group_of[a:b] = g
    x = np.arange(len(order)) + 0.6 * group_of
    W, left, width = 15.0, 1.3, 11.6
    ph = width / (x[-1] - x[0] + 1.2) * len(types)                       # each panel's height, for square cells
    bottoms = [1.75 + (len(dl) - 1 - k) * (ph + 0.55) for k in range(len(dl))]
    top = bottoms[0] + ph
    lines = title.count("\n")
    H = top + 3.3 + 0.32 * lines
    fig = plt.figure(figsize=(W, H))
    for k, (name, _, _, _) in enumerate(dl):
        ax = fig.add_axes([left / W, bottoms[k] / H, width / W, ph / H])
        v = (pairs.pivot(index="cell_type", columns="protein", values=value(name))
             .reindex(index=types, columns=order).to_numpy(dtype=float))
        for i in range(len(types)):
            for j in range(len(order)):
                on = judged[i, j]
                ax.add_patch(Rectangle((x[j] - 0.45, i - 0.45), 0.9, 0.9, linewidth=0.8 if on else 0,
                                       facecolor=cmap(norm(v[i, j])) if on else NOT_JUDGED,
                                       edgecolor=INK if on else "none"))
        ax.set_xlim(x[0] - 0.6, x[-1] + 0.6)
        ax.set_ylim(len(types) - 0.5, -0.5)
        ax.tick_params(length=0, pad=4)
        ax.set_yticks(range(len(types)), types, fontsize=12, color=INK)
        if k == len(dl) - 1:
            ax.set_xticks(x, [SHOWN.get(p, p) for p in order], rotation=90, fontsize=10.5, color=INK)
        else:
            ax.set_xticks([])
        for s in ax.spines.values():
            s.set_visible(False)
        pad = 24 if k == 0 else 7
        short, detail = titles[name]
        ax.set_title(short, loc="left", fontsize=13.5, fontweight="bold", color=INK, pad=pad)
        ax.annotate(detail, xy=(1, 1), xycoords="axes fraction", xytext=(0, pad), textcoords="offset points",
                    ha="right", va="baseline", fontsize=11.5, color=GREY)
        fig.text((left + width + 0.2) / W, (bottoms[k] + ph / 2) / H, summary(name), fontsize=12, color=INK,
                 ha="left", va="center", linespacing=1.4)
        if k == 0:
            for t, a, b in groups:
                ax.text(x[a:b].mean(), -0.62, t, ha="center", va="bottom", fontsize=11, color=GREY)
    fig.text(left / W, (H - 0.3) / H, title, fontsize=17, fontweight="bold", color=INK, ha="left", va="top",
             linespacing=1.25)
    fig.text(left / W, (H - 0.75 - 0.32 * lines) / H, sub, fontsize=12.5, color=GREY, ha="left", va="top",
             linespacing=1.5)
    yl = top + 1.0                                                       # the legend's row
    fig.text(left / W, (yl + 0.32) / H, cbar_label, fontsize=11.5, color=INK, ha="left", va="bottom")
    cax = fig.add_axes([(left + 1.25) / W, yl / H, 3.0 / W, 0.18 / H])
    cb = fig.colorbar(ScalarMappable(norm=norm, cmap=cmap), cax=cax, orientation="horizontal", ticks=ticks,
                      extend=extend)
    cb.ax.set_xticklabels([tick_label(t, signed) for t in ticks])
    cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=10.5, colors=GREY, length=0, pad=3)
    fig.text((left + 1.15) / W, (yl + 0.09) / H, ends[0], fontsize=11, color=GREY, ha="right", va="center")
    fig.text((left + 4.35) / W, (yl + 0.09) / H, ends[1], fontsize=11, color=GREY, ha="left", va="center")
    x0 = left + 6.3
    keys = [("white", INK, "judged: the cell type expresses the protein, measured reliably (%d of %d)"
             % (judged.sum(), judged.size)), (NOT_JUDGED, "none", "not judged (%d)" % (judged.size - judged.sum()))]
    for row, (face, edge, text) in enumerate(keys):
        yy = yl + 0.15 - 0.33 * row
        fig.patches.append(Rectangle((x0 / W, yy / H), 0.17 / W, 0.17 / H, transform=fig.transFigure, facecolor=face,
                                     edgecolor=edge, linewidth=0.8))
        fig.text((x0 + 0.25) / W, (yy + 0.085) / H, text, fontsize=11, color=INK, ha="left", va="center")
    fig.text(left / W, 0.62 / H, textwrap.fill(note, 200), fontsize=9.5, color=MUTED, ha="left", va="top",
             style="italic", linespacing=1.4)
    fig.savefig(path, dpi=200, facecolor="white", bbox_inches="tight", pad_inches=0.3)
    plt.close(fig)


def ceiling_figure(pairs, dl, titles, note, path):
    """The model's Spearman against the best possible for each pair, at each depth, the judged pairs green."""
    import textwrap
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    ms = (pairs.group == MS).to_numpy()
    share = {name: pairs.loc[ms, f"model_share_of_ceiling_{name}"].median() for name, _, _, _ in dl}
    fig = plt.figure(figsize=(15, 7.8))
    for k, (name, _, _, _) in enumerate(dl):
        ax = fig.add_axes([0.06 + 0.318 * k, 0.185, 0.27, 0.5])
        ax.set_xlim(0.15, 1.03)
        ax.set_ylim(-0.2, 1.03)
        ax.plot([0.15, 1.0], [0.15, 1.0], color=GREY, lw=1.3, ls=(0, (4, 3)), zorder=2)
        p0, p1 = ax.transData.transform((0.3, 0.3)), ax.transData.transform((0.9, 0.9))
        ax.text(0.62, 0.66, "best possible", rotation=np.degrees(np.arctan2(p1[1] - p0[1], p1[0] - p0[0])),
                rotation_mode="anchor", ha="center", va="bottom", fontsize=11, color=GREY)
        ax.scatter(pairs.ceiling[~ms], pairs[f"model_{name}"][~ms], s=16, color="#cfd4da", lw=0, zorder=3)
        ax.scatter(pairs.ceiling[ms], pairs[f"model_{name}"][ms], s=36, color=MODEL[0], edgecolor="white", lw=0.7,
                   zorder=4)
        ax.text(0.18, 0.99, f"the model reaches at least\na median {fmt(share[name] * 100, 0)}% of the best possible",
                fontsize=12, fontweight="bold", color=MODEL[0], ha="left", va="top", linespacing=1.35)
        short, detail = titles[name]
        ax.set_title(short, loc="left", fontsize=13.5, fontweight="bold", color=INK, pad=24)
        ax.annotate(detail, xy=(0, 1), xycoords="axes fraction", xytext=(0, 8), textcoords="offset points",
                    fontsize=11, color=GREY, ha="left", va="bottom")
        ax.set_xticks(np.arange(0.2, 1.01, 0.2), [fmt(t, 1) for t in np.arange(0.2, 1.01, 0.2)])
        ax.set_yticks(np.arange(-0.2, 1.01, 0.2), [tick_label(t) for t in np.arange(-0.2, 1.01, 0.2)])
        ax.set_xlabel("best possible Spearman ρ", fontsize=12, color=INK, labelpad=6)
        if k == 0:
            ax.set_ylabel("the model's Spearman ρ", fontsize=12, color=INK, labelpad=6)
        ax.grid(color=GRID, linewidth=1)
        ax.set_axisbelow(True)
        ax.tick_params(labelsize=10.5, colors=GREY, length=0, pad=5)
        for s in ax.spines.values():
            s.set_visible(False)
    names = [n for n, _, _, _ in dl]
    fig.text(0.06, 0.978, "The model reaches at least %s%% of the best possible accuracy at full RNA depth,\nand at "
             "least %s%% and %s%% on RNA as sparse as Xenium's" % tuple(fmt(share[n] * 100, 0) for n in names),
             fontsize=17, fontweight="bold", color=INK, ha="left", va="top", linespacing=1.25)
    fig.text(0.06, 0.885, "Each dot is one protein in one cell type. Across: the most any prediction could reach "
             "given the noise in counting the protein (an upper bound).\nUp: the model's Spearman ρ. A dot on the "
             "dashed line would be as good as possible. The percentages are medians over the judged pairs, in green.",
             fontsize=12.5, color=GREY, ha="left", va="top", linespacing=1.5)
    handles = [Line2D([], [], marker="o", ls="", ms=7, color=MODEL[0], mec="white",
                      label="judged: the cell type expresses the protein, measured reliably (%d)" % ms.sum()),
               Line2D([], [], marker="o", ls="", ms=6, color="#cfd4da", label="not judged (%d)" % (~ms).sum())]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.055, 0.8), ncol=2, frameon=False, fontsize=11.5,
               handletextpad=0.3, columnspacing=2.2)
    fig.text(0.06, 0.085, textwrap.fill(note, 205), fontsize=9.5, color=MUTED, ha="left", va="top", style="italic",
             linespacing=1.4)
    fig.savefig(path, dpi=200, facecolor="white", bbox_inches="tight", pad_inches=0.3)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default=os.path.join(ROOT, "results", "phase1_cvae"))
    ap.add_argument("--run", default="cvae_fixbg_combc_d24_w256_own0.1")
    ap.add_argument("--slides", nargs="+", default=["100153F1S", "PSRGEN_051_023PA4"])
    ap.add_argument("--out", default="", help="the tables' folder (default results/phase1_cvae/per_protein_<run>/)")
    ap.add_argument("--figures", default="", help="the figures' folder (default figures/per_protein_<run>/)")
    args = ap.parse_args(argv)
    out = args.out or os.path.join(args.results, f"per_protein_{args.run}")
    figs = args.figures or os.path.join(ROOT, "figures", f"per_protein_{args.run}")
    t0 = time.time()
    pairs, prot, inputs, problems, notes = build(args.results, args.run, args.slides)
    if problems:
        raise SystemExit("checks failed, nothing written:\n  " + "\n  ".join(problems))
    dl = depths(args.run, args.slides)
    os.makedirs(out, exist_ok=True)
    os.makedirs(figs, exist_ok=True)
    pairs.to_csv(os.path.join(out, "pairs.csv"), index=False)
    prot.to_csv(os.path.join(out, "proteins.csv"), index=False)
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib.colors import LinearSegmentedColormap, Normalize
    matplotlib.rcParams.update({"font.family": ["Arial", "DejaVu Sans"], "svg.fonttype": "none"})
    zeros = pd.read_csv(os.path.join(args.results, "protein_reliability", "reliability.csv"),
                        float_precision="round_trip").set_index(KEY).truth_share_at_0
    order, groups = protein_groups(pairs, zeros, sorted(pairs.cell_type.unique()))
    titles = depth_titles(args.results, args.slides)
    judged = pairs[pairs.group == MS]
    grouped = "Proteins are grouped by the judged cell type in which the largest share of cells carry them."
    accuracy = LinearSegmentedColormap.from_list("accuracy", ["#f3f8f5", "#a9d6b9", MODEL[0], "#143b26"])
    grid_figure(pairs, lambda n: f"model_{n}", order, groups, dl, titles,
                (accuracy, Normalize(0, 0.9), [0, 0.3, 0.6, 0.9], False, "neither"),
                ("unrelated", "measured order"),
                "How well the model's prediction puts cells in the measured order (Spearman ρ)",
                lambda n: f"median of the\njudged squares:\nρ = {fmt(judged[f'model_{n}'].median())}",
                "The model predicts protein best at full RNA depth, and less well as the RNA gets as sparse as on "
                "Xenium",
                "Each square is one protein in one cell type, colored by how well the model's predicted protein puts "
                "that type's cells in the measured order.\nOutlined squares are the pairs we can judge: the cell type "
                "expresses the protein, and the protein is measured reliably there.\n" + grouped,
                " ".join([JUDGED_NOTE, THIN_NOTE, "Values below 0 are drawn as 0.", CLONES_NOTE, SOURCE]),
                os.path.join(figs, "fig_model_spearman.png"))
    diff = pairs.copy()
    for name, _, _, _ in dl:
        diff[f"minus_{name}"] = diff[f"model_{name}"] - diff[f"inner_e1000_{name}"]
    dj = diff[diff.group == MS]
    difference = LinearSegmentedColormap.from_list("difference", [OTHER[0], OTHER[1], "#f7f7f7", "#92b8a3", MODEL[0]])
    grid_figure(diff, lambda n: f"minus_{n}", order, groups, dl, titles,
                (difference, Normalize(-0.15, 0.15), [-0.15, 0, 0.15], True, "both"),
                ("totalVI better", "the model better"), "Difference in Spearman ρ: the model minus totalVI",
                lambda n: f"the model ahead\nin {int((dj[f'minus_{n}'] > 0).sum())} of {len(dj)} judged;\n"
                          f"median difference\n{fmt(dj[f'minus_{n}'].median(), 3, sign=True)}",
                "At full RNA depth the model beats totalVI for most proteins and cell types;\non RNA as sparse as "
                "Xenium's, it falls behind",
                "Each outlined square: the model's Spearman ρ minus totalVI's, for the same judged pairs. totalVI is "
                "the established method for predicting protein from RNA,\ntrained on the same donors and stopped on "
                "the same validation donors as the model; both read the same RNA at each depth.\n" + grouped,
                " ".join([JUDGED_NOTE, THIN_NOTE, "Differences beyond ±0.15 are drawn at the ends of the scale.",
                          TOTALVI_NOTE, CLONES_NOTE, SOURCE]),
                os.path.join(figs, "fig_model_minus_inner_e1000.png"))
    ceiling_figure(pairs, dl, titles, " ".join([LIMIT_NOTE, JUDGED_NOTE, THIN_NOTE, SOURCE]),
                   os.path.join(figs, "fig_model_vs_ceiling.png"))
    try:
        head = subprocess.run(["git", "-C", ROOT, "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                              check=True).stdout.strip()
        state = subprocess.run(["git", "-C", ROOT, "status", "--porcelain", "--", os.path.relpath(__file__, ROOT)],
                               capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        head, state = "unknown", "unknown"
    ms = pairs[pairs.group == MS]
    lines = [LABEL,
             f"script: phase1/per_protein_tables.py at HEAD {head}" + (" (the script uncommitted)" if state else ""),
             f"arguments: run {args.run}, slides {' '.join(args.slides)}",
             "checks passed: 276 pairs for each of the 7 methods in all six comparisons; the model's and own gene "
             "RNA's Spearman equal in each comparison and its inner comparison; flags and cell counts equal in all six "
             "and, for the expressed flags and counts, in reliability.csv; own gene RNA missing at full depth exactly "
             "for the five proteins off the panel and the two isoforms, filled for the five from own_gene_full.csv",
             "intervals: the 95% percentile interval over held out donors, 200 draws, from each folder's "
             "bootstrap_ci.csv",
             "groups: " + "; ".join(f"{g} {int((pairs.group == g).sum())}" for g in GROUPS),
             "proteins with at least one meaningful and stable type: "
             f"{int((prot.n_types_meaningful_and_stable > 0).sum())} of {len(prot)}"]
    for name, _, _, _ in dl:
        share = pairs[f"model_share_of_ceiling_{name}"]
        minus = ms[f"model_{name}"] - ms[f"inner_e1000_{name}"]
        pooled = prot[f"model_all_cells_{name}"] - prot[f"model_median_{name}"]
        lines.append(f"{name}: the model's Spearman above the ceiling in {int((share > 1).sum())} pairs "
                     f"({int((ms[f'model_share_of_ceiling_{name}'] > 1).sum())} meaningful and stable); over the "
                     f"{len(ms)} meaningful and stable pairs, the median share of the ceiling "
                     f"{ms[f'model_share_of_ceiling_{name}'].median():.3f} and the model minus inner_e1000 median "
                     f"{minus.median():+.3f}, the model higher in {int((minus > 0).sum())}; the Spearman across all "
                     f"cells above the protein's median over its meaningful and stable types for "
                     f"{int((pooled > 0).sum())} proteins and below it for {int((pooled < 0).sum())}")
    lines += notes
    lines.append("inputs (SHA256): " + json.dumps(inputs, indent=1))
    lines.append(f"wrote pairs.csv, proteins.csv and log.txt to {os.path.relpath(out, ROOT)}/, and "
                 f"fig_model_spearman.png, fig_model_minus_inner_e1000.png and fig_model_vs_ceiling.png to "
                 f"{os.path.relpath(figs, ROOT)}/, in {time.time() - t0:.0f}s")
    with open(os.path.join(out, "log.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines[:-2] + lines[-1:]))


if __name__ == "__main__":
    main(sys.argv[1:])
