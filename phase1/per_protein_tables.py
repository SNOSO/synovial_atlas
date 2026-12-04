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
Figures, for a reader new to the project (the talk figures' words and colors): the model's Spearman for each
meaningful and stable ("judged") pair as a dot chart, the three depths as dots on one axis with the pair's ceiling ("the
best possible") as a tick (in place of the heatmap since 2026-12-04, the user's choice); the model minus inner_e1000,
the median over the judged pairs overall and by cell type, as bars left or right of 0 at each depth (in place of the
heatmap since 2026-12-04); and the model's Spearman as a share of the ceiling, the median over the judged pairs overall
and by cell type, as bars at each depth (in place of the scatter against the ceiling since 2026-12-04). The tables and
log.txt go to results/phase1_cvae/per_protein_<run>/, the figures to figures/per_protein_<run>/.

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
SHADES = (MODEL[0], "#6fb38a", "#c4e5cf")             # full depth, then RNA as sparse as each slide, lighter
OTHER = ("#762a83", "#b690bd")                       # where totalVI does better; its half tone
NOT_JUDGED = "#e4e7eb"
THIN_LOGS = "synatlas_p1_cvae_3561676[01]_[0-4].out"   # the model's thinned runs, as figures/talk_figures.py reads them
SLIDE_NAMES = {"100153F1S": "Xenium slide 1", "PSRGEN_051_023PA4": "Xenium slide 2"}
SHOWN = {"FR-beta": "FRβ", "CD27(LG.3A10)": "CD27", "CD38(HIT2)": "CD38", "CD45(2D1)": "CD45"}   # names on the figures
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


def tick_label(t, signed=False):
    """A scale's tick: 0 plain, else one decimal where it is enough, two otherwise."""
    if abs(t) < 1e-12:
        return "0"
    return fmt(t, 1 if abs(round(t, 1) - t) < 1e-9 else 2, sign=signed)


def depth_labels(dl, titles):
    """Each depth's legend label: its name with its RNA counts per cell (and the slide's ID) in brackets."""
    out = []
    for name, _, _, _ in dl:
        short, detail = titles[name]
        out.append(f"{short} ({detail.replace(': ', ', ')})" if detail else short)
    return out


def share_figure(pairs, dl, titles, path):
    """The model's Spearman as a share of the best possible, the median over the judged pairs, for all of them and for
    each cell type, at each depth, as bars toward a 100% line, in place of the scatter against the ceiling (the user,
    2026-12-04: the scatter was confusing); the title, legend and labels only."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    j = pairs[pairs.group == MS]
    names = [n for n, _, _, _ in dl]
    cols = [f"model_share_of_ceiling_{n}" for n in names]
    by_type = j.groupby("cell_type")[cols].median().sort_values(cols[0], ascending=False, kind="stable")
    rows = [(f"All judged pairs ({len(j)})", [float(j[c].median()) for c in cols], True)]
    rows += [(f"{t} ({int((j.cell_type == t).sum())})", [float(v) for v in by_type.loc[t]], False)
             for t in by_type.index]
    bar_h, bar_step, row_gap, first_gap = 0.17, 0.2, 0.38, 0.22         # inches
    rows_y, y = [], 0.0
    for r in range(len(rows)):
        rows_y.append(y)
        y += len(names) * bar_step + row_gap + (first_gap if r == 0 else 0)
    body = y - row_gap
    W, left, pw, top_block, bottom = 12.5, 2.6, 8.4, 1.95, 0.9
    H = top_block + body + bottom
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([left / W, bottom / H, pw / W, body / H])
    ax.tick_params(axis="x", labelsize=10.5, colors=GREY, length=0, pad=5)
    ax.tick_params(axis="y", length=0, pad=8)
    for (_, vals, bold), y0 in zip(rows, rows_y):
        for i, v in enumerate(vals):
            yc = y0 + i * bar_step + bar_h / 2
            ax.barh(yc, v, height=bar_h, color=SHADES[i], edgecolor=MODEL[0], lw=0.7, zorder=3)
            ax.text(v + 0.012, yc, f"{fmt(v * 100, 0)}%", va="center", ha="left", fontsize=10.5, color=INK,
                    fontweight="bold" if bold else "normal", zorder=4)
    ax.set_ylim(body, 0)                                                 # inches from the top
    ax.set_xlim(0, 1.08)
    ax.axvline(1.0, color=GREY, lw=1.3, ls=(0, (4, 3)), zorder=2)
    ax.text(1.0, -0.1, "best possible", ha="center", va="bottom", fontsize=11, color=GREY, clip_on=False)
    ax.set_yticks([y0 + bar_step + bar_h / 2 for y0 in rows_y], [lab for lab, _, _ in rows], fontsize=11.5)
    for tl, (_, _, bold) in zip(ax.get_yticklabels(), rows):
        tl.set_color(INK)
        tl.set_fontweight("bold" if bold else "normal")
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0], ["0%", "25%", "50%", "75%", "100%"])
    ax.set_xlabel("share of the best possible Spearman ρ the model reaches (median over the judged pairs)",
                  fontsize=11.5, color=INK, labelpad=8)
    ax.grid(axis="x", color=GRID, lw=1)
    ax.set_axisbelow(True)
    for s in ax.spines.values():
        s.set_visible(False)
    share = rows[0][1]
    fig.text(0.6 / W, (H - 0.3) / H, "The model reaches at least %s%% of the best possible accuracy at full RNA "
             "depth,\nand at least %s%% and %s%% on RNA as sparse as Xenium's" % tuple(fmt(v * 100, 0) for v in share),
             fontsize=16.5, fontweight="bold", color=INK, ha="left", va="top", linespacing=1.25)
    handles = [Patch(facecolor=SHADES[i], edgecolor=MODEL[0], lw=0.7, label=lab)
               for i, lab in enumerate(depth_labels(dl, titles))]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.6 / W, (H - 1.05) / H), ncol=1, frameon=False,
               fontsize=11.5, handletextpad=0.5, labelspacing=0.45)
    fig.savefig(path, dpi=200, facecolor="white", bbox_inches="tight", pad_inches=0.3)
    plt.close(fig)


def minus_figure(pairs, dl, titles, path):
    """The model's Spearman minus totalVI's (inner_e1000, stopped on the same validation donors), the median over the
    judged pairs, for all of them and for each cell type, at each depth, as bars left or right of 0, in place of the
    heatmap (the user, 2026-12-04: the heatmap was confusing); the title, legend and labels only."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    j = pairs[pairs.group == MS]
    names = [n for n, _, _, _ in dl]
    diff = pd.DataFrame({n: j[f"model_{n}"] - j[f"inner_e1000_{n}"] for n in names}).assign(cell_type=j.cell_type)
    overall = [float(diff[n].median()) for n in names]
    ahead = [int((diff[n] > 0).sum()) for n in names]
    if not (overall[0] > 0 and ahead[0] > len(j) / 2 and all(v < 0 for v in overall[1:])):
        raise SystemExit(f"the title's claim doesn't hold: medians {overall}, the model ahead in {ahead} of {len(j)}; "
                         "nothing drawn")
    by_type = diff.groupby("cell_type")[names].median().sort_values(names[0], ascending=False, kind="stable")
    rows = [(f"All judged pairs ({len(j)})", overall, True)]
    rows += [(f"{t} ({int((j.cell_type == t).sum())})", [float(v) for v in by_type.loc[t]], False)
             for t in by_type.index]
    bar_h, bar_step, row_gap, first_gap = 0.17, 0.2, 0.38, 0.22         # inches
    rows_y, y = [], 0.0
    for r in range(len(rows)):
        rows_y.append(y)
        y += len(names) * bar_step + row_gap + (first_gap if r == 0 else 0)
    body = y - row_gap
    W, left, pw, top_block, bottom = 12.5, 2.6, 8.4, 2.2, 0.9
    H = top_block + body + bottom
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([left / W, bottom / H, pw / W, body / H])
    ax.tick_params(axis="x", labelsize=10.5, colors=GREY, length=0, pad=5)
    ax.tick_params(axis="y", length=0, pad=8)
    for (_, vals, bold), y0 in zip(rows, rows_y):
        for i, v in enumerate(vals):
            yc = y0 + i * bar_step + bar_h / 2
            ax.barh(yc, v, height=bar_h, color=SHADES[i], edgecolor=MODEL[0], lw=0.7, zorder=3)
            ax.text(v + (0.003 if v >= 0 else -0.003), yc, fmt(v, 3, sign=True), va="center",
                    ha="left" if v >= 0 else "right", fontsize=10.5, color=INK,
                    fontweight="bold" if bold else "normal", zorder=4)
    ax.axvline(0, color=INK, lw=1.2, zorder=2)
    ax.set_ylim(body, 0)                                                 # inches from the top
    ax.set_xlim(-0.15, 0.075)
    ax.text(-0.006, -0.1, "← totalVI better", ha="right", va="bottom", fontsize=11.5, fontweight="bold",
            color=OTHER[0], clip_on=False)
    ax.text(0.006, -0.1, "the model better →", ha="left", va="bottom", fontsize=11.5, fontweight="bold",
            color=MODEL[0], clip_on=False)
    ticks = [-0.15, -0.1, -0.05, 0, 0.05]
    ax.set_xticks(ticks, [tick_label(t, signed=True) for t in ticks])
    ax.set_yticks([y0 + bar_step + bar_h / 2 for y0 in rows_y], [lab for lab, _, _ in rows], fontsize=11.5)
    for tl, (_, _, bold) in zip(ax.get_yticklabels(), rows):
        tl.set_color(INK)
        tl.set_fontweight("bold" if bold else "normal")
    ax.set_xlabel("the model's Spearman ρ minus totalVI's (median over the judged pairs)", fontsize=11.5,
                  color=INK, labelpad=8)
    ax.grid(axis="x", color=GRID, lw=1)
    ax.set_axisbelow(True)
    for s in ax.spines.values():
        s.set_visible(False)
    fig.text(0.6 / W, (H - 0.3) / H, "At full RNA depth the model beats totalVI for most proteins and cell types;\n"
             "on RNA as sparse as Xenium's, it falls behind", fontsize=16.5, fontweight="bold", color=INK,
             ha="left", va="top", linespacing=1.25)
    handles = [Patch(facecolor=SHADES[i], edgecolor=MODEL[0], lw=0.7, label=lab)
               for i, lab in enumerate(depth_labels(dl, titles))]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.6 / W, (H - 1.05) / H), ncol=1, frameon=False,
               fontsize=11.5, handletextpad=0.5, labelspacing=0.45)
    fig.savefig(path, dpi=200, facecolor="white", bbox_inches="tight", pad_inches=0.3)
    plt.close(fig)


def column_split(counts):
    """The cell types in two columns of panels, split so the taller column holds the fewest rows (the first such split
    in the types' order), each column's types by their number of rows, most first."""
    from itertools import combinations
    types = list(counts.index)
    best = None
    for r in range(1, len(types)):
        for one in combinations(types, r):
            other = [t for t in types if t not in one]
            tall = max(counts[list(one)].sum(), counts[other].sum())
            if best is None or tall < best[0]:
                best = (tall, list(one), other)
    return [sorted(c, key=lambda t: (-counts[t], t)) for c in best[1:]]


def dots_figure(pairs, dl, titles, path):
    """The model's within type Spearman for each judged pair, for a reader new to the project, in place of the heatmap
    (the user's choice, 2026-12-04): one row per pair, grouped by cell type in two columns of panels and sorted by the
    full depth value, the three depths as dots on one axis and the pair's best possible as a gray tick; the title,
    legend and labels only."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    j = pairs[pairs.group == MS]
    names = [n for n, _, _, _ in dl]
    assert len(names) == 3, "full depth and two slides"
    med = [float(j[f"model_{n}"].median()) for n in names]
    if not all(a > b for a, b in zip(med, med[1:])):
        raise SystemExit(f"the title's claim doesn't hold: the judged pairs' medians by depth {med}; nothing drawn")
    sizes = [64, 56, 56]                                                # full depth's dot a little larger
    cols = column_split(j.cell_type.value_counts().sort_index())
    row_h, head, gap = 0.25, 0.42, 0.28
    W, left, pw, colgap = 13.0, 1.35, 4.95, 1.6
    top_block, bottom = 2.2, 0.85                                       # the title and legend; the x axis's label
    body = max(sum(head + row_h * int((j.cell_type == t).sum()) + gap for t in col) for col in cols)
    H = top_block + body + bottom
    fig = plt.figure(figsize=(W, H))
    for c, col in enumerate(cols):
        x0, y = left + c * (pw + colgap), H - top_block
        for k, t in enumerate(col):
            d = j[j.cell_type == t].sort_values(f"model_{names[0]}", ascending=False, kind="stable")
            n = len(d)
            y -= head
            ax = fig.add_axes([x0 / W, (y - n * row_h) / H, pw / W, n * row_h / H])
            yy = np.arange(n)
            vals = d[[f"model_{m}" for m in names]].to_numpy(dtype=float)
            ax.hlines(yy, vals.min(1), vals.max(1), color="#cfd4da", lw=1.6, zorder=1)
            ax.scatter(d.ceiling, yy, marker="|", s=90, color=GREY, lw=1.6, zorder=2)
            for i in range(len(names) - 1, -1, -1):                      # full depth drawn last, on top
                ax.scatter(vals[:, i], yy, s=sizes[i], color=SHADES[i], edgecolor=MODEL[0], lw=0.7,
                           zorder=3 + len(names) - i)
            ax.set_ylim(n - 0.5, -0.5)
            ax.set_xlim(-0.05, 1.0)
            ax.set_yticks(yy, [SHOWN.get(q, q) for q in d.protein], fontsize=10.5)
            ticks = np.arange(0, 1.01, 0.2)
            last = k == len(col) - 1
            ax.set_xticks(ticks, [tick_label(v) for v in ticks] if last else [])
            ax.grid(axis="x", color=GRID, lw=1)
            ax.set_axisbelow(True)
            ax.tick_params(length=0, pad=4, labelsize=10.5, colors=GREY)
            for tl in ax.get_yticklabels():                               # after tick_params, which sets them gray
                tl.set_color(INK)
            for s in ax.spines.values():
                s.set_visible(False)
            ax.set_title(t, loc="left", fontsize=13, fontweight="bold", color=INK, pad=6)
            if last:
                ax.set_xlabel("how well the model puts the type's cells in the measured order (Spearman ρ)",
                              fontsize=11.5, color=INK, labelpad=6)
            y -= n * row_h + gap
    fig.text(left / W, (H - 0.3) / H, "The model predicts protein best at full RNA depth, and less well as the RNA "
             "gets as sparse as on Xenium", fontsize=16.5, fontweight="bold", color=INK, ha="left", va="top")
    handles = [Line2D([], [], marker="o", ls="", ms=8, color=SHADES[i], mec=MODEL[0], mew=0.7, label=lab)
               for i, lab in enumerate(depth_labels(dl, titles))]
    handles.append(Line2D([], [], marker="|", ls="", ms=11, mew=1.6, color=GREY, label="best possible"))
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(left / W, (H - 0.8) / H), ncol=1, frameon=False,
               fontsize=11.5, handletextpad=0.4, labelspacing=0.45)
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
    matplotlib.rcParams.update({"font.family": ["Arial", "DejaVu Sans"], "svg.fonttype": "none"})
    titles = depth_titles(args.results, args.slides)
    dots_figure(pairs, dl, titles, os.path.join(figs, "fig_model_spearman.png"))
    minus_figure(pairs, dl, titles, os.path.join(figs, "fig_model_minus_inner_e1000.png"))
    share_figure(pairs, dl, titles, os.path.join(figs, "fig_model_vs_ceiling.png"))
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
