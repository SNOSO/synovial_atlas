"""COMET AUC per protein under two label sets for one slide, drawn side by side: each protein's AUC
and 90% spatial block interval from two cite_vs_comet.py runs that differ only in --labels (e.g.
the current labels and phase2/reannotate_tnk.py's cluster first T / NK labels).

    python phase2/compare_labels.py --a 100153F1S/comet/cite_vs_comet_auc.csv --a-name "current labels" \
        --b labels_v2/100153F1S/cite_vs_comet_auc.csv --b-name "cluster first T / NK labels" \
        --title 100153F1S --out results/labels_v2/fig_auc_by_labels_100153F1S.png

Also writes the table beside the figure (same name, .csv): both AUCs, intervals and group sizes,
and the change.
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True, help="cite_vs_comet_auc.csv under the first label set")
    ap.add_argument("--b", required=True, help="cite_vs_comet_auc.csv under the second label set")
    ap.add_argument("--a-name", default="current labels")
    ap.add_argument("--b-name", default="new labels")
    ap.add_argument("--title", default="")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    keep = ["expressing", "auc_comet", "auc_comet_lo90", "auc_comet_hi90", "n_comet_expressing", "n_comet_other"]
    a = pd.read_csv(args.a).set_index("protein")[keep]
    b = pd.read_csv(args.b).set_index("protein")[keep]
    t = a.join(b, lsuffix="_a", rsuffix="_b")
    t["change"] = t["auc_comet_b"] - t["auc_comet_a"]
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    t.to_csv(os.path.splitext(args.out)[0] + ".csv")

    fig, ax = plt.subplots(figsize=(8.2, 0.48 * len(t) + 1.6))
    for i, (prot, r) in enumerate(t.iterrows()):
        ax.plot([r["auc_comet_a"], r["auc_comet_b"]], [i, i], color=GRID, lw=3, zorder=1)
        for k, color, dy in (("a", "#52514e", -0.12), ("b", "#2a78d6", 0.12)):
            ax.errorbar(r[f"auc_comet_{k}"], i + dy, xerr=[[r[f"auc_comet_{k}"] - r[f"auc_comet_lo90_{k}"]],
                                                           [r[f"auc_comet_hi90_{k}"] - r[f"auc_comet_{k}"]]],
                        fmt="o", color=color, ms=5.5, capsize=2.5, lw=1.3, zorder=2,
                        label=(args.a_name if k == "a" else args.b_name) if i == 0 else None)
        ax.text(1.005, i, f"{r['change']:+.3f}", transform=ax.get_yaxis_transform(), va="center", fontsize=9,
                color=INK if abs(r["change"]) >= 0.01 else INK2)
    ax.set_yticks(range(len(t)))
    ax.set_yticklabels([f"{p} ({r['expressing_b']})" for p, r in t.iterrows()], fontsize=9, color=INK)
    ax.invert_yaxis()
    ax.axvline(0.5, color=INK2, lw=0.8, ls=(0, (2, 2)))
    ax.set_xlim(0.45, 1.0)
    ax.set_xlabel("COMET AUC, expressing cells vs the rest (90% spatial block interval)", fontsize=9, color=INK2)
    ax.set_title(f"{args.title}: COMET AUC by label set" if args.title else "COMET AUC by label set",
                 fontsize=11, color=INK, loc="left")
    ax.legend(frameon=False, fontsize=9, loc="lower left")
    ax.tick_params(labelsize=8.5, colors=INK2)
    ax.grid(color=GRID, lw=0.6, axis="x")
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    fig.tight_layout()
    fig.savefig(args.out, dpi=300)
    print(t[["auc_comet_a", "auc_comet_b", "change", "n_comet_expressing_a", "n_comet_expressing_b"]].round(3).to_string())
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
