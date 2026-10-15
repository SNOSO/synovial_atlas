"""Draft, not applied: T cell states scored from RNA within the cluster first T cell labels, as a
separate state column, leaving the lineage labels as they are. The cluster first labels (reannotate.py)
drop the clustering step's Th1, Th17 and TRM types, each called cell by cell from 3 to 5 genes.

    python phase2/t_states_draft.py --slide 100153F1S \
        --labels labels_tnk_v2_bplasma_v1_myeloid_v1/100153F1S/imputed_totalvi.parquet \
        --out results/t_states_draft/100153F1S

A cell's state is called from the genes it detects (at least one count), in the T cells of the new
labels (CD4_T_cell and Treg, CD8_T_cell, and T_cell with the subset unresolved):
    Th17     IL17A or IL17F; or two of RORC, CCR6, IL23R
    Th1      IFNG with TBX21 or CXCR3; or TBX21 and CXCR3
    TRM      two of ITGAE, ZNF683, CXCR6
    Tph/Tfh  CXCL13 with PDCD1 or ICOS
A cell can take more than one state. The same rules applied to plasma cells, macrophages and stromal
cells give each rule's background, the rate at which transcripts from neighbors or noise alone meet
it; and the cells the slide's current labels call Th1, Th17 or TRM show how far the two agree.
Writes <out>_states.parquet (cell_id, label, one column per state) and <out>_summary.csv.
"""
import argparse
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

GENES = ["IL17A", "IL17F", "RORC", "CCR6", "IL23R", "IFNG", "TBX21", "CXCR3", "ITGAE", "ZNF683", "CXCR6",
         "CXCL13", "PDCD1", "ICOS"]
T_GROUPS = {"CD4 T (CD4_T_cell, Treg)": ["CD4_T_cell", "Treg"], "CD8 T": ["CD8_T_cell"],
            "T, subset unresolved": ["T_cell"]}
BACKGROUND = {"plasma cells": ["Plasma_cell"], "macrophages": ["Macrophage"], "stromal cells": ["Stromal"]}


def states(c):
    """Boolean state columns from a cells x genes count table."""
    d = c > 0
    return pd.DataFrame({
        "Th17": d["IL17A"] | d["IL17F"] | (d[["RORC", "CCR6", "IL23R"]].sum(1) >= 2),
        "Th1": (d["IFNG"] & (d["TBX21"] | d["CXCR3"])) | (d["TBX21"] & d["CXCR3"]),
        "TRM": d[["ITGAE", "ZNF683", "CXCR6"]].sum(1) >= 2,
        "Tph/Tfh": d["CXCL13"] & (d["PDCD1"] | d["ICOS"])}, index=c.index)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--slide", required=True)
    ap.add_argument("--labels", required=True, help="the cluster first label table")
    ap.add_argument("--current", default=None, help="the slide's current label table (default <slide>/imputed_totalvi.parquet)")
    ap.add_argument("--out", required=True, help="output path prefix")
    args = ap.parse_args()
    from comet_diagnostics import Slide
    s = Slide(args.slide)
    new = pd.read_parquet(args.labels, columns=["cell_id", "xenium_cell_type"])
    cur = pd.read_parquet(args.current or os.path.join(args.slide, "imputed_totalvi.parquet"), columns=["cell_id", "xenium_cell_type"])
    m = new.merge(cur, on="cell_id", suffixes=("", "_current"))
    m["cell_id"] = m["cell_id"].astype(str)
    counts = s.counts(GENES, None)
    rows = []
    calls = []
    for group, types in {**T_GROUPS, **BACKGROUND}.items():
        g = m[m["xenium_cell_type"].astype(str).isin(types)]
        st = states(counts.reindex(g["cell_id"].to_numpy()).fillna(0))
        st.index = g.index
        r = {"cells": group, "n": len(g)}
        for k in st.columns:
            r[f"{k}_n"], r[f"{k}_share"] = int(st[k].sum()), float(st[k].mean())
        r["more_than_one_state"] = int((st.sum(1) > 1).sum())
        rows.append(r)
        if group in T_GROUPS:
            calls.append(pd.concat([g[["cell_id", "xenium_cell_type", "xenium_cell_type_current"]], st], axis=1))
    states_t = pd.concat(calls)
    for old in ("Th17", "Th1", "TRM"):                      # the current per cell calls, against the draft
        was = m["xenium_cell_type_current"].astype(str).eq(old)
        inside = states_t["xenium_cell_type_current"].astype(str).eq(old)
        rows.append({"cells": f"current {old} calls", "n": int(was.sum()),
                     "in_new_T_cells": int(inside.sum()),
                     f"{old}_n": int(states_t.loc[inside, old].sum()),
                     "new_labels_of_the_rest": "; ".join(f"{k} {v:,}" for k, v in
                                                          m.loc[was & ~m["cell_id"].isin(states_t["cell_id"]), "xenium_cell_type"]
                                                          .astype(str).value_counts().head(4).items())})
    summary = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    states_t.to_parquet(f"{args.out}_states.parquet", index=False)
    summary.to_csv(f"{args.out}_summary.csv", index=False)
    pd.set_option("display.width", 250)
    print(summary.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
