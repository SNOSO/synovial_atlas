"""phase2/t_states.py: the state rules, their names by subset and the background test."""
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "phase2"))
import t_states as ts  # noqa: E402


def counts(rows):
    return pd.DataFrame({k: dict({g: 0 for g in ts.GENES}, **v) for k, v in rows.items()}).T


def test_rules():
    r = ts.rules(counts({"il17": {"IL17F": 1}, "pair": {"RORC": 1, "CCR6": 2}, "one of the pair": {"CCR6": 3},
                         "ifng and tbx21": {"IFNG": 1, "TBX21": 1}, "tbx21 and cxcr3": {"TBX21": 1, "CXCR3": 1},
                         "ifng alone": {"IFNG": 4}, "trm": {"ITGAE": 1, "CXCR6": 1}, "cxcl13 and icos": {"CXCL13": 1, "ICOS": 1},
                         "cxcl13 alone": {"CXCL13": 5}, "foxp3": {"FOXP3": 1}, "trdc": {"TRDC": 1},
                         "trdc and cd3e": {"TRDC": 1, "CD3E": 2}}))
    met = {cell: sorted(k for k in r.columns if r.loc[cell, k]) for cell in r.index}
    assert met == {"il17": ["type17_strict"], "pair": ["type17_broad"], "one of the pair": [],
                   "ifng and tbx21": ["type1"], "tbx21 and cxcr3": ["type1"], "ifng alone": [], "trm": ["trm"],
                   "cxcl13 and icos": ["tph_tfh"], "cxcl13 alone": [], "foxp3": ["foxp3"], "trdc": [],
                   "trdc and cd3e": ["trdc"]}                       # v2: TRDC needs CD3E (NK cells detect TRDC)
    v1 = ts.rules(counts({"trdc": {"TRDC": 1}}), "v1")
    assert v1.loc["trdc", "trdc"]


def test_names_follow_the_subset():
    t = pd.DataFrame({"t_subset": ["CD4", "CD8", "CD4", "Treg", "unresolved", "CD4"]})
    on = {"type17_strict": [1, 0, 0, 0, 0, 0], "type17_broad": [1, 1, 0, 0, 0, 0], "type1": [0, 0, 1, 0, 0, 0],
          "trm": [0, 0, 0, 0, 1, 0], "tph_tfh": [0, 0, 1, 1, 0, 0], "foxp3": [0, 0, 0, 0, 0, 0], "trdc": [0] * 6}
    for k, v in on.items():
        t[f"state_{k}"] = np.array(v, bool)
    assert ts.name_states(t) == ["Th17 (strict)", "type 17 (broad)", "Th1; Tph/Tfh", "CXCL13+", "TRM", ""]


def test_against_background():
    assert ts.against_background(30, 1000, 0.005)[3]           # 6 times background
    assert not ts.against_background(30, 10000, 0.002)[3]      # 1.5 times
    assert not ts.against_background(10, 100, 0.001)[3]        # fewer than 20 cells
    assert ts.against_background(25, 1000, 0.0)[3]             # no background at all
    assert abs(ts.against_background(30, 1000, 0.005)[1] - 1 / 6) < 1e-9


def test_depth_weighting():
    met_bg = np.r_[np.zeros(900), np.ones(50), np.zeros(50)]                 # 5% as is, all in deep cells
    depth_bg = np.r_[np.full(900, 100.0), np.full(100, 1000.0)]
    depth_t = np.r_[np.full(500, 100.0), np.full(500, 1000.0)]               # T cells: half of them deep
    assert abs(ts.depth_weighted_rate(met_bg, depth_bg, depth_t) - 0.25) < 1e-9


def test_states_are_named_only_above_background_and_flags_only_without_a_subcluster():
    rng = np.random.default_rng(0)
    types = np.array(["CD4_T_cell"] * 1000 + ["CD8_T_cell"] * 1000 + ["Stromal"] * 20000 + ["Unassigned"] * 500, dtype=object)
    n = len(types)
    t4, t8, st = types == "CD4_T_cell", types == "CD8_T_cell", types == "Stromal"
    r = pd.DataFrame({k: np.zeros(n, bool) for k in ts.NAMES})
    r.loc[t4 | t8, "type1"] = rng.random((t4 | t8).sum()) < 0.05            # 5% of T cells, 0.1% of stromal cells
    r.loc[st, "type1"] = rng.random(st.sum()) < 0.001
    r.loc[t4 | t8 | st, "trm"] = rng.random((t4 | t8 | st).sum()) < 0.002   # same rate everywhere
    r.loc[t4, "type17_broad"] = rng.random(t4.sum()) < 0.06                 # CD4 only
    r.loc[t4 | t8, "foxp3"] = rng.random((t4 | t8).sum()) < 0.05
    depth = np.full(n, 400.0)
    rates, named = ts.call_rates(r, types, depth)
    assert named[("type1", "CD4")] and named[("type1", "CD8")]
    assert not named[("trm", "CD4")] and not named[("trm", "CD8")]
    assert named[("type17_broad", "CD4")] and not named[("type17_broad", "CD8")]
    assert named[("foxp3", "CD4")]                                         # no Treg subcluster here
    _, with_tregs = ts.call_rates(r, np.where(np.arange(n) == 0, "Treg", types), depth)
    assert not with_tregs[("foxp3", "CD4")]                                 # a Treg subcluster: no flag
    lab = pd.DataFrame({"cell_id": [str(i) for i in range(n)], "xenium_cell_type": types})
    layer = ts.state_layer(lab, r, named)
    assert len(layer) == 2000 and set(layer["t_subset"]) == {"CD4", "CD8"}
    assert not layer["state_trm"].any() and (layer["state_type1"] == layer["rule_type1"]).all()
    assert (layer["states_version"] == ts.VERSION).all()
