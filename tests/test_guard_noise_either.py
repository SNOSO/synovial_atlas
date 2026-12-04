"""phase1/guard_noise_either.py on a made up guard_noise.py output folder: a family fails against either version when
its lowest centered bin over both versions' tested bins is below the guard, the 20% rule resets the guard to the 80%
limit only when it's crossed, only the deciding family (both slides, sixteen, bracket mixing) sets the guard while the
others are reported only, the label follows where it runs, and its checks stop it before anything is written."""
import json
import os
import sys

import numpy as np
import pandas as pd
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "phase1"))
import guard_noise as G  # noqa: E402
import guard_noise_either as GE  # noqa: E402

SLIDES = ["S1", "S2"]
VERSIONS = ["inner_e1000", "phase 1's totalVI"]
KINDS = {"depth": ["under 100", "100 to 249"], "equal mixing": ["m1", "m2"], "bracket mixing": ["m1", "m2"]}


def write_guard_folder(folder, rng, scale):
    """bins.csv, draws.npz and families.csv in guard_noise.py's layout; one bin untested on both versions."""
    rows = [{"slide": s, "baseline": b, "kind": k, "bin": lab, "tested": (s, k, lab) != ("S2", "depth", "under 100")}
            for s in SLIDES for b in VERSIONS for k, labs in KINDS.items() for lab in labs]
    bins = pd.DataFrame(rows)
    draws = rng.normal(0, scale, (400, len(bins))) + rng.normal(0, scale, (400, 1))     # the same donors: correlated
    draws[5, 3] = np.nan                                                                 # a resampling short of cells
    labels = np.array([f"{r.slide}|{r.baseline}|{r.kind}|{r.bin}" for r in bins.itertuples()])
    np.savez_compressed(folder / "draws.npz", draws=draws, points=np.zeros(len(bins)), bins=labels)
    bins.to_csv(folder / "bins.csv", index=False)
    fams = []
    families = ([(s, n, k) for s in SLIDES for n, k in GE.FAMILIES] + [("both slides", n, k) for n, k in GE.BOTH])
    for base in VERSIONS:
        for where, name, kinds in families:
            sel = (bins.baseline == base) & bins.kind.isin(kinds) & bins.tested
            if where != "both slides":
                sel &= bins.slide == where
            fams.append({"baseline": base, "slides": where, "family": name,
                         **G.family_stats(draws[:, np.flatnonzero(sel.to_numpy())])})
    pd.DataFrame(fams).to_csv(folder / "families.csv", index=False)
    return draws, bins


def run(folder, out):
    GE.main(["--draws", str(folder), "--slides", *SLIDES, "--out", str(out)])


@pytest.mark.parametrize("scale, any_over", [(0.005, False), (0.03, True)])
def test_either_version_is_the_union_over_both_versions(tmp_path, monkeypatch, scale, any_over):
    monkeypatch.delenv("SLURM_JOB_ID", raising=False)
    g = tmp_path / "guard"
    g.mkdir()
    draws, bins = write_guard_folder(g, np.random.default_rng(0), scale)
    run(g, tmp_path / "out")
    out = pd.read_csv(tmp_path / "out" / "families_either.csv")
    assert len(out) == 3 * len(SLIDES) + 3
    sel = np.flatnonzero(((bins.kind == "depth") & bins.tested).to_numpy())             # both slides and versions
    low = np.nanmin(draws[:, sel] - np.nanmean(draws[:, sel], axis=0), axis=1)
    row = out[(out.slides == "both slides") & (out.family == "eight depth bins")].iloc[0]
    assert row.bins_both_versions == len(sel) == 6
    assert row.fail_at_guard_either == np.mean(low < G.GUARD)
    for base in VERSIONS:                                     # at least each version's own share
        one = np.flatnonzero(((bins.kind == "depth") & bins.tested & (bins.baseline == base)).to_numpy())
        alone = np.nanmin(draws[:, one] - np.nanmean(draws[:, one], axis=0), axis=1)
        assert row.fail_at_guard_either >= np.mean(alone < G.GUARD)
    assert out.over_20_percent.any() == any_over
    assert (out.guard_if_deciding == np.where(out.fail_at_guard_either > 0.2, out.limit_80_both_rounded,
                                              G.GUARD)).all()
    assert (out.limit_80_both_rounded <= out.limit_80_both).all()                       # away from zero
    summary = json.load(open(tmp_path / "out" / "summary.json"))
    assert summary["label"] == "Mac debugging" and summary["check_largest_difference"] == 0.0
    assert open(tmp_path / "out" / "log.txt").readline().startswith("Mac debugging")
    monkeypatch.setenv("SLURM_JOB_ID", "1")
    run(g, tmp_path / "out_alpine")
    assert json.load(open(tmp_path / "out_alpine" / "summary.json"))["label"] == "Alpine"
    assert open(tmp_path / "out_alpine" / "log.txt").readline().startswith("Alpine")
    again = pd.read_csv(tmp_path / "out_alpine" / "families_either.csv")
    assert again.equals(out)


@pytest.mark.parametrize("scale, over", [(0.005, False), (0.03, True)])
def test_the_deciding_family_alone_sets_the_guard(tmp_path, monkeypatch, scale, over):
    monkeypatch.delenv("SLURM_JOB_ID", raising=False)
    g = tmp_path / "guard"
    g.mkdir()
    write_guard_folder(g, np.random.default_rng(0), scale)
    run(g, tmp_path / "out")
    out = pd.read_csv(tmp_path / "out" / "families_either.csv")
    assert GE.DECIDES == ("both slides", "sixteen, bracket mixing")
    deciding = out[out.decides]
    assert len(deciding) == 1 and tuple(deciding.iloc[0][["slides", "family"]]) == GE.DECIDES
    row = deciding.iloc[0]
    assert bool(row.over_20_percent) == over
    guard = row.limit_80_both_rounded if over else G.GUARD
    assert row.guard_if_deciding == guard and (guard < G.GUARD) == over
    summary = json.load(open(tmp_path / "out" / "summary.json"))
    assert summary["deciding_family"] == {"slides": "both slides", "family": "sixteen, bracket mixing"}
    assert summary["guard_decided"] == guard
    assert summary["guard_tested"] == G.GUARD and "guard" not in summary                # the −0.04 the families test
    assert [r["decides"] for r in summary["families"]] == list(out.decides)
    lines = open(tmp_path / "out" / "log.txt").read().splitlines()
    found = [line for line in lines if "tested bins over both versions" in line]
    assert len(found) == len(out)
    for line in found:
        if line.startswith("both slides, sixteen, bracket mixing ("):
            assert "the family that decides the guard" in line
            assert ("so every tested bin's guard becomes" in line) == over
            assert ("so the guard stays at" in line) == (not over)
        else:
            assert line.endswith("; reported only")
    assert not any("so the rule sets the guard" in line for line in lines)
    assert lines[-1] == f"the guard for every tested bin, from both slides, sixteen, bracket mixing: {guard:+g}"


def test_the_checks_stop_it_before_anything_is_written(tmp_path, monkeypatch):
    monkeypatch.delenv("SLURM_JOB_ID", raising=False)
    g = tmp_path / "guard"
    g.mkdir()
    write_guard_folder(g, np.random.default_rng(1), 0.01)
    f = pd.read_csv(g / "families.csv", float_precision="round_trip")
    f.loc[0, "limit_80"] += 1e-12                                                       # one family off by a little
    f.to_csv(g / "families.csv", index=False)
    with pytest.raises(SystemExit, match="don't reproduce families.csv"):
        run(g, tmp_path / "out1")
    write_guard_folder(g, np.random.default_rng(1), 0.01)
    b = pd.read_csv(g / "bins.csv")
    b.iloc[[0, 1]] = b.iloc[[1, 0]].to_numpy()                                          # bins.csv in another order
    b.to_csv(g / "bins.csv", index=False)
    with pytest.raises(SystemExit, match="don't list the same bins"):
        run(g, tmp_path / "out2")
    write_guard_folder(g, np.random.default_rng(1), 0.01)
    monkeypatch.setattr(GE, "DECIDES", ("both slides", "twenty bins"))                  # a family that isn't there
    with pytest.raises(SystemExit, match="the deciding family"):
        run(g, tmp_path / "out3")
    assert not any((tmp_path / name).exists() for name in ("out1", "out2", "out3"))
