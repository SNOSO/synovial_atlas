"""Conformal calibration (phase1/conformal_check.py, notes/conformal_calibration.md), on made up data: the predictive
mixture's CDF, randomized PIT and quantiles, CDF pooling's and repeated subsampling's cutoffs, the held out stage's
guard on a throwaway git repo and without git, the record's checksums of the contest's files, and the held out stage's
refusals of debugging settings."""
import hashlib
import json
import os
import pathlib
import re
import subprocess
import sys
import types

import numpy as np
import pytest
from scipy.stats import nbinom

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "phase1"))
from synatlas import cvae  # noqa: E402
import conformal_check as C  # noqa: E402


def scipy_mixture_cdf(mean, theta, y):
    th = np.broadcast_to(theta, mean.shape)
    return nbinom.cdf(np.broadcast_to(y, mean.shape), th, th / (th + mean)).mean(0)


def test_mixture_cdf_matches_scipy_with_one_thread_and_several():
    rng = np.random.default_rng(0)
    mean = rng.gamma(2.0, 20.0, size=(37, 50, 6))                  # draws x cells x proteins
    theta = rng.uniform(0.5, 30.0, size=6)
    y = np.floor(rng.gamma(2.0, 25.0, size=(50, 6)))
    y[0], y[1] = -1.0, 0.0                                         # below 0 the CDF is 0
    one = cvae.mixture_cdf(mean, theta, y, threads=1)
    several = cvae.mixture_cdf(mean, theta, y, threads=4)
    assert np.array_equal(one, several)
    assert (one[0] == 0).all()
    np.testing.assert_allclose(one, scipy_mixture_cdf(mean, theta, y), rtol=1e-12, atol=1e-15)


def test_randomized_pit_on_a_single_nb():
    rng = np.random.default_rng(1)
    mu, theta = np.array([0.4, 3.0, 40.0, 250.0]), np.array([0.7, 2.0, 9.0, 25.0])
    p = theta / (theta + mu)
    obs = nbinom.rvs(theta, p, size=(4000, 4), random_state=rng).astype(np.float64)
    v = rng.random(obs.shape)
    got = cvae.randomized_pit(np.broadcast_to(mu, obs.shape)[None], theta, obs, v)   # one draw: the NB itself
    np.testing.assert_allclose(got, nbinom.cdf(obs - 1, theta, p) + v * nbinom.pmf(obs, theta, p), rtol=1e-10,
                               atol=1e-12)
    for j in range(4):                                             # counts from the NB give uniform PITs
        assert abs((got[:, j] < 0.05).mean() - 0.05) < 0.015
        assert abs(got[:, j].mean() - 0.5) < 0.02


def test_mixture_quantile_on_a_single_nb():
    mu = np.array([[0.4, 3.0, 40.0, 250.0], [1.5, 0.05, 12.0, 600.0]])    # cells x proteins
    theta = np.array([0.7, 2.0, 9.0, 25.0])
    p = theta / (theta + mu)
    for q in (0.05, 0.3, 0.5, 0.95, 0.999):
        y = cvae.mixture_quantile(mu[None], theta, q)
        assert (nbinom.cdf(y, theta, p) >= q).all() and (nbinom.cdf(y - 1, theta, p) < q).all()
        assert np.array_equal(y, nbinom.ppf(q, theta, p))


def test_pool_cutoffs_weights_donors_equally():
    # donors A (1 value), B (4) and C (5), each weighing 1/3, so the averaged CDF climbs:
    # 0.02 C 0.067 | 0.10 B 0.150 | 0.20 B 0.233 | 0.30 A 0.567 | 0.40 C 0.633 | 0.50 C 0.700 | 0.60 B 0.783 |
    # 0.70 B 0.867 | 0.80 C 0.933 | 0.90 C 1
    x = np.array([0.30, 0.10, 0.20, 0.60, 0.70, 0.02, 0.40, 0.50, 0.80, 0.90])
    donor = np.array([0, 1, 1, 1, 1, 2, 2, 2, 2, 2])
    o = np.random.default_rng(2).permutation(len(x))
    assert C.pool_cutoffs(x[o], donor[o], 0.25, 0.75) == (0.30, 0.60)            # the cells pooled: 0.20 and 0.70
    assert C.pool_cutoffs(x[o], donor[o]) == (0.02, 0.90)
    # 99 cells below 0.5 from one donor and one cell at 0.9 from another: the single cell holds half the weight
    x2, d2 = np.r_[np.arange(99) / 200, 0.9], np.r_[np.zeros(99, dtype=int), 1]
    assert C.pool_cutoffs(x2, d2) == (9 / 200, 0.9)


class EachCellOnce:
    """In place of the generator: with B cells per donor, draw b takes every donor's cell b, so the B draws pool all
    the values once each."""

    def __init__(self, B):
        self.B = B

    def random(self, shape):
        assert shape[0] == self.B
        return np.broadcast_to(((np.arange(self.B) + 0.5) / self.B)[:, None], shape).copy()


def test_subsample_cutoffs_open_at_19_donors():
    rng = np.random.default_rng(3)
    x, donor = rng.random(19 * 30), np.repeat(np.arange(19), 30)
    assert C.subsample_cutoffs(x, donor, 100, rng) == (-np.inf, np.inf)


@pytest.mark.parametrize("k, m", [(20, 5), (26, 35)])
def test_subsample_cutoffs_at_position_m_from_each_end(k, m):
    # m = ceil(B (0.05 (k + 1) - 1)) with B = 100: position 5 from each end of the 2,000 values sorted at 20 donors,
    # position 35 of 2,600 at 26
    B, rng = 100, np.random.default_rng(4)
    x = rng.permutation(k * B) / (k * B)
    donor = rng.permutation(np.repeat(np.arange(k), B))
    v = np.sort(x)
    assert C.subsample_cutoffs(x, donor, B, EachCellOnce(B)) == (v[m - 1], v[-m])


def run_git(repo, *a):
    env = {**os.environ, "GIT_AUTHOR_NAME": "test", "GIT_AUTHOR_EMAIL": "test@example.invalid",
           "GIT_COMMITTER_NAME": "test", "GIT_COMMITTER_EMAIL": "test@example.invalid"}
    return subprocess.run(["git", "-C", str(repo), "-c", "commit.gpgsign=false", "-c", "core.hooksPath=/dev/null", *a],
                          capture_output=True, text=True, env=env, check=True).stdout.strip()


def commit(repo, message, files):
    for name, text in files.items():
        (repo / name).parent.mkdir(parents=True, exist_ok=True)
        (repo / name).write_text(text, encoding="utf-8")
    run_git(repo, "add", "-A")
    run_git(repo, "commit", "-q", "-m", message)
    return run_git(repo, "rev-parse", "HEAD")


def refused(commit_):
    with pytest.raises(SystemExit) as e:
        C.recorded_commit(commit_)
    return str(e.value)


@pytest.fixture
def throwaway(tmp_path, monkeypatch):
    """A git repo with a record before its note commit, the note commit, a README edit without the marker, a record
    off HEAD's history and the record; conformal_check's NOTE_COMMIT and repo folder replaced by its own."""
    repo = tmp_path / "repo"
    repo.mkdir()
    run_git(repo, "init", "-q")
    c = {"before": commit(repo, "a record before the note", {"README.md": f"# Repo\n\n{C.MARKER}\n"}),
         "note": commit(repo, "the note", {"README.md": "# Repo\n", "notes/note.md": "the note\n"}),
         "no_marker": commit(repo, "a README edit, no marker", {"README.md": "# Repo\n\nmore text\n"})}
    main = run_git(repo, "rev-parse", "--abbrev-ref", "HEAD")
    run_git(repo, "checkout", "-q", "-b", "side")
    c["side"] = commit(repo, "a record off HEAD's history", {"README.md": f"# Repo\n\nmore text\n\n{C.MARKER}\n"})
    run_git(repo, "checkout", "-q", main)
    c["record"] = commit(repo, "the record", {"README.md": f"# Repo\n\nmore text\n\n{C.MARKER}\n\nthe method, τ\n"})
    monkeypatch.setattr(C, "ROOT", str(repo))
    monkeypatch.setattr(C, "NOTE_COMMIT", c["note"][:7])
    return c


def test_guard_with_git(throwaway):
    c = throwaway
    assert "does not come after" in refused(c["before"][:7])
    assert "does not come after" in refused(c["note"][:7])
    assert "does not add the line" in refused(c["no_marker"][:7])
    assert "not an ancestor of HEAD" in refused(c["side"][:7])
    assert "no such commit" in refused("deadbee")
    assert C.recorded_commit(c["record"][:7]) == c["record"]
    assert "the method" in C.recorded_readme(c["record"]) and "the method" not in C.recorded_readme(c["side"])


def test_record_text_the_same_from_git_and_from_the_pack(throwaway, tmp_path, monkeypatch):
    repo, full = pathlib.Path(C.ROOT), throwaway["record"]
    commit(repo, "a README edit after the record", {"README.md": "# Repo\n\nedited after, τ\n"})
    pack = tmp_path / "pack"
    pack.mkdir()
    with open(pack / f"conformal_record_{full}.md", "wb") as f:      # as slurm/pack_code.sh writes it
        subprocess.run(["git", "-C", str(repo), "show", f"{full}:README.md"], stdout=f, check=True)
    on_the_mac = C.recorded_readme(full)
    monkeypatch.setattr(C, "ROOT", str(pack))
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(tmp_path))
    assert not C.has_git() and C.recorded_readme(full) == on_the_mac and "edited after" not in on_the_mac


def test_guard_without_git(tmp_path, monkeypatch):
    pack = tmp_path / "pack"
    pack.mkdir()
    one, two = "abcdef1" + "0" * 33, "abcdef1" + "1" * 33
    (pack / "CODE_VERSION").write_text(f"commit 1234567\ndate 2026-11-04\nconformal_records {one} {two}\n")
    (pack / "README.md").write_text(f"# Repo\n\n{C.MARKER}\n\nthe packed README, edited after the record\n")
    record = f"# Repo\n\n{C.MARKER}\n\nthe record as git shows it, with τ\n"
    (pack / f"conformal_record_{one}.md").write_text(record, encoding="utf-8")
    monkeypatch.setattr(C, "ROOT", str(pack))
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(tmp_path))  # git finds no repository above the pack either
    assert not C.has_git()
    assert C.recorded_commit("abcdef10") == one and C.recorded_commit(two) == two
    assert "not among" in refused("abcdef1")                      # ambiguous: both records start so
    assert "not among" in refused("1234567")                      # the packed commit, not a record
    assert C.recorded_readme(one) == record                       # the record's own README.md, not the packed one
    with pytest.raises(SystemExit, match=f"no conformal_record_{two}.md"):
        C.recorded_readme(two)                                    # listed, but its README.md not packed
    (pack / "CODE_VERSION").write_text("commit 1234567\ndate 2026-11-04\n")
    assert "no conformal_records" in refused(one)


def test_record_checksums_from_the_marker_section():
    a, b = "a" * 64, "b" * 64
    readme = (f"# Repo\n\n## Pass criteria\n\n{C.MARKER}\n\nThe method, the pick and the pass line.\n\n"
              f"- `calibration.csv` SHA256 `{a}`\n- `summary.json` SHA256 `{b.upper()}`\n"
              f"- `heldout_summary.json` SHA256 `{'c' * 64}`\n"
              f"{'d' * 64}  results/phase1_cvae/conformal_x/contest.csv\n\n"
              f"#### Later in the record\n\n## Next section\n\n- `summary.json` SHA256 `{'e' * 64}`\n")
    assert C.record_checksums(readme) == {"calibration.csv": a, "summary.json": b}
    as_shasum = readme.replace(f"- `calibration.csv` SHA256 `{a}`", f"{a}  results/conformal_x/calibration.csv")
    assert C.record_checksums(as_shasum) == {"calibration.csv": a, "summary.json": b}
    second = readme.replace("#### Later", f"- `summary.json` `{'f' * 64}`\n#### Later")   # two for summary.json
    for text, why in ((readme.replace(f"`{a}`", ""), "one SHA256 for each"),
                      (readme + f"\n{C.MARKER}\n", "2 times"),
                      (second, "one SHA256 for each"),
                      (readme.replace("SHA256 `" + a, "and summary.json SHA256 `" + a), "per line")):
        with pytest.raises(SystemExit, match=why):
            C.record_checksums(text)


def test_calibration_files_checked_against_the_record(tmp_path):
    (tmp_path / "calibration.csv").write_text("cell_type,protein,pool_lower,pool_upper\nT cell,CD3,0.05,0.97\n")
    (tmp_path / "summary.json").write_text('{"pick": "pool", "ra_inner_donors": 27}')
    sums = {f: hashlib.sha256((tmp_path / f).read_bytes()).hexdigest() for f in C.RECORDED_FILES}
    cal, summary, got = C.calibration_files(str(tmp_path), sums)
    assert got == sums and summary["pick"] == "pool" and cal.loc[("T cell", "CD3"), "pool_upper"] == 0.97
    assert C.calibration_files(str(tmp_path), None)[2] == sums                  # --debug-inner: hashed, not checked
    with pytest.raises(SystemExit, match="differ from the record"):
        C.calibration_files(str(tmp_path), {**sums, "summary.json": "0" * 64})


def run_settings(tmp_path, **changes):
    """A real held out run's settings: the defaults, with changes."""
    return types.SimpleNamespace(**{"max_cells": 0, "folds": [0, 1, 2, 3, 4], "min_cells": 20,
                                    "out": str(tmp_path / "out"), **changes})


def test_full_run_takes_the_defaults_on_cuda(tmp_path):
    C.full_run(run_settings(tmp_path), "cuda")
    C.full_run(run_settings(tmp_path), "cuda:0")


@pytest.mark.parametrize("device, changes, why", [
    ("mps", {}, "the device is mps, not cuda"),
    ("cpu", {}, "the device is cpu, not cuda"),
    ("cuda", {"max_cells": 300}, "--max-cells 300"),
    ("cuda", {"folds": [0]}, "--folds 0, not all five"),
    ("cuda", {"folds": [0, 1, 2, 3]}, "--folds 0 1 2 3, not all five"),
    ("cuda", {"min_cells": 1}, "--min-cells 1, not 20"),
], ids=["device=mps", "device=cpu", "max_cells=300", "folds=0", "folds=0,1,2,3", "min_cells=1"])
def test_full_run_refuses(tmp_path, device, changes, why):
    with pytest.raises(SystemExit, match=re.escape(why)):
        C.full_run(run_settings(tmp_path, **changes), device)


def test_full_run_refuses_auto_without_cuda(tmp_path, monkeypatch):
    import torch
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)  # as on the Mac
    with pytest.raises(SystemExit, match="not cuda"):
        C.full_run(run_settings(tmp_path), C.T.pick_device("auto"))


def test_full_run_refuses_an_out_that_holds_a_summary(tmp_path):
    (tmp_path / "out").mkdir()
    (tmp_path / "out" / "heldout_summary.json").write_text("{}")
    with pytest.raises(SystemExit, match="already holds heldout_summary.json: the stage runs once"):
        C.full_run(run_settings(tmp_path), "cuda")


def contest_summary(**changes):
    """A full cuda contest's summary.json of the run r, with changes."""
    return {"run": "r", "stage": "contest", "device": "cuda", **C.CONTEST_DEFAULTS, "pick": "pool",
            "tau_factor_all_donors": 2.0, "ra_inner_donors": 27, **changes}


def test_full_contest_takes_a_full_cuda_contest():
    C.full_contest(json.loads(json.dumps(contest_summary())), "r")             # as read back from summary.json


@pytest.mark.parametrize("changes", [{"run": "other"}, {"stage": "heldout"}, {"device": "mps"}, {"device": "cpu"},
                                     {"folds": [0]}, {"max_cells": 300}, {"min_cells": 1}, {"B": 50}, {"B": None},
                                     {"tau_grid": [1.0, 2.0]}, {"width_cells": 0}, {"seed": 1}],
                         ids=lambda c: "{}={}".format(*next(iter(c.items()))))
def test_full_contest_refuses(changes):
    (key, value), = changes.items()
    with pytest.raises(SystemExit, match=re.escape(f"{key} {value!r}")):
        C.full_contest(json.loads(json.dumps(contest_summary(**changes))), "r")


class Loaded(Exception):
    """Raised in place of setup(): the stage got as far as loading."""


def loaded(args):
    raise Loaded


def test_main_refuses_before_anything_loads(throwaway, tmp_path, monkeypatch):
    """Through main(), with a record listing a full cuda contest's checksums: another device, a changed summary.json
    and a used --out stop before setup(), and the right settings reach it."""
    contest = tmp_path / "contest"
    contest.mkdir()
    (contest / "calibration.csv").write_text("cell_type,protein,pool_lower,pool_upper\nT cell,CD3,0.05,0.97\n")
    (contest / "summary.json").write_text(json.dumps(contest_summary()))
    sums = {f: hashlib.sha256((contest / f).read_bytes()).hexdigest() for f in C.RECORDED_FILES}
    repo = pathlib.Path(C.ROOT)
    commit(repo, "the record taken out", {"README.md": "# Repo\n"})
    rec = commit(repo, "the record with its checksums", {"README.md": f"# Repo\n\n{C.MARKER}\n\n" + "".join(
        f"- `{f}` SHA256 `{s}`\n" for f, s in sums.items())})
    monkeypatch.setattr(C, "setup", loaded)
    argv = lambda out, device: ["conformal_check.py", "--work", str(tmp_path), "--run", "r", "--stage", "heldout",
                                "--recorded", rec[:7], "--calibration", str(contest), "--out", str(out),
                                "--device", device]
    monkeypatch.setattr(sys, "argv", argv(tmp_path / "out", "cpu"))
    with pytest.raises(SystemExit, match="the device is cpu, not cuda"):
        C.main()
    monkeypatch.setattr(sys, "argv", argv(tmp_path / "out", "cuda"))
    with pytest.raises(Loaded):
        C.main()
    (tmp_path / "used").mkdir()
    (tmp_path / "used" / "heldout_summary.json").write_text("{}")
    monkeypatch.setattr(sys, "argv", argv(tmp_path / "used", "cuda"))
    with pytest.raises(SystemExit, match="the stage runs once"):
        C.main()
    (contest / "summary.json").write_text(json.dumps(contest_summary(device="mps")))
    monkeypatch.setattr(sys, "argv", argv(tmp_path / "out", "cuda"))
    with pytest.raises(SystemExit, match="differ from the record"):
        C.main()
