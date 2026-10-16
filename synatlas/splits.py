"""Donor level train and test splits for the synovial reference.

Repeat biopsies carry their own subject IDs (300-0251F2 for 300-0251V0, and so on),
so donors are grouped on the subject ID with the visit suffix removed. Each donor
group is assigned to exactly one test fold, and a group's stratum is the CTAP of its
original biopsy. OA donors (no CTAP) form their own stratum and by default are kept out
of every test fold but used for training; the split table records them as train_only_OA.
"""
import re

import numpy as np
import pandas as pd

# The three repeat biopsies named in the project plan, as (repeat sample, original sample).
KNOWN_REPEATS = [("BRI-629", "BRI-627"), ("BRI-633R", "BRI-631"), ("BRI-637R", "BRI-635")]

_SUBJECT = re.compile(r"^(\d{3}-\d{4})")


def donor_group(subject_id):
    m = _SUBJECT.match(str(subject_id))
    if m is None:
        raise ValueError(f"unexpected subject_id format: {subject_id!r}")
    return m.group(1)


def sample_table(obs):
    """One row per sample with its donor group, stratum and cell count."""
    s = (obs.groupby("sample", observed=True)
            .agg(subject_id=("subject_id", "first"), CTAP=("CTAP", "first"),
                 tissue_type=("tissue_type", "first"), n_cells=("sample", "size"))
            .reset_index())
    s["subject_id"] = s["subject_id"].astype(str)
    s["donor"] = s["subject_id"].map(donor_group)
    s["is_OA"] = s["tissue_type"].astype(str).eq("Arthroplasty")
    # a donor's stratum comes from whichever of its samples has a CTAP (the original biopsy)
    ctap = s.dropna(subset=["CTAP"]).groupby("donor")["CTAP"].first().astype(str)
    s["stratum"] = s["donor"].map(ctap)
    s.loc[s["is_OA"], "stratum"] = "OA"
    if s["stratum"].isna().any():
        raise ValueError(f"donors with no stratum: {s.loc[s.stratum.isna(), 'donor'].unique()}")
    _check_repeats(s)
    return s


def _check_repeats(s):
    by_sample = s.set_index("sample")["donor"]
    for rep, orig in KNOWN_REPEATS:
        if rep in by_sample.index and orig in by_sample.index:
            assert by_sample[rep] == by_sample[orig], (rep, orig, by_sample[rep], by_sample[orig])


# fold codes for samples that are never in a test fold
EXCLUDED = -1    # in neither training nor test
TRAIN_ONLY = -2  # always in training (OA by default)


def _oa_codes(s, oa):
    if oa not in ("train", "exclude", "test"):
        raise ValueError(f"oa must be train, exclude or test, not {oa!r}")
    return s["stratum"].eq("OA") & (oa != "test"), TRAIN_ONLY if oa == "train" else EXCLUDED


def _roles(s):
    s["role"] = np.select([s.fold >= 0, s.fold == TRAIN_ONLY], ["test_fold", "train_only"], "excluded")
    s.loc[s.stratum.eq("OA") & s.role.ne("test_fold"), "role"] += "_OA"
    return s


def donor_kfold(samples, n_folds=5, seed=0, oa="train"):
    """Stratified K fold over donor groups. Returns samples with 'fold' and 'role' columns.

    oa="train" (default) keeps OA donors out of every test fold but in every training
    set; "exclude" drops them entirely; "test" deals them into folds like any stratum.
    """
    s = samples.copy()
    is_oa, oa_code = _oa_codes(s, oa)
    donors = s.loc[~is_oa].drop_duplicates("donor")[["donor", "stratum"]]
    rng = np.random.default_rng(seed)
    assignment = {}
    # deal donors within each stratum round robin after a shuffle; the starting fold
    # rotates between strata so small strata do not all land in fold 0
    offset = 0
    for _, grp in donors.groupby("stratum", sort=True):
        d = grp["donor"].to_numpy()
        rng.shuffle(d)
        for i, donor in enumerate(d):
            assignment[donor] = (offset + i) % n_folds
        offset += len(d)
    s["fold"] = s["donor"].map(assignment)
    s.loc[is_oa, "fold"] = oa_code
    s["fold"] = s["fold"].astype(int)
    return _roles(s)


def leave_one_ctap_out(samples, oa="train"):
    """One fold per CTAP: train on all other strata, test on the held out one."""
    s = samples.copy()
    is_oa, oa_code = _oa_codes(s, oa)
    strata = sorted(s.loc[~is_oa, "stratum"].unique())
    code = {x: i for i, x in enumerate(strata)}
    s["fold"] = s["stratum"].map(code)
    s.loc[is_oa, "fold"] = oa_code
    s["fold"] = s["fold"].astype(int)
    return _roles(s)


def inner_validation(splits, frac=0.1, seed=0):
    """Inner validation donors inside each test fold's training set: about frac of the training
    donor groups, taken from every stratum (OA included) in proportion to its size, seeded per
    fold. The test folds are untouched. Returns one row per (fold, sample) with role test, train,
    inner_val or excluded."""
    folds = sorted(int(k) for k in splits["fold"].unique() if k >= 0)
    rows = []
    for k in folds:
        train = splits[(splits.fold != k) & (splits.fold != EXCLUDED)]
        donors = train.drop_duplicates("donor")[["donor", "stratum"]]
        n_val = max(1, int(np.floor(frac * len(donors) + 0.5)))
        size = donors.groupby("stratum").size().sort_index()
        quota = size * n_val / len(donors)
        take = np.floor(quota).astype(int)
        extra = (quota - take).sort_values(ascending=False, kind="stable").index[:n_val - take.sum()]
        take.loc[extra] += 1                        # largest remainders, ties in stratum order
        rng = np.random.default_rng([seed, k])
        val = set()
        for stratum, grp in donors.groupby("stratum", sort=True):
            d = grp["donor"].to_numpy().copy()
            rng.shuffle(d)
            val.update(d[:take[stratum]])
        role = np.select([splits.fold.eq(k), splits.fold.eq(EXCLUDED), splits.donor.isin(val)],
                         ["test", "excluded", "inner_val"], "train")
        rows.append(splits[["sample", "donor", "stratum"]].assign(fold=k, role=role))
    return pd.concat(rows, ignore_index=True)


def inner_masks(cell_samples, inner, fold):
    """Boolean masks over cells (train, inner validation, test) for one fold of an inner_validation table."""
    role = inner[inner.fold == fold].set_index("sample")["role"]
    r = pd.Series(cell_samples).astype(str).map(role).to_numpy()
    return r == "train", r == "inner_val", r == "test"


def deal_oa(splits, seed=0):
    """OA donor groups dealt into the existing test folds, round robin after a seeded shuffle,
    so held out OA donors can be scored (goal 6) while every other sample keeps its fold."""
    s = splits.copy()
    folds = sorted(int(k) for k in s["fold"].unique() if k >= 0)
    oa = s["stratum"].eq("OA")
    d = s.loc[oa, "donor"].drop_duplicates().to_numpy().copy()
    np.random.default_rng(seed).shuffle(d)
    s.loc[oa, "fold"] = s.loc[oa, "donor"].map({x: folds[i % len(folds)] for i, x in enumerate(d)})
    s["fold"] = s["fold"].astype(int)
    s = _roles(s)
    assert (s.loc[~oa, "fold"].to_numpy() == splits.loc[~oa, "fold"].to_numpy()).all(), "a non OA fold moved"
    return s


def train_test_masks(cell_samples, splits, fold):
    """Boolean masks over cells for a given fold. Train only samples are always in
    training; excluded samples are in neither."""
    f = pd.Series(splits.set_index("sample")["fold"])
    cf = pd.Series(cell_samples).astype(str).map(f).to_numpy()
    test = cf == fold
    train = (cf != fold) & (cf != EXCLUDED)
    return train, test
