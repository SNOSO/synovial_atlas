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


def train_test_masks(cell_samples, splits, fold):
    """Boolean masks over cells for a given fold. Train only samples are always in
    training; excluded samples are in neither."""
    f = pd.Series(splits.set_index("sample")["fold"])
    cf = pd.Series(cell_samples).astype(str).map(f).to_numpy()
    test = cf == fold
    train = (cf != fold) & (cf != EXCLUDED)
    return train, test
