"""Consistent inclusion, pairing and data checks for saved recording tables."""

import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests

from config import (
    FOLDERS,
    METRICS,
    OPTIONS,
    PREP,
    PROJECT,
    STATES,
    TEMPORAL,
    TRANSITIONS,
    K,
    input_path,
)

KEYS = ["Group", "subject"]
QC = ["n_bad_chans", "n_removed_icas_total"]


def read(path):
    if not PROJECT:
        return pd.read_csv(path, dtype={"subject": str, "Subject_Model": str})
    # Metrics generated from EEG already use the internal names and comma delimiter.
    if OPTIONS.get("recordings") and path in (TEMPORAL, TRANSITIONS):
        return pd.read_csv(
            path,
            dtype={"Group": str, "subject": str, "Microstate": str, "From": str, "To": str},
            keep_default_na=False,
        )
    aliases = OPTIONS.get("columns", {})
    if path.suffix.lower() == ".xlsx":
        data = pd.read_excel(path, dtype=str, keep_default_na=False)
    else:
        sep = "\t" if path.suffix.lower() == ".tsv" else OPTIONS.get("delimiter", ",")
        data = pd.read_csv(path, sep=sep, dtype=str, keep_default_na=False)
    data = data.rename(columns=aliases)
    if data.columns.duplicated().any():
        raise ValueError(f"Duplicate column names after renaming in {path}")
    for column in ["Group", "subject", "Subject_Model", "Microstate", "From", "To", "Sex"]:
        if column in data:
            data[column] = data[column].str.strip().replace("", np.nan)
    for column in [*METRICS, *QC, "TransitionProbability", "Age"]:
        if column in data:
            data[column] = pd.to_numeric(data[column], errors="raise")
    return data


def quality():
    if PROJECT:
        qc = read(input_path("qc"))[KEYS + QC].copy()
        if (
            qc.duplicated(KEYS).any()
            or (qc[QC] < 0).any().any()
            or not np.isfinite(qc[QC]).all().all()
        ):
            raise ValueError("Use one complete row per recording with nonnegative QC counts.")
        return qc.assign(included=True)
    tables = []
    for name, key in FOLDERS.items():
        path = PREP / f"preprocess_{key}" / f"process_stats_{key}.csv"
        data = read(path)[["subject", *QC]].copy()
        if (
            data.empty
            or data.isna().any().any()
            or data.subject.duplicated().any()
            or not data.subject.str.fullmatch(r"sub-[a-zA-Z0-9]+").all()
            or not np.isfinite(data[QC]).all().all()
            or (data[QC] < 0).any().any()
        ):
            raise ValueError(f"Check missing, duplicate or invalid QC records in {path}")
        tables.append(data.assign(Group=name, included=data.n_bad_chans.le(10)))
    return pd.concat(tables, ignore_index=True)


def validate(data, columns, expected):
    if data[KEYS + columns].isna().any().any() or data.duplicated(KEYS + columns).any():
        raise ValueError("Incomplete or duplicated recording keys")
    if set(data.Group) != set(FOLDERS) or data.subject.str.strip().eq("").any():
        raise ValueError("Expected the configured groups and nonempty subject IDs")
    if not data.groupby(KEYS).size().eq(expected).all():
        raise ValueError("Incomplete recording profiles")
    if not PROJECT and "Template" in data and not data.Template.eq(f"pooled_k{K}").all():
        raise ValueError("Wrong pooled solution for this analysis")


def temporal(path=TEMPORAL):
    data = read(path)
    validate(data, ["Microstate"], K)
    if set(data.Microstate) != set(STATES) or not np.isfinite(data[METRICS]).all().all():
        raise ValueError("Invalid microstate labels or nonfinite temporal outcomes")
    if (
        (data[METRICS] < 0).any().any()
        or data[METRICS[0]].gt(1).any()
        or data[METRICS[3]].gt(100).any()
    ):
        raise ValueError("Check temporal units and ranges")
    return data[KEYS + ["Microstate", *METRICS]].copy()


def transitions(path=TRANSITIONS):
    data = read(path)
    validate(data, ["From", "To"], K * (K - 1))
    p = data.TransitionProbability
    if (
        not p.between(0, 1).all()
        or data.From.eq(data.To).any()
        or set(data.From) != set(STATES)
        or set(data.To) != set(STATES)
    ):
        raise ValueError("Invalid non-self transitions")
    sums = data.groupby(KEYS + ["From"]).TransitionProbability.sum()
    if not np.allclose(sums, 1, atol=1e-6):
        raise ValueError("Outgoing probabilities must sum to one. Inspect empty rows.")
    return data[KEYS + ["From", "To", "TransitionProbability"]].copy()


def samples(table, pain, control, paired):
    a, b = table.loc[pain], table.loc[control]
    if paired:
        common = a.index.intersection(b.index)
        a, b = a.loc[common], b.loc[common]
    if min(len(a), len(b)) < 3:
        raise ValueError(f"Insufficient observations for {pain}")
    return a.to_numpy(float), b.to_numpy(float)


def correct(data, family, size, column="p_value", output="p_corrected"):
    """Apply BH to each complete, predefined family. Never drop failed tests."""
    groups = data.groupby(family, dropna=False)[column]
    if not groups.size().eq(size).all() or not data[column].between(0, 1).all():
        raise ValueError(f"Expected {size} valid P values per {family}")
    data[output] = groups.transform(lambda p: multipletests(p, method="fdr_bh")[1])
    return data
