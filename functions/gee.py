"""Participant-clustered Gaussian GEE for planned pain-control contrasts."""

import numpy as np
import pandas as pd
import statsmodels.api as sm
from patsy import build_design_matrices

from config import CONTRASTS, METADATA, NAMES, PAIRS, PROJECT, PUBLIC, RESULTS
from functions.records import KEYS, QC, quality, read


def prepare(data, qc=False, metadata=METADATA):
    demo = read(metadata)[KEYS + ["Subject_Model", "Age", "Sex"]]
    if demo.duplicated(KEYS).any() or demo.duplicated(["Group", "Subject_Model"]).any():
        raise ValueError("Each recording and participant must be unique within group")
    out = data.merge(demo, on=KEYS, how="left", validate="many_to_one")
    if qc:
        selected = quality()
        out = out.merge(
            selected.loc[selected.included, KEYS + QC], how="left", on=KEYS, validate="many_to_one"
        )
    if out.isna().any().any() or out.Subject_Model.str.strip().eq("").any():
        raise ValueError("Missing demographics, participant linkage, QC or outcome")
    out["Age_c"] = pd.to_numeric(out.Age) - pd.to_numeric(out.Age).mean()
    out["Pair"] = out.Group.map({g: a for a, b, _, _ in PAIRS for g in (a, b)})
    out["Condition"] = np.where(out.Group.isin(NAMES), "Pain", "Control")
    if out.groupby("Subject_Model").Sex.nunique().gt(1).any():
        raise ValueError("Check sex coding for linked participants")
    ids = out[KEYS + ["Subject_Model"]].drop_duplicates().set_index(KEYS).Subject_Model
    for pain, control, _, paired in PAIRS:
        left, right = ids.loc[pain], ids.loc[control]
        overlap = set(left) & set(right)
        if paired:
            common = left.index.intersection(right.index)
            if not left.loc[common].equals(right.loc[common]) or len(common) != len(overlap):
                raise ValueError("Paired recording IDs and harmonized IDs disagree")
        elif overlap:
            raise ValueError(f"Overlapping participants in independent comparison {pain}")
    return out


def fit(data, outcome, *, log=False, qc=False):
    frame = data.copy()
    if log and (frame[outcome] <= 0).any():
        raise ValueError(f"Log transform requires positive values of {outcome}")
    frame["Y"] = np.log(frame[outcome]) if log else frame[outcome]
    terms = "C(Pair) * C(Condition)"
    formula = f"Y ~ {terms} + Age_c + C(Sex)"
    if qc:
        formula += " + " + " + ".join(QC)
    model = sm.GEE.from_formula(
        formula,
        groups="Subject_Model",
        data=frame,
        family=sm.families.Gaussian(),
        cov_struct=sm.cov_struct.Exchangeable(),
        missing="raise",
    )
    if np.linalg.matrix_rank(model.exog) < model.exog.shape[1]:
        raise ValueError("Rank deficient GEE design")
    result = model.fit(maxiter=200, cov_type="bias_reduced")
    if not result.converged:
        raise RuntimeError(f"GEE did not converge for {outcome}")
    return result


def effects(result):
    """Build pain minus control design rows at identical covariate values."""
    info = result.model.data.design_info
    frame = result.model.data.frame.iloc[[0] * (2 * len(NAMES))].copy()
    frame["Pair"] = np.repeat(NAMES, 2)
    frame["Condition"] = ["Pain", "Control"] * len(NAMES)
    x = np.asarray(build_design_matrices([info], frame)[0])
    return dict(zip(NAMES, x[::2] - x[1::2]))


def estimate(result, vector):
    test = result.t_test(vector)
    low, high = test.conf_int()[0]
    return dict(
        beta=np.asarray(test.effect).item(),
        SE=np.asarray(test.sd).item(),
        CI_low=low,
        CI_high=high,
        z_value=np.asarray(test.tvalue).item(),
        p_value=np.asarray(test.pvalue).item(),
        N_rows=int(result.nobs),
        N_clusters=len(result.model.group_labels),
        Converged=result.converged,
    )


def contrasts(result):
    vectors = effects(result)
    for left, right in CONTRASTS:
        yield dict(
            Contrast=f"{left}_minus_{right}_difference",
            **estimate(result, vectors[left] - vectors[right]),
        )


def export(table, filename, *, log=False):
    assert table.N_clusters.nunique() == 1 and table.N_rows.nunique() == 1
    if log:
        table["exp_beta"] = np.exp(table.beta)
        table["exp_low"] = np.exp(table.CI_low)
        table["exp_high"] = np.exp(table.CI_high)
    if "Contrast" in table:
        table = table.rename(
            columns=dict(
                beta="estimate_difference_of_differences",
                CI_low="CI95_low",
                CI_high="CI95_high",
            )
        )
    table.to_csv(RESULTS / (filename + ".csv"), index=False)
    if not PROJECT:
        table.to_csv(PUBLIC / (filename + ".csv"), index=False)
