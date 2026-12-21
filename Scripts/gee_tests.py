"""Participant-level Gaussian GEE contrasts, with and without preprocessing covariates."""

import numpy as np
import pandas as pd
from config import METRICS, OPTIONS, PAIRS, PROJECT, PUBLIC, RESULTS, STATES, K
from gee import contrasts, effects, estimate, fit, prepare
from records import QC, correct, temporal, transitions
from scipy.stats import skew


# %% Estimate differences between pain-control comparisons
def analyze(temporal_outcome):
    # Temporal outcomes use natural logs. Transition probabilities stay on their original scale.
    use_qc = not PROJECT or bool(OPTIONS.get("qc"))
    diagnostics = []
    comparisons, predictors, models = [], [], []
    if temporal_outcome:
        frame = prepare(temporal(), qc=use_qc)
        cells = [
            (dict(Microstate=s, Metric=m, Scale="Log"), frame[frame.Microstate == s], m)
            for m in METRICS
            for s in STATES
        ]
    else:
        frame = prepare(transitions())
        cells = [
            (dict(From=a, To=b, Transition=f"{a}_to_{b}"), x, "TransitionProbability")
            for (a, b), x in frame.groupby(["From", "To"])
        ]
    for key, data, outcome in cells:
        log = key.get("Scale") == "Log"
        base = fit(data, outcome, log=log)
        for row in contrasts(base):
            models.append({**key, **row})
        if temporal_outcome and use_qc:
            full = fit(data, outcome, log=log, qc=True)
            for adjusted, fit_result in [(False, base), (True, full)]:
                diagnostics.append(
                    dict(
                        **key,
                        adjusted=adjusted,
                        minimum=data[outcome].min(),
                        residual_skewness=skew(fit_result.resid_response, bias=False),
                        converged=fit_result.converged,
                        clusters=len(fit_result.model.group_labels),
                    )
                )
            for predictor in QC:
                vector = np.eye(len(full.params))[full.params.index.get_loc(predictor)]
                predictors.append(dict(**key, predictor=predictor, **estimate(full, vector)))
            for flag, res in [(False, base), (True, full)]:
                for g, v in effects(res).items():
                    comparisons.append(
                        dict(
                            **key,
                            Comparison=next(f"{a} vs {b}" for a, b, _, _ in PAIRS if a == g),
                            adjusted=flag,
                            **estimate(res, v),
                        )
                    )

    def export(table, filename):
        assert table.N_clusters.nunique() == 1 and table.N_rows.nunique() == 1
        if temporal_outcome:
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

    table = correct(pd.DataFrame(models), "Contrast", 4 * K if temporal_outcome else K * (K - 1))
    if temporal_outcome:
        export(table, "GEE_temporal_across_pair_difference_contrasts")
        if not use_qc:
            return
        pd.DataFrame(diagnostics).to_csv(RESULTS / "residual_log.csv", index=False)
        export(
            correct(pd.DataFrame(comparisons), ["Comparison", "adjusted"], 4 * K), "qc_comparisons"
        )
        export(correct(pd.DataFrame(predictors), "predictor", 4 * K), "qc_associations")
    else:
        export(
            table.rename(columns={"p_corrected": "p_FDR_within20" if K == 5 else "p_corrected"}),
            "GEE_transition_across_pair_difference_contrasts",
        )


if __name__ == "__main__":
    analyze(False)
    analyze(True)
