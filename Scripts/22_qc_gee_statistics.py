"""Test preprocessing covariates and compare adjusted and unadjusted log GEE estimates."""

import numpy as np
import pandas as pd
from scipy.stats import skew

from config import METRICS, PAIRS, PUBLIC, RESULTS, STATES, K
from functions.gee import effects, estimate, export, fit, prepare
from functions.records import QC, correct, temporal


def main():
    data_all = prepare(temporal(), qc=True)
    diagnostics, predictors, comparisons = [], [], []
    for outcome in METRICS:
        for state in STATES:
            key = dict(Microstate=state, Metric=outcome, Scale="Log")
            data = data_all[data_all.Microstate == state]
            base = fit(data, outcome, log=True)
            full = fit(data, outcome, log=True, qc=True)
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

    for folder in {PUBLIC, RESULTS}:
        pd.DataFrame(diagnostics).to_csv(
            folder / ("residual_log.csv" if folder == RESULTS else "GEE_residual_diagnostics.csv"),
            index=False,
        )
    family_size = len(METRICS) * K
    export(
        correct(pd.DataFrame(comparisons), ["Comparison", "adjusted"], family_size),
        "qc_comparisons",
        log=True,
    )
    export(correct(pd.DataFrame(predictors), "predictor", family_size), "qc_associations", log=True)


if __name__ == "__main__":
    main()
