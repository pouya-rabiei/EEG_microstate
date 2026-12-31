"""Show preprocessing associations and adjusted temporal contrasts."""

import pandas as pd

from config import METRICS, PAIRS, RESULTS
from functions.plotting import grid


def main():
    effects = pd.read_csv(RESULTS / "qc_associations.csv", dtype={"Microstate": str})
    labels = {"n_bad_chans": "Bad channels", "n_removed_icas_total": "Rejected ICA components"}
    for predictor, data in effects.groupby("predictor"):
        grid(data, "Metric", METRICS, "z_value", f"{labels[predictor]} (GEE z)", predictor)

    comparisons = pd.read_csv(RESULTS / "qc_comparisons.csv", dtype={"Microstate": str})
    adjusted = comparisons[comparisons.adjusted]
    order = [f"{a} vs {b}" for a, b, _, _ in PAIRS]
    for i, metric in enumerate(METRICS, 1):
        grid(
            adjusted[adjusted.Metric == metric],
            "Comparison",
            order,
            "z_value",
            f"{metric} adjusted for preprocessing (GEE z)",
            f"qc_adjusted_{i}",
        )


if __name__ == "__main__":
    main()
