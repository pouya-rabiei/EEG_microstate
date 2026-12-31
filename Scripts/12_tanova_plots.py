"""Global map dissimilarity and FDR significance for each group comparison."""

import pandas as pd

from config import PAIRS, PROJECT, RESULTS, K
from functions.plotting import grid


def main():
    filename = "TANOVA.csv" if PROJECT else f"TANOVA_independent_subject_k{K}_GMD_results.csv"
    data = pd.read_csv(RESULTS / filename, dtype={"Microstate": str})
    order = [f"{a}_vs_{b}" for a, b, _, _ in PAIRS]
    grid(
        data,
        "Comparison",
        order,
        "GMD_obs",
        "Global map dissimilarity",
        "tanova",
        q="p_FDR_within_comparison",
    )


if __name__ == "__main__":
    main()
