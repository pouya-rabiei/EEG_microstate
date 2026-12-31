"""Estimate GEE contrasts on the transition probability scale."""

import pandas as pd

from config import K
from functions.gee import contrasts, export, fit, prepare
from functions.records import correct, transitions


def main():
    data = prepare(transitions())
    rows = []
    for (a, b), subset in data.groupby(["From", "To"]):
        model = fit(subset, "TransitionProbability")
        for contrast in contrasts(model):
            rows.append(dict(From=a, To=b, Transition=f"{a}_to_{b}", **contrast))
    table = correct(pd.DataFrame(rows), "Contrast", K * (K - 1))
    if K == 5:
        table = table.rename(columns={"p_corrected": "p_FDR_within20"})
    export(table, "GEE_transition_across_pair_difference_contrasts")


if __name__ == "__main__":
    main()
