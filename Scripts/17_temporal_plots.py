"""Figure 4. Mean pain–control differences with 95% bootstrap intervals."""

import pandas as pd

from config import PAIRS, PROJECT, PUBLIC
from functions.temporal_plots import forest, intervals, save


def main():
    series, rows = [], []
    for i, label, table in intervals():
        estimates = table.drop(columns=["pain", "control"])
        series.append((label, estimates))
        rows.append(estimates.reset_index().assign(Group=PAIRS[i][0]))
    pd.concat(rows).to_csv(PUBLIC / "Fig4_intervals.csv", index=False)

    title = "Temporal microstate differences between pain and matched control"
    if PROJECT:
        title = "Temporal microstate differences between conditions"
    ticks = [[-.04, -.02, 0, .02, .04], [-6, -3, 0, 3, 6], [-.4, -.2, 0, .2, .4], [-4, -2, 0, 2, 4]]
    bounds = [(-v, v) for v in [.049, 7.4, .53, 5.6]]
    save(forest(series, title, ticks, bounds), "Fig4")


if __name__ == "__main__":
    main()
