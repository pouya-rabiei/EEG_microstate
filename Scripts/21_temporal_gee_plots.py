"""Figure 7. Ratios of pain-to-control geometric mean ratios from temporal GEE."""

import pandas as pd

from config import CONTRASTS, PROJECT, RESULTS
from functions.temporal_plots import display, forest, save


def main():
    path = RESULTS / "GEE_temporal_across_pair_difference_contrasts.csv"
    data = pd.read_csv(path, dtype={"Microstate": str}, keep_default_na=False)
    # The GEE export already exponentiates the log contrasts and Wald limits.
    data = data.loc[data.Scale == "Log"].rename(
        columns={"exp_beta": "estimate", "exp_low": "low", "exp_high": "high"}
    )
    series = []
    for a, b in CONTRASTS:
        rows = data[data.Contrast == f"{a}_minus_{b}_difference"]
        series.append((f"{display(a)} / {display(b)}", rows.set_index(["Metric", "Microstate"])))
    ticks = [[.7, .85, 1, 1.3, 1.7], [.9, .95, 1, 1.05], [.85, 1, 1.15, 1.3], [.8, 1, 1.2, 1.35]]
    bounds = [(.65, 1.90), (.89, 1.076), (.79, 1.35), (.74, 1.405)]
    title = "Temporal GEE contrasts" if PROJECT else "Across-pain-type differences in temporal microstate metrics"
    save(forest(series, title, ticks, bounds, ratio=True), "Fig7")


if __name__ == "__main__":
    main()
