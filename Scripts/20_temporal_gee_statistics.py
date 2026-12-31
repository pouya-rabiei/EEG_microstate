"""Compare log-transformed temporal outcomes across pain-control pairs."""

import pandas as pd

from config import METRICS, STATES, K
from functions.gee import contrasts, export, fit, prepare
from functions.records import correct, temporal


def main():
    data = prepare(temporal())
    rows = []
    for metric in METRICS:
        for state in STATES:
            model = fit(data[data.Microstate == state], metric, log=True)
            for contrast in contrasts(model):
                rows.append(dict(Microstate=state, Metric=metric, Scale="Log", **contrast))
    table = correct(pd.DataFrame(rows), "Contrast", len(METRICS) * K)
    export(table, "GEE_temporal_across_pair_difference_contrasts", log=True)


if __name__ == "__main__":
    main()
