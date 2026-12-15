"""Compare all ten pairs of five runs for each group and the pooled model."""
from itertools import combinations

import numpy as np
import pandas as pd

from clustering import load_model, match, project
from config import GROUPS, K, OUT, RUNS


def main():
    rows, summary = [], []
    for key in ["pooled", *GROUPS]:
        models = {run: load_model(key, run=run) for run in RUNS}
        names = models[1].info["ch_names"]
        if any(set(m.info["ch_names"]) != set(names) for m in models.values()):
            raise ValueError(f"Montages changed across runs for {key}")
        maps = {run: project(model, names) for run, model in models.items()}
        scores = {run: [] for run in RUNS}
        for a, b in combinations(RUNS, 2):
            order, r = match(maps[a], maps[b])
            scores[a].extend(abs(r))
            scores[b].extend(abs(r))
            for i, j in enumerate(order):
                rows.append(dict(group=key, run_a=a, run_b=b, map_a=i, map_b=j, abs_r=abs(r[i])))
        medoid = max(scores, key=lambda run: np.mean(scores[run]))
        values = list(scores.values())
        summary.append(dict(group=key, medoid=medoid, mean_r=np.mean(values),
                            min_r=np.min(values), medoid_r=np.mean(scores[medoid])))
    pd.DataFrame(rows).to_csv(OUT / f"matches_k{K}.csv", index=False)
    pd.DataFrame(summary).to_csv(OUT / f"stability_k{K}.csv", index=False)


if __name__ == "__main__":
    main()
