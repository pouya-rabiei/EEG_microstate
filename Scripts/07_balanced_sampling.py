"""Exploratory equal-group sampling check of pooled template geometry."""

import joblib
import numpy as np
import pandas as pd
from pycrostates.cluster import ModKMeans
from pycrostates.io import ChData
from scipy.optimize import linear_sum_assignment

from config import PUBLIC, RUN_DIR, STATES, K


def _normalized_spatial_maps(maps):
    """Channel-centered, L2-normalized maps for Pearson correlations."""
    centered = maps - maps.mean(axis=0, keepdims=True)
    norms = np.linalg.norm(centered, axis=0)
    if np.any(norms < 1e-12):
        raise ValueError("An empty or constant microstate map cannot be correlated")
    return centered / norms[None, :]


def _match_spatial_maps(a, b):
    """Match b to a by maximum sum of |Pearson r| (polarity-invariant)."""
    corr = _normalized_spatial_maps(a).T @ _normalized_spatial_maps(b)
    rows, cols = linear_sum_assignment(-np.abs(corr))
    # Assignment is one-to-one; return indices in a's cluster order.
    order = cols[np.argsort(rows)]
    signed_r = corr[np.arange(a.shape[1]), order]
    return order, signed_r


folder = RUN_DIR / "microstate_pooled"
model = joblib.load(folder / f"pooled_model_k{K}_final.joblib")
counts = pd.read_csv(folder / "pooled_input_summary.csv").n_maps.to_numpy()
x = np.load(folder / "pooled_input_maps.npy")
assert x.shape[1] == sum(counts)
parts = np.split(x, counts.cumsum()[:-1], axis=1)
rows = []
for i in range(20):
    seed = 20261220 + i
    rng = np.random.default_rng(seed)
    data = np.hstack([a[:, rng.choice(a.shape[1], min(counts), replace=False)] for a in parts])
    test = ModKMeans(n_clusters=K, n_init=100, random_state=seed)
    test.fit(ChData(data, model.info), n_jobs=1)
    order, r = _match_spatial_maps(model.cluster_centers_.T, test.cluster_centers_.T)
    for state, corr in zip(STATES, abs(r)):
        rows.append([seed, min(counts), state, corr])
out = pd.DataFrame(rows, columns=["Seed", "Maps_per_group", "Microstate", "Abs_r"])
out.to_csv(PUBLIC / "balanced_maps.csv", index=False)
print(out.groupby("Microstate").Abs_r.agg(["mean", "min", "max"]))
