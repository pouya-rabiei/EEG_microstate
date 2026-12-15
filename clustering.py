"""Shared modified k-means, GEV selection and spatial matching."""
import joblib
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from pycrostates.cluster import ModKMeans
from pycrostates.cluster.utils import optimize_order
from pycrostates.io import ChData
from pycrostates.metrics import (
    silhouette_score,
    calinski_harabasz_score,
    dunn_score,
    davies_bouldin_score,
)
from scipy.optimize import linear_sum_assignment

from config import JOBS, K, RUN, model_dir


def gain_to_next(gev):
    """Relative gain from k to k+1, indexed by k. The last k has no next gain."""
    gev = gev.sort_index()
    if (gev.empty or not gev.index.is_unique or not np.all(np.diff(gev.index) == 1)
            or not np.isfinite(gev).all() or (gev <= 0).any()):
        raise ValueError("Expected positive finite GEV for consecutive, unique k values")
    return gev.pct_change(fill_method=None).shift(-1)


def select_k(gev):
    """Keep the first k whose next gain is below 5%, or the largest k tested."""
    gain = gain_to_next(gev)
    # An exactly 5% increase can round just below the cutoff in binary arithmetic.
    below = gain[(gain < 0.05) & ~np.isclose(gain, 0.05, rtol=0, atol=1e-15)]
    return int(below.index[0] if len(below) else gain.index[-1])


def _fit_microstate_seed(ch_data, k, seed):
    """Fit one seeded model and evaluate the original quality metrics."""
    model = ModKMeans(
        n_clusters=k,
        n_init=100,
        tol=1e-6,
        max_iter=1000,
        random_state=seed
    )

    model.fit(ch_data, n_jobs=1)

    if not model.fitted:
        return {"Seed": seed, "GEV": np.nan, "model": model}
    return {
        "Seed": seed,
        "GEV": model.GEV_,
        "Silhouette": silhouette_score(model),
        "Calinski-Harabasz": calinski_harabasz_score(model),
        "Dunn": dunn_score(model),
        "Davies-Bouldin": davies_bouldin_score(model),
        "model": model
    }


def fit_level(maps, info, folder, prefix, seeds):
    """Input has one map per column. Save every candidate k for later comparisons."""
    folder.mkdir(parents=True, exist_ok=True)
    data = ChData(maps, info)
    first = 0 if RUN == 1 else 10_000 * RUN
    rows = []
    with Parallel(n_jobs=JOBS, return_as="generator") as parallel:
        for k in range(3, 9):
            scores = []
            winner = None
            candidates = parallel(delayed(_fit_microstate_seed)(data, k, seed)
                                  for seed in range(first, first + seeds))
            for result in candidates:
                model = result.pop("model")
                scores.append(result)
                if np.isfinite(result["GEV"]) and (winner is None or result["GEV"] > winner.GEV_):
                    best, winner = result["Seed"], model
            if winner is None:
                raise RuntimeError(f"No converged fit for {folder}, k={k}")
            pd.DataFrame(scores).to_csv(folder / f"{prefix}_all_seed_results_k{k}.csv", index=False)
            np.save(folder / f"{prefix}_microstates_k{k}.npy", winner.cluster_centers_.T)
            joblib.dump(winner, folder / f"{prefix}_model_k{k}.joblib")
            rows.append(dict(k=k, GEV=winner.GEV_, best_seed=best))
    table = pd.DataFrame(rows).set_index("k")
    chosen = select_k(table.GEV)
    table["relative_gain"] = gain_to_next(table.GEV)
    table["selected"] = table.index == chosen
    table.to_csv(folder / f"{prefix}_selection.csv")
    return chosen


def load_model(key, k=K, run=RUN, subject=None):
    folder = model_dir(key, run)
    prefix = "pooled" if key == "pooled" else "group"
    if subject is not None:
        folder, prefix = folder / subject, subject
    return joblib.load(folder / f"{prefix}_model_k{k}.joblib")


def project(model, channels):
    names = list(model.info["ch_names"])
    if len(set(names)) != len(names) or not set(channels).issubset(names):
        raise ValueError("Missing or duplicate channels")
    maps = model.cluster_centers_[:, [names.index(ch) for ch in channels]]
    return maps - maps.mean(axis=1, keepdims=True)


def normalize(maps):
    x = maps - maps.mean(axis=-1, keepdims=True)
    sd = x.std(axis=-1, keepdims=True)
    if (sd < 1e-12).any() or not np.isfinite(sd).all():
        raise ValueError("Cannot normalize a constant or invalid topography")
    return x / sd


def match(reference, maps):
    corr = normalize(reference) @ normalize(maps).T / reference.shape[1]
    _, order = linear_sum_assignment(-np.abs(corr))
    return order, corr[np.arange(len(order)), order]


def align(template, model):
    """Use Pycrostates on temporary common-channel copies, then orient for averaging."""
    ref, candidate = template.copy(), template.copy()
    channels = list(template.info["ch_names"])
    a = normalize(project(template, channels))
    b = normalize(project(model, channels))
    # optimize_order reads the fitted centers and polarity flags of both models.
    ref._cluster_centers_ = a
    candidate._cluster_centers_ = b
    order = np.asarray(optimize_order(candidate, ref))
    r = (a * b[order]).mean(axis=1)
    return b[order] * np.where(r < 0, -1, 1)[:, None], order, r
