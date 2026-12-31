"""Test polarity-invariant topographic differences using subject maps."""

import numpy as np
import pandas as pd

from config import FOLDERS, OPTIONS, PROJECT, RESULTS, STATES, K, input_path
from functions.permutations import comparisons, p_mc, save


def gmd(weights, maps):
    a = weights @ maps
    b = maps.sum(0) - a
    a, b = (arr.reshape(len(weights), K, -1) for arr in (a, b))
    a, b = (arr - arr.mean(2, keepdims=True) for arr in (a, b))
    r = (a * b).sum(2) / np.sqrt((a * a).sum(2) * (b * b).sum(2))
    return np.sqrt(np.maximum(0, 2 - 2 * np.abs(r)))


def load_maps():
    if PROJECT:
        path = RESULTS / "maps.npz" if OPTIONS.get("recordings") else input_path("maps")
    else:
        path = RESULTS / f"independent_subject_k{K}_maps_for_TANOVA.npz"

    chunks = {}
    with np.load(path) as bank:
        if "microstates" in bank and list(bank["microstates"].astype(str)) != STATES:
            raise ValueError("The map order differs from the configured state order.")
        for group in FOLDERS:
            maps = bank["maps_" + group]
            if maps.ndim != 3 or maps.shape[1] != K:
                raise ValueError("Expected maps shaped as recordings x states x channels.")
            chunks[group] = pd.DataFrame(
                maps.reshape(len(maps), -1), index=bank["subjects_" + group].astype(str)
            )
    frame = pd.concat(chunks).sort_index()
    if not frame.index.is_unique or not np.isfinite(frame).all().all():
        raise ValueError("Check map channels and participant identifiers.")
    return frame


def run(independent=False):
    rows = []
    for info, a, b, x, y, _, draws in comparisons(load_maps(), independent):
        maps = np.vstack((x, y))
        distances = np.vstack([gmd(weights, maps) for weights in draws])
        p = p_mc(distances)
        for j, state in enumerate(STATES):
            observed = distances[0, j]
            rows.append(
                dict(
                    **info,
                    Group1=a,
                    Group2=b,
                    n_Group1=len(x),
                    n_Group2=len(y),
                    Microstate=state,
                    GMD_obs=observed,
                    r_obs=1 - observed**2 / 2,
                    p_perm=p[j],
                )
            )
    name = "TANOVA" if PROJECT else f"TANOVA_independent_subject_k{K}_GMD_results"
    save(rows, name, K, independent, "p_perm", "p_FDR_within_comparison")


def main():
    run(independent=False)
    if not PROJECT:
        # Repeat only the oral comparison without pairing as a sensitivity analysis.
        run(independent=True)


if __name__ == "__main__":
    main()
