"""Test temporal profile interactions and state-specific differences."""

import numpy as np
import pandas as pd

from config import METRICS, PROJECT, STATES, K
from functions.permutations import comparisons, effect_size, p_mc, save, t_statistics
from functions.records import temporal


def profile_f(weights, values, n, m, paired):
    """Test profile shape after centering each participant's measures across states."""
    x = values.reshape(n + m, 4, K)
    x = (x - x.mean(2, keepdims=True)).reshape(n + m, 4 * K)
    if paired:
        d = x[:n] - x[n:]
        u = (2 * weights[:, :n] - 1) @ d / n
        ss = n * u**2
        total = (d * d).sum(0)
        df = n - 1
    else:
        x = x - x.mean(0)
        ss = (weights @ x) ** 2 * (1 / n + 1 / m)
        total = (x * x).sum(0)
        df = n + m - 2
    signal = ss.reshape(-1, 4, K).sum(2)
    noise = total.reshape(4, K).sum(1) - signal
    return signal * df / noise


def run(independent=False):
    frame = temporal().set_index(["Group", "subject", "Microstate"])[METRICS].unstack()
    frame = frame.loc[:, pd.MultiIndex.from_product([METRICS, STATES])].sort_index()
    interactions, posthoc = [], []
    for info, _, _, x, y, paired, draws in comparisons(frame, independent):
        n, m = len(x), len(y)
        values = np.vstack((x, y))
        ts, fs = [], []
        for weights in draws:
            ts.append(t_statistics(weights, values, n, m, paired))
            fs.append(profile_f(weights, values, n, m, paired))
        t, f = np.vstack(ts), np.vstack(fs)
        pt, pf = p_mc(abs(t)), p_mc(f)
        left, right = x.mean(0), y.mean(0)
        df = n - 1 if paired else n + m - 2
        for i, metric in enumerate(METRICS):
            observed = f[0, i]
            interactions.append(
                dict(
                    **info,
                    Metric=metric,
                    F=observed,
                    partial_eta2=observed / (observed + df),
                    p_value=pf[i],
                )
            )
            for k, state in enumerate(STATES):
                j = K * i + k
                posthoc.append(
                    dict(
                        **info,
                        Metric=metric,
                        Microstate=state,
                        n_pain=n,
                        n_control=m,
                        mean_pain=left[j],
                        mean_control=right[j],
                        mean_diff_pain_minus_control=left[j] - right[j],
                        t_value=t[0, j],
                        p_value=pt[j],
                        **effect_size(x[:, j], y[:, j], paired),
                    )
                )
    # The interaction tests and the state-specific tests form separate FDR families.
    save(interactions, "NHST_temporal_omnibus", len(METRICS), independent)
    save(posthoc, "NHST_temporal_posthoc", len(METRICS) * K, independent)


def main():
    run(independent=False)
    if not PROJECT:
        # Repeat only the oral comparison without pairing as a sensitivity analysis.
        run(independent=True)


if __name__ == "__main__":
    main()
