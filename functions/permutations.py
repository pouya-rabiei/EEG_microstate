"""Permutation sampling, effect sizes and FDR correction shared by the three tests."""

import numpy as np
import pandas as pd
from scipy.stats import t as student

from config import PAIRS, PERMUTATIONS, PUBLIC, RESULTS
from functions.records import correct, samples


def assignments(rng, n, m, paired):
    # Keep the observed assignment first so p-values include it exactly once.
    obs = np.zeros(n + m)
    obs[:n] = 1
    yield obs[None, :]
    # Batching limits memory use. The full permutation count is unchanged.
    for start in range(0, PERMUTATIONS, 400):
        size = min(400, PERMUTATIONS - start)
        if paired:
            x = rng.integers(2, size=(size, n))
            yield np.column_stack((x, 1 - x)).astype(float)
        else:
            yield rng.permuted(np.tile(obs, (size, 1)), axis=1)


def t_statistics(weights, values, n, m, paired):
    if paired:
        d = values[:n] - values[n:]
        diff = (2 * weights[:, :n] - 1) @ d / n
        se2 = ((d * d).sum(0) - n * diff**2) / (n * (n - 1))
    else:
        a = weights @ values
        b = values.sum(0) - a
        q = weights @ (values**2)
        diff = a / n - b / m
        se2 = (q - a * a / n) / (n * (n - 1)) + ((values**2).sum(0) - q - b * b / m) / (m * (m - 1))
    if (se2 <= 0).any():
        raise ValueError("Degenerate permutation variance")
    return diff / np.sqrt(se2)


def p_mc(stat):
    """Include the observed assignment once in the Monte Carlo p-value."""
    assert len(stat) == PERMUTATIONS + 1 and np.isfinite(stat).all()
    return (1 + np.sum(stat[1:] >= stat[0] - 1e-12, axis=0)) / len(stat)


def effect_size(x, y, paired):
    """Cohen's d and 95% CI for the unstandardized mean difference."""
    n, m = len(x), len(y)
    delta = x.mean() - y.mean()
    if paired:
        se = (x - y).std(ddof=1) / np.sqrt(n)
        df = n - 1
    else:
        u, v = x.var(ddof=1) / n, y.var(ddof=1) / m
        se = np.sqrt(u + v)
        df = (u + v) ** 2 / (u**2 / (n - 1) + v**2 / (m - 1))
    sd = np.sqrt(((n - 1) * x.var(ddof=1) + (m - 1) * y.var(ddof=1)) / (n + m - 2))
    margin = student.ppf(0.975, df) * se
    return dict(d=delta / sd, lo=delta - margin, hi=delta + margin)


def comparisons(frame, independent):
    """Reuse the same draws across outcomes for each comparison."""
    for i, (a, b, _, paired) in enumerate(PAIRS[:1] if independent else PAIRS):
        paired = paired and not independent
        x, y = samples(frame, a, b, paired)
        rng = np.random.default_rng(20261220 + i + 10 * int(independent))
        info = dict(
            Comparison=f"{a}_vs_{b}",
            Design="Paired" if paired else "Independent",
            n_perm=PERMUTATIONS,
        )
        draws = assignments(rng, len(x), len(y), paired)
        yield info, a, b, x, y, paired, draws


def save(rows, filename, family_size, independent, p="p_value", q="p_corrected"):
    result = correct(pd.DataFrame(rows), "Comparison", family_size, p, q)
    for folder in {RESULTS, PUBLIC}:
        if independent:
            folder = folder / "independent_eOP"
        folder.mkdir(parents=True, exist_ok=True)
        result.to_csv(folder / (filename + ".csv"), index=False)
