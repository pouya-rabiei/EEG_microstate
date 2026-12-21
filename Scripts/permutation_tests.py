"""Joint row permutations preserve all state, channel and transition dependencies."""

import numpy as np
import pandas as pd
from config import (
    METRICS,
    OPTIONS,
    PAIRS,
    PERMUTATIONS,
    PROJECT,
    PUBLIC,
    RESULTS,
    STATES,
    TEMPORAL,
    TRANSITIONS,
    K,
    input_path,
)
from records import correct, samples, temporal, transitions
from scipy.stats import t as student


# %% Permutation statistics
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


def gmd(weights, maps):
    a = weights @ maps
    b = maps.sum(0) - a
    a, b = (arr.reshape(len(weights), K, -1) for arr in (a, b))
    a, b = (arr - arr.mean(2, keepdims=True) for arr in (a, b))
    r = (a * b).sum(2) / np.sqrt((a * a).sum(2) * (b * b).sum(2))
    return np.sqrt(np.maximum(0, 2 - 2 * np.abs(r)))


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


# %% Apply the same permutation to all measurements from each participant
def run(independent=False):
    folder = RESULTS / "independent_eOP" if independent else RESULTS
    folder.mkdir(exist_ok=True)
    inputs = []
    if TEMPORAL:
        temp = temporal().set_index(["Group", "subject", "Microstate"])[METRICS].unstack()
        inputs.append(temp.loc[:, pd.MultiIndex.from_product([METRICS, STATES])])
    edge_names = []
    if TRANSITIONS:
        tr = (
            transitions()
            .pivot(
                index=["Group", "subject"], columns=["From", "To"], values="TransitionProbability"
            )
            .sort_index(axis=1)
        )
        edge_names = list(tr.columns)
        inputs.append(tr)
    index = inputs[0].index
    if any(set(frame.index) != set(index) for frame in inputs):
        raise ValueError("Temporal and transition files must contain the same recordings.")
    inputs = [frame.reindex(index) for frame in inputs]
    maps = None
    if PROJECT:
        bank_path = RESULTS / "maps.npz" if OPTIONS.get("recordings") else input_path("maps")
    else:
        bank_path = RESULTS / f"independent_subject_k{K}_maps_for_TANOVA.npz"
    if bank_path:
        with np.load(bank_path) as bank:
            if (
                PROJECT
                and "microstates" in bank
                and list(bank["microstates"].astype(str)) != STATES
            ):
                raise ValueError("The TANOVA state order does not match the configured states.")
            chunks = {}
            for group in index.get_level_values(0).unique():
                array = bank["maps_" + group]
                if array.ndim != 3 or array.shape[1] != K:
                    raise ValueError("Expected maps shaped as recordings x states x channels.")
                chunks[group] = pd.DataFrame(
                    array.reshape(len(array), -1), index=bank["subjects_" + group].astype(str)
                )
            maps = pd.concat(chunks)
        if (
            not maps.index.is_unique
            or set(maps.index) != set(index)
            or not np.isfinite(maps).all().all()
        ):
            raise ValueError("Check map channels and participant identifiers.")
        maps = maps.reindex(index)
    topo = []
    edges = []
    post = []
    interactions = []
    for gi, (g, c, _, pair) in enumerate(PAIRS[:1] if independent else PAIRS):
        paired = pair and not independent
        rng = np.random.default_rng(20261220 + gi + 10 * int(independent))
        x, y = samples(inputs[0], g, c, paired)
        n, m = len(x), len(y)
        values = np.column_stack([np.vstack(samples(frame, g, c, paired)) for frame in inputs])
        if maps is not None:
            scalp = np.vstack(samples(maps, g, c, paired))
        ts = []
        fs = []
        gs = []
        for w in assignments(rng, n, m, paired):
            ts.append(t_statistics(w, values, n, m, paired))
            if TEMPORAL:
                fs.append(profile_f(w, values[:, : 4 * K], n, m, paired))
            if maps is not None:
                gs.append(gmd(w, scalp))
        t = np.vstack(ts)
        pt = p_mc(abs(t))
        if TEMPORAL:
            f = np.vstack(fs)
            pf = p_mc(f)
        if maps is not None:
            h = np.vstack(gs)
            ph = p_mc(h)
        a, b = values[:n].mean(0), values[n:].mean(0)
        shared = dict(
            Comparison=g + "_vs_" + c,
            Design="Paired" if paired else "Independent",
            n_perm=PERMUTATIONS,
        )
        count = dict(Group1=g, Group2=c, n_Group1=n, n_Group2=m)

        for j, state in enumerate(STATES if maps is not None else []):
            topo.append(
                dict(
                    **shared,
                    **count,
                    Microstate=state,
                    GMD_obs=h[0, j],
                    r_obs=1 - h[0, j] ** 2 / 2,
                    p_perm=ph[j],
                )
            )
        for j, (src, dst) in enumerate(edge_names, 4 * K if TEMPORAL else 0):
            label = f"{src}_to_{dst}"
            edges.append(
                dict(
                    **shared,
                    **count,
                    From=src,
                    To=dst,
                    Transition=label,
                    mean_Group1=a[j],
                    mean_Group2=b[j],
                    mean_diff_Group1_minus_Group2=a[j] - b[j],
                    t_value=t[0, j],
                    p_value=pt[j],
                    **effect_size(values[:n, j], values[n:, j], paired),
                )
            )
        for i, metric in enumerate(METRICS if TEMPORAL else []):
            ff = f[0, i]
            interactions.append(
                dict(
                    **shared,
                    Metric=metric,
                    F=ff,
                    partial_eta2=ff / (ff + (n - 1 if paired else n + m - 2)),
                    p_value=pf[i],
                )
            )
            for k, state in enumerate(STATES):
                j = K * i + k
                post.append(
                    dict(
                        **shared,
                        Metric=metric,
                        Microstate=state,
                        n_pain=n,
                        n_control=m,
                        mean_pain=a[j],
                        mean_control=b[j],
                        mean_diff_pain_minus_control=a[j] - b[j],
                        t_value=t[0, j],
                        p_value=pt[j],
                        **effect_size(values[:n, j], values[n:, j], paired),
                    )
                )
    # Correct within each comparison and outcome family, separately for each model order.
    for rows, filename, size in [
        (edges, "transitions", K * (K - 1)),
        (post, "NHST_temporal_posthoc", 4 * K),
        (interactions, "NHST_temporal_omnibus", 4),
        (topo, "TANOVA", K),
    ]:
        if not rows:
            continue
        args = ("p_perm", "p_FDR_within_comparison") if filename == "TANOVA" else ()
        if not PROJECT:
            filename = {
                "TANOVA": f"TANOVA_independent_subject_k{K}_GMD_results",
                "transitions": f"NHST_transition_probability_stats_pooled_k{K}",
            }.get(filename, filename)
        result = correct(pd.DataFrame(rows), "Comparison", size, *args)
        result.to_csv(folder / (filename + ".csv"), index=False)
        if not PROJECT:
            dest = PUBLIC / "independent_eOP" if independent else PUBLIC
            dest.mkdir(exist_ok=True)
            result.to_csv(dest / (filename + ".csv"), index=False)


if __name__ == "__main__":
    run()
    if not PROJECT:
        run(True)
