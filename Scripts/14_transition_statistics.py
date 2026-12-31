"""Two-sided permutation tests of non-self transition probabilities."""

import numpy as np

from config import PROJECT, K
from functions.permutations import comparisons, effect_size, p_mc, save, t_statistics
from functions.records import transitions


def run(independent=False):
    frame = (
        transitions()
        .pivot(index=["Group", "subject"], columns=["From", "To"], values="TransitionProbability")
        .sort_index()
        .sort_index(axis=1)
    )
    rows = []
    for info, a, b, x, y, paired, draws in comparisons(frame, independent):
        values = np.vstack((x, y))
        stats = np.vstack([t_statistics(w, values, len(x), len(y), paired) for w in draws])
        p = p_mc(abs(stats))
        left, right = x.mean(0), y.mean(0)
        for j, (src, dst) in enumerate(frame.columns):
            rows.append(
                dict(
                    **info,
                    Group1=a,
                    Group2=b,
                    n_Group1=len(x),
                    n_Group2=len(y),
                    From=src,
                    To=dst,
                    Transition=f"{src}_to_{dst}",
                    mean_Group1=left[j],
                    mean_Group2=right[j],
                    mean_diff_Group1_minus_Group2=left[j] - right[j],
                    t_value=stats[0, j],
                    p_value=p[j],
                    **effect_size(x[:, j], y[:, j], paired),
                )
            )
    name = "transitions" if PROJECT else f"NHST_transition_probability_stats_pooled_k{K}"
    save(rows, name, K * (K - 1), independent)


def main():
    run(independent=False)
    if not PROJECT:
        # Repeat only the oral comparison without pairing as a sensitivity analysis.
        run(independent=True)


if __name__ == "__main__":
    main()
