"""Bootstrap pain–control mean differences and draw Supplementary Figure S8."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import FIG, METRICS, PAIRS, PUBLIC, STATES, TEMPORAL, K

names = ["eOP", "nCBP", "CBPEC", "CBPEO"]
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 11,
        "axes.spines.right": False,
        "axes.spines.top": False,
    }
)


def save(fig, name):
    fig.savefig(
        FIG / (name + ".png"), dpi=220, facecolor="white", bbox_inches="tight", pad_inches=0.05
    )
    fig.savefig(FIG / (name + ".pdf"), facecolor="white", bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)


# %% Keep paired observations together in every bootstrap sample
data = pd.read_csv(TEMPORAL)
rows = []
for gi, (group, control, _, paired) in enumerate(PAIRS):
    rng = np.random.default_rng(20261219 + gi)
    for mi, metric in enumerate(METRICS):
        wide = data.pivot(index=["Group", "subject"], columns="Microstate", values=metric)[STATES]
        a, b = wide.loc[group], wide.loc[control]
        if paired:
            ids = a.index.intersection(b.index)
            a, b = a.loc[ids], b.loc[ids]
        if mi == 0:
            ix = rng.integers(0, len(a), size=(10000, len(a)))
            iy = ix if paired else rng.integers(0, len(b), size=(10000, len(b)))
        samples = a.values[ix].mean(1) - b.values[iy].mean(1)
        limits = np.quantile(samples, [0.025, 0.975], axis=0)
        for j, state in enumerate(STATES):
            diff = a[state].mean() - b[state].mean()
            rows.append([names[gi], metric, state, diff, *limits[:, j]])

boot = pd.DataFrame(rows, columns=["Group", "Metric", "Microstate", "diff", "low", "high"])
boot.to_csv(PUBLIC / "S8_intervals.csv", index=False)

# %% Mean differences with 95% bootstrap intervals
colors = ["#8d2b4a", "#28648d", "#3c7f65", "#9c5d20"]
fig, axs = plt.subplots(2, 2, figsize=(14, 9.3), layout="constrained")
for k, ax in enumerate(axs.flat):
    for gi, g in enumerate(names):
        f = boot[(boot.Group == g) & (boot.Metric == METRICS[k])]
        y = np.arange(K) + (gi - 1.5) * 0.18
        ax.errorbar(
            f["diff"],
            y,
            xerr=[f["diff"] - f.low, f.high - f["diff"]],
            fmt="o",
            ms=4,
            color=colors[gi],
            capsize=2,
            label=g,
        )
    ax.axvline(0, ls="--", lw=1, color="#45515b")
    ax.set_yticks(range(K), STATES)
    ax.invert_yaxis()
    ax.grid(axis="y", alpha=0.18)
    ax.set_title(
        "ABCD"[k]
        + ".  "
        + [
            "GEV (proportion)",
            "Mean duration (ms)",
            "Occurrence (per s)",
            "Time coverage (percentage points)",
        ][k],
        loc="left",
        weight="bold",
    )
    ax.spines[["bottom", "left"]].set_color("#bbc6cb")
    if k == 0:
        ax.legend(
            fontsize=9, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.04), frameon=False
        )
save(fig, "S8")
