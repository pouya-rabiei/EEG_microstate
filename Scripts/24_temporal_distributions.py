"""Density plots S1–S4, Q–Q plots S5–S7 and box plots S9–S12."""

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import gaussian_kde, levene, probplot, shapiro, skew

from config import FIG, METRICS, NAMES, RESULTS, STATES, K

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


# %% Distribution checks and paired box plots
frame = pd.read_csv(RESULTS / "temporal_long_all_for_stats.csv")
ts = pd.read_csv(RESULTS / "NHST_temporal_posthoc.csv")
diag = []
paired = []
clinical = []
palette = ["#89334e", "#246887", "#94601b", "#357565", "#743e92", "#688522", "#b15016", "#304775"]
for mi, metric in enumerate(METRICS):
    dfig, daxes = plt.subplots(
        (K + 3) // 3, 3, figsize=(14, 3.5 * ((K + 3) // 3)), layout="constrained"
    )
    dfig.suptitle(metric, weight="bold")
    dashes = daxes.flat[-1]
    for unused in list(daxes.flat)[K:]:
        unused.axis("off")
    fig, axes = plt.subplots(4, K, figsize=(3 * K, 9), sharey="row", layout="constrained")
    fig.suptitle(metric, weight="bold")
    wide = frame.pivot(index=["Group", "subject"], columns="Microstate", values=metric)
    for gi, g in enumerate(NAMES):
        a, b = wide.loc[g], wide.loc[g + "-MC"]
        for j, state in enumerate(STATES):
            x, y = a[state], b[state]
            diag.append(
                [
                    g + "_vs_" + g + "-MC",
                    metric,
                    state,
                    shapiro(x).pvalue,
                    shapiro(y).pvalue,
                    levene(x, y).pvalue,
                ]
            )
            if not gi:
                delta = (x - y).dropna()
                paired.append(
                    [
                        metric,
                        state,
                        len(delta),
                        delta.mean(),
                        skew(delta, bias=False),
                        shapiro(delta).pvalue,
                    ]
                )
            ax = axes[gi, j]
            if not gi:
                # The paired panel shows only participants recorded in both conditions.
                ids = x.index.intersection(y.index)
                ax.plot(
                    [0, 1],
                    np.stack((x.loc[ids], y.loc[ids])),
                    color="#425369",
                    alpha=0.17,
                    lw=0.7,
                    zorder=0,
                )
                x, y = x.loc[ids], y.loc[ids]
            for k, series in enumerate((a[state], b[state])):
                color = palette[gi * 2 + k]
                xx = np.linspace(0, series.max() * 1.25, 180)
                dax = daxes.flat[j]
                dax.plot(
                    xx, gaussian_kde(series)(xx), c=color, label=names[gi] + ("-MC" if k else "")
                )
                dax.set_title("Microstate " + state)
                if j in (0, 3):
                    dax.set_ylabel("Density")
            for k, series in enumerate((x, y)):
                color = ["#a73a4d", "#246887"][k]
                offset = (
                    np.random.default_rng(444 + gi + j).uniform(-0.10, 0.10, len(series))
                    if gi
                    else 0
                )
                ax.scatter(np.full(len(series), k) + offset, series, s=8, alpha=0.45, color=color)
                ax.boxplot(
                    series,
                    positions=[k],
                    widths=0.34,
                    showfliers=False,
                    medianprops=dict(color="black", lw=2),
                )
            ax.set_xticks([0, 1], ["Pain", "Control"], fontsize=9)
            if j == 0:
                ax.set_ylabel(names[gi], weight="bold")
            q = ts[
                (ts.Metric == metric)
                & (ts.Microstate == state)
                & ts.Comparison.str.startswith(g + "_")
            ].p_corrected.item()
            ax.set_title(
                state + (" ***" if q < 0.001 else " **" if q < 0.01 else " *" if q < 0.05 else ""),
                fontsize=11,
            )
    dashes.legend(*daxes.flat[0].get_legend_handles_labels(), loc="center", ncol=2, frameon=False)
    save(dfig, "S" + str(mi + 1))
    save(fig, "S" + str(mi + 9))
# %% Clinical residual Q–Q plots
for gi, g in enumerate(NAMES[1:]):
    fig, axes = plt.subplots(2, 2, figsize=(13, 7.3), layout="constrained")
    for j, metric in enumerate(METRICS):
        t = frame[frame.Group.isin([g, g + "-MC"])]
        resid = t[metric] - t.groupby(["Group", "Microstate"])[metric].transform("mean")
        p = shapiro(resid).pvalue
        clinical.append([g + "_vs_" + g + "-MC", metric, len(t), skew(resid, bias=False), p])
        ax = axes.flat[j]
        probplot(resid, plot=ax)
        ax.set_title(metric + "     " + ("p < 0.001" if p < 0.001 else f"p = {p:.3f}"))
        ax.set_ylabel("Observed residual")
    fig.suptitle(names[gi + 1] + " vs " + names[gi + 1] + "-MC", weight="bold")
    save(fig, "S" + str(gi + 5))
for rows, cols, name in [
    (
        diag,
        "Comparison Metric Microstate Shapiro_pain Shapiro_control Levene_p",
        "temporal_distribution_tests",
    ),
    (
        paired,
        "Metric Microstate N_paired Mean_difference Skewness Shapiro_p",
        "eOP_paired_difference_normality",
    ),
    (clinical, "Comparison Metric N_residuals Skewness Shapiro_p", "clinical_residual_normality"),
]:
    pd.DataFrame(rows, columns=cols.split()).to_csv(RESULTS / (name + ".csv"), index=False)
