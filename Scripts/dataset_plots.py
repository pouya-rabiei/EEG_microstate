"""Heatmaps and box plots sized to the supplied groups and states."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from config import CONTRASTS, FIG, METRICS, PAIRS, PROJECT, RESULTS, STATES, K
from records import temporal as read_temporal

plt.rcParams["svg.fonttype"] = "none"


def save(fig, name):
    for ext in ("svg", "png"):
        fig.savefig(FIG / f"{name}.{ext}", dpi=180, bbox_inches="tight")
    plt.close(fig)


def boxes():
    data = read_temporal()
    for i, metric in enumerate(METRICS):
        fig, axes = plt.subplots(
            len(PAIRS),
            1,
            squeeze=False,
            figsize=(max(7, K * 1.3), 4 * len(PAIRS)),
            layout="constrained",
        )
        for (a, b, title, paired), ax in zip(PAIRS, axes.flat):
            subset = data[data.Group.isin([a, b])]
            if paired:
                counts = subset.groupby("subject").Group.transform("nunique")
                subset = subset[counts == 2]
            sns.boxplot(
                data=subset,
                x="Microstate",
                y=metric,
                hue="Group",
                hue_order=[a, b],
                order=STATES,
                ax=ax,
            )
            ax.set_title(title)
        save(fig, ["GEV", "duration", "occurrence", "coverage"][i] + "_boxplots")


def draw(temporal, gee, include_boxes=True):
    kind = "temporal" if temporal else "transition"
    if gee:
        filename = f"GEE_{kind}_across_pair_difference_contrasts"
        panels = [(f"{a}_minus_{b}_difference", f"{a} − {b}") for a, b in CONTRASTS]
    else:
        filename = "NHST_temporal_posthoc" if temporal else "transitions"
        if not temporal and not PROJECT:
            filename = f"NHST_transition_probability_stats_pooled_k{K}"
        panels = [(f"{a}_vs_{b}", title) for a, b, title, _ in PAIRS]
    results = pd.read_csv(
        RESULTS / (filename + ".csv"),
        dtype={"Microstate": str, "From": str, "To": str},
        keep_default_na=False,
    )
    column = "Contrast" if gee else "Comparison"
    rows, cols, order = ("Metric", "Microstate", METRICS) if temporal else ("From", "To", STATES)
    statistic = "z_value" if gee else "t_value"
    qname = "p_corrected" if "p_corrected" in results else "p_FDR_within20"
    limit = 4 if gee else 6
    fig, axes = plt.subplots(
        len(panels),
        1,
        squeeze=False,
        layout="constrained",
        figsize=(max(8, K * 1.1), len(panels) * max(4, len(order) * 0.75)),
    )
    for (key, title), ax in zip(panels, axes.flat):
        data = results.loc[results[column] == key]
        values = data.pivot(index=rows, columns=cols, values=statistic).loc[order, STATES]
        q = data.pivot(index=rows, columns=cols, values=qname).loc[order, STATES]
        stars = np.select([q < 0.001, q < 0.01, q < 0.05], ["***", "**", "*"], default="")
        annotations = np.char.add(np.char.mod("%.2f", values.abs().to_numpy()), stars)
        sns.heatmap(
            values,
            ax=ax,
            cmap="BrBG_r" if temporal else "RdBu_r",
            vmin=-limit,
            vmax=limit,
            annot=annotations,
            fmt="",
            linewidths=0.6,
            cbar_kws={"label": "GEE z" if gee else "t statistic"},
        )
        ax.set_title(title)
    save(fig, kind + ("_gee" if gee else "") + "_heatmap")
    if include_boxes and temporal and not gee:
        boxes()
