"""Plot the original KDE, box and observation panels."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.patches import Rectangle
import seaborn as sns
import numpy as np
import pandas as pd
from config import RESULTS as comparison_dir
from config import TEMPORAL, FIG
from records import read


def main():
    temporal_long_all = read(TEMPORAL)
    posthoc_df = pd.read_csv(comparison_dir / "NHST_temporal_posthoc.csv")
    # TEMPORAL DISTRIBUTIONS: ONE FIGURE PER METRIC
    # Four pain-control comparisons (rows) × available microstates (columns).
    # Each cell combines KDE curves, boxplots, observations, and FDR stars.

    from scipy.stats import gaussian_kde
    from matplotlib.patches import Patch

    metric_order = [
        "GEV (proportion)",
        "Mean Duration (ms)",
        "Occurrence (per s)",
        "Time Coverage (%)",
    ]
    comparison_dict = {
        "eOP vs eOP-MC": ("eOP", "eOP-MC"),
        "nCBP vs nCBP-MC": ("nCBP", "nCBP-MC"),
        "CBPEC vs CBPEC-MC": ("CBPCE", "CBPCE-MC"),
        "CBPEO vs CBPEO-MC": ("CBPOE", "CBPOE-MC"),
    }
    palette = {
        "eOP": "#7b61c9", "eOP-MC": "#c6b7eb",
        "nCBP": "#c95a5a", "nCBP-MC": "#e89a9a",
        "CBPCE": "#4f8fc7", "CBPCE-MC": "#a9cbe8",
        "CBPOE": "#8a4f4f", "CBPOE-MC": "#d9a8a8",
    }
    display_names = {
        "eOP": "eOP", "eOP-MC": "eOP-MC",
        "nCBP": "nCBP", "nCBP-MC": "nCBP-MC",
        "CBPCE": "CBPEC", "CBPCE-MC": "CBPEC-MC",
        "CBPOE": "CBPEO", "CBPOE-MC": "CBPEO-MC",
    }

    def pcorr_star(p):
        if not np.isfinite(p):
            return ""
        return "***" if p < .001 else "**" if p < .01 else "*" if p < .05 else ""

    # Draw exactly the recordings contributing to the paired tests.
    oral = temporal_long_all.Group.isin(["eOP", "eOP-MC"])
    pairs = temporal_long_all.loc[oral].groupby("subject").Group.nunique()
    plot_df = temporal_long_all.loc[~oral | temporal_long_all.subject.isin(pairs[pairs == 2].index)].copy()
    microstate_order = sorted(plot_df["Microstate"].dropna().unique())
    plot_df["Microstate"] = plot_df["Microstate"].astype(str)

    sig_lookup = {
        (str(r.Comparison), str(r.Metric), str(r.Microstate)): float(r.p_corrected)
        for r in posthoc_df.itertuples(index=False)
    }
    plot_dir = FIG
    plot_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams["svg.fonttype"] = "none"

    for metric in metric_order:
        n_states = len(microstate_order)
        fig, axes = plt.subplots(
            nrows=len(comparison_dict), ncols=n_states,
            figsize=(4.6 * n_states + 3.5, 16), squeeze=False,
        )
        rng = np.random.default_rng(42)
        for row, (comparison, groups) in enumerate(comparison_dict.items()):
            for col, state in enumerate(microstate_order):
                ax = axes[row, col]
                subset = plot_df.loc[
                    plot_df["Group"].isin(groups) & (plot_df["Microstate"] == state)
                ]
                values_by_group = {
                    group: pd.to_numeric(
                        subset.loc[subset["Group"] == group, metric], errors="coerce"
                    ).dropna().to_numpy(dtype=float)
                    for group in groups
                }
                arrays = [v[np.isfinite(v)] for v in values_by_group.values() if len(v)]
                if not arrays:
                    ax.set_axis_off()
                    continue
                vals = np.concatenate(arrays)
                low, high = float(vals.min()), float(vals.max())
                span = max(high - low, abs(low) * .1, .001)
                lo, hi = low - .15 * span, high + .15 * span
                if metric == "GEV (proportion)":
                    lo, hi = max(0, lo), min(1, hi)
                elif metric == "Time Coverage (%)":
                    lo, hi = max(0, lo), min(100, hi)
                else:
                    lo = max(0, lo)
                if hi <= lo:
                    hi = lo + max(span, .001)
                grid = np.linspace(lo, hi, 300)
                densities = {}
                for group in groups:
                    v = values_by_group[group]
                    if len(v) >= 3 and np.std(v) > 0:
                        try:
                            densities[group] = gaussian_kde(v)(grid)
                        except np.linalg.LinAlgError:
                            pass
                max_density = max(
                    (float(d.max()) for d in densities.values()), default=1.
                )
                if max_density <= 0:
                    max_density = 1.
                for group in groups:
                    if group not in densities:
                        continue
                    d = densities[group]
                    ax.fill_between(grid, 0, d, color=palette[group], alpha=.22)
                    ax.plot(grid, d, color=palette[group], lw=1.8)
                for group, y in zip(groups, [-.12 * max_density, -.25 * max_density]):
                    v = values_by_group[group]
                    if not len(v):
                        continue
                    ax.scatter(
                        v, y + rng.normal(0, .012 * max_density, len(v)),
                        color=palette[group], s=10, alpha=.38, edgecolors="none", zorder=2,
                    )
                    box = ax.boxplot(
                        v, orientation="horizontal", positions=[y], widths=.065 * max_density,
                        patch_artist=True, showfliers=False, manage_ticks=False,
                    )
                    for patch in box["boxes"]:
                        patch.set(facecolor=palette[group], edgecolor="black", alpha=.70)
                    for med in box["medians"]:
                        med.set(color="black", linewidth=1.4)
                key = ("_vs_".join(groups), metric, state)
                p_fdr = sig_lookup[key]
                star = pcorr_star(p_fdr)
                if star:
                    ax.text(.5, .97, star, transform=ax.transAxes, ha="center",
                            va="top", fontsize=17, fontweight="bold")
                ax.set_ylim(-.34 * max_density, 1.20 * max_density)
                ax.set_xlim(lo, hi)
                ax.set_yticks([])
                ax.grid(axis="x", alpha=.2)
                ax.tick_params(axis="x", labelsize=11)
                if row == 0:
                    ax.set_title(f"Microstate {state}", fontsize=17, fontweight="bold")
                if col == 0:
                    ax.set_ylabel(comparison.replace("CBPCE", "CBPEC").replace("CBPOE", "CBPEO"),
                                  fontsize=14, fontweight="bold")
        handles = [Patch(facecolor=palette[g], label=display_names[g])
                   for gs in comparison_dict.values() for g in gs]
        fig.legend(handles=handles, loc="lower center", ncol=4,
                   frameon=False, fontsize=13, bbox_to_anchor=(.5, .005))
        fig.suptitle(f"{metric} across pain-control comparisons",
                     fontsize=20, fontweight="bold", y=.99)
        fig.subplots_adjust(left=.11, right=.99, top=.93, bottom=.09,
                            hspace=.33, wspace=.15)
        stem = plot_dir / f"S{9 + metric_order.index(metric)}"
        for ext in (".svg", ".pdf", ".png"):
            fig.savefig(stem.with_suffix(ext), dpi=180, bbox_inches="tight", facecolor="white")
        plt.close(fig)


if __name__ == "__main__":
    main()
