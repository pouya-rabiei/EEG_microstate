"""Plot distributions and Q-Q panels from the diagnostic tables."""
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
from config import TEMPORAL
from records import read
import scipy.stats as scipy_stats


def main():
    temporal_long_all = read(TEMPORAL)
    distribution_df = temporal_long_all.copy()

    temporal_metrics = [
        "Mean Duration (ms)",
        "Time Coverage (%)",
        "Occurrence (per s)",
        "GEV (proportion)",
    ]
    cluster_names_target = ["A", "B", "C", "D", "E", "F"]

    group_order = [
        "Cap", "Cap-MC",
        "nCBP", "nCBP-MC",
        "CBPCE", "CBPCE-MC",
        "CBPOE", "CBPOE-MC"
    ]

    # Plot distributions
    for metric in temporal_metrics:

        fig, axes = plt.subplots(
            2, 3,
            figsize=(19, 11)
        )

        axes = axes.ravel()

        for i, microstate in enumerate(cluster_names_target):

            ax = axes[i]

            data_ms = distribution_df.loc[
                distribution_df["Microstate"] == microstate
            ]

            for group in group_order:

                values = data_ms.loc[
                    data_ms["Group"] == group,
                    metric
                ].to_numpy(dtype=float)

                values = values[np.isfinite(values)]

                if len(values) < 3:
                    continue

                sns.kdeplot(
                    x=values,
                    ax=ax,
                    label=group,
                    linewidth=1.5,
                    warn_singular=False
                )

            ax.set_title(
                f"Microstate {microstate}",
                fontsize=16,
                fontweight="bold"
            )

            ax.set_xlabel(metric)
            ax.set_ylabel("Density")

        handles, labels = axes[0].get_legend_handles_labels()

        fig.legend(
            handles,
            labels,
            loc="upper center",
            bbox_to_anchor=(0.5, 0.94),
            ncol=4,
            frameon=False
        )

        fig.suptitle(
            f"Distribution of {metric}",
            fontsize=20,
            fontweight="bold",
            y=0.99
        )

        fig.tight_layout(rect=[0, 0, 1, 0.89])

        metric_name = (
            metric.replace(" ", "_")
                  .replace("(", "")
                  .replace(")", "")
                  .replace("%", "percent")
                  .replace("/", "_")
        )

        fig.savefig(
            comparison_dir / f"distribution_{metric_name}.svg",
            format="svg",
            dpi=600,
            bbox_inches="tight"
        )
        plt.close(fig)
    clinical_pairs = {
        "nCBP_vs_nCBP-MC": ["nCBP", "nCBP-MC"],
        "CBPCE_vs_CBPCE-MC": ["CBPCE", "CBPCE-MC"],
        "CBPOE_vs_CBPOE-MC": ["CBPOE", "CBPOE-MC"],
    }
    diagnostics = pd.read_csv(comparison_dir / "clinical_residual_normality.csv")
    for comparison, groups in clinical_pairs.items():

        fig, axes = plt.subplots(
            2, 2,
            figsize=(12, 10)
        )

        axes = axes.ravel()

        for i, metric in enumerate(temporal_metrics):
            residuals = pd.read_csv(comparison_dir / f"residuals_{comparison}_{i}.csv").residual.to_numpy()
            shapiro_p = diagnostics.loc[(diagnostics.Comparison == comparison) &
                                        (diagnostics.Metric == metric), "Shapiro_p"].item()
            # Q-Q plot
            scipy_stats.probplot(
                residuals,
                dist="norm",
                plot=axes[i]
            )

            axes[i].set_title(
                f"{metric}\nShapiro p = {shapiro_p:.3g}",
                fontsize=12
            )

            axes[i].set_xlabel("Theoretical quantiles")
            axes[i].set_ylabel("Observed residual quantiles")

        fig.suptitle(
            f"Residual normality: {comparison}",
            fontsize=16,
            fontweight="bold"
        )

        fig.tight_layout()

        fig.savefig(
            comparison_dir / f"QQ_residuals_{comparison}.svg",
            dpi=600,
            format="svg",
            bbox_inches="tight"
        )

        plt.close(fig)


if __name__ == "__main__":
    main()
