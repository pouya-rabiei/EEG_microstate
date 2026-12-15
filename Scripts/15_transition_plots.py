"""Plot signed transition t statistics and within-comparison BH stars."""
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


def main():
    transition_df = pd.read_csv(comparison_dir / "NHST_transition_probability_stats_pooled_k6.csv")
    cluster_names_target = ["A", "B", "C", "D", "E", "F"]

    comparison_order = [
        "Cap_vs_Cap-MC",
        "nCBP_vs_nCBP-MC",
        "CBPCE_vs_CBPCE-MC",
        "CBPOE_vs_CBPOE-MC",
    ]

    comparison_titles = {
        "Cap_vs_Cap-MC": "Cap vs Cap-MC",
        "nCBP_vs_nCBP-MC": "nCBP vs nCBP-MC",
        "CBPCE_vs_CBPCE-MC": "CBPCE vs CBPCE-MC",
        "CBPOE_vs_CBPOE-MC": "CBPOE vs CBPOE-MC",
    }

    def pcorr_star(p):
        """Significance markers based on BH-FDR-corrected p-values."""

        if not np.isfinite(p):
            return ""
        if p < 0.001:
            return "***"
        if p < 0.01:
            return "**"
        if p < 0.05:
            return "*"
        return ""

    # Construct t-statistic and p-value matrices
    t_mats = {}
    p_mats = {}

    for comparison in comparison_order:

        df_comp = transition_df.loc[
            transition_df["Comparison"] == comparison
        ].copy()

        t_mat = pd.DataFrame(
            np.nan,
            index=cluster_names_target,
            columns=cluster_names_target,
        )

        p_mat = pd.DataFrame(
            np.nan,
            index=cluster_names_target,
            columns=cluster_names_target,
        )

        for _, row in df_comp.iterrows():

            from_state = row["From"]
            to_state = row["To"]

            if from_state not in cluster_names_target:
                raise ValueError(f"Unexpected source state: {from_state}")

            if to_state not in cluster_names_target:
                raise ValueError(f"Unexpected target state: {to_state}")

            if from_state == to_state:
                continue

            t_mat.loc[from_state, to_state] = row["t_value"]
            p_mat.loc[from_state, to_state] = row["p_corrected"]

        # Exclude self-transitions
        np.fill_diagonal(t_mat.values, np.nan)
        np.fill_diagonal(p_mat.values, np.nan)

        t_mats[comparison] = t_mat
        p_mats[comparison] = p_mat


    # Common symmetric color scale
    all_t_values = np.concatenate([
        mat.to_numpy(dtype=float).ravel()
        for mat in t_mats.values()
    ])

    all_t_values = all_t_values[
        np.isfinite(all_t_values)
    ]

    if len(all_t_values) == 0:
        raise ValueError("No finite t-statistics available for plotting.")

    max_abs_t = float(np.max(np.abs(all_t_values)))

    # Round upward to a convenient whole-number limit.
    # A minimum of 1 prevents degenerate normalization.
    t_limit = max(1.0, float(np.ceil(max_abs_t)))

    norm = TwoSlopeNorm(
        vmin=-t_limit,
        vcenter=0,
        vmax=t_limit,
    )

    # Plot four heatmaps
    with sns.axes_style("white"):

        fig, axes = plt.subplots(
            nrows=1,
            ncols=4,
            figsize=(24, 7),
            sharex=True,
            sharey=True,
        )

        fig.subplots_adjust(
            left=0.070,
            right=0.90,
            bottom=0.20,
            top=0.80,
            wspace=0.10,
        )

        # Dedicated common colorbar axis
        cbar_ax = fig.add_axes([
            0.925,
            0.21,
            0.015,
            0.52,
        ])

        for panel_idx, comparison in enumerate(comparison_order):

            ax = axes[panel_idx]

            t_mat = t_mats[comparison]
            p_mat = p_mats[comparison]

            t_values = t_mat.to_numpy(dtype=float)
            p_values = p_mat.to_numpy(dtype=float)

            mask = ~np.isfinite(t_values)

            # Only the final heatmap creates the common colorbar
            show_colorbar = (
                panel_idx == len(comparison_order) - 1
            )

            sns.heatmap(
                t_mat,
                ax=ax,
                mask=mask,
                cmap="RdBu_r",
                norm=norm,
                annot=False,
                square=True,
                xticklabels=cluster_names_target,
                yticklabels=cluster_names_target,
                linewidths=1.0,
                linecolor="white",
                cbar=show_colorbar,
                cbar_ax=cbar_ax if show_colorbar else None,
                cbar_kws={"label": "t statistic"},
            )

            for row in range(len(cluster_names_target)):
                for col in range(len(cluster_names_target)):

                    # Diagonal: self-transition excluded
                    if row == col:

                        ax.add_patch(
                            Rectangle(
                                (col, row),
                                1,
                                1,
                                facecolor="#E8E8E8",
                                edgecolor="white",
                                linewidth=1.0,
                                zorder=3,
                            )
                        )

                        ax.text(
                            col + 0.5,
                            row + 0.5,
                            "—",
                            ha="center",
                            va="center",
                            fontsize=18,
                            color="#777777",
                            zorder=4,
                        )

                        continue

                    t_value = t_values[row, col]
                    p_corrected = p_values[row, col]

                    if not np.isfinite(t_value):
                        continue

                    # Use actual color normalization to determine
                    # whether white or black text is easier to read.
                    text_color = (
                        "white"
                        if abs(t_value) >= 0.60 * t_limit
                        else "black"
                    )

                    # t-statistic
                    ax.text(
                        col + 0.5,
                        row + 0.53,
                        f"{t_value:+.2f}",
                        ha="center",
                        va="center",
                        fontsize=16,
                        color=text_color,
                        zorder=4,
                    )

                    # FDR significance
                    star = pcorr_star(p_corrected)

                    if star:

                        ax.text(
                            col + 0.91,
                            row + 0.08,
                            star,
                            ha="right",
                            va="top",
                            fontsize=18,
                            fontweight="bold",
                            color=text_color,
                            zorder=5,
                        )

                        # Outline significant cells
                        ax.add_patch(
                            Rectangle(
                                (col, row),
                                1,
                                1,
                                fill=False,
                                edgecolor="black",
                                linewidth=1.6,
                                zorder=5,
                            )
                        )

            ax.set_title(
                comparison_titles[comparison],
                fontsize=22,
                fontweight="bold",
                pad=14,
            )

            ax.set_xlabel(
                "To",
                fontsize=22,
                labelpad=8,
            )

            if panel_idx == 0:

                ax.set_ylabel(
                    "From",
                    fontsize=22,
                    labelpad=8,
                )

            else:

                ax.set_ylabel("")

                ax.tick_params(
                    axis="y",
                    labelleft=False,
                )

            ax.tick_params(
                axis="both",
                labelsize=20,
                length=0,
            )

            ax.set_xticklabels(
                cluster_names_target,
                rotation=0,
            )

            if panel_idx == 0:
                ax.set_yticklabels(
                    cluster_names_target,
                    rotation=0,
                )

        cbar = axes[-1].collections[0].colorbar

        if cbar is not None:

            cbar.set_label(
                "t statistic",
                fontsize=20,
                labelpad=12,
            )

            cbar.ax.tick_params(
                labelsize=18,
            )
        fig.suptitle(
            "Microstate transition probability differences between pain and control condition",
            fontsize=22,
            fontweight="bold",
            y=0.94,
        )


        output_file = (
            comparison_dir
            / "pooled_k6_transition_probability_heatmap.svg"
        )

        fig.savefig(
            output_file,
            dpi=600,
            bbox_inches="tight",
            transparent=False,
        )

        plt.close(fig)


if __name__ == "__main__":
    main()
