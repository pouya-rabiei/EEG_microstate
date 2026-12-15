"""Plot transition differences of differences using the saved GEE table."""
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
    transition_difference_df = pd.read_csv(comparison_dir / "GEE_transition_across_pair_difference_contrasts.csv")
    microstate_order = ["A", "B", "C", "D", "E", "F"]

    contrast_order = [
        "nCBP_minus_Cap_difference",
        "CBPCE_minus_Cap_difference",
        "CBPOE_minus_Cap_difference",
        "CBPCE_minus_nCBP_difference",
        "CBPOE_minus_nCBP_difference",
        "CBPOE_minus_CBPCE_difference",
    ]

    contrast_labels = {
        "nCBP_minus_Cap_difference":
            "nCBP − eOP",

        "CBPCE_minus_Cap_difference":
            "CBPEC − eOP",

        "CBPOE_minus_Cap_difference":
            "CBPEO − eOP",

        "CBPCE_minus_nCBP_difference":
            "CBPEC − nCBP",

        "CBPOE_minus_nCBP_difference":
            "CBPEO − nCBP",

        "CBPOE_minus_CBPCE_difference":
            "CBPEO − CBPEC",
    }

    def pcorr_star(p):
        """Significance based on BH-FDR across 30 transitions."""

        if not np.isfinite(p):
            return ""
        if p < 0.001:
            return "***"
        if p < 0.01:
            return "**"
        if p < 0.05:
            return "*"
        return ""

    gee_transition_heat_df = transition_difference_df.copy()

    if "Converged" in gee_transition_heat_df.columns:

        gee_transition_heat_df = gee_transition_heat_df.loc[
            gee_transition_heat_df["Converged"] == True
        ].copy()


    required_columns = [
        "From",
        "To",
        "Contrast",
        "estimate_difference_of_differences",
        "z_value",
        "p_FDR_within30",
    ]

    missing_columns = [
        col for col in required_columns
        if col not in gee_transition_heat_df.columns
    ]

    if missing_columns:
        raise KeyError(
            f"Missing required columns: {missing_columns}"
        )

    # Ensure contrast names are strings
    gee_transition_heat_df["Contrast"] = (
        gee_transition_heat_df["Contrast"].astype(str)
    )

    gee_transition_heat_df["From"] = (
        gee_transition_heat_df["From"].astype(str)
    )

    gee_transition_heat_df["To"] = (
        gee_transition_heat_df["To"].astype(str)
    )

    for contrast in contrast_order:

        df_comp = gee_transition_heat_df.loc[
            gee_transition_heat_df["Contrast"] == contrast
        ]


        if df_comp.duplicated(["From", "To"]).any():

            raise ValueError(
                f"{contrast}: duplicate transition entries."
            )

    z_mats = {}
    p_mats = {}

    for contrast in contrast_order:

        contrast_df = gee_transition_heat_df.loc[
            gee_transition_heat_df["Contrast"] == contrast
        ].copy()

        z_mat = (
            contrast_df.pivot(
                index="From",
                columns="To",
                values="z_value"
            )
            .reindex(
                index=microstate_order,
                columns=microstate_order
            )
        )

        p_mat = (
            contrast_df.pivot(
                index="From",
                columns="To",
                values="p_FDR_within30"
            )
            .reindex(
                index=microstate_order,
                columns=microstate_order
            )
        )

        # Exclude self-transitions
        np.fill_diagonal(z_mat.values, np.nan)
        np.fill_diagonal(p_mat.values, np.nan)

        z_mats[contrast] = z_mat
        p_mats[contrast] = p_mat


    all_z_values = np.concatenate([
        mat.to_numpy(dtype=float).ravel()
        for mat in z_mats.values()
    ])

    all_z_values = all_z_values[
        np.isfinite(all_z_values)
    ]

    if len(all_z_values) == 0:
        raise ValueError(
            "No finite GEE z-statistics available."
        )

    max_abs_z = float(
        np.max(np.abs(all_z_values))
    )

    # Consistent scale across all six panels
    z_limit = max(
        1.0,
        float(np.ceil(max_abs_z))
    )

    norm = TwoSlopeNorm(
        vmin=-z_limit,
        vcenter=0,
        vmax=z_limit
    )


    with sns.axes_style("white"):

        fig, axes = plt.subplots(
            nrows=2,
            ncols=3,
            figsize=(19, 12),
            sharex=False,
            sharey=False
        )

        axes = axes.ravel()

        fig.subplots_adjust(
            left=0.07,
            right=0.90,
            bottom=0.09,
            top=0.88,
            wspace=0.22,
            hspace=0.36
        )

        # One shared colorbar
        cbar_ax = fig.add_axes([
            0.925,
            0.23,
            0.018,
            0.55
        ])

        for panel_idx, contrast in enumerate(contrast_order):

            ax = axes[panel_idx]

            z_mat = z_mats[contrast]
            p_mat = p_mats[contrast]

            z_values = z_mat.to_numpy(dtype=float)
            p_values = p_mat.to_numpy(dtype=float)

            mask = ~np.isfinite(z_values)

            show_colorbar = (
                panel_idx == len(contrast_order) - 1
            )

            heat = sns.heatmap(
                z_mat,
                ax=ax,
                norm=norm,
                mask=mask,
                cmap="RdBu_r",
                annot=False,
                square=True,
                xticklabels=microstate_order,
                yticklabels=microstate_order,
                linewidths=1.0,
                linecolor="white",
                cbar=show_colorbar,
                cbar_ax=cbar_ax if show_colorbar else None,
                cbar_kws={
                    "label": "Signed GEE z statistic"
                }
            )

            for row in range(len(microstate_order)):
                for col in range(len(microstate_order)):

                    # Self-transition
                    if row == col:

                        ax.add_patch(
                            Rectangle(
                                (col, row),
                                1,
                                1,
                                facecolor="#E8E8E8",
                                edgecolor="white",
                                linewidth=1.0,
                                zorder=3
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
                            zorder=4
                        )

                        continue

                    z_value = z_values[row, col]
                    p_corrected = p_values[row, col]

                    if not np.isfinite(z_value):
                        continue

                    # Text color based on cell intensity
                    text_color = (
                        "white"
                        if abs(z_value) >= 0.60 * z_limit
                        else "black"
                    )

                    # Signed z-statistic
                    ax.text(
                        col + 0.5,
                        row + 0.53,
                        f"{z_value:+.2f}",
                        ha="center",
                        va="center",
                        fontsize=16,
                        color=text_color,
                        zorder=4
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
                            zorder=5
                        )

                        ax.add_patch(
                            Rectangle(
                                (col, row),
                                1,
                                1,
                                fill=False,
                                edgecolor="black",
                                linewidth=1.6,
                                zorder=5
                            )
                        )

            ax.set_title(
                contrast_labels[contrast],
                fontsize=22,
                fontweight="bold",
                pad=12
            )

            ax.set_xlabel(
                "To",
                fontsize=22,
                labelpad=8
            )

            ax.set_ylabel(
                "From",
                fontsize=22,
                labelpad=8
            )

            ax.tick_params(
                axis="both",
                labelsize=16,
                length=0
            )

            ax.set_xticklabels(
                microstate_order,
                rotation=0
            )

            ax.set_yticklabels(
                microstate_order,
                rotation=0
            )

        cbar = axes[-1].collections[0].colorbar

        if cbar is not None:

            cbar.set_label(
                "Signed GEE z statistic",
                fontsize=20,
                labelpad=12
            )

            cbar.ax.tick_params(
                labelsize=18
            )

        fig.suptitle(
            "Across-pair differences in microstate transition probabilities",
            fontsize=22,
            fontweight="bold",
            y=0.96
        )

        output_file = (
            comparison_dir
            / "GEE_transition_across_pair.svg"
        )

        fig.savefig(
            output_file,
            dpi=600,
            format="svg",
            bbox_inches="tight",
            transparent=False
        )

        plt.close(fig)


if __name__ == "__main__":
    main()
