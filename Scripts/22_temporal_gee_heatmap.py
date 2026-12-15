"""Plot signed original-scale GEE z statistics and corrected P values."""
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
from config import METRICS as metric_order


def pcorr_star(p):
    if not np.isfinite(p):
        return ""
    return "***" if p < .001 else "**" if p < .01 else "*" if p < .05 else ""


def main():
    primary_df = pd.read_csv(comparison_dir / "GEE_temporal_across_pair_difference_contrasts.csv")
    # TEMPORAL GEE HEATMAPS: ONE PANEL PER METRIC (original scale only)
    # Six contrasts (rows) × observed microstates (columns), with FDR stars.
    from matplotlib.cm import ScalarMappable

    contrast_order = [
        "nCBP_minus_Cap_difference",
        "CBPCE_minus_Cap_difference",
        "CBPOE_minus_Cap_difference",
        "CBPCE_minus_nCBP_difference",
        "CBPOE_minus_nCBP_difference",
        "CBPOE_minus_CBPCE_difference",
    ]
    contrast_labels = {
        "nCBP_minus_Cap_difference": "nCBP − eOP",
        "CBPCE_minus_Cap_difference": "CBPEC − eOP",
        "CBPOE_minus_Cap_difference": "CBPEO − eOP",
        "CBPCE_minus_nCBP_difference": "CBPEC − nCBP",
        "CBPOE_minus_nCBP_difference": "CBPEO − nCBP",
        "CBPOE_minus_CBPCE_difference": "CBPEO − CBPEC",
    }
    metric_labels = {
        "GEV (proportion)": "GEV", "Mean Duration (ms)": "Mean duration",
        "Occurrence (per s)": "Occurrence", "Time Coverage (%)": "Time coverage",
    }
    gee_plot_df = primary_df.copy()
    gee_plot_df = gee_plot_df.loc[gee_plot_df["Contrast"].isin(contrast_order)].copy()
    if "Converged" in gee_plot_df:
        gee_plot_df = gee_plot_df.loc[gee_plot_df["Converged"] == True]
    state_order = sorted(gee_plot_df["Microstate"].dropna().unique())
    z_mats, p_mats = {}, {}
    for metric in metric_order:
        cur = gee_plot_df.loc[gee_plot_df["Metric"] == metric]
        z_mats[metric] = cur.pivot(index="Contrast", columns="Microstate", values="z_value").reindex(
            index=contrast_order, columns=state_order
        )
        p_mats[metric] = cur.pivot(index="Contrast", columns="Microstate", values="p_corrected").reindex(
            index=contrast_order, columns=state_order
        )
    all_z = np.concatenate([x.to_numpy(dtype=float).ravel() for x in z_mats.values()])
    finite_z = all_z[np.isfinite(all_z)]
    z_limit = max(1., float(np.ceil(np.max(np.abs(finite_z)))))
    norm = TwoSlopeNorm(vmin=-z_limit, vcenter=0, vmax=z_limit)

    with sns.axes_style("white"):
        fig, axes = plt.subplots(1, 4, figsize=(24, 6.8), sharex=True, sharey=True)
        fig.subplots_adjust(left=.16, right=.91, bottom=.17, top=.79, wspace=.12)
        cbar_ax = fig.add_axes([.925, .21, .015, .52])
        for panel_idx, metric in enumerate(metric_order):
            ax = axes[panel_idx]
            z_values = z_mats[metric].to_numpy(dtype=float)
            p_values = p_mats[metric].to_numpy(dtype=float)
            sns.heatmap(z_mats[metric], ax=ax, cmap="BrBG_r", norm=norm,
                        mask=~np.isfinite(z_values), annot=False, square=True,
                        linewidths=1, linecolor="white", cbar=False,
                        xticklabels=state_order, yticklabels=(panel_idx == 0))
            for row in range(z_values.shape[0]):
                for col in range(z_values.shape[1]):
                    z = z_values[row, col]
                    if not np.isfinite(z):
                        continue
                    color = "white" if abs(z) >= .60 * z_limit else "black"
                    ax.text(col + .5, row + .53, f"{z:+.2f}",
                            ha="center", va="center", fontsize=15, color=color)
                    star = pcorr_star(p_values[row, col])
                    if star:
                        ax.text(col + .91, row + .08, star, ha="right", va="top",
                                fontsize=16, color=color, fontweight="bold")
                        ax.add_patch(Rectangle((col, row), 1, 1, fill=False,
                                               edgecolor="black", linewidth=1.6))
            ax.set_title(metric_labels[metric], fontsize=22, fontweight="bold", pad=14)
            ax.set_xlabel("Microstate", fontsize=22, labelpad=8)
            if panel_idx == 0:
                ax.set_ylabel("Contrast", fontsize=20)
                ax.set_yticklabels([contrast_labels[c] for c in contrast_order],
                                   rotation=0, fontsize=15)
            else:
                ax.set_ylabel("")
                ax.tick_params(axis="y", labelleft=False)
            ax.tick_params(axis="x", labelsize=19, length=0)
        sm = ScalarMappable(norm=norm, cmap="BrBG_r")
        sm.set_array([])
        cbar = fig.colorbar(sm, cax=cbar_ax)
        cbar.set_label("Signed GEE z statistic", fontsize=20, labelpad=12)
        cbar.ax.tick_params(labelsize=17)
        fig.suptitle("Across-pair differences in temporal microstate metrics",
                     fontsize=22, fontweight="bold", y=.94)
        stem = Path(comparison_dir) / f"GEE_temporal_original_k{len(state_order)}_BrBG"
        fig.savefig(stem.with_suffix(".svg"), dpi=600, bbox_inches="tight", facecolor="white")

        plt.close(fig)


if __name__ == "__main__":
    main()
