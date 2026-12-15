"""Plot signed temporal t statistics with empirical permutation-FDR stars."""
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


def pcorr_star(p):
    if not np.isfinite(p):
        return ""
    return "***" if p < .001 else "**" if p < .01 else "*" if p < .05 else ""


def main():
    posthoc_df = pd.read_csv(comparison_dir / "NHST_temporal_posthoc.csv")
    comparison_specs = dict.fromkeys(posthoc_df.Comparison.unique())
    cluster_names_target = list("ABCDEF")
    # PRIMARY TEMPORAL HEATMAP — 4 comparisons × 4 metrics × A–F
    # ================================================================
    # Cell colors show signed OBSERVED paired/Welch t values (pain − control).
    # Significance symbols show BH-FDR-adjusted EMPIRICAL PERMUTATION p values.
    # Do NOT use parametric t-test p values for the significance symbols.
    # BrBG_r style matches the manuscript's temporal microstate heatmap.

    from matplotlib.cm import ScalarMappable

    heatmap_metric_order = [
        "GEV (proportion)", "Mean Duration (ms)",
        "Occurrence (per s)", "Time Coverage (%)",
    ]
    heatmap_comparison_order = list(comparison_specs.keys())
    heatmap_titles = {
        "Cap_vs_Cap-MC":"eOP vs eOP-MC",
        "nCBP_vs_nCBP-MC":"nCBP vs nCBP-MC",
        "CBPCE_vs_CBPCE-MC":"CBPEC vs CBPEC-MC",
        "CBPOE_vs_CBPOE-MC":"CBPEO vs CBPEO-MC",
    }
    heatmap_metric_labels = {
        "GEV (proportion)":"GEV",
        "Mean Duration (ms)":"Mean duration (ms)",
        "Occurrence (per s)":"Occurrence (/s)",
        "Time Coverage (%)":"Time coverage (%)",
    }
    expected_cells={(c,m,s) for c in heatmap_comparison_order for m in heatmap_metric_order
                    for s in cluster_names_target}
    observed_cells=set(zip(posthoc_df.Comparison,posthoc_df.Metric,posthoc_df.Microstate))
    if observed_cells!=expected_cells or posthoc_df.duplicated(["Comparison","Metric","Microstate"]).any():
        raise ValueError("Heatmap: expected exactly 96 unique permutation post hoc results.")
    if not posthoc_df["P_provenance"].astype(str).str.contains("empirical_permutation").all():
        raise ValueError("Heatmap refuses significance stars from non-permutation p values.")
    all_t=posthoc_df["t_value"].to_numpy(dtype=float)
    if not np.isfinite(all_t).all():
        raise ValueError("Heatmap requires 96 finite observed t statistics")
    lim=max(2.,float(np.ceil(np.abs(all_t).max())))
    norm=TwoSlopeNorm(vmin=-lim,vcenter=0,vmax=lim)
    with sns.axes_style("white"):
        fig,axes=plt.subplots(1,4,figsize=(29,7),sharex=True,sharey=True)
        fig.subplots_adjust(left=.12,right=.915,bottom=.18,top=.79,wspace=.1)
        cbar_ax=fig.add_axes([.927,.19,.015,.53])
        for i,comp in enumerate(heatmap_comparison_order):
            sub=posthoc_df.loc[posthoc_df.Comparison.eq(comp)]
            tm=sub.pivot(index="Metric",columns="Microstate",values="t_value").reindex(
                index=heatmap_metric_order,columns=cluster_names_target)
            pm=sub.pivot(index="Metric",columns="Microstate",values="p_corrected").reindex(
                index=heatmap_metric_order,columns=cluster_names_target)
            sns.heatmap(tm,ax=axes[i],cmap="BrBG_r",norm=norm,
                        annot=False,linewidths=1.0,linecolor="white",cbar=False,
                        xticklabels=cluster_names_target,
                        yticklabels=[heatmap_metric_labels[x] for x in heatmap_metric_order])
            for row in range(4):
                for col in range(6):
                    tv=float(tm.iloc[row,col]);pv=float(pm.iloc[row,col])
                    color="white" if abs(tv)>=.60*lim else "black"
                    axes[i].text(col+.50,row+.54,f"{tv:+.2f}",ha="center",va="center",color=color,fontsize=16)
                    symbol=pcorr_star(pv)
                    if symbol:
                        axes[i].text(col+.91,row+.08,symbol,ha="right",va="top",color=color,
                                     fontsize=19,fontweight="bold")
                        axes[i].add_patch(Rectangle((col,row),1,1,fill=False,edgecolor="black",linewidth=1.5))
            axes[i].set_title(heatmap_titles[comp],fontsize=20,fontweight="bold",pad=12)
            axes[i].set_xlabel("Microstate",fontsize=18)
            axes[i].set_ylabel("Temporal metric" if i==0 else "",fontsize=17)
            axes[i].tick_params(axis="x",labelsize=18,length=0)
            axes[i].tick_params(axis="y",labelsize=16,length=0)
            if i:
                axes[i].tick_params(axis="y",labelleft=False)
        sm=ScalarMappable(norm=norm,cmap="BrBG_r");sm.set_array([])
        cb=fig.colorbar(sm,cax=cbar_ax)
        cb.set_label("Observed signed t statistic",fontsize=18,labelpad=10)
        cb.ax.tick_params(labelsize=16)
        fig.suptitle("Temporal microstate differences: permutation inference",
                     fontsize=22,fontweight="bold",y=.96)
        hpath=Path(comparison_dir)/"Temporal_WithinPair_Permutation_Heatmap_k6"
        for fmt in ("svg","png","pdf"):
            fig.savefig(hpath.with_suffix("."+fmt),dpi=300 if fmt=="png" else 600,
                        bbox_inches="tight",facecolor="white")
        plt.close(fig)
    print("[TEMPORAL HEATMAP] Observed t statistics; stars from permutation BH-FDR only.")


if __name__ == "__main__":
    main()
