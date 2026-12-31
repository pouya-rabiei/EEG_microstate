"""Fit group templates to the selected recording maps."""

from os.path import join as opj

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from mne import Report
from pycrostates.io import ChData
from tqdm.auto import tqdm

from functions.clustering import (
    GEV_ELBOW_THRESHOLD,
    K_RANGE,
    fit_microstate_seed,
    group_directory,
    group_list,
    plot_gev_selection,
    save_quality_metric_outputs,
    select_k_by_gev_elbow,
    summarize_gev_elbow_selection,
    tqdm_joblib,
)
from config import JOBS, RUN_DIR


# %% Group-level clustering
def run_group_level_microstates(group_data, derivpath, group_name, GROUP_SEEDS):
    """
    Run group-level clustering for one independent group.

    For each k in K_RANGE:
    - fit 200 seeds;
    - select the best seed by maximum GEV;
    - save all seed metrics;
    - save the best model, centers, and topographic plot;
    - save GEV selection plus raw and normalized quality metrics.

    Group-level k is selected by the 5% GEV-elbow rule.
    """
    group = group_name
    group_results = []
    cluster_numbers = K_RANGE

    group_report = Report(verbose=False, title="Group-level Microstate Report")

    for k in cluster_numbers:
        with tqdm_joblib(tqdm(total=len(GROUP_SEEDS), desc=f"{group} k={k} seeds", leave=False)):
            run_results = Parallel(n_jobs=JOBS)(
                delayed(fit_microstate_seed)(group_data, k, seed) for seed in GROUP_SEEDS
            )

        for r in run_results:
            r["k"] = int(k)

        run_df = pd.DataFrame(run_results)

        # Save all 200 seed results for this k, excluding model objects.
        run_df.drop(columns=["model"]).to_csv(
            opj(derivpath, f"group_all_seed_results_k{k}.csv"), index=False
        )

        # For each k, retain the best seed according to maximum GEV.
        best_idx = run_df["GEV"].idxmax()
        best_row = run_df.loc[best_idx]
        best_model = best_row["model"]
        centers_best = best_model.cluster_centers_.T

        np.save(opj(derivpath, f"group_microstates_k{k}.npy"), centers_best)
        np.savetxt(opj(derivpath, f"group_microstates_k{k}.csv"), centers_best, delimiter=",")
        joblib.dump(best_model, opj(derivpath, f"group_model_k{k}.joblib"))

        # Plot each tested group-level solution.
        fig_k = best_model.plot(sensors=False, contours=0, show=False)
        fig_k.suptitle(f"{group} group microstates | k={k} | best seed by max GEV", fontsize=20)
        group_report.add_figure(fig_k, title=f"Group Microstates k={k}")
        fig_k.savefig(
            opj(derivpath, f"group_microstates_k{k}.svg"),
            format="svg",
            dpi=600,
            bbox_inches="tight",
            transparent=True,
        )
        plt.close(fig_k)

        group_results.append(
            {
                "k": int(k),
                "Best_Seed": int(best_row["Seed"]),
                "GEV": float(best_row["GEV"]),
                "Silhouette": float(best_row["Silhouette"]),
                "Calinski-Harabasz": float(best_row["Calinski-Harabasz"]),
                "Dunn": float(best_row["Dunn"]),
                "Davies-Bouldin": float(best_row["Davies-Bouldin"]),
            }
        )

    group_df = pd.DataFrame(group_results).sort_values("k").reset_index(drop=True)

    scored_group_df = save_quality_metric_outputs(
        metrics_df=group_df,
        output_dir=derivpath,
        prefix="group",
        report=group_report,
    )

    # Select the group maps based on the gev_elbow <5%
    selected_group_k, group_selection_table = select_k_by_gev_elbow(
        gev_df=group_df,
        threshold=GEV_ELBOW_THRESHOLD,
    )

    group_selection_info = summarize_gev_elbow_selection(
        selected_k=selected_group_k,
        selection_table=group_selection_table,
    )

    pd.DataFrame([group_selection_info]).to_csv(
        opj(derivpath, "group_GEV_elbow_selection_summary.csv"),
        index=False,
    )

    group_selection_table.to_csv(
        opj(derivpath, "group_GEV_elbow_selection_table.csv"),
        index=False,
    )

    plot_gev_selection(
        selection_table=group_selection_table,
        selected_k=selected_group_k,
        selection_info=group_selection_info,
        output_dir=derivpath,
        prefix="group",
        report=group_report,
    )

    group_report.save(
        opj(derivpath, "group_microstate_report.html"), overwrite=True, open_browser=False
    )

    print(f"\nGroup-level analysis completed. All k solutions were saved to: {derivpath}")

    return {
        "group": group_name,
        "selected_k": selected_group_k,
        "selection_info": group_selection_info,
        "quality_table": scored_group_df,
    }


if __name__ == "__main__":
    for g in group_list:
        path = group_directory(RUN_DIR, g)
        data = ChData(
            np.load(path / "group_level_microstate_data.npy"),
            joblib.load(path / "group_level_info.joblib"),
        )
        run_group_level_microstates(data, path, g, range(200))
