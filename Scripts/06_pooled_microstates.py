"""Fit pooled templates using all selected recording maps on shared channels."""

from os.path import join as opj

import joblib
import matplotlib.pyplot as plt
import mne
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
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


# %% Pool recording maps on the shared EEG channels
def run_clustering():
    GROUP_SEEDS = range(200)  # group and pooled level
    pooled_dir = RUN_DIR / "microstate_pooled"
    pooled_dir.mkdir(parents=True, exist_ok=True)

    # The CBP datasets use a different 64-channel montage, so maps are
    # restricted to the shared channels and re-referenced to their average.
    infos = {
        g: joblib.load(group_directory(RUN_DIR, g) / "group_level_info.joblib") for g in group_list
    }

    # Channels present in every group, in the order of the first group
    first_info = infos[group_list[0]]
    common_channels = [
        ch for ch in first_info["ch_names"] if all(ch in infos[g]["ch_names"] for g in group_list)
    ]

    # raw.info reduced to the common channels (must match the pooled rows)
    reference_info = mne.pick_info(
        first_info, [first_info["ch_names"].index(ch) for ch in common_channels]
    )

    pd.DataFrame({"channel": common_channels}).to_csv(
        pooled_dir / "pooled_common_channels.csv", index=False
    )
    print(f"Common channels across all groups: {len(common_channels)}")

    all_subject_maps = []
    input_log = []

    for group in group_list:
        derivpath = group_directory(RUN_DIR, group)

        maps = np.load(opj(derivpath, "group_level_microstate_data.npy"))
        ch_names = infos[group]["ch_names"]

        # Safety check: the maps must match this group's own channel list
        if maps.shape[0] != len(ch_names):
            raise ValueError(
                f"{group}: maps have {maps.shape[0]} rows but info has {len(ch_names)} channels"
            )

        # Keep only the common channels, in the same order for every group
        maps = maps[[ch_names.index(ch) for ch in common_channels], :]

        # Re-reference each map to the average of the common channels
        maps = maps - maps.mean(axis=0, keepdims=True)

        n_subjects = len(pd.read_csv(opj(derivpath, "subject_optimal_k_summary.csv")))

        all_subject_maps.append(maps)
        input_log.append(
            {
                "group": group,
                "n_subjects": n_subjects,
                "n_maps": maps.shape[1],
                "n_channels_original": len(ch_names),
                "n_channels_used": len(common_channels),
            }
        )

    pooled_maps = np.hstack(all_subject_maps)

    input_log_df = pd.DataFrame(input_log)
    input_log_df.to_csv(pooled_dir / "pooled_input_summary.csv", index=False)
    np.save(opj(pooled_dir, "pooled_input_maps.npy"), pooled_maps)

    print(input_log_df)
    print(
        f"Pooled input: {input_log_df['n_subjects'].sum()} recordings, "
        f"{pooled_maps.shape[1]} maps, {pooled_maps.shape[0]} channels"
    )

    pooled_data = ChData(pooled_maps, reference_info)

    # Cluster the SAME input for every k
    pooled_results = []

    for k in K_RANGE:
        with tqdm_joblib(tqdm(total=len(GROUP_SEEDS), desc=f"Pooled k={k} seeds", leave=False)):
            run_results = Parallel(n_jobs=JOBS)(
                delayed(fit_microstate_seed)(pooled_data, k, seed) for seed in GROUP_SEEDS
            )

        run_df = pd.DataFrame(run_results)
        run_df.drop(columns=["model"]).to_csv(
            opj(pooled_dir, f"pooled_all_seed_results_k{k}.csv"), index=False
        )

        best_row = run_df.loc[run_df["GEV"].idxmax()]
        best_model = best_row["model"]
        centers = best_model.cluster_centers_.T

        np.save(opj(pooled_dir, f"pooled_microstates_k{k}.npy"), centers)
        np.savetxt(opj(pooled_dir, f"pooled_microstates_k{k}.csv"), centers, delimiter=",")
        joblib.dump(best_model, opj(pooled_dir, f"pooled_model_k{k}.joblib"))

        fig = best_model.plot(sensors=False, contours=0, show=False)
        fig.suptitle(f"Pooled microstate templates | k={k}", fontsize=20)
        fig.savefig(
            opj(pooled_dir, f"pooled_microstates_k{k}.svg"),
            format="svg",
            dpi=600,
            bbox_inches="tight",
            transparent=True,
        )
        plt.close(fig)

        pooled_results.append(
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

    pooled_results_df = pd.DataFrame(pooled_results)

    # Quality metrics + plots (same function as subject and group levels)
    save_quality_metric_outputs(
        metrics_df=pooled_results_df,
        output_dir=pooled_dir,
        prefix="pooled",
    )

    # 5% elbow rule at the pooled level -> main k
    pooled_k, pooled_selection_table = select_k_by_gev_elbow(
        gev_df=pooled_results_df,
        threshold=GEV_ELBOW_THRESHOLD,
    )
    pooled_selection_info = summarize_gev_elbow_selection(
        selected_k=pooled_k,
        selection_table=pooled_selection_table,
    )
    pd.DataFrame([pooled_selection_info]).to_csv(
        pooled_dir / "pooled_GEV_elbow_selection_summary.csv", index=False
    )
    pooled_selection_table.to_csv(pooled_dir / "pooled_GEV_elbow_selection_table.csv", index=False)
    plot_gev_selection(
        selection_table=pooled_selection_table,
        selected_k=pooled_k,
        selection_info=pooled_selection_info,
        output_dir=pooled_dir,
        prefix="pooled",
    )

    print(f"\n[{RUN_DIR}] Pooled clustering done {pooled_k}")
    return pooled_k


if __name__ == "__main__":
    run_clustering()
