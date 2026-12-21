from clustering import *
from clustering import _fit_microstate_seed
def run_clustering(RUN_ID):
    if RUN_ID not in STABILITY_RUN_IDS:
        raise ValueError("Run ID must be in 1 to 5")
    RUN_DIR = f"MICROSTATE_{RUN_ID}_run"
    # Run 1 keeps the original seeds (0-99, 0-199, peak seed 42).
    SEED_BASE = 0 if RUN_ID == 1 else RUN_ID * 10000
    SUB_SEEDS = range(SEED_BASE, SEED_BASE + 100)     # subject level
    GROUP_SEEDS = range(SEED_BASE, SEED_BASE + 200)   # group and pooled level
    PEAK_SEED = 42 if RUN_ID == 1 else 42 + RUN_ID    # GFP peak selection
    # Stores subject-level maps.
    subject_maps_by_group = {}
    info_by_group = {}

    # When False, subjects whose outputs already exist on disk are skipped
    # instead of being re-clustered from scratch.
    OVERWRITE = False

    for group_idx, group in enumerate(group_list, start=1):
        print(f"\nGroup {group_idx}/{len(group_list)}: {group}")

        derivpath = group_directory(basepath / RUN_DIR, group)
        derivpath.mkdir(parents=True, exist_ok=True)

        # Path to the preprocessed data
        source = INPUT_GROUP_NAMES.get(group, group)
        datapath = PREP / f"preprocess_{source}"

        # Inspect the subject in the datapath
        sub_ids = sorted(
            d.name for d in datapath.iterdir()
            if d.is_dir() and d.name.startswith("sub-")
        )

        # -------------- Subject-level microstate analysis -------------------
        matplotlib.use("Agg")

        subject_clusters = []
        subject_optimal_k = []
        cluster_numbers = K_RANGE
        process_stats = pd.read_csv(datapath / f"process_stats_{source}.csv")

        # Keep recordings with at most 10 bad channels.
        sub_ids = process_stats.loc[
            process_stats["n_bad_chans"] <= 10,
            "subject"
        ].astype(str).tolist()

        removed_subjects = process_stats.loc[
            process_stats["n_bad_chans"] > 10,
            "subject"
        ].astype(str).tolist()

        print(f"removed subjects (> 10 bad channels): {len(removed_subjects)} - {removed_subjects}")
        print(f"Included subjects: {len(sub_ids)}")

        # for sub_id in tqdm(sub_ids, desc=f"{group}: subject-level microstates"):
        subject_pbar = tqdm(
            sub_ids,
            desc=f"{group}",
            unit="subject",
            dynamic_ncols=True,
            leave=True
        )
        for subject_number, sub_id in enumerate(subject_pbar, start=1):

            subject_pbar.set_postfix(
                subject=sub_id,
                k="-",
                completed=f"{subject_number - 1}/{len(sub_ids)}"
            )

            sub_out = derivpath / sub_id
            sub_out.mkdir(parents=True, exist_ok=True)

            fname = opj(datapath,  sub_id,  f"{sub_id}_clean_raw.fif")

            quality_csv = sub_out / f"{sub_id}_normalized_quality_metrics.csv"
            gev_selection_csv = sub_out / f"{sub_id}_GEV_elbow_selection_summary.csv"
            expected_centers = [
                sub_out / f"{sub_id}_microstates_k{k}.npy"
                for k in cluster_numbers
            ]
            already_done = (
                quality_csv.exists()
                and gev_selection_csv.exists()
                and all(p.is_file() for p in expected_centers)
                # Independent subject models are also required by TANOVA.
                and all((sub_out / f"{sub_id}_model_k{k}.joblib").is_file()
                        for k in cluster_numbers)
            )

            if already_done and not OVERWRITE:

                # Lightweight header-only read just to recover the processed
                # channel info needed later for the group-level ChData object.
                raw = mne.io.read_raw_fif(fname, preload=False, verbose="ERROR")
                raw.drop_channels([ch for ch in raw.ch_names if ch not in mne.channels.make_standard_montage("easycap-M1").ch_names])
                raw.set_channel_types({ch: "eeg" for ch in raw.ch_names})
                raw.set_montage("standard_1020")
                raw.pick("eeg")

                sub_quality_df = pd.read_csv(quality_csv)
                # Recompute selection from saved GEV values: older summary files
                # may have selected k+1 under the former stopping rule.
                best_k, gev_selection_table = select_k_by_gev_elbow(
                    sub_quality_df, threshold=GEV_ELBOW_THRESHOLD
                )
                gev_selection_info = summarize_gev_elbow_selection(
                    best_k, gev_selection_table
                )
                pd.DataFrame([gev_selection_info]).to_csv(gev_selection_csv, index=False)
                gev_selection_table.to_csv(
                    sub_out / f"{sub_id}_GEV_elbow_selection_table.csv", index=False
                )
                best_row = sub_quality_df.loc[
                    sub_quality_df["k"].astype(int) == best_k
                ].iloc[0]

                centers_path = sub_out / f"{sub_id}_microstates_k{best_k}.npy"
                centers_optimal = np.load(centers_path)
                subject_clusters.append(centers_optimal)

                subject_optimal_k.append({
                    "subject": sub_id,
                    "optimal_k": best_k,
                    "selection_method": gev_selection_info["selection_method"],
                    "GEV": float(best_row["GEV"]),
                    "Silhouette": float(best_row["Silhouette"]),
                    "Calinski-Harabasz": float(best_row["Calinski-Harabasz"]),
                    "Dunn": float(best_row["Dunn"]),
                    "Davies-Bouldin": float(best_row["Davies-Bouldin"]),
                    "elbow_found": bool(gev_selection_info["elbow_found"]),
                    "GEV_elbow_threshold": float(gev_selection_info["GEV_elbow_threshold"]),
                    "GEV_gain_from_previous_pct": gev_selection_info["selected_GEV_gain_from_previous_pct"],
                    "GEV_gain_to_next_pct": gev_selection_info["selected_GEV_gain_to_next_pct"],
                    "best_seed": int(best_row["best_seed"])
                        if not pd.isna(best_row["best_seed"]) else np.nan,
                })

                subject_pbar.set_postfix(
                    subject=sub_id,
                    k="skipped",
                    completed=f"{subject_number}/{len(sub_ids)}",
                    refresh=True,
                )
                continue

            sub_report = Report(
                verbose=False,
                subject=sub_id,
                title=f"Microstate_report_{sub_id}"
            )

            raw = mne.io.read_raw_fif(fname, preload=True, verbose="ERROR")
            raw.drop_channels([ch for ch in raw.ch_names if ch not in mne.channels.make_standard_montage("easycap-M1").ch_names])
            raw.set_channel_types({ch: "eeg" for ch in raw.ch_names}) # DO this because some participants have all channels as misc
            raw.set_montage("standard_1020")
            raw.pick("eeg")
            raw.filter(l_freq=None, h_freq=40, verbose="ERROR")
            raw.resample(125, verbose="ERROR")

            min_peak_distance = int(np.ceil(0.010 * raw.info["sfreq"]))
            min_peak_distance = max(1, min_peak_distance)

            gfp_peaks = extract_gfp_peaks(
                raw,
                min_peak_distance=min_peak_distance,
                reject_by_annotation=True
            )

            X = gfp_peaks.get_data()

            # Randomly select 1000 GFP peaks
            n_peaks = X.shape[1]
            n_sel = min(1000, n_peaks)

            rng = np.random.default_rng(PEAK_SEED)
            idx = rng.choice(n_peaks, size=n_sel, replace=False)

            X_sel = X[:, idx]
            gfp_sel = ChData(X_sel, raw.info)

            results_per_k = []

            # for k in tqdm(cluster_numbers, desc=f"{sub_id} k-values", leave=False):
            for k in cluster_numbers:
                subject_pbar.set_postfix(
                    subject=sub_id,
                    k=k,
                    completed=f"{subject_number - 1}/{len(sub_ids)}",
                    refresh=True,
                )

                run_results = Parallel(n_jobs=JOBS)(
                    delayed(_fit_microstate_seed)(gfp_sel, X_sel, k, seed)
                    for seed in SUB_SEEDS
                    )

                # Select best seed for this k using maximum GEV
                run_df = pd.DataFrame(run_results)
                best_idx = run_df["GEV"].idxmax()
                best_row = run_df.loc[best_idx]
                best_model = best_row["model"]
                centers_k = best_model.cluster_centers_.T

                # Save all 100 seed-level metrics for this subject and k.
                run_df.drop(columns=["model"]).to_csv(
                    opj(sub_out, f"{sub_id}_all_seed_results_k{k}.csv"),
                    index=False
                )

                # Save the best-seed model and maps for every k=3,...,8.
                np.save(
                    opj(sub_out, f"{sub_id}_microstates_k{k}.npy"),
                    centers_k
                )
                np.savetxt(
                    opj(sub_out, f"{sub_id}_microstates_k{k}.csv"),
                    centers_k,
                    delimiter=","
                )
                joblib.dump(
                    best_model,
                    opj(sub_out, f"{sub_id}_model_k{k}.joblib")
                )

                # Plot best-seed solution for this k
                fig_k = best_model.plot(sensors=False, contours=0, show=False)
                fig_k.suptitle(f"{sub_id} | k={k}", fontsize=20)

                sub_report.add_figure(fig_k, title=f"Microstates k={k}")

                fig_k.savefig(
                    opj(sub_out, f"{sub_id}_microstates_k{k}.svg"),
                    format="svg",
                    dpi=600,
                    bbox_inches="tight",
                    transparent=True
                )

                plt.close(fig_k)

                results_per_k.append({
                    "k": int(k),
                    "GEV": float(best_row["GEV"]),
                    "Silhouette": float(best_row["Silhouette"]),
                    "Calinski-Harabasz": float(best_row["Calinski-Harabasz"]),
                    "Dunn": float(best_row["Dunn"]),
                    "Davies-Bouldin": float(best_row["Davies-Bouldin"]),
                    "best_seed": int(best_row["Seed"]),
                    "model": best_model
                })

            # After all k values have been tested, save raw and normalized
            # quality metrics, then select the subject-specific k using
            # the GEV 5% elbow rule.
            sub_df = pd.DataFrame(results_per_k)
            sub_df = sub_df.sort_values("k").reset_index(drop=True)
            sub_metrics_df = sub_df.drop(columns=["model"]).copy()

            scored_sub_df = save_quality_metric_outputs(
                metrics_df=sub_metrics_df,
                output_dir=sub_out,
                prefix=sub_id,
                report=sub_report,
            )

            best_k, gev_selection_table = select_k_by_gev_elbow(
                gev_df=sub_metrics_df,
                threshold=GEV_ELBOW_THRESHOLD,
                )

            gev_selection_info = summarize_gev_elbow_selection(
                selected_k=best_k,
                selection_table=gev_selection_table,
            )

            pd.DataFrame([gev_selection_info]).to_csv(
                opj(sub_out, f"{sub_id}_GEV_elbow_selection_summary.csv"),
                index=False,
            )

            gev_selection_table.to_csv(
                opj(sub_out, f"{sub_id}_GEV_elbow_selection_table.csv"),
                index=False,
            )

            plot_gev_selection(
                selection_table=gev_selection_table,
                selected_k=best_k,
                selection_info=gev_selection_info,
                output_dir=sub_out,
                prefix=sub_id,
                report=sub_report,
            )

            if best_k is None:
                subject_optimal_k.append({
                    "subject": sub_id,
                    "optimal_k": np.nan,
                    "selection_method": "no_GEV_elbow_solution",
                    "GEV": np.nan,
                    "Silhouette": np.nan,
                    "Calinski-Harabasz": np.nan,
                    "Dunn": np.nan,
                    "Davies-Bouldin": np.nan,
                    "elbow_found": False,
                    "GEV_elbow_threshold": GEV_ELBOW_THRESHOLD,
                    "GEV_gain_from_previous_pct": np.nan,
                    "GEV_gain_to_next_pct": np.nan,
                    "best_seed": np.nan,
                })

                subject_pbar.set_postfix(
                    subject=sub_id,
                    k="no solution",
                    completed=f"{subject_number}/{len(sub_ids)}",
                    refresh=True,
                )
                continue

            best_k_row = scored_sub_df.loc[
                scored_sub_df["k"].astype(int) == int(best_k)
            ].iloc[0]

            best_model_optimal = sub_df.loc[sub_df["k"] == best_k, "model"].iloc[0]
            centers_optimal = best_model_optimal.cluster_centers_.T
            subject_clusters.append(centers_optimal)

            # Save an explicit optimal-k alias, while retaining every k=3,...,8 output.
            np.save(
                opj(sub_out, f"{sub_id}_optimal_centers_k{best_k}.npy"),
                centers_optimal,
            )
            np.savetxt(
                opj(sub_out, f"{sub_id}_optimal_centers_k{best_k}.csv"),
                centers_optimal,
                delimiter=",",
            )
            joblib.dump(
                best_model_optimal,
                opj(sub_out, f"{sub_id}_optimal_model_k{best_k}.joblib"),
            )

            subject_optimal_k.append({
                "subject": sub_id,
                "optimal_k": best_k,
                "selection_method": gev_selection_info["selection_method"],
                "GEV": float(best_k_row["GEV"]),
                "Silhouette": float(best_k_row["Silhouette"]),
                "Calinski-Harabasz": float(best_k_row["Calinski-Harabasz"]),
                "Dunn": float(best_k_row["Dunn"]),
                "Davies-Bouldin": float(best_k_row["Davies-Bouldin"]),
                "elbow_found": bool(gev_selection_info["elbow_found"]),
                "GEV_elbow_threshold": float(gev_selection_info["GEV_elbow_threshold"]),
                "GEV_gain_from_previous_pct": gev_selection_info["selected_GEV_gain_from_previous_pct"],
                "GEV_gain_to_next_pct": gev_selection_info["selected_GEV_gain_to_next_pct"],
                "best_seed": int(best_k_row["best_seed"])
                    if not pd.isna(best_k_row["best_seed"]) else np.nan,
            })

            # Save subject report inside the subject loop
            sub_report.save(
                opj(sub_out, f"{sub_id}_microstate_report.html"),
                overwrite=True,
                open_browser=False
            )

            subject_pbar.set_postfix(
                subject=sub_id,
                k="done",
                completed=f"{subject_number}/{len(sub_ids)}",
                refresh=True,
            )

        # Save per-subject optimal-k summary after all subjects
        optimal_df = pd.DataFrame(subject_optimal_k)

        optimal_df = optimal_df.sort_values(
            by=["optimal_k", "GEV"],
            ascending=[True, False]
        )

        optimal_df.to_csv(
            opj(derivpath, "subject_optimal_k_summary.csv"),
            index=False
        )

        # Create group-level input from all optimal subject-level maps.
        group_cluster_centers = np.hstack(subject_clusters)

        subject_maps_by_group[group] = group_cluster_centers.copy()
        info_by_group[group] = raw.info.copy()

        print(f"{group}: group-level input shape = {group_cluster_centers.shape}")

        np.save(
            opj(derivpath, "group_level_microstate_data.npy"),
            group_cluster_centers
        )

        joblib.dump(
            raw.info,
            opj(derivpath, "group_level_info.joblib")
        )


if __name__=='__main__':run_clustering(RUN)
