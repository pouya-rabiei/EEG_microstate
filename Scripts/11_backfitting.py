"""Backfit all eight datasets using the same six pooled maps."""
import os
from os.path import join as opj
from pathlib import Path
import joblib
import mne
from tqdm.auto import tqdm

from config import PREP, FOLDERS, model_dir
import numpy as np
import pandas as pd
from config import RESULTS as comparison_dir


def list_subjects_from_microstate_summary(datapath, derivpath_group):
    """
    Return subjects that:
    1. exist in the preprocessing folder
    2. are listed in subject_optimal_k_summary.csv
       from microstate analysis
    """
    summary_file = (
        Path(derivpath_group)
    / "subject_optimal_k_summary.csv"
    )

    if not summary_file.exists():
        raise FileNotFoundError(f"Missing microstate summary file: {summary_file}")

    summary_df = pd.read_csv(summary_file)
    microstate_subs = summary_df["subject"].astype(str).tolist()

    folder_subs = [
        s for s in os.listdir(datapath)
        if s.startswith("sub-") and Path(datapath, s).is_dir()
    ]

    valid_subs = sorted([s for s in microstate_subs if s in folder_subs])
    skipped_subs = sorted(set(folder_subs) - set(valid_subs))


    if len(valid_subs) != len(microstate_subs):
        raise ValueError("Missing preprocessed recordings for included subjects")
    return valid_subs


def main():
    model_pooled = joblib.load(model_dir("pooled") / "pooled_model_k6_final.joblib")
    comparison_dir.mkdir(parents=True, exist_ok=True)

    all_long = []
    all_P = []

    # Useful for later paired alignment
    P_by_group = {}
    subjects_by_group = {}

    cluster_names_target = ["A", "B", "C", "D", "E", "F"]

    # Verify pooled template identities
    if list(model_pooled.cluster_names) != cluster_names_target:
        raise ValueError(
            "Pooled model must be labeled A-F before backfitting. "
            f"Current labels: {model_pooled.cluster_names}"
        )

    template_channels = list(model_pooled.info["ch_names"])
    backfit_specs = [(group, PREP / f"preprocess_{key}", model_dir(key))
                     for group, key in FOLDERS.items()]
    template_type = "pooled_k6"

    # Store segmentation QC across all subjects
    backfit_qc = []

    # False: Reuse existing subject-level results
    # True: Recompute backfitting for every subject
    OVERWRITE = True

    METRICS_FILENAME = "pooled_k6_microstate_metrics.csv"
    TRANSITION_FILENAME = "pooled_k6_transition_matrix.npy"

    # Backfit each group
    for group_name, datapath, derivpath_group in backfit_specs:

        sub_ids = list_subjects_from_microstate_summary(
            datapath=datapath,
            derivpath_group=derivpath_group
        )

        if len(sub_ids) == 0:
            raise ValueError(f"No eligible subjects for {group_name}.")

        if len(sub_ids) != len(set(sub_ids)):
            raise ValueError(f"Duplicate subject IDs in {group_name}.")

        subjects_by_group[group_name] = sub_ids

        temporal_all = []
        P_list = []

        for sub_id in tqdm(
            sub_ids,
            desc=f"Backfitting {group_name}",
            unit="subject",
            dynamic_ncols=True
        ):

            sub_out = Path(derivpath_group) / sub_id
            sub_out.mkdir(parents=True, exist_ok=True)

            metrics_file = sub_out / METRICS_FILENAME
            transition_file = sub_out / TRANSITION_FILENAME

            # ========================================================
            # Skip completed backfitting and load existing results
            # ========================================================

            if (
                not OVERWRITE
                and metrics_file.is_file()
                and transition_file.is_file()
            ):

                try:
                    cached_metrics = pd.read_csv(metrics_file)
                    cached_P = np.load(
                        transition_file,
                        allow_pickle=False
                    )

                    # Validate cached outputs
                    if len(cached_metrics) != 1:
                        raise ValueError("Invalid number of metric rows.")

                    if cached_P.shape != (len(cluster_names_target), len(cluster_names_target)):
                        raise ValueError("Invalid transition matrix shape.")

                    if cached_metrics["subject"].iloc[0] != sub_id:
                        raise ValueError("Subject ID mismatch.")

                    if cached_metrics["Group"].iloc[0] != group_name:
                        raise ValueError("Group mismatch.")

                    if cached_metrics["Template"].iloc[0] != template_type:
                        raise ValueError("Template mismatch.")

                    # Restore temporal metrics
                    temporal_all.append(cached_metrics)

                    # Restore transition matrix
                    P_list.append(cached_P)

                    # Restore segmentation QC
                    qc_columns = [
                        "n_samples",
                        "n_labeled_samples",
                        "n_unlabeled_samples",
                        "prop_unlabeled_total",
                    ]

                    backfit_qc.append({
                        "Group": group_name,
                        "subject": sub_id,
                        **cached_metrics.iloc[0][qc_columns].to_dict()
                    })

                    tqdm.write(
                        f"SKIPPED (already completed): {group_name} / {sub_id}"
                    )

                    continue

                except (OSError, ValueError, KeyError) as exc:
                    tqdm.write(
                        f"Invalid cache for {group_name}/{sub_id}: {exc}. "
                        "Recomputing."
                    )

            # ========================================================
            # Otherwise, perform backfitting normally
            # ========================================================

            raw = mne.io.read_raw_fif(
                opj(datapath, sub_id, f"{sub_id}_clean_raw.fif"),
                preload=True,
                verbose="ERROR"
            )

            raw.pick_types(eeg=True)

            # Verify required pooled channels
            missing_channels = [
                ch for ch in template_channels
                if ch not in raw.ch_names
            ]

            if missing_channels:
                raise ValueError(
                    f"{group_name}, {sub_id}: "
                    f"Missing pooled channels: {missing_channels}"
                )

            # Select channels in the pooled-template order
            raw.pick(template_channels)

            if raw.ch_names != template_channels:
                raise ValueError(
                    f"{group_name}, {sub_id}: Channel order mismatch."
                )

            # Average reference over the same 59 channels
            raw.set_eeg_reference(
                ref_channels="average",
                projection=False,
                verbose="ERROR"
            )

            # Preserve existing filtering/resampling settings
            raw.filter(
                l_freq=None,
                h_freq=40,
                verbose="ERROR"
            )

            raw.resample(
                sfreq=125,
                verbose="ERROR"
            )

            if raw.ch_names != template_channels:
                raise ValueError(
                    f"{group_name}, {sub_id}: "
                    "Channel mismatch after preprocessing."
                )

            # Predict pooled microstate segmentation
            segmentation = model_pooled.predict(
                raw,
                min_corr=0.5,
                factor=5,
                half_window_size=3,
                min_segment_length=5,
                reject_by_annotation=True,
                reject_edges=True
            )

            labels = np.asarray(segmentation.labels)

            # Segmentation quality control
            n_samples = int(len(labels))
            n_unlabeled = int(np.sum(labels == -1))
            n_labeled = int(np.sum(labels != -1))

            prop_unlabeled_total = n_unlabeled / n_samples

            backfit_qc.append({
                "Group": group_name,
                "subject": sub_id,
                "n_samples": n_samples,
                "n_labeled_samples": n_labeled,
                "n_unlabeled_samples": n_unlabeled,
                "prop_unlabeled_total": prop_unlabeled_total,
            })

            # Temporal metrics
            metrics = segmentation.compute_parameters()

            metrics["subject"] = sub_id
            metrics["Group"] = group_name
            metrics["Template"] = template_type

            metrics["prop_unlabeled_total"] = prop_unlabeled_total

            metrics["n_samples"] = n_samples
            metrics["n_labeled_samples"] = n_labeled
            metrics["n_unlabeled_samples"] = n_unlabeled

            temporal_all.append(pd.DataFrame([metrics]))

            # Save participant-level metrics
            pd.DataFrame([metrics]).to_csv(
                metrics_file,
                index=False
            )

            # Transition matrix
            P_i = segmentation.compute_transition_matrix(
                stat="probability",
                ignore_repetitions=True
            )

            # Save subject-level transition matrix for future reuse
            np.save(
                transition_file,
                P_i
            )

            P_list.append(P_i)

        # Save group-level temporal metrics
        temporal_df = pd.concat(
            temporal_all,
            ignore_index=True
        )

        temporal_df.to_csv(
            opj(
                derivpath_group,
                "pooled_k6_temporal_metrics.csv"
            ),
            index=False
        )

        # Convert to long format
        long_df = []

        for name in cluster_names_target:

            cols_needed = [
                f"{name}_meandurs",
                f"{name}_timecov",
                f"{name}_occurrences",
                f"{name}_gev",
                f"{name}_mean_corr",
                "subject",
                "prop_unlabeled_total",
            ]

            missing_cols = [
                col for col in cols_needed
                if col not in temporal_df.columns
            ]

            if missing_cols:
                raise KeyError(
                    f"{group_name}, {name}: "
                    f"Missing columns: {missing_cols}"
                )

            sub = temporal_df[cols_needed].copy()

            sub["Mean Duration (ms)"] = (
                sub[f"{name}_meandurs"] * 1000.0
            )

            sub["Time Coverage (%)"] = (
                sub[f"{name}_timecov"] * 100.0
            )

            sub["Occurrence (per s)"] = (
                sub[f"{name}_occurrences"]
            )

            sub["GEV (proportion)"] = (
                sub[f"{name}_gev"]
            )

            sub["Unlabeled (%)"] = (
                sub["prop_unlabeled_total"] * 100.0
            )

            sub["Microstate"] = name
            sub["Group"] = group_name
            sub["Template"] = template_type

            sub = sub[
                [
                    "Group",
                    "Template",
                    "Microstate",
                    "Mean Duration (ms)",
                    "Time Coverage (%)",
                    "Occurrence (per s)",
                    "GEV (proportion)",
                    "Unlabeled (%)",
                    "subject",
                ]
            ]

            long_df.append(sub)

        temporal_long_group = pd.concat(
            long_df,
            ignore_index=True
        )

        temporal_long_group.to_csv(
            opj(
                derivpath_group,
                "pooled_k6_temporal_metrics_long.csv"
            ),
            index=False
        )

        # Save transition matrices
        P_array = np.stack(P_list, axis=0)

        all_long.append(temporal_long_group)
        all_P.append(P_array)

        P_by_group[group_name] = P_array

        p_filename = (
            f"P_{group_name.replace('-', '')}_pooled_k6.npy"
        )

        np.save(
            opj(derivpath_group, p_filename),
            P_array
        )

    # Save combined outputs
    temporal_long_all = pd.concat(
        all_long,
        ignore_index=True
    )

    temporal_long_all.to_csv(
        opj(
            comparison_dir,
            "pooled_k6_temporal_long_all_groups.csv"
        ),
        index=False
    )

    backfit_qc_df = pd.DataFrame(backfit_qc)

    backfit_qc_df.to_csv(
        opj(
            comparison_dir,
            "pooled_k6_backfitting_QC_all_groups.csv"
        ),
        index=False
    )


    for group_name, P in P_by_group.items():
        pass

    for group_name, subs in subjects_by_group.items():
        pass


    # -------------- Transition probability matrices: quality control and saving -------------------
    group_order = [
        "Cap", "Cap-MC",
        "nCBP", "nCBP-MC",
        "CBPCE", "CBPCE-MC",
        "CBPOE", "CBPOE-MC"
    ]

    comparison_pairs = [
        ("Cap", "Cap-MC"),
        ("nCBP", "nCBP-MC"),
        ("CBPCE", "CBPCE-MC"),
        ("CBPOE", "CBPOE-MC")
    ]

    microstates = ["A", "B", "C", "D", "E", "F"]

    assert list(cluster_names_target) == microstates

    # VALIDATE TRANSITION MATRICES
    transition_qc = []

    for group_name in group_order:

        if group_name not in P_by_group:
            raise KeyError(
                f"Missing transition matrices for {group_name}"
            )

        P = np.asarray(P_by_group[group_name], dtype=float)

        # Check dimensions
        if P.ndim != 3 or P.shape[1:] != (6, 6):
            raise ValueError(
                f"{group_name}: unexpected shape {P.shape}"
            )

        # Check subject numbers
        n_subjects = len(subjects_by_group[group_name])

        if P.shape[0] != n_subjects:
            raise ValueError(
                f"{group_name}: transition matrices={P.shape[0]}, "
                f"subjects={n_subjects}"
            )

        # Missing and infinite values
        n_nan = int(np.isnan(P).sum())
        n_inf = int(np.isinf(P).sum())

        # Check probabilities
        finite_values = P[np.isfinite(P)]

        if finite_values.size == 0:
            raise ValueError(
                f"{group_name}: no finite transition probabilities"
            )

        min_probability = float(np.min(finite_values))
        max_probability = float(np.max(finite_values))

        # Check row sums
        row_sums = np.sum(P, axis=2)

        # Only rows with finite entries can be assessed
        valid_rows = np.isfinite(P).all(axis=2)

        # A row without outgoing transitions may contain zeros.
        row_sum_one = np.isclose(
            row_sums, 1.0, atol=1e-6
        )

        row_sum_zero = np.isclose(
            row_sums, 0.0, atol=1e-6
        )

        unexpected_rows = (
            valid_rows
            & ~(row_sum_one | row_sum_zero)
        )

        n_zero_rows = int(
            np.sum(valid_rows & row_sum_zero)
        )

        n_unexpected_rows = int(
            np.sum(unexpected_rows)
        )

        # Diagonal transitions should normally be zero
        # when ignore_repetitions=True.
        diagonal = np.diagonal(
            P, axis1=1, axis2=2
        )

        n_nonzero_diagonal = int(
            np.sum(
                np.isfinite(diagonal)
                & ~np.isclose(diagonal, 0.0, atol=1e-10)
            )
        )

        transition_qc.append({

            "Group": group_name,
            "N_subjects": n_subjects,

            "NaN_values": n_nan,
            "Infinite_values": n_inf,

            "Min_probability": min_probability,
            "Max_probability": max_probability,

            "Zero_rows": n_zero_rows,
            "Unexpected_row_sums": n_unexpected_rows,

            "Nonzero_diagonal_values": n_nonzero_diagonal
        })

    # Save QC results
    transition_qc_df = pd.DataFrame(transition_qc)

    transition_qc_df.to_csv(
        opj(comparison_dir, "transition_matrix_QC.csv"),
        index=False
    )

    # Stop if invalid probabilities are detected.
    # Zero rows are reported separately because they can occur
    # when a microstate has no observed outgoing transitions.
    qc_failed = (
        (transition_qc_df["NaN_values"] > 0)
        | (transition_qc_df["Infinite_values"] > 0)
        | (transition_qc_df["Min_probability"] < -1e-10)
        | (transition_qc_df["Max_probability"] > 1 + 1e-10)
        | (transition_qc_df["Unexpected_row_sums"] > 0)
        | (transition_qc_df["Nonzero_diagonal_values"] > 0)
    )

    if qc_failed.any():
        raise ValueError(
            "Transition matrix QC failed. "
            "Inspect transition_matrix_QC.csv before proceeding."
        )

    # SAVE SUBJECT-LEVEL TRANSITION MATRICES
    # Preserve group-specific subject order.
    transition_subjects = {
        f"subjects_{group_name}": np.asarray(
            subjects_by_group[group_name],
            dtype=str
        )
        for group_name in group_order
    }

    np.savez(
        opj(comparison_dir, "all_transition_matrices.npz"),
        **P_by_group,
        **transition_subjects,
        cluster_names=np.array(cluster_names_target)
    )
    cluster_names_target = ["A", "B", "C", "D", "E", "F"]

    group_order = [
        "Cap",
        "Cap-MC",
        "nCBP",
        "nCBP-MC",
        "CBPCE",
        "CBPCE-MC",
        "CBPOE",
        "CBPOE-MC",
    ]

    transition_long_rows = []

    for group in group_order:

        P_group = np.asarray(P_by_group[group], dtype=float)
        subject_ids = list(subjects_by_group[group])

        if P_group.shape != (len(subject_ids), 6, 6):
            raise ValueError(
                f"{group}: unexpected transition matrix shape "
                f"{P_group.shape}"
            )

        if len(subject_ids) != len(set(subject_ids)):
            raise ValueError(f"{group}: duplicate subject IDs")

        for subject_idx, subject_id in enumerate(subject_ids):

            for i, from_state in enumerate(cluster_names_target):
                for j, to_state in enumerate(cluster_names_target):

                    if i == j:
                        continue

                    transition_long_rows.append({
                        "Group": group,
                        "subject": str(subject_id),
                        "From": from_state,
                        "To": to_state,
                        "Transition": f"{from_state}_to_{to_state}",
                        "TransitionProbability": P_group[
                            subject_idx, i, j
                        ],
                    })

    transition_long = pd.DataFrame(transition_long_rows)

    output_file = comparison_dir / "transition_probability_long.csv"

    transition_long.to_csv(output_file, index=False)


if __name__ == "__main__":
    main()
