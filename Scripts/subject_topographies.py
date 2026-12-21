"""Align independent recording maps to the pooled reference before TANOVA."""

from copy import deepcopy

import joblib
import mne
import numpy as np
import pandas as pd
from backfit import groupdir
from config import FOLDERS, MAP_ORDER, RESULTS, RUN_DIR, STATES, K
from pycrostates.cluster.utils import optimize_order
from tqdm import tqdm


def normalize_topography(x):
    """Center and GFP-normalize a single scalp topography."""
    x = np.asarray(x, dtype=float)
    if x.ndim != 1 or not np.isfinite(x).all():
        raise ValueError("Invalid 1D topography")
    x = x - x.mean()
    gfp = np.sqrt(np.mean(x**2))
    if gfp <= 1e-12:
        raise ValueError("Zero/near-zero GFP map")
    return x / gfp


def normalize_topographies(rows):
    """Normalize an n_maps x n_channels array row-by-row."""
    rows = np.asarray(rows, dtype=float)
    return np.vstack([normalize_topography(row) for row in rows])


def build_map_bank():
    pooled = RUN_DIR / "microstate_pooled"
    model_file = pooled / f"pooled_model_k{K}_final.joblib"
    order = MAP_ORDER
    model_pooled = joblib.load(model_file)
    centers = np.load(pooled / f"pooled_microstates_k{K}.npy")
    np.testing.assert_array_equal(model_pooled.cluster_centers_, centers.T[order])
    # TANOVA uses the pooled model only to identify corresponding states.
    reference_templates = np.asarray(model_pooled.cluster_centers_, dtype=float)
    reference_channels = list(model_pooled.info["ch_names"])
    if list(model_pooled.cluster_names) != STATES:
        raise ValueError(f"Pooled reference must have labels {STATES} in that order")
    if reference_templates.shape != (len(STATES), len(reference_channels)):
        raise ValueError("Pooled model templates/channels mismatch")
    if len(reference_channels) != len(set(reference_channels)):
        raise ValueError("Duplicate channels in pooled reference")

    normalized_reference = normalize_topographies(reference_templates)

    def match_subject_maps(model_file, common_channels):
        """Load independently fitted maps and assign them to pooled states one-to-one.

        Matching uses abs(Pearson spatial r) and the Hungarian algorithm.
        Polarity is aligned for averaging; map topographies are normalized.
        """
        subject_model = joblib.load(model_file)
        subject_maps = np.asarray(subject_model.cluster_centers_, dtype=float)
        subject_channels = list(subject_model.info["ch_names"])
        if subject_maps.shape != (len(STATES), len(subject_channels)):
            raise ValueError(f"{model_file}: unexpected shape {subject_maps.shape}")
        if len(subject_channels) != len(set(subject_channels)):
            raise ValueError(f"{model_file}: duplicate subject channels")
        missing = sorted(set(common_channels) - set(subject_channels))
        if missing:
            raise ValueError(f"{model_file}: missing shared channels {missing}")

        # Use identical physical electrodes and ordering in all maps.
        subject_maps = subject_maps[:, [subject_channels.index(c) for c in common_channels]]
        normalized_subject = normalize_topographies(subject_maps)

        # Each reference class receives one distinct subject cluster.
        subject_inst = deepcopy(model_pooled)
        reference_inst = deepcopy(model_pooled)

        subject_inst._cluster_centers_ = normalized_subject.copy()
        reference_inst._cluster_centers_ = normalized_reference.copy()

        order = optimize_order(inst=subject_inst, template_inst=reference_inst)

        correlations = (normalized_reference @ normalized_subject.T) / len(common_channels)

        matched = np.empty_like(normalized_reference)
        match_records = []

        for i, j in enumerate(order):
            signed_r = float(correlations[i, j])

            matched[i] = normalized_subject[j] * (-1 if signed_r < 0 else 1)

            match_records.append(
                {
                    "Microstate": STATES[i],
                    "Original_subject_cluster_index": int(j),
                    "Signed_r": signed_r,
                    "Abs_r": abs(signed_r),
                }
            )

        return matched, match_records

    # LOAD ALL INCLUDED SUBJECTS' INDEPENDENTLY CLUSTERED MAPS
    cluster_maps_by_group = {}
    match_qc_records = []
    subjects_by_group = {}
    for group_name in FOLDERS:
        group_maps = []
        directory = groupdir(group_name)
        subject_ids = sorted(
            pd.read_csv(directory / "subject_optimal_k_summary.csv", dtype={"subject": str}).subject
        )
        subjects_by_group[group_name] = subject_ids
        if len(subject_ids) != len(set(subject_ids)):
            raise ValueError(f"Duplicate subject IDs: {group_name}")
        for subject_id in tqdm(subject_ids, desc=f"Independent maps: {group_name}", unit="subject"):
            model_file = directory / subject_id / f"{subject_id}_model_k{K}.joblib"
            if not model_file.is_file():
                raise FileNotFoundError(f"Required subject k={K} model missing: {model_file}")
            matched, records = match_subject_maps(model_file, reference_channels)
            group_maps.append(matched)
            for rec in records:
                match_qc_records.append({"Group": group_name, "subject": subject_id, **rec})

        cluster_maps_by_group[group_name] = np.stack(group_maps, axis=0)

    # All groups have arrays (n_subjects, clusters, channels).
    match_qc_df = pd.DataFrame(match_qc_records)
    match_qc_df.to_csv(RESULTS / f"subject_k{K}_to_pooled_matching_QC.csv", index=False)

    # Save arrays with unambiguous subject order and channel order.
    np.savez_compressed(
        RESULTS / f"independent_subject_k{K}_maps_for_TANOVA.npz",
        **{f"maps_{g}": v for g, v in cluster_maps_by_group.items()},
        **{f"subjects_{g}": np.asarray(subjects_by_group[g], dtype=str) for g in FOLDERS},
        microstates=np.asarray(STATES),
        channels=np.asarray(reference_channels),
    )


if __name__ == "__main__":
    mne.set_log_level("ERROR")
    build_map_bank()
