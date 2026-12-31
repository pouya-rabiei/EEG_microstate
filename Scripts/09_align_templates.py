"""Label pooled templates and match group topographies."""

from copy import deepcopy

import joblib
import matplotlib.pyplot as plt
import mne
import numpy as np
import pandas as pd
from pycrostates.cluster.utils import optimize_order
from tqdm import tqdm

from functions.clustering import INPUT_GROUP_NAMES, group_directory, load_pooled_model
from config import FOLDERS, MAP_ORDER, RESULTS, RUN_DIR, STATES, K, groupdir


def label_maps(pooled_order):
    """Apply manual pooled labels and align the group maps to them."""
    pooled_dir, pooled_model, selected_k = load_pooled_model(K)
    N_STATES = len(pooled_model.cluster_centers_)
    STATE_NAMES = list("ABCDEFGH"[:N_STATES])
    if sorted(pooled_order) != list(range(N_STATES)):
        raise ValueError(
            f"For k={N_STATES}, give each index 0 through {N_STATES - 1} once "
            f"in {' '.join(STATE_NAMES)} order."
        )
    cluster_names_target = STATE_NAMES.copy()

    original_maps = pooled_model.cluster_centers_.copy()
    pooled_model.reorder_clusters(order=pooled_order)
    if not np.allclose(pooled_model.cluster_centers_, original_maps[pooled_order]):
        raise ValueError("Pooled centers do not match the requested map order.")

    pooled_model.rename_clusters(new_names=cluster_names_target)

    joblib.dump(pooled_model, pooled_dir / f"pooled_model_k{N_STATES}_final.joblib")

    # Save correspondence for reproducibility
    pd.DataFrame(
        {
            "Microstate": cluster_names_target,
            "Original_cluster": pooled_order,
            "GEV_selected_k": selected_k,
            "Analysis_k": N_STATES,
        }
    ).to_csv(pooled_dir / f"pooled_k{N_STATES}_label_correspondence.csv", index=False)

    # Plot final labeled maps
    fig = pooled_model.plot(
        sensors=False,
        contours=0,
        show=False,
    )

    fig.suptitle(f"Final pooled microstate templates (k={N_STATES})", fontsize=18)

    fig.savefig(
        pooled_dir / f"pooled_microstates_k{N_STATES}_final.svg",
        format="svg",
        dpi=600,
        bbox_inches="tight",
    )

    plt.close(fig)

    # Each group is matched to the pooled reference for display only.
    # Backfitting always uses the pooled model.
    model_pooled = pooled_model
    run_dir = RUN_DIR
    comparison_dir = run_dir / f"MICROSTATE_COMPARISON_{N_STATES}K"
    comparison_dir.mkdir(parents=True, exist_ok=True)
    models_original = {}
    for group_name, source in FOLDERS.items():
        folder_name = group_name if group_name in INPUT_GROUP_NAMES else source
        derivpath_group = group_directory(run_dir, folder_name)
        model = joblib.load(derivpath_group / f"group_model_k{N_STATES}.joblib")
        models_original[group_name] = model
        fig = model.plot(sensors=False, contours=0, show=False)
        fig.suptitle(f"{group_name} — original k={N_STATES} map indices", fontsize=20)
        fig.savefig(
            comparison_dir / f"{folder_name}_k{N_STATES}_original.svg",
            format="svg",
            dpi=600,
            bbox_inches="tight",
            transparent=True,
        )
        plt.close(fig)

    common_channels = (
        pd.read_csv(pooled_dir / "pooled_common_channels.csv")["channel"].astype(str).tolist()
    )

    group_maps_common = {}

    for group_name, model in models_original.items():
        ch_names = list(model.info["ch_names"])

        missing_channels = [ch for ch in common_channels if ch not in ch_names]

        if missing_channels:
            raise ValueError(f"{group_name}: Missing channels: {missing_channels}")

        # Select channels in exactly the pooled order
        channel_idx = [ch_names.index(ch) for ch in common_channels]

        maps = model.cluster_centers_[:, channel_idx].copy()

        # Average-reference maps over the common channels
        maps = maps - maps.mean(axis=1, keepdims=True)

        group_maps_common[group_name] = maps

    pooled_ch_names = list(model_pooled.info["ch_names"])

    pooled_idx = [pooled_ch_names.index(ch) for ch in common_channels]

    pooled_maps_common = model_pooled.cluster_centers_[:, pooled_idx].copy()

    pooled_maps_common -= pooled_maps_common.mean(axis=1, keepdims=True)

    np.save(comparison_dir / f"pooled_k{N_STATES}_common_channels.npy", pooled_maps_common)

    for group_name, maps in group_maps_common.items():
        filename = (
            group_name if group_name in INPUT_GROUP_NAMES else group_name.lower().replace("-", "_")
        )

        np.save(comparison_dir / f"{filename}_k{N_STATES}_common_channels.npy", maps)

    def normalize_maps(maps):
        """Mean-center and L2-normalize each microstate map."""

        maps = np.asarray(maps, dtype=float)
        maps = maps - maps.mean(axis=1, keepdims=True)

        norms = np.linalg.norm(maps, axis=1, keepdims=True)

        if not np.all(np.isfinite(maps)) or np.any(norms < 1e-12):
            raise ValueError("Invalid microstate maps.")

        return maps / norms

    pooled_norm = normalize_maps(pooled_maps_common)
    pycrostates_results = []
    # Work on copies so matching cannot alter the saved fitted models.
    pooled_temp = deepcopy(model_pooled)
    pooled_temp._cluster_centers_ = pooled_maps_common.copy()

    for group_name, original_model in models_original.items():
        group_temp = deepcopy(original_model)

        group_temp._cluster_centers_ = group_maps_common[group_name].copy()

        # Built-in Pycrostates Hungarian matching
        order = optimize_order(inst=group_temp, template_inst=pooled_temp)

        order = [int(idx) for idx in order]
        group_norm = normalize_maps(group_maps_common[group_name])

        corr_matrix = pooled_norm @ group_norm.T

        for i, state in enumerate(cluster_names_target):
            original_cluster = order[i]
            spatial_r = corr_matrix[i, original_cluster]

            pycrostates_results.append(
                {
                    "Group": group_name,
                    "Microstate": state,
                    "Original_cluster": original_cluster,
                    "Abs_r": abs(spatial_r),
                    "R2": spatial_r**2,
                }
            )

    pycrostates_df = pd.DataFrame(pycrostates_results)

    pycrostates_df.to_csv(
        comparison_dir / f"group_k{N_STATES}_pycrostates_matching.csv", index=False
    )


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
    label_maps(MAP_ORDER)
    build_map_bank()
