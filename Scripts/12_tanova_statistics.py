"""Compare independent subject topographies using 5,000 GMD permutations."""
from copy import deepcopy
from scipy.optimize import linear_sum_assignment
import joblib
from pycrostates.cluster.utils import optimize_order
from statsmodels.stats.multitest import multipletests
from tqdm.auto import tqdm
from config import OUT as basepath, RUN as RUN_ID, model_dir, FOLDERS
import numpy as np
import pandas as pd
from config import RESULTS as comparison_dir


def main():
    model_pooled = joblib.load(model_dir("pooled") / "pooled_model_k6_final.joblib")
    with np.load(comparison_dir / "all_transition_matrices.npz") as archive:
        subjects_by_group = {g: archive[f"subjects_{g}"].tolist() for g in FOLDERS}
    MS_ORDER = ["A", "B", "C", "D", "E", "F"]

    GROUP_TO_FOLDER = {
        "Cap": "cap", "Cap-MC": "capmc",
        "nCBP": "ncbp", "nCBP-MC": "ncbpmc",
        "CBPCE": "cbp", "CBPCE-MC": "cbpmc",
        "CBPOE": "cbpoe", "CBPOE-MC": "cbpoemc",
    }
    TANOVA_PAIRS = [
        ("Cap", "Cap-MC"),
        ("nCBP", "nCBP-MC"),
        ("CBPCE", "CBPCE-MC"),
        ("CBPOE", "CBPOE-MC"),
    ]
    TANOVA_N_PERM = 5000
    TANOVA_RUN_DIR = basepath / f"MICROSTATE_{RUN_ID}_run"

    # The pooled k=6 model is used ONLY as a fixed labeling reference.
    reference_templates = np.asarray(model_pooled.cluster_centers_, dtype=float)
    reference_channels = list(model_pooled.info["ch_names"])
    if list(model_pooled.cluster_names) != MS_ORDER:
        raise ValueError("Pooled reference model must have A–F in that order")
    if reference_templates.shape != (len(MS_ORDER), len(reference_channels)):
        raise ValueError("Pooled model templates/channels mismatch")
    if len(reference_channels) != len(set(reference_channels)):
        raise ValueError("Duplicate channels in pooled reference")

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

    def polarity_invariant_gmd(map_a, map_b):
        """Standard GMD on GFP-normalized maps; sign chosen to minimize GMD."""
        a = normalize_topography(map_a)
        b = normalize_topography(map_b)
        if np.dot(a, b) < 0:
            b = -b
        return float(np.sqrt(np.mean((a - b) ** 2)))

    def match_subject_k6_maps(model_file, common_channels, reference):
        """Load independently fitted maps and assign them one-to-one to A–F.

        Matching uses abs(Pearson spatial r) and the Hungarian algorithm.
        Polarity is aligned for averaging; map topographies are normalized.
        """
        subject_model = joblib.load(model_file)
        subject_maps = np.asarray(subject_model.cluster_centers_, dtype=float)
        subject_channels = list(subject_model.info["ch_names"])
        if subject_maps.shape != (len(MS_ORDER), len(subject_channels)):
            raise ValueError(f"{model_file}: unexpected shape {subject_maps.shape}")
        if len(subject_channels) != len(set(subject_channels)):
            raise ValueError(f"{model_file}: duplicate subject channels")
        missing = sorted(set(common_channels) - set(subject_channels))
        if missing:
            raise ValueError(f"{model_file}: missing shared channels {missing}")

        # Use identical physical electrodes and ordering in all maps.
        subject_maps = subject_maps[:, [subject_channels.index(c) for c in common_channels]]
        normalized_subject = normalize_topographies(subject_maps)
        normalized_reference = normalize_topographies(reference)

        # Each reference class receives one distinct subject cluster.
        subject_inst = deepcopy(model_pooled)
        reference_inst = deepcopy(model_pooled)

        subject_inst._cluster_centers_ = normalized_subject.copy()
        reference_inst._cluster_centers_ = normalized_reference.copy()

        order = optimize_order(
            inst=subject_inst,
            template_inst=reference_inst
        )

        correlations = (
            normalized_reference @ normalized_subject.T
        ) / len(common_channels)

        matched = np.empty_like(normalized_reference)
        match_records = []

        for i, j in enumerate(order):
            signed_r = float(correlations[i, j])

            matched[i] = normalized_subject[j] * (
                -1 if signed_r < 0 else 1
            )

            match_records.append({
                "Microstate": MS_ORDER[i],
                "Original_subject_cluster_index": int(j),
                "Signed_r": signed_r,
                "Abs_r": abs(signed_r),
            })

        return matched, match_records

    # LOAD ALL INCLUDED SUBJECTS' INDEPENDENTLY CLUSTERED MAPS
    cluster_maps_by_group = {}
    match_qc_records = []
    for group_name, group_folder in GROUP_TO_FOLDER.items():
        group_maps = []
        subject_ids = list(subjects_by_group[group_name])
        if len(subject_ids) != len(set(subject_ids)):
            raise ValueError(f"Duplicate subject IDs: {group_name}")
        for subject_id in tqdm(subject_ids, desc=f"Independent maps: {group_name}", unit="subject"):
            model_file = (TANOVA_RUN_DIR / f"microstate_{group_folder}" /
                          subject_id / f"{subject_id}_model_k6.joblib")
            if not model_file.is_file():
                raise FileNotFoundError(f"Required subject k=6 model missing: {model_file}")
            matched, records = match_subject_k6_maps(
                model_file, reference_channels, reference_templates
            )
            group_maps.append(matched)
            for rec in records:
                match_qc_records.append({"Group": group_name, "subject": subject_id, **rec})

        cluster_maps_by_group[group_name] = np.stack(group_maps, axis=0)

    # All groups have arrays (n_subjects, clusters, channels).
    match_qc_df = pd.DataFrame(match_qc_records)
    match_qc_df.to_csv( comparison_dir / "subject_k6_to_pooled_matching_QC.csv", index=False)

    # Save arrays with unambiguous subject order and channel order.
    np.savez_compressed(
         comparison_dir / "independent_subject_k6_maps_for_TANOVA.npz",
        **{f"maps_{g}": v for g, v in cluster_maps_by_group.items()},
        **{f"subjects_{g}": np.asarray(subjects_by_group[g], dtype=str)
           for g in GROUP_TO_FOLDER},
        microstates=np.asarray(MS_ORDER),
        channels=np.asarray(reference_channels),
    )


    # PERMUTATION GMD: paired (Cap), independent (clinical)
    def tanova_cluster_gmd(maps_1, maps_2, paired, n_perm=5000, seed=42):
        """GMD between means of individual GFP-normalized, polarity-aligned maps.

        For paired observations, exchange condition labels WITHIN participants.
        For independent observations, shuffle whole-subject group membership.
        The upper-tail p-value tests unusually LARGE observed GMD.
        """
        a = np.asarray(maps_1, dtype=float)
        b = np.asarray(maps_2, dtype=float)
        if a.ndim != 2 or b.ndim != 2 or a.shape[1] != b.shape[1]:
            raise ValueError("Inputs must be n_subjects x common_channels")
        if not np.isfinite(a).all() or not np.isfinite(b).all():
            raise ValueError("Nonfinite subject topographies")
        if paired and a.shape[0] != b.shape[0]:
            raise ValueError("Paired comparison must contain matched subjects")
        if min(a.shape[0], b.shape[0]) < 2:
            raise ValueError("Insufficient observations")
        rng = np.random.default_rng(seed)
        mean_a, mean_b = a.mean(axis=0), b.mean(axis=0)
        observed = polarity_invariant_gmd(mean_a, mean_b)
        correlation = float(abs(np.corrcoef(mean_a, mean_b)[0, 1]))
        null = np.empty(n_perm, dtype=float)

        if paired:
            for index in range(n_perm):
                flips = rng.random(a.shape[0]) < 0.5
                a_perm = np.where(flips[:, None], b, a)
                b_perm = np.where(flips[:, None], a, b)
                null[index] = polarity_invariant_gmd(a_perm.mean(0), b_perm.mean(0))
        else:
            pooled = np.vstack((a, b))
            n1 = len(a)
            for index in range(n_perm):
                order = rng.permutation(len(pooled))
                null[index] = polarity_invariant_gmd(
                    pooled[order[:n1]].mean(0), pooled[order[n1:]].mean(0)
                )

        p = (1 + np.count_nonzero(null >= observed)) / (n_perm + 1)
        return dict(GMD_obs=observed, r_obs=correlation, p_perm=float(p),
                    n_Group1=len(a), n_Group2=len(b),
                    null_mean=float(null.mean()), null_p95=float(np.percentile(null, 95)))

    # PAIRING AND INDEPENDENT GROUP CHECKS; RUN 24 TESTS
    tanova_results = []
    for pair_idx, (group1, group2) in enumerate(TANOVA_PAIRS):
        paired = (group1, group2) == ("Cap", "Cap-MC")
        ids1 = list(map(str, subjects_by_group[group1]))
        ids2 = list(map(str, subjects_by_group[group2]))
        a_all = cluster_maps_by_group[group1]
        b_all = cluster_maps_by_group[group2]
        if paired:
            common = set(ids1) & set(ids2)
            matched_ids = [sub for sub in ids1 if sub in common]
            lookup1 = {sub: i for i, sub in enumerate(ids1)}
            lookup2 = {sub: i for i, sub in enumerate(ids2)}
            idx1 = [lookup1[sub] for sub in matched_ids]
            idx2 = [lookup2[sub] for sub in matched_ids]
            a_all = a_all[idx1]
            b_all = b_all[idx2]
            if len(matched_ids) < 2:
                raise ValueError("No usable matched Cap recordings")
        else:
            # Identity overlaps must be checked against original participant metadata.
            # Identical strings across separately numbered cohorts are not proof of overlap.
            pass

        for state_index, state_name in enumerate(MS_ORDER):
            result = tanova_cluster_gmd(
                a_all[:, state_index, :],
                b_all[:, state_index, :],
                paired=paired,
                n_perm=TANOVA_N_PERM,
                seed=int(np.random.SeedSequence([42, pair_idx, state_index]).generate_state(1)[0])
            )
            tanova_results.append({
                "Group1": group1, "Group2": group2,
                "Comparison": f"{group1}_vs_{group2}",
                "Microstate": state_name,
                "Design": "Paired" if paired else "Independent",
                **result,
                "n_perm": TANOVA_N_PERM,
            })

    # Six microstates in each of four planned comparisons.
    tanova_df = pd.DataFrame(tanova_results)
    # assert len(tanova_df) == 24

    tanova_df["p_FDR_within_comparison"] = np.nan
    for comparison, idx in tanova_df.groupby("Comparison").groups.items():
        _, corrected, _, _ = multipletests(
            tanova_df.loc[idx, "p_perm"].to_numpy(dtype=float),
            alpha=0.05, method="fdr_bh"
        )
        tanova_df.loc[idx, "p_FDR_within_comparison"] = corrected
    _, tanova_df["p_FDR_all24"], _, _ = multipletests(
        tanova_df["p_perm"].to_numpy(dtype=float), alpha=0.05, method="fdr_bh"
    )

    output_csv = comparison_dir / "TANOVA_independent_subject_k6_GMD_results.csv"
    tanova_df.to_csv(output_csv, index=False)


if __name__ == "__main__":
    main()
