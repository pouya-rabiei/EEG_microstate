"""Paired and Welch tests for the 30 non-self transitions."""
import pingouin as pg
from statsmodels.stats.multitest import multipletests
from config import FOLDERS
import numpy as np
import pandas as pd
from config import RESULTS as comparison_dir


def align_cap_pair(P_cap, cap_ids, P_capmc, capmc_ids):
    """
    Align Cap and Cap-MC transition matrices by subject ID.

    Returns
    -------
    P_cap_aligned : ndarray
    P_capmc_aligned : ndarray
    matched_ids : list
    """
    cap_ids = list(map(str, cap_ids))
    capmc_ids = list(map(str, capmc_ids))

    if len(cap_ids) != len(set(cap_ids)):
        raise ValueError("Duplicate Cap subject IDs.")

    if len(capmc_ids) != len(set(capmc_ids)):
        raise ValueError("Duplicate Cap-MC subject IDs.")

    if len(P_cap) != len(cap_ids):
        raise ValueError("Cap transition matrices/IDs mismatch.")

    if len(P_capmc) != len(capmc_ids):
        raise ValueError("Cap-MC transition matrices/IDs mismatch.")

    cap_map = {
        sub_id: idx
        for idx, sub_id in enumerate(cap_ids)
    }

    capmc_map = {
        sub_id: idx
        for idx, sub_id in enumerate(capmc_ids)
    }

    # Preserve Cap participant ordering
    matched_ids = [
        sub_id
        for sub_id in cap_ids
        if sub_id in capmc_map
    ]

    idx_cap = [
        cap_map[sub_id]
        for sub_id in matched_ids
    ]

    idx_capmc = [
        capmc_map[sub_id]
        for sub_id in matched_ids
    ]

    P_cap_aligned = P_cap[idx_cap]
    P_capmc_aligned = P_capmc[idx_capmc]


    if len(matched_ids) < 2:
        raise ValueError(
            "Insufficient matched Cap participants."
        )

    return P_cap_aligned, P_capmc_aligned, matched_ids


def main():
    with np.load(comparison_dir / "all_transition_matrices.npz") as archive:
        P_by_group = {g: archive[g] for g in FOLDERS}
        subjects_by_group = {g: archive[f"subjects_{g}"].tolist() for g in FOLDERS}
    comparison_pairs = [
        ("Cap", "Cap-MC"),
        ("nCBP", "nCBP-MC"),
        ("CBPCE", "CBPCE-MC"),
        ("CBPOE", "CBPOE-MC"),
    ]

    cluster_names_target = ["A", "B", "C", "D", "E", "F"]

    transition_results = []


    # Perform group comparisons
    for g1, g2 in comparison_pairs:

        comparison_name = f"{g1}_vs_{g2}"

        P_g1 = np.asarray(P_by_group[g1], dtype=float)
        P_g2 = np.asarray(P_by_group[g2], dtype=float)

        # Validate dimensions
        if (
            P_g1.ndim != 3
            or P_g2.ndim != 3
            or P_g1.shape[1:] != (6, 6)
            or P_g2.shape[1:] != (6, 6)
        ):
            raise ValueError(
                f"{comparison_name}: Invalid transition matrix dimensions."
            )

        if P_g1.shape[0] != len(subjects_by_group[g1]):
            raise ValueError(f"{g1}: Subject count mismatch.")

        if P_g2.shape[0] != len(subjects_by_group[g2]):
            raise ValueError(f"{g2}: Subject count mismatch.")

        paired = (g1, g2) == ("Cap", "Cap-MC")

        if paired:

            P_g1, P_g2, matched_ids = align_cap_pair(
                P_g1,
                subjects_by_group[g1],
                P_g2,
                subjects_by_group[g2]
            )

            test_name = "Paired t-test"

        else:

            matched_ids = None
            test_name = "Welch t-test"


        # Test each directed transition
        for i, from_state in enumerate(cluster_names_target):

            for j, to_state in enumerate(cluster_names_target):

                # Exclude self-transitions
                if i == j:
                    continue

                x = P_g1[:, i, j]
                y = P_g2[:, i, j]

                # Handle missing observations
                if paired:

                    # Retain only complete participant pairs
                    valid = np.isfinite(x) & np.isfinite(y)

                    x_test = x[valid]
                    y_test = y[valid]

                else:

                    # Independent groups can be filtered separately
                    x_test = x[np.isfinite(x)]
                    y_test = y[np.isfinite(y)]

                n1 = len(x_test)
                n2 = len(y_test)

                mean_1 = (
                    float(np.mean(x_test))
                    if n1 > 0 else np.nan
                )

                mean_2 = (
                    float(np.mean(y_test))
                    if n2 > 0 else np.nan
                )

                mean_diff = (
                    mean_1 - mean_2
                    if np.isfinite(mean_1) and np.isfinite(mean_2)
                    else np.nan
                )

                # Initialize statistical outputs
                t_value = np.nan
                dof = np.nan
                p_value = np.nan
                cohen_d = np.nan
                ci95 = [np.nan, np.nan]


                # Statistical testing
                if n1 >= 2 and n2 >= 2:

                    if paired:

                        # Paired t-test
                        test_result = pg.ttest(
                            x_test,
                            y_test,
                            paired=True,
                            alternative="two-sided"
                        )

                    else:

                        # Welch independent t-test
                        test_result = pg.ttest(
                            x_test,
                            y_test,
                            paired=False,
                            correction=True,
                            alternative="two-sided"
                        )

                    t_value = float(test_result["T"].iloc[0])
                    dof = float(test_result["dof"].iloc[0])
                    p_value = float(test_result["p_val"].iloc[0])
                    cohen_d = float(test_result["cohen_d"].iloc[0])

                    ci = test_result["CI95"].iloc[0]

                    ci95 = [
                        float(ci[0]),
                        float(ci[1])
                    ]

                # Store results
                transition_results.append({

                    "Group1": g1,
                    "Group2": g2,
                    "Comparison": comparison_name,

                    "Test": test_name,
                    "Design": (
                        "Paired" if paired else "Independent"
                    ),

                    "From": from_state,
                    "To": to_state,

                    "Transition": (
                        f"{from_state}_to_{to_state}"
                    ),

                    "n_Group1": n1,
                    "n_Group2": n2,

                    "n_Paired": (
                        n1 if paired else np.nan
                    ),

                    "mean_Group1": mean_1,
                    "mean_Group2": mean_2,

                    "mean_diff_Group1_minus_Group2": mean_diff,

                    "t_value": t_value,
                    "dof": dof,
                    "p_value": p_value,
                    "cohen_d": cohen_d,

                    "CI95_lower": ci95[0],
                    "CI95_upper": ci95[1],

                })

    # Combine results
    transition_df = pd.DataFrame(transition_results)

    # FDR correction within each comparison
    transition_df["p_corrected"] = np.nan
    transition_df["significant_corrected"] = False

    for comparison, idx in transition_df.groupby("Comparison").groups.items():

        pvals = transition_df.loc[
            idx, "p_value"
        ].to_numpy(dtype=float)

        valid = np.isfinite(pvals)

        if valid.sum() == 0:
            print(
                f"WARNING: No valid p-values for {comparison}"
            )
            continue

        reject, p_corrected, _, _ = multipletests(
            pvals[valid],
            alpha=0.05,
            method="fdr_bh"
        )

        valid_indices = transition_df.loc[idx].index[valid]

        transition_df.loc[
            valid_indices, "p_corrected"
        ] = p_corrected

        transition_df.loc[
            valid_indices, "significant_corrected"
        ] = reject


    output_file = (
        comparison_dir
        / "NHST_transition_probability_stats_pooled_k6.csv"
    )

    transition_df.to_csv(
        output_file,
        index=False
    )


if __name__ == "__main__":
    main()
