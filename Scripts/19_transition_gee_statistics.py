"""Fit the six original age- and sex-adjusted transition contrasts."""
import statsmodels.formula.api as smf
import statsmodels.api as sm_api
from statsmodels.stats.multitest import multipletests
from scipy.stats import skew
from config import METADATA
import numpy as np
import pandas as pd
from config import RESULTS as comparison_dir
from records import read
from config import TRANSITIONS


def main():
    transition_long = read(TRANSITIONS)
    links = read(METADATA)[["Group", "subject", "Subject_Model"]]
    if links.isna().any().any() or links.duplicated(["Group", "Subject_Model"]).any():
        raise ValueError("Verify participant identities in the private metadata")
    transition_long = transition_long.merge(links, on=["Group", "subject"], how="left", validate="many_to_one")
    cluster_names_target = ["A", "B", "C", "D", "E", "F"]

    pair_order = [
        "Cap",
        "nCBP",
        "CBPCE",
        "CBPOE",
    ]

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

    pair_map = {
        "Cap": "Cap",
        "Cap-MC": "Cap",
        "nCBP": "nCBP",
        "nCBP-MC": "nCBP",
        "CBPCE": "CBPCE",
        "CBPCE-MC": "CBPCE",
        "CBPOE": "CBPOE",
        "CBPOE-MC": "CBPOE",
    }

    condition_map = {
        "Cap": "Pain",
        "Cap-MC": "Control",
        "nCBP": "Pain",
        "nCBP-MC": "Control",
        "CBPCE": "Pain",
        "CBPCE-MC": "Control",
        "CBPOE": "Pain",
        "CBPOE-MC": "Control",
    }

    def scalar(x):
        """Convert a scalar-like statsmodels result to float."""
        return float(np.asarray(x).reshape(-1)[0])

    required_columns = [
        "Group",
        "subject",
        "Subject_Model",
        "From",
        "To",
        "Transition",
        "TransitionProbability",
    ]

    missing_columns = [
        col for col in required_columns
        if col not in transition_long.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing columns in transition_long: {missing_columns}"
        )

    # Work on a copy
    transition_gee = transition_long[
        required_columns
    ].copy()

    # Preserve participant identities
    transition_gee["Group"] = (
        transition_gee["Group"].astype(str).str.strip()
    )

    transition_gee["subject"] = (
        transition_gee["subject"].astype(str).str.strip()
    )

    if transition_gee["Subject_Model"].isna().any():
        raise ValueError("Missing Subject_Model identifiers.")

    # Verify group membership
    unknown_groups = (
        set(transition_gee["Group"]) - set(group_order)
    )

    if unknown_groups:
        raise ValueError(
            f"Unexpected groups: {unknown_groups}"
        )

    # Validate transition probabilities
    transition_gee["TransitionProbability"] = pd.to_numeric(
        transition_gee["TransitionProbability"],
        errors="raise"
    )

    finite_prob = np.isfinite(
        transition_gee["TransitionProbability"].to_numpy()
    )

    invalid_prob = (
        finite_prob
        & (
            (transition_gee["TransitionProbability"].to_numpy() < 0)
            | (transition_gee["TransitionProbability"].to_numpy() > 1)
        )
    )

    if invalid_prob.any():
        raise ValueError(
            "Transition probabilities outside [0, 1] detected."
        )

    # Verify unique recording-transition combinations
    if transition_gee.duplicated(
        ["Group", "subject", "Transition"]
    ).any():
        raise ValueError(
            "Duplicate recording-transition combinations detected."
        )

    # Verify microstate labels
    expected_transitions = {
        f"{a}_to_{b}"
        for a in cluster_names_target
        for b in cluster_names_target
        if a != b
    }

    actual_transitions = set(
        transition_gee["Transition"].astype(str)
    )

    if actual_transitions != expected_transitions:
        raise ValueError(
            "Transition labels do not match the expected "
            "30 directed transitions."
        )


    # Merge demographic covariates
    demographics_df = read(METADATA)

    covariates_df = demographics_df[
        ["Group", "subject", "Age", "Sex"]
    ].copy()

    covariates_df["Group"] = (
        covariates_df["Group"].astype(str).str.strip()
    )

    covariates_df["subject"] = (
        covariates_df["subject"].astype(str).str.strip()
    )

    if covariates_df.duplicated(
        ["Group", "subject"]
    ).any():
        raise ValueError(
            "Duplicate Group/subject combinations in demographics."
        )

    transition_gee = transition_gee.merge(
        covariates_df,
        on=["Group", "subject"],
        how="left",
        validate="many_to_one"
    )

    # Convert age to numeric
    transition_gee["Age"] = pd.to_numeric(
        transition_gee["Age"],
        errors="raise"
    )

    # Check covariates
    missing_covariates = (
        transition_gee.loc[
            transition_gee[["Age", "Sex"]]
            .isna()
            .any(axis=1),
            ["Group", "subject", "Age", "Sex"]
        ]
        .drop_duplicates()
    )

    if not missing_covariates.empty:
        raise ValueError(
            "Missing Age or Sex after demographic merge."
        )

    if not np.isfinite(transition_gee["Age"]).all():
        raise ValueError("Non-finite age values detected.")

    # Sex as categorical
    transition_gee["Sex"] = (
        transition_gee["Sex"].astype("category")
    )

    # Center age using unique EEG recordings
    recording_age_mean = (
        transition_gee[
            ["Group", "subject", "Age"]
        ]
        .drop_duplicates(["Group", "subject"])
        ["Age"]
        .mean()
    )

    transition_gee["Age_c"] = (
        transition_gee["Age"] - recording_age_mean
    )

    # Define Pair and Condition
    transition_gee["Pair"] = (
        transition_gee["Group"].map(pair_map)
    )

    transition_gee["Condition"] = (
        transition_gee["Group"].map(condition_map)
    )

    if transition_gee[
        ["Pair", "Condition"]
    ].isna().any().any():
        raise ValueError(
            "Missing Pair or Condition mapping."
        )

    transition_gee["Pair"] = pd.Categorical(
        transition_gee["Pair"],
        categories=pair_order,
        ordered=True
    )

    transition_gee["Condition"] = pd.Categorical(
        transition_gee["Condition"],
        categories=["Control", "Pain"],
        ordered=True
    )

    # Save dataset
    transition_gee.to_csv(
        comparison_dir / "GEE_transition_probability_long.csv",
        index=False
    )


    # Define GEE model

    formula = (
        "TransitionProbability ~ "
        'C(Pair, Treatment(reference="Cap")) * '
        'C(Condition, Treatment(reference="Control")) + '
        "Age_c + C(Sex)"
    )

    contrast_definitions = [
        ("nCBP", "Cap"),
        ("CBPCE", "Cap"),
        ("CBPOE", "Cap"),
        ("CBPCE", "nCBP"),
        ("CBPOE", "nCBP"),
        ("CBPOE", "CBPCE"),
    ]

    contrast_order = [
        f"{pair1}_minus_{pair2}_difference"
        for pair1, pair2 in contrast_definitions
    ]

    # Fit one GEE model per directed transition
    transition_difference_results = []
    omnibus_results = []
    model_qc = []

    for from_state in cluster_names_target:
        for to_state in cluster_names_target:

            if from_state == to_state:
                continue

            transition_name = f"{from_state}_to_{to_state}"

            data_transition = transition_gee.loc[
                transition_gee["Transition"] == transition_name,
                [
                    "Subject_Model",
                    "Pair",
                    "Condition",
                    "TransitionProbability",
                    "Age_c",
                    "Sex",
                ]
            ].dropna().copy()

            n_rows = len(data_transition)

            n_subjects = (
                data_transition["Subject_Model"].nunique()
            )


            try:

                gee_model = smf.gee(
                    formula=formula,
                    groups="Subject_Model",
                    data=data_transition,
                    family=sm_api.families.Gaussian(),
                    cov_struct=sm_api.cov_struct.Exchangeable()
                )

                res = gee_model.fit(maxiter=200)

                if not res.converged:
                    raise RuntimeError(
                        "GEE did not converge."
                    )

                params = res.params.index.tolist()

                # Identify Pair x Condition interaction terms
                interaction_names = {}

                for pair in ["nCBP", "CBPCE", "CBPOE"]:

                    pair_term = (
                        'C(Pair, Treatment(reference="Cap"))'
                        f"[T.{pair}]"
                    )

                    condition_term = (
                        'C(Condition, Treatment(reference="Control"))'
                        "[T.Pain]"
                    )

                    candidates = [
                        name for name in params
                        if (
                            ":" in name
                            and pair_term in name
                            and condition_term in name
                        )
                    ]

                    if len(candidates) != 1:
                        raise ValueError(
                            f"Could not identify interaction for {pair}. "
                            f"Candidates: {candidates}"
                        )

                    interaction_names[pair] = candidates[0]

                # Difference-of-differences contrasts
                def contrast_weights(pair):

                    L = np.zeros(
                        len(params),
                        dtype=float
                    )

                    # Cap is the reference group.
                    # Its interaction contribution is zero.
                    if pair != "Cap":

                        idx = params.index(
                            interaction_names[pair]
                        )

                        L[idx] = 1.0

                    return L

                for pair1, pair2 in contrast_definitions:

                    # Example:
                    #
                    # (nCBP - nCBP-MC)
                    # -
                    # (Cap - Cap-MC)

                    L = (
                        contrast_weights(pair1)
                        -
                        contrast_weights(pair2)
                    )

                    test = res.t_test(L)

                    estimate = scalar(test.effect)
                    se = scalar(test.sd)
                    z_value = scalar(test.tvalue)
                    p_value = scalar(test.pvalue)

                    ci_low = estimate - 1.96 * se
                    ci_high = estimate + 1.96 * se

                    contrast_label = (
                        f"{pair1}_minus_{pair2}_difference"
                    )

                    transition_difference_results.append({
                        "From": from_state,
                        "To": to_state,
                        "Transition": transition_name,
                        "Contrast": contrast_label,
                        "estimate_difference_of_differences": estimate,
                        "SE": se,
                        "CI95_low": ci_low,
                        "CI95_high": ci_high,
                        "z_value": z_value,
                        "p_value": p_value,
                        "n_rows": n_rows,
                        "n_subjects": n_subjects,
                        "Converged": True,
                    })

                model_qc.append({
                    "Transition": transition_name,
                    "Converged": True,
                    "n_rows": n_rows,
                    "n_subjects": n_subjects,
                    "n_iterations": len(res.fit_history.get(
                        "iteration", []
                    )),
                    "Error": "",
                })

            except Exception as error:

                print(
                    f"[WARN] Failed {transition_name}: {error}"
                )

                for contrast_label in contrast_order:

                    transition_difference_results.append({
                        "From": from_state,
                        "To": to_state,
                        "Transition": transition_name,
                        "Contrast": contrast_label,
                        "estimate_difference_of_differences": np.nan,
                        "SE": np.nan,
                        "CI95_low": np.nan,
                        "CI95_high": np.nan,
                        "z_value": np.nan,
                        "p_value": np.nan,
                        "n_rows": n_rows,
                        "n_subjects": n_subjects,
                        "Converged": False,
                    })

                model_qc.append({
                    "Transition": transition_name,
                    "Converged": False,
                    "n_rows": n_rows,
                    "n_subjects": n_subjects,
                    "n_iterations": np.nan,
                    "Error": str(error),
                })

    transition_difference_df = pd.DataFrame(
        transition_difference_results
    )
    model_qc_df = pd.DataFrame(model_qc)

    # FDR within each contrast (30 transitions)
    transition_difference_df["p_FDR_within30"] = np.nan

    for contrast in contrast_order:

        idx = transition_difference_df.index[
            transition_difference_df["Contrast"] == contrast
        ]

        pvals = transition_difference_df.loc[
            idx, "p_value"
        ].to_numpy(dtype=float)

        valid = np.isfinite(pvals)

        if not valid.any():
            continue

        corrected = multipletests(
            pvals[valid],
            method="fdr_bh"
        )[1]

        transition_difference_df.loc[
            idx[valid], "p_FDR_within30"
        ] = corrected


    transition_difference_df["sig_FDR_within30"] = (
        transition_difference_df["p_FDR_within30"] < 0.05
    )

    transition_difference_df["From"] = pd.Categorical(
        transition_difference_df["From"],
        categories=cluster_names_target,
        ordered=True
    )

    transition_difference_df["To"] = pd.Categorical(
        transition_difference_df["To"],
        categories=cluster_names_target,
        ordered=True
    )

    transition_difference_df["Contrast"] = pd.Categorical(
        transition_difference_df["Contrast"],
        categories=contrast_order,
        ordered=True
    )

    transition_difference_df = (
        transition_difference_df
        .sort_values(["Contrast", "From", "To"])
        .reset_index(drop=True)
    )

    # Save results
    transition_difference_df.to_csv(
        comparison_dir
        / "GEE_transition_across_pair_difference_contrasts.csv",
        index=False
    )

    model_qc_df.to_csv(
        comparison_dir
        / "GEE_transition_model_QC.csv",
        index=False
    )


if __name__ == "__main__":
    main()
