"""Fit temporal GEE contrasts on original and log sensitivity scales."""
import statsmodels.formula.api as smf
import statsmodels.api as sm_api
from statsmodels.stats.multitest import multipletests
from scipy.stats import skew
from config import METADATA
import numpy as np
import pandas as pd
from config import RESULTS as comparison_dir
from config import TEMPORAL
from records import read


def main():
    temporal_long_all = read(TEMPORAL)
    temporal_metrics = [
        "GEV (proportion)", "Mean Duration (ms)",
        "Occurrence (per s)", "Time Coverage (%)",
    ]
    cluster_names_target = ["A", "B", "C", "D", "E", "F"]


    # ------------------------------------------------------------
    # 1. Start from original temporal metrics
    # ------------------------------------------------------------

    df_alt = temporal_long_all.copy()

    df_alt["Group"] = (
        df_alt["Group"].astype(str).str.strip()
    )

    df_alt["subject"] = (
        df_alt["subject"].astype(str).str.strip()
    )

    df_alt["Microstate"] = pd.Categorical(
        df_alt["Microstate"],
        categories=cluster_names_target,
        ordered=True
    )


    # ------------------------------------------------------------
    # 2. Four pain-control pairs
    # ------------------------------------------------------------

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

    df_alt["Pair"] = df_alt["Group"].map(pair_map)

    df_alt["Condition"] = (
        df_alt["Group"].map(condition_map)
    )

    if df_alt[["Pair", "Condition"]].isna().any().any():
        raise ValueError("Unrecognized group in GEE data.")

    df_alt["Pair"] = pd.Categorical(
        df_alt["Pair"],
        categories=["Cap", "nCBP", "CBPCE", "CBPOE"],
        ordered=True
    )

    df_alt["Condition"] = pd.Categorical(
        df_alt["Condition"],
        categories=["Control", "Pain"],
        ordered=True
    )


    # ------------------------------------------------------------
    # 3. Merge validated global participant IDs and demographics
    # ------------------------------------------------------------
    # IMPORTANT:
    # Use the previously validated participant mapping.
    #
    # The demographic file should contain:
    # Group, subject, Subject_Model, Age, Sex
    #
    # Subject_Model must represent the same actual participant
    # across repeated recordings, including cross-dataset overlap.

    demog = read(METADATA)

    required_demog = [
        "Group",
        "subject",
        "Subject_Model",
        "Age",
        "Sex",
    ]

    missing_demog = [
        col for col in required_demog
        if col not in demog.columns
    ]

    if missing_demog:
        raise KeyError(
            f"Missing demographic columns: {missing_demog}"
        )

    demog = demog[required_demog].copy()

    demog["Group"] = (
        demog["Group"].astype(str).str.strip()
    )

    demog["subject"] = (
        demog["subject"].astype(str).str.strip()
    )

    # Check that each recording has one participant identity
    if demog.duplicated(["Group", "subject"]).any():
        raise ValueError(
            "Duplicate demographic records for a recording."
        )

    df_alt = df_alt.merge(
        demog,
        on=["Group", "subject"],
        how="left",
        validate="many_to_one"
    )

    if df_alt[
        ["Subject_Model", "Age", "Sex"]
    ].isna().any().any():

        raise ValueError(
            "Missing participant IDs or demographic covariates."
        )


    # ------------------------------------------------------------
    # 4. Center age
    # ------------------------------------------------------------

    recording_demog = (
        df_alt[
            ["Group", "subject", "Age"]
        ]
        .drop_duplicates(["Group", "subject"])
    )

    mean_age = recording_demog["Age"].mean()

    df_alt["Age_c"] = (
        df_alt["Age"] - mean_age
    )

    df_alt["Sex"] = (
        df_alt["Sex"].astype("category")
    )


    # ------------------------------------------------------------
    # 5. Verify participant clustering
    # ------------------------------------------------------------

    n_recordings = (
        df_alt[["Group", "subject"]]
        .drop_duplicates()
        .shape[0]
    )

    n_clusters = df_alt["Subject_Model"].nunique()


    print(f"Fitting models for {n_recordings} recordings and {n_clusters} participants")
    for metric in temporal_metrics:

        df_alt[metric] = pd.to_numeric(
            df_alt[metric],
            errors="raise"
        )


    # ------------------------------------------------------------
    # 7. Log-transformed metrics
    # ------------------------------------------------------------
    # Only metrics with substantial positive skewness.
    #
    # We retain original values for the primary analysis.

    log_metrics = [
        "Mean Duration (ms)",
        "GEV (proportion)",
    ]

    for metric in log_metrics:

        values = df_alt[metric].to_numpy(dtype=float)

        if not np.all(np.isfinite(values) & (values > 0)):
            raise ValueError(
                f"{metric} contains missing, non-finite, "
                "zero or negative values. "
                "A direct log transformation is not appropriate."
            )

        df_alt[f"Log_{metric}"] = np.log(
            df_alt[metric]
        )


    # ------------------------------------------------------------
    # 8. Save GEE dataset
    # ------------------------------------------------------------

    df_alt.to_csv(
        comparison_dir / "GEE_temporal_long.csv",
        index=False
    )


    # TEMPORAL METRICS — GEE MODEL FITTING
    # Original scale + log-transformation sensitivity

    def scalar(x):
        return float(
            np.asarray(x).reshape(-1)[0]
        )


    # ------------------------------------------------------------
    # 1. Model settings
    # ------------------------------------------------------------

    formula_rhs = (
        'C(Pair, Treatment(reference="Cap")) * '
        'C(Condition, Treatment(reference="Control")) + '
        'Age_c + C(Sex)'
    )

    # Six across-pair contrasts
    contrast_definitions = [
        ("nCBP", "Cap"),
        ("CBPCE", "Cap"),
        ("CBPOE", "Cap"),
        ("CBPCE", "nCBP"),
        ("CBPOE", "nCBP"),
        ("CBPOE", "CBPCE"),
    ]


    # ------------------------------------------------------------
    # 2. Model scales
    # ------------------------------------------------------------

    # Primary:
    # All metrics on original scale.
    #
    # Sensitivity:
    # Log duration and GEV; other metrics unchanged.

    scale_definitions = {
        "Original": {
            metric: metric
            for metric in temporal_metrics
        },

        "Log_sensitivity": {
            "Mean Duration (ms)": "Log_Mean Duration (ms)",
            "Time Coverage (%)": "Time Coverage (%)",
            "Occurrence (per s)": "Occurrence (per s)",
            "GEV (proportion)": "Log_GEV (proportion)",
        },
    }


    # ------------------------------------------------------------
    # 3. Results containers
    # ------------------------------------------------------------

    difference_results = []
    diagnostic_results = []


    # ------------------------------------------------------------
    # 4. Fit models
    # ------------------------------------------------------------

    for scale_name, scale_metrics in scale_definitions.items():


        for metric in temporal_metrics:

            outcome = scale_metrics[metric]

            for microstate in cluster_names_target:

                data_ms = df_alt.loc[
                    df_alt["Microstate"] == microstate,
                    [
                        "Subject_Model",
                        "Pair",
                        "Condition",
                        outcome,
                        "Age_c",
                        "Sex",
                    ]
                ].copy()

                data_ms = (
                    data_ms
                    .replace([np.inf, -np.inf], np.nan)
                    .dropna()
                    .rename(columns={outcome: "Y"})
                )

                n_subjects = (
                    data_ms["Subject_Model"].nunique()
                )

                n_rows = len(data_ms)

                formula = f"Y ~ {formula_rhs}"


                try:

                    # --------------------------------------------
                    # Gaussian GEE
                    # --------------------------------------------

                    gee_model = smf.gee(
                        formula=formula,
                        groups="Subject_Model",
                        data=data_ms,
                        family=sm_api.families.Gaussian(),
                        cov_struct=sm_api.cov_struct.Exchangeable()
                    )

                    res = gee_model.fit(
                        maxiter=200,
                        cov_type="robust"
                    )

                    if not res.converged:
                        raise RuntimeError(
                            "GEE did not converge."
                        )

                    # --------------------------------------------
                    # Residual diagnostics
                    # --------------------------------------------

                    residuals = np.asarray(
                        res.resid_pearson,
                        dtype=float
                    )

                    residuals = residuals[
                        np.isfinite(residuals)
                    ]

                    residual_skew = (
                        float(skew(residuals, bias=False))
                        if len(residuals) >= 3
                        and np.std(residuals) > 0
                        else np.nan
                    )

                    diagnostic_results.append({
                        "Scale": scale_name,
                        "Metric": metric,
                        "Outcome": outcome,
                        "Microstate": microstate,
                        "N_rows": n_rows,
                        "N_clusters": n_subjects,
                        "Residual_skewness": residual_skew,
                        "Converged": True,
                    })

                    # --------------------------------------------
                    # Identify interaction terms
                    # --------------------------------------------

                    params = res.params.index.tolist()

                    interaction_names = {}

                    for pair in ["nCBP", "CBPCE", "CBPOE"]:

                        pair_term = (
                            'C(Pair, Treatment(reference="Cap"))'
                            f'[T.{pair}]'
                        )

                        condition_term = (
                            'C(Condition, '
                            'Treatment(reference="Control"))'
                            '[T.Pain]'
                        )

                        candidates = [
                            name for name in params
                            if pair_term in name
                            and condition_term in name
                            and ":" in name
                        ]

                        if len(candidates) != 1:
                            raise ValueError(
                                f"Interaction term not identified: "
                                f"{pair}. Candidates={candidates}"
                            )

                        interaction_names[pair] = candidates[0]


                    # --------------------------------------------
                    # Contrast weights
                    # --------------------------------------------

                    def contrast_weights(pair):

                        L = np.zeros(
                            len(params),
                            dtype=float
                        )

                        if pair != "Cap":

                            name = interaction_names[pair]

                            L[params.index(name)] = 1.0

                        return L


                    # --------------------------------------------
                    # Six difference-of-differences contrasts
                    # --------------------------------------------

                    for pair1, pair2 in contrast_definitions:

                        L = (
                            contrast_weights(pair1)
                            - contrast_weights(pair2)
                        )

                        test = res.t_test(L)

                        estimate = scalar(test.effect)
                        se = scalar(test.sd)
                        z_value = scalar(test.tvalue)
                        p_value = scalar(test.pvalue)

                        difference_results.append({

                            "Scale": scale_name,

                            "Metric": metric,
                            "Outcome": outcome,
                            "Microstate": microstate,

                            "Contrast": (
                                f"{pair1}_minus_{pair2}_difference"
                            ),

                            "estimate_difference_of_differences":
                                estimate,

                            "SE": se,

                            "CI95_low": estimate - 1.96 * se,
                            "CI95_high": estimate + 1.96 * se,

                            "z_value": z_value,
                            "p_value": p_value,

                            "N_rows": n_rows,
                            "N_clusters": n_subjects,

                            "Residual_skewness": residual_skew,

                            "Converged": True,
                        })

                except Exception as e:

                    print(
                        f"[WARN] Failed: {scale_name}, "
                        f"{metric}, {microstate}: {e}"
                    )

                    diagnostic_results.append({
                        "Scale": scale_name,
                        "Metric": metric,
                        "Outcome": outcome,
                        "Microstate": microstate,
                        "N_rows": n_rows,
                        "N_clusters": n_subjects,
                        "Residual_skewness": np.nan,
                        "Converged": False,
                        "Error": str(e),
                    })

                    # Preserve failed contrast records
                    for pair1, pair2 in contrast_definitions:

                        difference_results.append({
                            "Scale": scale_name,
                            "Metric": metric,
                            "Outcome": outcome,
                            "Microstate": microstate,
                            "Contrast": (
                                f"{pair1}_minus_{pair2}_difference"
                            ),
                            "estimate_difference_of_differences": np.nan,
                            "SE": np.nan,
                            "CI95_low": np.nan,
                            "CI95_high": np.nan,
                            "z_value": np.nan,
                            "p_value": np.nan,
                            "N_rows": n_rows,
                            "N_clusters": n_subjects,
                            "Residual_skewness": np.nan,
                            "Converged": False,
                            "Error": str(e),
                        })


    # ------------------------------------------------------------
    # 5. DataFrames
    # ------------------------------------------------------------

    difference_df = pd.DataFrame(
        difference_results
    )

    diagnostic_df = pd.DataFrame(
        diagnostic_results
    )


    # Flag models with relatively few independent clusters

    # ------------------------------------------------------------
    # 6. Compare residual skewness
    # ------------------------------------------------------------

    skew_comparison = (
        diagnostic_df.pivot(
            index=["Metric", "Microstate"],
            columns="Scale",
            values="Residual_skewness"
        )
        .reset_index()
    )

    skew_comparison["Abs_skew_original"] = (
        skew_comparison["Original"].abs()
    )

    skew_comparison["Abs_skew_sensitivity"] = (
        skew_comparison["Log_sensitivity"].abs()
    )

    skew_comparison["Improvement"] = (
        skew_comparison["Abs_skew_original"]
        - skew_comparison["Abs_skew_sensitivity"]
    )


    # ------------------------------------------------------------
    # 7. Save diagnostics
    # ------------------------------------------------------------

    diagnostic_df.to_csv(
        comparison_dir / "GEE_temporal_model_diagnostics.csv",
        index=False
    )

    skew_comparison.to_csv(
        comparison_dir / "GEE_temporal_log_sensitivity_diagnostics.csv",
        index=False
    )


    # TEMPORAL GEE — DIFFERENCE-OF-DIFFERENCES FDR
    # Convert GEE results into a DataFrame


    difference_df["p_corrected"] = np.nan
    difference_df["sig_corrected"] = 0

    # BH-FDR within each contrast, separately for each model scale.
    #
    # 4 metrics × 6 microstates = 24 tests per contrast.
    #
    # No additional correction across all contrasts.

    for (scale, contrast), idx in difference_df.groupby(
        ["Scale", "Contrast"]
    ).groups.items():

        pvals = difference_df.loc[
            idx,
            "p_value"
        ].to_numpy(dtype=float)

        valid = np.isfinite(pvals)

        if valid.sum() == 0:
            continue

        reject, p_corrected, _, _ = multipletests(
            pvals[valid],
            alpha=0.05,
            method="fdr_bh"
        )

        valid_idx = difference_df.loc[idx].index[valid]

        difference_df.loc[
            valid_idx,
            "p_corrected"
        ] = p_corrected

        difference_df.loc[
            valid_idx,
            "sig_corrected"
        ] = reject.astype(int)


    difference_df["Significant"] = np.where(
        difference_df["sig_corrected"] == 1,
        "Yes (corrected)",
        "No"
    )


    # ------------------------------------------------------------
    # Save full results
    # ------------------------------------------------------------

    difference_df.to_csv(
        comparison_dir / "GEE_temporal_across_pair_all_scales.csv",
        index=False
    )


    # ------------------------------------------------------------
    # Save primary analysis separately
    # ------------------------------------------------------------

    primary_df = difference_df.loc[
        difference_df["Scale"] == "Original"
    ].copy()

    primary_df.to_csv(
        comparison_dir / "GEE_temporal_across_pair_difference_contrasts.csv",
        index=False
    )


    # ------------------------------------------------------------
    # Save log-sensitivity analysis separately
    # ------------------------------------------------------------

    sensitivity_df = difference_df.loc[
        difference_df["Scale"] == "Log_sensitivity"
    ].copy()

    sensitivity_df.to_csv(
        comparison_dir / "GEE_temporal_across_pair_log_sensitivity.csv",
        index=False
    )


if __name__ == "__main__":
    main()
