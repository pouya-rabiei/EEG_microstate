"""Check normality, skewness, group dispersion and clinical residuals."""
import numpy as np
import pandas as pd
from config import RESULTS as comparison_dir
from config import TEMPORAL
from records import read
import statsmodels.formula.api as smf
from scipy.stats import shapiro, levene, skew


def main():
    temporal_long_all = read(TEMPORAL)
    comparison_pairs = {
        "Cap_vs_Cap-MC": ("Cap", "Cap-MC"),
        "nCBP_vs_nCBP-MC": ("nCBP", "nCBP-MC"),
        "CBPCE_vs_CBPCE-MC": ("CBPCE", "CBPCE-MC"),
        "CBPOE_vs_CBPOE-MC": ("CBPOE", "CBPOE-MC"),
    }

    distribution_df = temporal_long_all.copy()

    temporal_metrics = [
        "Mean Duration (ms)",
        "Time Coverage (%)",
        "Occurrence (per s)",
        "GEV (proportion)",
    ]

    cluster_names_target = ["A", "B", "C", "D", "E", "F"]

    results = []

    for comparison, (pain_group, control_group) in comparison_pairs.items():

        for metric in temporal_metrics:
            for microstate in cluster_names_target:

                x = distribution_df.loc[
                    (distribution_df["Group"] == pain_group) &
                    (distribution_df["Microstate"] == microstate),
                    metric
                ].dropna().to_numpy(dtype=float)

                y = distribution_df.loc[
                    (distribution_df["Group"] == control_group) &
                    (distribution_df["Microstate"] == microstate),
                    metric
                ].dropna().to_numpy(dtype=float)

                x = x[np.isfinite(x)]
                y = y[np.isfinite(y)]

                # Normality within each group
                p_shapiro_pain = (
                    shapiro(x).pvalue if len(x) >= 3 else np.nan
                )

                p_shapiro_control = (
                    shapiro(y).pvalue if len(y) >= 3 else np.nan
                )

                # Homogeneity of variance
                p_levene = (
                    levene(x, y, center="median").pvalue
                    if len(x) >= 2 and len(y) >= 2
                    else np.nan
                )

                results.append({
                    "Comparison": comparison,
                    "Metric": metric,
                    "Microstate": microstate,
                    "Shapiro_pain": p_shapiro_pain,
                    "Shapiro_control": p_shapiro_control,
                    "Levene_p": p_levene
                })

    distribution_tests = pd.DataFrame(results)

    distribution_tests.to_csv(
        comparison_dir / "temporal_distribution_tests.csv",
        index=False
    )
    group_order = [
        "Cap", "Cap-MC",
        "nCBP", "nCBP-MC",
        "CBPCE", "CBPCE-MC",
        "CBPOE", "CBPOE-MC"
    ]
    # Calculate skewness and percentage of zeros
    distribution_rows = []

    for metric in temporal_metrics:
        for group in group_order:
            for microstate in cluster_names_target:

                values = distribution_df.loc[
                    (distribution_df["Group"] == group) &
                    (distribution_df["Microstate"] == microstate),
                    metric
                ].to_numpy(dtype=float)

                values = values[np.isfinite(values)]

                if len(values) == 0:
                    continue

                distribution_rows.append({
                    "Metric": metric,
                    "Group": group,
                    "Microstate": microstate,
                    "N": len(values),
                    "Skewness": (
                        skew(values, bias=False)
                        if len(values) >= 3 and np.std(values) > 0
                        else np.nan
                    ),
                    "Zero_percent": 100 * np.mean(values == 0)
                })

    distribution_summary = pd.DataFrame(distribution_rows)

    distribution_summary.to_csv(
        comparison_dir  / "temporal_distribution_summary.csv",
        index=False
    )


    # ------------------- Cap vs Cap-MC: Paired difference normality -------------------

    results = []

    cap_df = temporal_long_all.loc[
        temporal_long_all["Group"].isin(["Cap", "Cap-MC"])
    ].copy()

    for metric in temporal_metrics:
        for microstate in cluster_names_target:

            data_ms = cap_df.loc[
                cap_df["Microstate"] == microstate
            ]

            wide = data_ms.pivot(
                index="subject",
                columns="Group",
                values=metric
            )

            wide = wide[["Cap", "Cap-MC"]].dropna()

            differences = (
                wide["Cap"] - wide["Cap-MC"]
            ).to_numpy(dtype=float)

            differences = differences[np.isfinite(differences)]

            results.append({
                "Metric": metric,
                "Microstate": microstate,
                "N_paired": len(differences),
                "Mean_difference": np.mean(differences),
                "Skewness": skew(differences, bias=False),
                "Shapiro_p": shapiro(differences).pvalue
            })

    paired_normality_df = pd.DataFrame(results)


    paired_normality_df.to_csv(
        comparison_dir / "Cap_paired_difference_normality.csv",
        index=False
    )


    # ------------------- Temporal metrics: Clinical residual diagnostics -------------------


    clinical_pairs = {
        "nCBP_vs_nCBP-MC": ["nCBP", "nCBP-MC"],
        "CBPCE_vs_CBPCE-MC": ["CBPCE", "CBPCE-MC"],
        "CBPOE_vs_CBPOE-MC": ["CBPOE", "CBPOE-MC"],
    }

    temporal_anova_df = temporal_long_all.copy()

    residual_results = []

    for comparison, groups in clinical_pairs.items():
        for i, metric in enumerate(temporal_metrics):

            data = temporal_anova_df.loc[
                temporal_anova_df["Group"].isin(groups),
                ["Group", "Microstate", metric]
            ].dropna().copy()

            # Group × Microstate preliminary model
            model = smf.ols(
                "Q('" + metric + "') ~ C(Group) * C(Microstate)",
                data=data
            ).fit()

            residuals = model.resid.to_numpy(dtype=float)
            residuals = residuals[np.isfinite(residuals)]

            shapiro_p = shapiro(residuals).pvalue
            skewness = skew(residuals, bias=False)

            residual_results.append({
                "Comparison": comparison,
                "Metric": metric,
                "N_residuals": len(residuals),
                "Skewness": skewness,
                "Shapiro_p": shapiro_p
            })
            pd.DataFrame({"residual": residuals}).to_csv(
                comparison_dir / f"residuals_{comparison}_{i}.csv", index=False)
    residual_normality_df = pd.DataFrame(residual_results)

    residual_normality_df.to_csv(
        comparison_dir / "clinical_residual_normality.csv",
        index=False
    )


if __name__ == "__main__":
    main()
