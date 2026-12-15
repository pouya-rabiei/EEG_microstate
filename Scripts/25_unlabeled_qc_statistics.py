"""Compare pooled EEG segmentation labeled/unlabeled fractions between groups.

Inputs produced by Scripts/11_backfitting.py (preferred order):
  1. pooled_k6_backfitting_QC_all_groups.csv (one row per recording)
  2. pooled_k6_temporal_long_all_groups.csv (six rows per recording)
"""
from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import ttest_rel, ttest_ind
from statsmodels.stats.multitest import multipletests

COMPARISONS = (
    ("eOP vs eOP-MC", "Cap", "Cap-MC", True),
    ("nCBP vs nCBP-MC", "nCBP", "nCBP-MC", False),
    ("CBPEC vs CBPEC-MC", "CBPCE", "CBPCE-MC", False),
    ("CBPEO vs CBPEO-MC", "CBPOE", "CBPOE-MC", False),
)

def load_recording_qc(input_file: Path) -> pd.DataFrame:
    raw = pd.read_csv(input_file)
    required = {"Group", "subject"}
    if not required.issubset(raw.columns):
        raise ValueError(f"Missing columns: {sorted(required - set(raw.columns))}")

    work = raw.copy()
    work["Group"] = work["Group"].astype("string").str.strip()
    work["subject"] = work["subject"].astype("string").str.strip()
    if work[["Group", "subject"]].isna().any().any():
        raise ValueError("Missing Group or subject value")

    # Prefer exact counts if QC export contains them; otherwise use the
    # percentages already calculated during backfitting.
    count_cols = {"n_samples", "n_unlabeled_samples"}
    if count_cols.issubset(work.columns):
        total = pd.to_numeric(work["n_samples"], errors="raise")
        unlabeled = pd.to_numeric(work["n_unlabeled_samples"], errors="raise")
        if not (np.isfinite(total).all() and np.isfinite(unlabeled).all()):
            raise ValueError("Missing or non-finite sample counts")
        if (total <= 0).any() or (unlabeled < 0).any() or (unlabeled > total).any():
            raise ValueError("Invalid segmentation sample counts")
        work["Unlabeled (%)"] = 100.0 * unlabeled / total
        work["Labeled (%)"] = 100.0 - work["Unlabeled (%)"]
        if "n_labeled_samples" in work:
            labeled = pd.to_numeric(work["n_labeled_samples"], errors="raise")
            if not np.allclose(labeled + unlabeled, total):
                raise ValueError("Labeled + unlabeled sample counts do not equal total")
    elif "prop_unlabeled_total" in work:
        prop = pd.to_numeric(work["prop_unlabeled_total"], errors="raise")
        work["Unlabeled (%)"] = 100.0 * prop
        work["Labeled (%)"] = 100.0 - work["Unlabeled (%)"]
    elif "Unlabeled (%)" in work:
        work["Unlabeled (%)"] = pd.to_numeric(work["Unlabeled (%)"], errors="raise")
        work["Labeled (%)"] = 100.0 - work["Unlabeled (%)"]
    else:
        raise ValueError("Input must contain sample counts, prop_unlabeled_total, or Unlabeled (%)")

    if not np.isfinite(work["Unlabeled (%)"].to_numpy(dtype=float)).all():
        raise ValueError("Non-finite unlabeled percentages")
    if not work["Unlabeled (%)"].between(0, 100).all():
        raise ValueError("Unlabeled percentages outside [0,100]")
    if "Template" in work.columns and not work["Template"].eq("pooled_k6").all():
        raise ValueError("Expected only pooled_k6 template results")

    # The temporal long file repeats recording-level QC once per microstate.
    # This prevents pseudoreplication from those repeated A–F rows.
    if work.duplicated(["Group", "subject"]).any():
        spread = work.groupby(["Group", "subject"])["Unlabeled (%)"].agg(lambda s: s.max()-s.min())
        if (spread > 1e-9).any():
            raise ValueError("Inconsistent unlabeled percentages within a recording")
        if "Microstate" in work.columns:
            counts = work.groupby(["Group", "subject"])["Microstate"].nunique()
            if not counts.eq(6).all() or set(work["Microstate"].dropna()) != set("ABCDEF"):
                raise ValueError("Expected exactly six microstate rows A–F per recording")
        else:
            raise ValueError("Duplicate recording rows in QC input")

    out = work.drop_duplicates(["Group", "subject"])[["Group", "subject", "Labeled (%)", "Unlabeled (%)"]].copy()
    return out.sort_values(["Group", "subject"]).reset_index(drop=True)


def compare_groups(recordings: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    observed_groups = set(recordings["Group"].astype(str))
    expected_groups = {g for _, pain, control, _ in COMPARISONS for g in (pain, control)}
    if observed_groups != expected_groups:
        raise ValueError(f"Group mismatch: missing={sorted(expected_groups-observed_groups)}, extra={sorted(observed_groups-expected_groups)}")

    rows, unmatched = [], []
    for title, pain_group, control_group, paired in COMPARISONS:
        x = recordings.loc[recordings["Group"].eq(pain_group)].set_index("subject")["Unlabeled (%)"]
        y = recordings.loc[recordings["Group"].eq(control_group)].set_index("subject")["Unlabeled (%)"]
        if min(len(x), len(y)) < 2:
            raise ValueError(f"Not enough recordings for {title}")
        if paired:
            common = x.index.intersection(y.index)
            if len(common) < 2:
                raise ValueError("Not enough matched eOP participants for a paired test")
            for sid in x.index.difference(y.index):
                unmatched.append({"Group": pain_group, "subject": sid})
            for sid in y.index.difference(x.index):
                unmatched.append({"Group": control_group, "subject": sid})
            stat, p = ttest_rel(x.loc[common].to_numpy(float), y.loc[common].to_numpy(float))
            test = "Paired t-test"
            n_matched = len(common)
        else:
            stat, p = ttest_ind(x.to_numpy(float), y.to_numpy(float), equal_var=False)
            test = "Welch independent t-test"
            n_matched = np.nan
        rows.append({
            "Comparison": title,
            "Test": test,
            "n_pain": len(x), "n_control": len(y), "n_paired": n_matched,
            "Pain mean (%)": x.mean(), "Pain SD (%)": x.std(ddof=1),
            "Control mean (%)": y.mean(), "Control SD (%)": y.std(ddof=1),
            "Mean difference pain-control (pp)": x.mean()-y.mean(),
            "t": float(stat), "p_raw": float(p),
        })
    result = pd.DataFrame(rows)
    if not np.isfinite(result["p_raw"].to_numpy(dtype=float)).all():
        raise ValueError("Undefined QC p-value; check variance and sample size")
    result["p_FDR_BH_4_comparisons"] = multipletests(result["p_raw"], method="fdr_bh")[1]
    result["Significant_FDR_0.05"] = result["p_FDR_BH_4_comparisons"] < 0.05
    unmatched_df = pd.DataFrame(unmatched, columns=["Group", "subject"])
    return result, unmatched_df

def main() -> None:
    parser = argparse.ArgumentParser(description="Compare unlabeled EEG (%) across pain/control pairs")
    parser.add_argument("--input", type=Path, default=None, help="CSV from Scripts/11_backfitting.py")
    parser.add_argument("--output", type=Path, default=None, help="Directory for QC result CSV files")
    args = parser.parse_args()
    results_dir = Path.cwd() / "MICROSTATE_1_run" / "MICROSTATE_COMPARISON_6K"
    input_path = args.input
    if input_path is None:
        for filename in ("pooled_k6_backfitting_QC_all_groups.csv", "pooled_k6_temporal_long_all_groups.csv"):
            candidate = results_dir / filename
            if candidate.is_file():
                input_path = candidate
                break
    if input_path is None or not input_path.is_file():
        raise FileNotFoundError(f"Cannot find backfitting QC input. Provide --input path/to/file.csv (default results dir: {results_dir})")
    output_path = args.output if args.output is not None else results_dir
    output_path.mkdir(parents=True, exist_ok=True)
    recordings = load_recording_qc(input_path)
    comparisons, unmatched = compare_groups(recordings)
    recordings.to_csv(output_path / "Unlabeled_QC_subject_values.csv", index=False)
    comparisons.to_csv(output_path / "Unlabeled_QC_pain_control_comparisons.csv", index=False)
    unmatched.to_csv(output_path / "Unlabeled_QC_unmatched_paired_IDs.csv", index=False)
    print(f"Input: {input_path}")
    print(comparisons.to_string(index=False, float_format=lambda n: f"{n:.5f}"))
    print(f"Outputs: {output_path}")
    if len(unmatched):
        print("WARNING: Unmatched paired IDs were saved for review")


if __name__ == "__main__":
    main()
