"""Summarize participants, pooled maps and unlabeled EEG samples by group."""

from config import FOLDERS, K, PUBLIC, RESULTS, RUN_DIR
from functions.records import read


def main():
    maps = read(RUN_DIR / "microstate_pooled" / "pooled_input_summary.csv")
    group_names = {folder: group for group, folder in FOLDERS.items()}
    maps["Group"] = maps["group"].replace(group_names)

    recordings = read(RESULTS / f"pooled_k{K}_backfitting_QC_all_groups.csv")
    recordings["unlabeled_pct"] = 100 * recordings["prop_unlabeled_total"]
    summary = recordings.groupby("Group").agg(
        participants=("subject", "nunique"),
        unlabeled_mean_pct=("unlabeled_pct", "mean"),
        unlabeled_sd_pct=("unlabeled_pct", "std"),
        unlabeled_min_pct=("unlabeled_pct", "min"),
        unlabeled_max_pct=("unlabeled_pct", "max"),
    )
    summary.insert(1, "pooled_maps", maps.set_index("Group")["n_maps"])
    if summary["pooled_maps"].isna().any():
        raise ValueError("Group labels differ between pooled maps and backfitting.")
    summary.to_csv(PUBLIC / "study_summary.csv")


if __name__ == "__main__":
    main()
