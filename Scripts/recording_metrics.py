"""Collect the backfitting results in a consistent recording order."""

import numpy as np
import pandas as pd
from backfit import groupdir
from config import FOLDERS, METADATA, RESULTS, STATES, TEMPORAL, TRANSITIONS, K

QC_FIELDS = [
    "Group",
    "subject",
    "n_samples",
    "n_labeled_samples",
    "n_unlabeled_samples",
    "prop_unlabeled_total",
]


def temporal_profiles(frame):
    """Convert seconds to milliseconds and proportions to percentages for reporting."""
    profiles = []
    for state in STATES:
        profiles.append(
            pd.DataFrame(
                {
                    "Group": frame.Group,
                    "Template": frame.Template,
                    "Microstate": state,
                    "Mean Duration (ms)": frame[f"{state}_meandurs"] * 1000,
                    "Time Coverage (%)": frame[f"{state}_timecov"] * 100,
                    "Occurrence (per s)": frame[f"{state}_occurrences"],
                    "GEV (proportion)": frame[f"{state}_gev"],
                    "Unlabeled (%)": frame.prop_unlabeled_total * 100,
                    "subject": frame.subject,
                }
            )
        )
    return pd.concat(profiles, ignore_index=True)


def transition_summary(group, matrices):
    """Count empty rows separately because a state may have no outgoing transitions."""
    if matrices.shape[1:] != (len(STATES), len(STATES)):
        raise ValueError(f"{group}: unexpected transition shape {matrices.shape}")
    finite = np.isfinite(matrices)
    values = matrices[finite]
    if not values.size:
        raise ValueError(f"{group}: no finite transition probabilities")
    sums = matrices.sum(axis=2)
    zero = np.isclose(sums, 0, atol=1e-6)
    one = np.isclose(sums, 1, atol=1e-6)
    diagonal = np.diagonal(matrices, axis1=1, axis2=2)
    return {
        "Group": group,
        "N_subjects": len(matrices),
        "NaN_values": np.isnan(matrices).sum(),
        "Infinite_values": np.isinf(matrices).sum(),
        "Min_probability": values.min(),
        "Max_probability": values.max(),
        "Zero_rows": zero.sum(),
        "Unexpected_row_sums": (finite.all(axis=2) & ~(one | zero)).sum(),
        "Nonzero_diagonal_values": (
            np.isfinite(diagonal) & ~np.isclose(diagonal, 0, atol=1e-10)
        ).sum(),
    }


def collect():
    profiles, quality, summaries, edges = [], [], [], []
    matrices, subjects = {}, {}
    for group in FOLDERS:
        folder = groupdir(group)
        ids = sorted(
            pd.read_csv(folder / "subject_optimal_k_summary.csv", dtype={"subject": str}).subject
        )
        frames, transitions = [], []
        for subject in ids:
            path = folder / subject
            frame = pd.read_csv(
                path / f"pooled_k{K}_microstate_metrics.csv",
                dtype={"subject": str},
                float_precision="round_trip",
            )
            if (
                len(frame) != 1
                or frame.subject.item() != subject
                or frame.Group.item() != group
                or frame.Template.item() != f"pooled_k{K}"
            ):
                raise ValueError(f"Unexpected recording or template in {path}")
            frames.append(frame)
            transitions.append(np.load(path / f"pooled_k{K}_transition_matrix.npy"))

        wide = pd.concat(frames, ignore_index=True)
        long = temporal_profiles(wide)
        profiles.append(long)
        quality.append(wide[QC_FIELDS])
        wide.to_csv(folder / f"pooled_k{K}_temporal_metrics.csv", index=False)
        long.to_csv(folder / f"pooled_k{K}_temporal_metrics_long.csv", index=False)

        # Retain the IDs in the exact order used to stack the transition matrices.
        matrices[group] = np.stack(transitions)
        subjects[f"subjects_{group}"] = np.asarray(ids, dtype=str)
        summaries.append(transition_summary(group, matrices[group]))
        key = group if group.startswith("eOP") else group.replace("-", "")
        np.save(folder / f"P_{key}_pooled_k{K}.npy", matrices[group])
        for subject, matrix in zip(ids, transitions, strict=True):
            for i, a in enumerate(STATES):
                for j, b in enumerate(STATES):
                    if i != j:
                        edges.append([group, subject, a, b, f"{a}_to_{b}", matrix[i, j]])

    qc = pd.DataFrame(summaries)
    qc.to_csv(RESULTS / "transition_matrix_QC.csv", index=False)
    errors = ["NaN_values", "Infinite_values", "Unexpected_row_sums", "Nonzero_diagonal_values"]
    if (
        qc[errors].to_numpy().any()
        or qc.Min_probability.min() < -1e-10
        or qc.Max_probability.max() > 1 + 1e-10
    ):
        raise ValueError("Invalid transition probabilities. See transition_matrix_QC.csv.")

    temporal = pd.concat(profiles, ignore_index=True)
    temporal.to_csv(TEMPORAL, index=False)
    temporal.to_csv(RESULTS / f"pooled_k{K}_temporal_long_all_groups.csv", index=False)
    pd.concat(quality, ignore_index=True).to_csv(
        RESULTS / f"pooled_k{K}_backfitting_QC_all_groups.csv", index=False
    )
    np.savez(
        RESULTS / "all_transition_matrices.npz",
        **matrices,
        **subjects,
        cluster_names=np.array(STATES),
    )
    columns = ["Group", "subject", "From", "To", "Transition", "TransitionProbability"]
    pd.DataFrame(edges, columns=columns).to_csv(TRANSITIONS, index=False)
    pd.read_csv(METADATA).to_csv(RESULTS / "demographic_data_all_groups.csv", index=False)


if __name__ == "__main__":
    collect()
