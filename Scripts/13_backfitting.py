"""Backfit a single pooled template to every recording."""

import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import joblib
import mne
import numpy as np
import pandas as pd
from pycrostates.cluster._base import _BaseCluster, _corr_vectors

from config import (
    FOLDERS,
    JOBS,
    METADATA,
    PREP,
    RESULTS,
    RUN_DIR,
    STATES,
    TEMPORAL,
    TRANSITIONS,
    K,
)


def reject_short_segments(segmentation, data, min_segment_length):
    """Merge short segments without rescanning completed runs."""
    # Every completed run on the left is already valid (or unlabeled/edge).
    # It can only grow when a short segment is absorbed, so never rescan it.
    s = segmentation
    n = len(s)
    if n < 3:
        return s
    corr = np.abs(_corr_vectors(data[:, :-1], data[:, 1:]))
    start = 0
    while start < n:
        end = start + 1
        while end < n and s[end] == s[start]:
            end += 1
        if end == n:
            break
        if start == 0 or s[start] == -1 or end - start >= min_segment_length:
            start = end
            continue
        left, right = start, end - 1
        while left <= right:
            lc, rc = corr[left - 1], corr[right]
            if abs(lc - rc) < 2e-8:
                # Resolve ties using exactly the original scalar reductions.
                lc = abs(_corr_vectors(data[:, left - 1], data[:, left]))
                rc = abs(_corr_vectors(data[:, right], data[:, right + 1]))
            if abs(rc - lc) <= 1e-8:
                if left < right:
                    s[right] = s[right + 1]
                    right -= 1
                s[left] = s[left - 1]
                left += 1
            elif lc < rc:
                s[right] = s[right + 1]
                right -= 1
            else:
                s[left] = s[left - 1]
                left += 1
        # The run on the right can have grown on its left side or merged.
        if s[end] == s[start - 1]:
            while end < n and s[end] == s[start - 1]:
                end += 1
            start = end
        else:
            start = left
    return s


from config import groupdir


def initialize():
    """Load the shared template once per worker."""
    global model
    mne.set_log_level("ERROR")
    pooled = RUN_DIR / "microstate_pooled"
    model = joblib.load(pooled / f"pooled_model_k{K}_final.joblib")
    if list(model.cluster_names) != STATES:
        raise ValueError("Pooled model labels do not match the selected states.")
    _BaseCluster._reject_short_segments = staticmethod(reject_short_segments)


def prepare_recording(raw, channels):
    """Use the same ordered EEG channels and sampling rate for all templates."""
    raw.pick_types(eeg=True)
    raw.pick(channels)
    if raw.ch_names != channels:
        raise ValueError("Recording channels do not match the pooled template.")
    raw.set_eeg_reference(ref_channels="average", projection=False, verbose="ERROR")
    raw.filter(l_freq=None, h_freq=40, verbose="ERROR")
    raw.resample(sfreq=125, verbose="ERROR")


def predict(model, raw):
    """Keep smoothing and rejection settings identical across model orders."""
    return model.predict(
        raw,
        min_corr=0.5,
        factor=5,
        half_window_size=3,
        min_segment_length=5,
        reject_by_annotation=True,
        reject_edges=True,
    )


def backfit(g, subject):
    path = PREP / f"preprocess_{FOLDERS[g]}" / subject / f"{subject}_clean_raw.fif"
    with mne.io.read_raw_fif(path, preload=True, verbose="ERROR") as raw:
        prepare_recording(raw, model.info["ch_names"])
        seg = predict(model, raw)
        labs = np.asarray(seg.labels)
        n, u = len(labs), int(np.sum(labs == -1))
        metrics = seg.compute_parameters()
        metrics.update(
            subject=subject,
            Group=g,
            Template=f"pooled_k{K}",
            prop_unlabeled_total=u / n,
            n_samples=n,
            n_labeled_samples=n - u,
            n_unlabeled_samples=u,
        )
        frame = pd.DataFrame([metrics])
        matrix = seg.compute_transition_matrix(stat="probability", ignore_repetitions=True)
        assert matrix.shape == (K, K) and np.isfinite(matrix).all()
        path = groupdir(g) / subject
        m = path / f"pooled_k{K}_microstate_metrics.csv"
        t = path / f"pooled_k{K}_transition_matrix.npy"
        frame.to_csv(m, index=False)
        np.save(t, matrix)


def jobs():
    items = []
    for g in FOLDERS:
        ids = pd.read_csv(
            groupdir(g) / "subject_optimal_k_summary.csv", dtype={"subject": str}
        ).subject
        if ids.duplicated().any():
            raise ValueError(f"Duplicate subjects in {g}")
        items.extend((g, sub) for sub in sorted(ids))
    return items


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


def main():
    start = time.time()
    batch = jobs()
    print(len(batch), "recordings", flush=True)
    with ProcessPoolExecutor(max_workers=JOBS, initializer=initialize) as ex:
        tasks = [ex.submit(backfit, g, sub) for g, sub in batch]
        for j, task in enumerate(as_completed(tasks), 1):
            task.result()
            if j % 10 == 0 or j == len(batch):
                print(j, len(batch), round(time.time() - start, 1), flush=True)
    collect()
    print("Backfitting complete.")


if __name__ == "__main__":
    main()
