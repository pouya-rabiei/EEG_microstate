"""Backfit a single pooled template to every recording."""

import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import joblib
import mne
import numpy as np
import pandas as pd
from config import FOLDERS as GROUPS
from config import JOBS, PREP, RUN_DIR, STATES, K
from pycrostates.cluster._base import _BaseCluster, _corr_vectors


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


def groupdir(group):
    key = group if group.startswith("eOP") else GROUPS[group]
    return RUN_DIR / f"microstate_{key}"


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
    path = PREP / f"preprocess_{GROUPS[g]}" / subject / f"{subject}_clean_raw.fif"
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
    for g in GROUPS:
        ids = pd.read_csv(
            groupdir(g) / "subject_optimal_k_summary.csv", dtype={"subject": str}
        ).subject
        if ids.duplicated().any():
            raise ValueError(f"Duplicate subjects in {g}")
        items.extend((g, sub) for sub in sorted(ids))
    return items


if __name__ == "__main__":
    start = time.time()
    batch = jobs()
    print(len(batch), "recordings", flush=True)
    with ProcessPoolExecutor(max_workers=JOBS, initializer=initialize) as ex:
        tasks = [ex.submit(backfit, g, sub) for g, sub in batch]
        for j, task in enumerate(as_completed(tasks), 1):
            task.result()
            if j % 10 == 0 or j == len(batch):
                print(j, len(batch), round(time.time() - start, 1), flush=True)
    print("Complete")
