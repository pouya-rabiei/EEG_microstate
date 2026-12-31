"""Fit a new dataset from clean, continuous EEG files listed in a manifest."""

from collections import defaultdict
from pathlib import Path

import mne
import numpy as np
import pandas as pd
from pycrostates.cluster import ModKMeans
from pycrostates.io import ChData
from pycrostates.preprocessing import extract_gfp_peaks
from scipy.optimize import linear_sum_assignment

from functions.clustering import select_k_by_gev_elbow
from config import (
    FOLDERS,
    METRICS,
    OPTIONS,
    RESULTS,
    STATES,
    TEMPORAL,
    TRANSITIONS,
    K,
    input_path,
)
from functions.records import read


def load(path, channels=None):
    raw = mne.io.read_raw(path, preload=True, verbose="ERROR")
    if raw.info["sfreq"] <= 80:
        raw.close()
        raise ValueError("The 40 Hz low-pass filter requires a sampling rate above 80 Hz.")
    raw.pick("eeg", exclude="bads")
    if channels is not None:
        if set(raw.ch_names) != set(channels):
            raise ValueError(f"Use the same clean EEG channels across recordings. Check {path}.")
        raw.reorder_channels(channels)
    raw.set_eeg_reference("average", projection=False, verbose="ERROR")
    raw.filter(None, 40, verbose="ERROR")
    return raw.resample(125, verbose="ERROR")


def fit(data, info, k, seed):
    model = ModKMeans(n_clusters=k, n_init=100, max_iter=1000, tol=1e-6, random_state=seed)
    model.fit(ChData(data, info), n_jobs=1)
    return model


def normalize(x):
    return (x - x.mean(1, keepdims=True)) / x.std(1, keepdims=True)


def align(reference, maps):
    reference, maps = normalize(reference), normalize(maps)
    r = reference @ maps.T / maps.shape[1]
    rows, order = linear_sum_assignment(-abs(r))
    signs = np.where(r[rows, order] < 0, -1, 1)
    return maps[order] * signs[:, None]


def extract():
    manifest = input_path("recordings")
    records = read(manifest)[["Group", "subject", "file"]]
    if records.isna().any().any() or records.duplicated(["Group", "subject"]).any():
        raise ValueError("Use a unique group and subject for every recording.")
    if set(records.Group) != set(FOLDERS):
        raise ValueError("Recording groups must match the comparisons.")
    seed = int(OPTIONS.get("seed", 42))
    order = OPTIONS.get("order", list(range(K)))
    if sorted(order) != list(range(K)):
        raise ValueError("Specify each zero-based pooled index once.")
    channels = None
    selected, individual, paths = [], [], []
    for row in records.itertuples(index=False):
        path = manifest.parent / Path(row.file).expanduser()
        paths.append(path)
        with load(path, channels) as raw:
            channels, info = raw.ch_names.copy(), raw.info.copy()
            peaks = extract_gfp_peaks(
                raw, min_peak_distance=2, reject_by_annotation=True
            ).get_data()
        rng = np.random.default_rng(seed)
        peaks = peaks[:, rng.choice(peaks.shape[1], min(1000, peaks.shape[1]), replace=False)]
        fits = {k: fit(peaks, info, k, seed) for k in range(3, max(8, K) + 1)}
        gev = pd.DataFrame([(k, model.GEV_) for k, model in fits.items()], columns=["k", "GEV"])
        best, _ = select_k_by_gev_elbow(gev)
        selected.append(fits[best].cluster_centers_.copy())
        individual.append(fits[K].cluster_centers_.copy())

    pooled = fit(np.vstack(selected).T, info, K, seed)
    original = pooled.cluster_centers_.copy()
    pooled.reorder_clusters(order=order)
    pooled.rename_clusters(new_names=STATES)
    reference = pooled.cluster_centers_
    group_maps = []
    for group in FOLDERS:
        inputs = [x for x, g in zip(selected, records.Group) if g == group]
        model = fit(np.vstack(inputs).T, info, K, seed)
        group_maps.append(align(reference, model.cluster_centers_))
    np.savez_compressed(
        RESULTS / "templates.npz",
        original=original,
        pooled=reference,
        channels=channels,
        states=STATES,
        groups=list(FOLDERS),
        maps=group_maps,
    )

    rows, edges = [], []
    bank = defaultdict(list)
    for record, path, maps in zip(records.itertuples(index=False), paths, individual):
        with load(path, channels) as raw:
            seg = pooled.predict(
                raw,
                min_corr=0.5,
                factor=5,
                half_window_size=3,
                min_segment_length=5,
                reject_by_annotation=True,
                reject_edges=True,
            )
            metrics = seg.compute_parameters()
            matrix = seg.compute_transition_matrix(stat="probability", ignore_repetitions=True)
        group, subject = record.Group, record.subject
        bank["subjects_" + group].append(subject)
        bank["maps_" + group].append(align(reference, maps))
        for i, a in enumerate(STATES):
            values = [
                metrics[a + "_" + field] * scale
                for field, scale in [
                    ("gev", 1),
                    ("meandurs", 1000),
                    ("occurrences", 1),
                    ("timecov", 100),
                ]
            ]
            rows.append([group, subject, a, *values])
            for j, b in enumerate(STATES):
                if i != j:
                    edges.append([group, subject, a, b, matrix[i, j]])
    np.savez_compressed(RESULTS / "maps.npz", **bank, microstates=STATES, channels=channels)
    pd.DataFrame(rows, columns=["Group", "subject", "Microstate", *METRICS]).to_csv(
        TEMPORAL, index=False
    )
    pd.DataFrame(edges, columns=["Group", "subject", "From", "To", "TransitionProbability"]).to_csv(
        TRANSITIONS, index=False
    )
