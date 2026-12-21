"""Align five-state subject maps to pooled templates for TANOVA."""
import sys
from backfit import OUT as basepath, ROOT as script_dir, ORDERS, GROUPS, groupdir, folder
import argparse
from itertools import combinations
import re
import os
import math
import inspect
import joblib
import hashlib
from joblib import Parallel, delayed
import joblib.parallel
import contextlib
from tqdm.auto import tqdm
from pathlib import Path
from os.path import join as opj
import pandas as pd
import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.colors import TwoSlopeNorm

import seaborn as sns

import mne
from mne import Report

import pycrostates

from pycrostates.preprocessing import extract_gfp_peaks
from pycrostates.io import ChData
from pycrostates.cluster import ModKMeans

from pycrostates.metrics import (
    silhouette_score,
    calinski_harabasz_score,
    dunn_score,
    davies_bouldin_score,
)

from sklearn.preprocessing import normalize

from scipy.stats import rankdata
from scipy.stats import iqr

import pingouin as pg
import statsmodels.formula.api as smf
import statsmodels.api as sm_api
from statsmodels.stats.multitest import multipletests

from copy import deepcopy
from pycrostates.cluster.utils import optimize_order
import scipy.stats as scipy_stats
from scipy.stats import shapiro, levene, skew, f as f_dist
from scipy.optimize import linear_sum_assignment

# Keep console output focused on the group/subject progress bars.
mne.set_log_level("ERROR")

from config import RUN as RUN_ID
N_STATES = 5
STATE_NAMES = list("ABCDE")
cluster_names_target = STATE_NAMES.copy()
microstates = STATE_NAMES.copy()
pooled_dir = folder(RUN_ID)/"microstate_pooled"
comparison_dir = folder(RUN_ID)/"MICROSTATE_COMPARISON_5K"
sensitivity = comparison_dir/"independent_eOP"
sensitivity.mkdir(exist_ok=True)
model_pooled = joblib.load(pooled_dir/"pooled_model_k5_final.joblib")
np.testing.assert_array_equal(model_pooled.cluster_centers_,
        np.load(pooled_dir/"pooled_microstates_k5.npy").T[ORDERS[RUN_ID-1]])
def group_directory(root, group):
    return root/f"microstate_{group}"

INPUT_GROUP_NAMES = {"eOP":"cap","eOP-MC":"capmc"}
subjects_by_group = {g: sorted(pd.read_csv(groupdir(RUN_ID,g)/'subject_optimal_k_summary.csv').subject.astype(str)) for g in GROUPS}


def tanova(comparison_dir):
    MS_ORDER = STATE_NAMES.copy()

    GROUP_TO_FOLDER = {
        "eOP": "eOP", "eOP-MC": "eOP-MC",
        "nCBP": "ncbp", "nCBP-MC": "ncbpmc",
        "CBPCE": "cbp", "CBPCE-MC": "cbpmc",
        "CBPOE": "cbpoe", "CBPOE-MC": "cbpoemc",
    }
    TANOVA_PAIRS = [
        ("eOP", "eOP-MC"),
        ("nCBP", "nCBP-MC"),
        ("CBPCE", "CBPCE-MC"),
        ("CBPOE", "CBPOE-MC"),
    ]
    TANOVA_RUN_DIR = basepath / f"MICROSTATE_{RUN_ID}_run"

    # TANOVA uses the pooled model only to identify corresponding states.
    reference_templates = np.asarray(model_pooled.cluster_centers_, dtype=float)
    reference_channels = list(model_pooled.info["ch_names"])
    if list(model_pooled.cluster_names) != MS_ORDER:
        raise ValueError(f"Pooled reference must have labels {MS_ORDER} in that order")
    if reference_templates.shape != (len(MS_ORDER), len(reference_channels)):
        raise ValueError("Pooled model templates/channels mismatch")
    if len(reference_channels) != len(set(reference_channels)):
        raise ValueError("Duplicate channels in pooled reference")

    def normalize_topography(x):
        """Center and GFP-normalize a single scalp topography."""
        x = np.asarray(x, dtype=float)
        if x.ndim != 1 or not np.isfinite(x).all():
            raise ValueError("Invalid 1D topography")
        x = x - x.mean()
        gfp = np.sqrt(np.mean(x**2))
        if gfp <= 1e-12:
            raise ValueError("Zero/near-zero GFP map")
        return x / gfp

    def normalize_topographies(rows):
        """Normalize an n_maps x n_channels array row-by-row."""
        rows = np.asarray(rows, dtype=float)
        return np.vstack([normalize_topography(row) for row in rows])

    def polarity_invariant_gmd(map_a, map_b):
        """Standard GMD on GFP-normalized maps; sign chosen to minimize GMD."""
        a = normalize_topography(map_a)
        b = normalize_topography(map_b)
        if np.dot(a, b) < 0:
            b = -b
        return float(np.sqrt(np.mean((a - b) ** 2)))

    def match_subject_maps(model_file, common_channels, reference):
        """Load independently fitted maps and assign them to pooled states one-to-one.

        Matching uses abs(Pearson spatial r) and the Hungarian algorithm.
        Polarity is aligned for averaging; map topographies are normalized.
        """
        subject_model = joblib.load(model_file)
        subject_maps = np.asarray(subject_model.cluster_centers_, dtype=float)
        subject_channels = list(subject_model.info["ch_names"])
        if subject_maps.shape != (len(MS_ORDER), len(subject_channels)):
            raise ValueError(f"{model_file}: unexpected shape {subject_maps.shape}")
        if len(subject_channels) != len(set(subject_channels)):
            raise ValueError(f"{model_file}: duplicate subject channels")
        missing = sorted(set(common_channels) - set(subject_channels))
        if missing:
            raise ValueError(f"{model_file}: missing shared channels {missing}")

        # Use identical physical electrodes and ordering in all maps.
        subject_maps = subject_maps[:, [subject_channels.index(c) for c in common_channels]]
        normalized_subject = normalize_topographies(subject_maps)
        normalized_reference = normalize_topographies(reference)

        # Each reference class receives one distinct subject cluster.
        subject_inst = deepcopy(model_pooled)
        reference_inst = deepcopy(model_pooled)

        subject_inst._cluster_centers_ = normalized_subject.copy()
        reference_inst._cluster_centers_ = normalized_reference.copy()

        order = optimize_order(
            inst=subject_inst,
            template_inst=reference_inst
        )

        correlations = (
            normalized_reference @ normalized_subject.T
        ) / len(common_channels)

        matched = np.empty_like(normalized_reference)
        match_records = []

        for i, j in enumerate(order):
            signed_r = float(correlations[i, j])

            matched[i] = normalized_subject[j] * (
                -1 if signed_r < 0 else 1
            )

            match_records.append({
                "Microstate": MS_ORDER[i],
                "Original_subject_cluster_index": int(j),
                "Signed_r": signed_r,
                "Abs_r": abs(signed_r),
            })

        return matched, match_records

    # LOAD ALL INCLUDED SUBJECTS' INDEPENDENTLY CLUSTERED MAPS
    cluster_maps_by_group = {}
    match_qc_records = []
    for group_name, group_folder in GROUP_TO_FOLDER.items():
        group_maps = []
        subject_ids = list(subjects_by_group[group_name])
        if len(subject_ids) != len(set(subject_ids)):
            raise ValueError(f"Duplicate subject IDs: {group_name}")
        for subject_id in tqdm(subject_ids, desc=f"Independent maps: {group_name}", unit="subject"):
            model_file = (group_directory(TANOVA_RUN_DIR, group_folder) /
                          subject_id / f"{subject_id}_model_k{N_STATES}.joblib")
            if not model_file.is_file():
                raise FileNotFoundError(f"Required subject k={N_STATES} model missing: {model_file}")
            matched, records = match_subject_maps(
                model_file, reference_channels, reference_templates
            )
            group_maps.append(matched)
            for rec in records:
                match_qc_records.append({"Group": group_name, "subject": subject_id, **rec})

        cluster_maps_by_group[group_name] = np.stack(group_maps, axis=0)

    # All groups have arrays (n_subjects, clusters, channels).
    match_qc_df = pd.DataFrame(match_qc_records)
    match_qc_df.to_csv( comparison_dir / f"subject_k{N_STATES}_to_pooled_matching_QC.csv", index=False)

    # Save arrays with unambiguous subject order and channel order.
    np.savez_compressed(
         comparison_dir / f"independent_subject_k{N_STATES}_maps_for_TANOVA.npz",
        **{f"maps_{g}": v for g, v in cluster_maps_by_group.items()},
        **{f"subjects_{g}": np.asarray(subjects_by_group[g], dtype=str)
           for g in GROUP_TO_FOLDER},
        microstates=np.asarray(MS_ORDER),
        channels=np.asarray(reference_channels),
    )

    # PERMUTATION GMD: paired (eOP), independent (clinical)


tanova(comparison_dir)
