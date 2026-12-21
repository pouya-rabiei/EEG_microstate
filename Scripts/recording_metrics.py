"""Collect five-state temporal measures, transition probabilities and recording QC."""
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


def collect():
    # Read losslessly the per-recording results produced by backfit.py.
    all_long, all_P, backfit_qc, P_by_group = [], [], [], {}
    template_type = "pooled_k5"
    for group_name, sub_ids in subjects_by_group.items():
        temporal_all, P_list = [], []
        derivpath_group = groupdir(RUN_ID,group_name)
        for sub_id in sub_ids:
            sub_out = derivpath_group/sub_id
            frame = pd.read_csv(sub_out/'pooled_k5_microstate_metrics.csv',float_precision="round_trip")
            assert len(frame)==1 and frame.subject.item()==sub_id and frame.Group.item()==group_name
            assert frame.Template.item()==template_type
            temporal_all.append(frame)
            backfit_qc.append(frame.iloc[0][["Group","subject","n_samples","n_labeled_samples",
                                             "n_unlabeled_samples","prop_unlabeled_total"]].to_dict())
            P_list.append(np.load(sub_out/'pooled_k5_transition_matrix.npy'))
        # Save group-level temporal metrics
        temporal_df = pd.concat(
            temporal_all,
            ignore_index=True
        )

        temporal_df.to_csv(
            opj(
                derivpath_group,
                f"pooled_k{N_STATES}_temporal_metrics.csv"
            ),
            index=False
        )

        # Convert to long format
        long_df = []

        for name in cluster_names_target:

            cols_needed = [
                f"{name}_meandurs",
                f"{name}_timecov",
                f"{name}_occurrences",
                f"{name}_gev",
                f"{name}_mean_corr",
                "subject",
                "prop_unlabeled_total",
            ]

            missing_cols = [
                col for col in cols_needed
                if col not in temporal_df.columns
            ]

            if missing_cols:
                raise KeyError(
                    f"{group_name}, {name}: "
                    f"Missing columns: {missing_cols}"
                )

            sub = temporal_df[cols_needed].copy()

            sub["Mean Duration (ms)"] = (
                sub[f"{name}_meandurs"] * 1000.0
            )

            sub["Time Coverage (%)"] = (
                sub[f"{name}_timecov"] * 100.0
            )

            sub["Occurrence (per s)"] = (
                sub[f"{name}_occurrences"]
            )

            sub["GEV (proportion)"] = (
                sub[f"{name}_gev"]
            )

            sub["Unlabeled (%)"] = (
                sub["prop_unlabeled_total"] * 100.0
            )

            sub["Microstate"] = name
            sub["Group"] = group_name
            sub["Template"] = template_type

            sub = sub[
                [
                    "Group",
                    "Template",
                    "Microstate",
                    "Mean Duration (ms)",
                    "Time Coverage (%)",
                    "Occurrence (per s)",
                    "GEV (proportion)",
                    "Unlabeled (%)",
                    "subject",
                ]
            ]

            long_df.append(sub)

        temporal_long_group = pd.concat(
            long_df,
            ignore_index=True
        )

        temporal_long_group.to_csv(
            opj(
                derivpath_group,
                f"pooled_k{N_STATES}_temporal_metrics_long.csv"
            ),
            index=False
        )

        # Save transition matrices
        P_array = np.stack(P_list, axis=0)

        all_long.append(temporal_long_group)
        all_P.append(P_array)

        P_by_group[group_name] = P_array

        p_filename = (
            f"P_{group_name if group_name in INPUT_GROUP_NAMES else group_name.replace('-', '')}_pooled_k{N_STATES}.npy"
        )

        np.save(
            opj(derivpath_group, p_filename),
            P_array
        )

    # Save combined outputs
    temporal_long_all = pd.concat(
        all_long,
        ignore_index=True
    )

    temporal_long_all.to_csv(
        opj(
            comparison_dir,
            f"pooled_k{N_STATES}_temporal_long_all_groups.csv"
        ),
        index=False
    )

    backfit_qc_df = pd.DataFrame(backfit_qc)

    backfit_qc_df.to_csv(
        opj(
            comparison_dir,
            f"pooled_k{N_STATES}_backfitting_QC_all_groups.csv"
        ),
        index=False
    )

    for group_name, P in P_by_group.items():
        pass

    for group_name, subs in subjects_by_group.items():
        pass

    # -------------- Transition probability matrices: quality control and saving -------------------
    group_order = [
        "eOP", "eOP-MC",
        "nCBP", "nCBP-MC",
        "CBPCE", "CBPCE-MC",
        "CBPOE", "CBPOE-MC"
    ]

    comparison_pairs = [
        ("eOP", "eOP-MC"),
        ("nCBP", "nCBP-MC"),
        ("CBPCE", "CBPCE-MC"),
        ("CBPOE", "CBPOE-MC")
    ]

    microstates = STATE_NAMES.copy()

    assert list(cluster_names_target) == microstates

    # VALIDATE TRANSITION MATRICES
    transition_qc = []

    for group_name in group_order:

        if group_name not in P_by_group:
            raise KeyError(
                f"Missing transition matrices for {group_name}"
            )

        P = np.asarray(P_by_group[group_name], dtype=float)

        # Check dimensions
        if P.ndim != 3 or P.shape[1:] != (N_STATES, N_STATES):
            raise ValueError(
                f"{group_name}: unexpected shape {P.shape}"
            )

        # Check subject numbers
        n_subjects = len(subjects_by_group[group_name])

        if P.shape[0] != n_subjects:
            raise ValueError(
                f"{group_name}: transition matrices={P.shape[0]}, "
                f"subjects={n_subjects}"
            )

        # Missing and infinite values
        n_nan = int(np.isnan(P).sum())
        n_inf = int(np.isinf(P).sum())

        # Check probabilities
        finite_values = P[np.isfinite(P)]

        if finite_values.size == 0:
            raise ValueError(
                f"{group_name}: no finite transition probabilities"
            )

        min_probability = float(np.min(finite_values))
        max_probability = float(np.max(finite_values))

        # Check row sums
        row_sums = np.sum(P, axis=2)

        # Only rows with finite entries can be assessed
        valid_rows = np.isfinite(P).all(axis=2)

        # A row without outgoing transitions may contain zeros.
        row_sum_one = np.isclose(
            row_sums, 1.0, atol=1e-6
        )

        row_sum_zero = np.isclose(
            row_sums, 0.0, atol=1e-6
        )

        unexpected_rows = (
            valid_rows
            & ~(row_sum_one | row_sum_zero)
        )

        n_zero_rows = int(
            np.sum(valid_rows & row_sum_zero)
        )

        n_unexpected_rows = int(
            np.sum(unexpected_rows)
        )

        # Diagonal transitions should normally be zero
        # when ignore_repetitions=True.
        diagonal = np.diagonal(
            P, axis1=1, axis2=2
        )

        n_nonzero_diagonal = int(
            np.sum(
                np.isfinite(diagonal)
                & ~np.isclose(diagonal, 0.0, atol=1e-10)
            )
        )

        transition_qc.append({

            "Group": group_name,
            "N_subjects": n_subjects,

            "NaN_values": n_nan,
            "Infinite_values": n_inf,

            "Min_probability": min_probability,
            "Max_probability": max_probability,

            "Zero_rows": n_zero_rows,
            "Unexpected_row_sums": n_unexpected_rows,

            "Nonzero_diagonal_values": n_nonzero_diagonal
        })

    # Save QC results
    transition_qc_df = pd.DataFrame(transition_qc)

    transition_qc_df.to_csv(
        opj(comparison_dir, "transition_matrix_QC.csv"),
        index=False
    )

    # Stop if invalid probabilities are detected.
    # Zero rows are reported separately because they can occur
    # when a microstate has no observed outgoing transitions.
    qc_failed = (
        (transition_qc_df["NaN_values"] > 0)
        | (transition_qc_df["Infinite_values"] > 0)
        | (transition_qc_df["Min_probability"] < -1e-10)
        | (transition_qc_df["Max_probability"] > 1 + 1e-10)
        | (transition_qc_df["Unexpected_row_sums"] > 0)
        | (transition_qc_df["Nonzero_diagonal_values"] > 0)
    )

    if qc_failed.any():
        raise ValueError(
            "Transition matrix QC failed. "
            "Inspect transition_matrix_QC.csv before proceeding."
        )

    # SAVE SUBJECT-LEVEL TRANSITION MATRICES
    # Preserve group-specific subject order.
    transition_subjects = {
        f"subjects_{group_name}": np.asarray(
            subjects_by_group[group_name],
            dtype=str
        )
        for group_name in group_order
    }

    np.savez(
        opj(comparison_dir, "all_transition_matrices.npz"),
        **P_by_group,
        **transition_subjects,
        cluster_names=np.array(cluster_names_target)
    )

    return temporal_long_all,P_by_group


long,matrices=collect()
long.to_csv(comparison_dir/'temporal_long_all_for_stats.csv',index=False)
rows=[]
for g,ids in subjects_by_group.items():
    for subject,matrix in zip(ids,matrices[g]):
        for i,a in enumerate(STATE_NAMES):
            for j,b in enumerate(STATE_NAMES):
                if i!=j:rows.append([g,subject,a,b,a+'_to_'+b,matrix[i,j]])
pd.DataFrame(rows,columns='Group subject From To Transition TransitionProbability'.split()).to_csv(comparison_dir/'transition_probability_long.csv',index=False)
from config import METADATA
pd.read_csv(METADATA).to_csv(comparison_dir/'demographic_data_all_groups.csv',index=False)
