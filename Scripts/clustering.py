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

# %%
def _fit_microstate_seed(ch_data, X_ref, k, seed):
    """Fit one ModKMeans seed and compute its quality metrics. Module-level so joblib can pickle it for multiprocessing."""
    model = ModKMeans(
        n_clusters=k,
        n_init=100,
        tol=1e-6,
        max_iter=1000,
        random_state=seed
    )

    model.fit(ch_data, n_jobs=1)

    centers = model.cluster_centers_.T

    X_norm = np.linalg.norm(X_ref, axis=0, keepdims=True)
    C_norm = np.linalg.norm(centers, axis=0, keepdims=True)

    Xn = X_ref / np.maximum(X_norm, np.finfo(float).eps)
    Cn = centers / np.maximum(C_norm, np.finfo(float).eps)

    corr_matrix = np.abs(Cn.T @ Xn)

    labels = np.argmax(corr_matrix, axis=0)
    max_corr = corr_matrix[labels, np.arange(corr_matrix.shape[1])]
    labels[max_corr < 0.5] = -1

    return {
        "Seed": seed,
        "GEV": model.GEV_,
        "Silhouette": silhouette_score(model),
        "Calinski-Harabasz": calinski_harabasz_score(model),
        "Dunn": dunn_score(model),
        "Davies-Bouldin": davies_bouldin_score(model),
        "model": model
    }

@contextlib.contextmanager
def tqdm_joblib(tqdm_object):
    """Report joblib.Parallel completion progress into a tqdm bar (jobs finish out of order across workers, so this hooks joblib's completion callback rather than the dispatch generator)."""
    class TqdmBatchCompletionCallback(joblib.parallel.BatchCompletionCallBack):
        def __call__(self, *args, **kwargs):
            tqdm_object.update(n=self.batch_size)
            return super().__call__(*args, **kwargs)

    old_callback = joblib.parallel.BatchCompletionCallBack
    joblib.parallel.BatchCompletionCallBack = TqdmBatchCompletionCallback
    try:
        yield tqdm_object
    finally:
        joblib.parallel.BatchCompletionCallBack = old_callback
        tqdm_object.close()

# %%
# Quality metrics for cluster selection
def select_k_by_gev_elbow(gev_df, threshold=0.05):
    """Keep k when GEV at k+1 improves by less than threshold relative to k."""
    df = gev_df[["k", "GEV"]].sort_values("k").reset_index(drop=True).copy()
    if (df.empty or not np.all(np.diff(df["k"]) == 1)
            or not np.isfinite(df["GEV"]).all() or (df["GEV"] <= 0).any()):
        raise ValueError("Expected positive finite GEV for consecutive, unique k values")
    df["GEV_next"] = df["GEV"].shift(-1)
    gain = df["GEV"].pct_change(fill_method=None).shift(-1)
    df["GEV_gain_to_next_pct"] = gain * 100
    df["GEV_gain_from_previous_pct"] = df["GEV_gain_to_next_pct"].shift(1)
    df["GEV_gain"] = df["GEV_gain_to_next_pct"]
    df["GEV_elbow_threshold"] = threshold
    # A gain of exactly 5% can round just below the cutoff in binary arithmetic.
    df["below_threshold"] = (gain < threshold) & ~np.isclose(
        gain, threshold, rtol=0, atol=1e-15
    )
    candidates = df.loc[df["below_threshold"], "k"]
    selected_k = int(candidates.iloc[0] if not candidates.empty else df["k"].iloc[-1])
    df["selected"] = df["k"] == selected_k
    return selected_k, df

def summarize_gev_elbow_selection(selected_k, selection_table):
    row = selection_table.loc[selection_table["k"] == selected_k].iloc[0]
    found = bool(row["below_threshold"])
    return {
        "selected_k": int(selected_k),
        "selected_GEV": float(row["GEV"]),
        "next_GEV": float(row["GEV_next"]),
        "GEV_gain_pct": float(row["GEV_gain_to_next_pct"]),
        "selected_GEV_gain_to_next_pct": float(row["GEV_gain_to_next_pct"]),
        "selected_GEV_gain_from_previous_pct": float(row["GEV_gain_from_previous_pct"]),
        "GEV_elbow_threshold": float(row["GEV_elbow_threshold"]),
        "below_threshold": found,
        "elbow_found": found,
        "selection_method": "first_k_below_next_gain_threshold" if found else "max_k_fallback",
        "minimum_tested_k": int(selection_table["k"].min()),
        "maximum_tested_k": int(selection_table["k"].max()),
    }

def plot_gev_selection(selection_table, selected_k, selection_info, output_dir, prefix, report=None):
    """Plot GEV at k and percentage gain from k to k+1 on the same x index."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    work = selection_table.sort_values("k").reset_index(drop=True)
    threshold_pct = 100.0 * float(selection_info["GEV_elbow_threshold"])

    fig, (ax_gev, ax_gain) = plt.subplots(2, 1, figsize=(9, 9), sharex=True,
                                         gridspec_kw={"height_ratios": [2, 1]})
    ax_gev.plot(work["k"], work["GEV"], marker="o", linewidth=2.5, label="GEV")
    selected_gev = float(work.loc[work["k"].eq(selected_k), "GEV"].iloc[0])
    ax_gev.scatter([selected_k], [selected_gev], s=140, zorder=5,
                   label=f"Selected k={selected_k}")
    ax_gev.axvline(selected_k, linestyle="--", linewidth=2)
    ax_gev.set_ylabel("GEV", fontsize=14)
    ax_gev.set_title(f"{prefix.replace('_', ' ')}: GEV 5% stopping criterion",
                     fontsize=18, fontweight="bold")
    ax_gev.tick_params(axis="both", labelsize=12)
    ax_gev.grid(alpha=0.25)
    ax_gev.legend(frameon=False, fontsize=11)

    ax_gain.plot(work["k"], work["GEV_gain_to_next_pct"], marker="o",
                 linewidth=2.2, label="Gain from k to k+1")
    ax_gain.axhline(threshold_pct, linestyle=":", linewidth=2,
                    label=f"Threshold = {threshold_pct:g}%")
    ax_gain.axvline(selected_k, linestyle="--", linewidth=2)
    ax_gain.set_xlabel("Number of clusters (k)", fontsize=18)
    ax_gain.set_ylabel("GEV gain to k+1 (%)", fontsize=14)
    ax_gain.set_xticks(work["k"].astype(int))
    ax_gain.tick_params(axis="both", labelsize=12)
    ax_gain.grid(alpha=0.25)
    ax_gain.legend(frameon=False, fontsize=11)
    fig.tight_layout()

    figure_path = output_dir / f"{prefix}_GEV_elbow_selection.svg"
    fig.savefig(figure_path, format="svg", dpi=600, bbox_inches="tight", transparent=True)
    if report is not None:
        report.add_figure(fig, title=f"{prefix}: GEV 5% stopping criterion")
    plt.close(fig)
    return figure_path

def compute_quality_scores(metrics_df, k_col="k"):
    """
    Add direction-aware min-max normalized clustering metrics and an
    equal-weight composite score.

    Higher values are better for GEV, Silhouette, Calinski-Harabasz, and Dunn.
    Lower values are better for Davies-Bouldin, so it is reversed before
    normalization.

    Notes
    -----
    - Raw metrics are retained unchanged.
    - Normalized metrics are in [0, 1] within the tested k range.
    - This function does not choose k automatically; it only prepares the
      evidence needed for manual inspection.
    """
    required = [
        k_col,
        "Silhouette",
        "Calinski-Harabasz",
        "Dunn",
        "Davies-Bouldin",
    ]
    missing = [c for c in required if c not in metrics_df.columns]
    if missing:
        raise KeyError(f"Missing required clustering metrics: {missing}")

    out = metrics_df.copy().sort_values(k_col).reset_index(drop=True)

    def _minmax(values, higher_is_better=True):
        values = pd.to_numeric(values, errors="coerce").to_numpy(dtype=float)
        values[~np.isfinite(values)] = np.nan

        if not higher_is_better:
            values = -values

        if np.all(np.isnan(values)):
            return np.full(values.shape, np.nan, dtype=float)

        vmin = np.nanmin(values)
        vmax = np.nanmax(values)

        if np.isclose(vmin, vmax):
            # Equal performance across k carries no discriminatory information.
            return np.full(values.shape, 0.5, dtype=float)

        return (values - vmin) / (vmax - vmin)

    out["Silhouette_norm"] = _minmax(out["Silhouette"], higher_is_better=True)
    out["Calinski-Harabasz_norm"] = _minmax(
        out["Calinski-Harabasz"], higher_is_better=True
    )
    out["Dunn_norm"] = _minmax(out["Dunn"], higher_is_better=True)
    out["Davies-Bouldin_norm"] = _minmax(
        out["Davies-Bouldin"], higher_is_better=False
    )

    normalized_cols = [
        "Silhouette_norm",
        "Calinski-Harabasz_norm",
        "Dunn_norm",
        "Davies-Bouldin_norm",
    ]

    return out, normalized_cols

def save_quality_metric_outputs(metrics_df, output_dir, prefix, report=None):
    """
    Save raw metrics, normalized metrics/composite scores, and corresponding
    figures. This function deliberately does not select an optimal k.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    scored_df, normalized_cols = compute_quality_scores(metrics_df)

    raw_cols = [
        "k",
        "Silhouette",
        "Calinski-Harabasz",
        "Dunn",
        "Davies-Bouldin",
    ]
    extra_cols = [
        c for c in ["best_seed", "Best_Seed"]
        if c in scored_df.columns
    ]

    scored_df[raw_cols + extra_cols].to_csv(
        output_dir / f"{prefix}_raw_quality_metrics.csv",
        index=False,
    )
    scored_df.to_csv(
        output_dir / f"{prefix}_normalized_quality_metrics.csv",
        index=False,
    )

    # Raw metric plots: separate axes because the scales are not comparable.
    raw_plot_metrics = [
        "Silhouette",
        "Calinski-Harabasz",
        "Dunn",
        "Davies-Bouldin",
    ]
    n_cols = 3
    n_rows = math.ceil(len(raw_plot_metrics) / n_cols)
    fig_raw, axes = plt.subplots(n_rows, n_cols, figsize=(13, 8), sharex=True)
    axes = np.asarray(axes).reshape(-1)

    for ax, metric in zip(axes, raw_plot_metrics):
        ax.bar(scored_df["k"], scored_df[metric])
        ax.set_title(metric, fontsize=18, fontweight="bold")
        ax.set_xticks(scored_df["k"].astype(int))
        ax.tick_params(axis="both", labelsize=14)
        ax.grid(alpha=0.25)

    for ax in axes[len(raw_plot_metrics):]:
        ax.axis("off")

    fig_raw.suptitle(
        f"{prefix.replace('_', ' ')}: raw clustering metrics",
        fontsize=18,
        fontweight="bold",
    )
    fig_raw.supxlabel("Number of clusters (k)", fontsize=16)
    fig_raw.supylabel("Raw metric value", fontsize=16)
    fig_raw.tight_layout(rect=[0.03, 0.03, 1, 0.95])
    fig_raw.savefig(
        output_dir / f"{prefix}_raw_quality_metrics.svg",
        format="svg",
        dpi=600,
        bbox_inches="tight",
        transparent=True,
    )
    if report is not None:
        report.add_figure(fig_raw, title=f"{prefix}: raw clustering metrics")
    plt.close(fig_raw)

    # Normalized metrics plus the composite score on a common scale.
    normalized_plot_cols = normalized_cols

    fig_norm, ax = plt.subplots(figsize=(12, 7))
    bar_columns = normalized_plot_cols
    x = np.arange(len(scored_df))
    bar_width = 0.14

    for i, col in enumerate(bar_columns):
        offset = (i - (len(bar_columns) - 1) / 2) * bar_width
        label = (col.replace("_norm", "").replace("_", " ").title())
        ax.bar(
            x + offset,
            scored_df[col],
            width=bar_width,
            label=label,
        )
    ax.set_title(
        f"{prefix.replace('_', ' ')}: normalized metrics",
        fontsize=19,
        fontweight="bold",
    )
    ax.set_xlabel("Number of clusters (k)", fontsize=18)
    ax.set_ylabel("Normalized score (higher = better)", fontsize=18)
    ax.set_xticks(x)
    ax.set_xticklabels(scored_df["k"].astype(int))
    ax.set_ylim(-0.05, 1.05)
    ax.tick_params(axis="both", labelsize=13)
    ax.grid(alpha=0.25)
    ax.legend(frameon=False, fontsize=14, ncol=2)
    fig_norm.tight_layout()
    fig_norm.savefig(
        output_dir / f"{prefix}_normalized_quality_metrics.svg",
        format="svg",
        dpi=600,
        bbox_inches="tight",
        transparent=True,
    )
    if report is not None:
        report.add_figure(
            fig_norm,
            title=f"{prefix}: normalized metrics",
        )
    plt.close(fig_norm)

    return scored_df

K_RANGE = range(3, 9)
GEV_ELBOW_THRESHOLD = 0.05
from config import OUT as basepath, PREP, JOBS, RUN
script_dir = basepath
group_list = ["eOP", "eOP-MC", "ncbp", "ncbpmc", "cbp", "cbpmc", "cbpoe", "cbpoemc"]
STABILITY_RUN_IDS = (1, 2, 3, 4, 5)
STABILITY_LEVELS = ("pooled", *group_list)
STABILITY_OUT = basepath / "MICROSTATE_STABILITY"

# Source filenames stay as recorded. Group labels in results use eOP and eOP-MC.
INPUT_GROUP_NAMES = {"eOP": "cap", "eOP-MC": "capmc"}

def group_directory(run_folder, group):
    """Reuse existing clustering folders and use the analysis names for new runs."""
    current = run_folder / f"microstate_{group}"
    if group in INPUT_GROUP_NAMES and not current.exists():
        previous = run_folder / f"microstate_{INPUT_GROUP_NAMES[group]}"
        if previous.is_dir():
            return previous
    return current

def load_pooled_run(run_id, requested_k=None):
    """Read the unlabeled solution and the forward GEV selection for one saved run."""
    pooled_dir = basepath / f"MICROSTATE_{run_id}_run" / "microstate_pooled"
    summary = pooled_dir / "pooled_GEV_elbow_selection_summary.csv"
    if not summary.is_file():
        raise FileNotFoundError(f"Finish --run {run_id} first. Missing {summary}")
    selected_k = pd.read_csv(summary)["selected_k"].item()
    if selected_k not in K_RANGE:
        raise ValueError(f"Invalid pooled k in {summary}")
    selected_k = int(selected_k)
    k = selected_k if requested_k is None else requested_k
    print(f"Run {run_id}: pooled GEV selection k={selected_k}, requested solution k={k}")
    if k != selected_k:
        print("This is a fixed-k analysis. It differs from this run's GEV selection.")
    model = joblib.load(pooled_dir / f"pooled_model_k{k}.joblib")
    if len(model.cluster_centers_) != k:
        raise ValueError(f"Expected {k} pooled maps in run {run_id}")
    return pooled_dir, model, selected_k
