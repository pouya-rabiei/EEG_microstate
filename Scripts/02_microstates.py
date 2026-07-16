# %%
# Install in your environment if needed:
!pip install pycrostates

import re
import os 
import math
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
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.colors import TwoSlopeNorm

import seaborn as sns

import mne
from mne import Report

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
import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests

# Keep console output focused on the group/subject progress bars.
mne.set_log_level("ERROR")

# %%
def _fit_microstate_seed(ch_data, X_ref, k, seed):
    """Fit one ModKMeans seed and compute its quality metrics. Module-level so joblib can pickle it for multiprocessing."""
    model = ModKMeans(
        n_clusters=k,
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

def select_k_by_gev_elbow(
    gev_df,
    k_col="k",
    gev_col="GEV",
    threshold=0.05,
    mode="relative"
):
    """
    Select the first k where the GEV improvement over the previous k
    is smaller than the chosen threshold.

    Parameters
    ----------
    gev_df : pandas.DataFrame
        Table containing at least k_col and gev_col.
    k_col : str
        Name of the column containing the number of clusters.
    gev_col : str
        Name of the column containing global explained variance.
    threshold : float
        Stopping threshold. Use 0.05 for a 5% rule.
    mode : {"relative", "absolute"}
        "relative": (GEV_k - GEV_k-1) / GEV_k-1 < threshold
        "absolute": GEV_k - GEV_k-1 < threshold

    Returns
    -------
    selected_k : int
        First k satisfying the criterion. If no tested k satisfies it,
        the largest tested k is selected.
    selection_table : pandas.DataFrame
        Per-k table with absolute and relative GEV increments and the
        criterion decision.
    """

    if mode not in {"relative", "absolute"}:
        raise ValueError("mode must be either 'relative' or 'absolute'.")

    required = {k_col, gev_col}
    missing = required - set(gev_df.columns)
    if missing:
        raise KeyError(
            f"Missing required columns for GEV elbow selection: {sorted(missing)}"
        )

    out = gev_df[[k_col, gev_col]].copy()
    out[k_col] = pd.to_numeric(out[k_col], errors="coerce")
    out[gev_col] = pd.to_numeric(out[gev_col], errors="coerce")
    out = (
        out.replace([np.inf, -np.inf], np.nan)
        .dropna(subset=[k_col, gev_col])
        .sort_values(k_col)
        .drop_duplicates(subset=[k_col], keep="first")
        .reset_index(drop=True)
    )

    if len(out) < 2:
        raise ValueError(
            f"At least two valid k values are required for GEV elbow selection; "
            f"found {len(out)}."
        )

    out["GEV_previous"] = out[gev_col].shift(1)
    out["GEV_delta_absolute"] = out[gev_col] - out["GEV_previous"]

    out["GEV_delta_relative"] = np.where(
        np.isclose(out["GEV_previous"], 0) | out["GEV_previous"].isna(),
        np.nan,
        out["GEV_delta_absolute"] / out["GEV_previous"],
    )

    criterion_col = (
        "GEV_delta_relative"
        if mode == "relative"
        else "GEV_delta_absolute"
    )

    out["GEV_elbow_threshold"] = float(threshold)
    out["GEV_elbow_mode"] = mode
    out["below_threshold"] = out[criterion_col] < threshold
    out.loc[out["GEV_previous"].isna(), "below_threshold"] = False

    candidate_rows = out.loc[out["below_threshold"]].copy()

    if candidate_rows.empty:
        selected_k = int(out[k_col].max())
        out["selected"] = out[k_col].astype(int) == selected_k
        out["selection_method"] = (
            f"max_k_no_{mode}_GEV_delta_below_{threshold:.3f}"
        )
    else:
        selected_k = int(candidate_rows.iloc[0][k_col])
        out["selected"] = out[k_col].astype(int) == selected_k
        out["selection_method"] = (
            f"first_k_with_{mode}_GEV_delta_below_{threshold:.3f}"
        )

    return selected_k, out

def summarize_gev_elbow_selection(
    selected_k,
    selection_table,
    k_col="k",
    gev_col="GEV",
):
    """Create a one-row summary from the GEV elbow selection table."""

    selected_rows = selection_table.loc[
        selection_table[k_col].astype(int) == int(selected_k)
    ]

    if selected_rows.empty:
        raise ValueError(
            f"Selected k={selected_k} was not found in the selection table."
        )

    selected_row = selected_rows.iloc[0]

    return {
        "selected_k": int(selected_k),
        "selection_method": str(selected_row["selection_method"]),
        "elbow_found": bool(selected_row["below_threshold"]),
        "GEV_elbow_threshold": float(selected_row["GEV_elbow_threshold"]),
        "GEV_elbow_mode": str(selected_row["GEV_elbow_mode"]),
        "selected_GEV": float(selected_row[gev_col]),
        "selected_GEV_previous": (
            float(selected_row["GEV_previous"])
            if pd.notna(selected_row["GEV_previous"])
            else np.nan
        ),
        "selected_GEV_delta_absolute": (
            float(selected_row["GEV_delta_absolute"])
            if pd.notna(selected_row["GEV_delta_absolute"])
            else np.nan
        ),
        "selected_GEV_delta_relative": (
            float(selected_row["GEV_delta_relative"])
            if pd.notna(selected_row["GEV_delta_relative"])
            else np.nan
        ),
        "minimum_tested_k": int(selection_table[k_col].min()),
        "maximum_tested_k": int(selection_table[k_col].max()),
        "n_valid_k": int(len(selection_table)),
    }

def plot_gev_selection(
    selection_table,
    selected_k,
    selection_info,
    output_dir,
    prefix,
    report=None,
):
    """Plot GEV and the GEV increment used for the 5% elbow criterion."""

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    work = selection_table.copy()
    work["k"] = pd.to_numeric(work["k"], errors="coerce")
    work["GEV"] = pd.to_numeric(work["GEV"], errors="coerce")
    work = work.replace([np.inf, -np.inf], np.nan).dropna(subset=["k", "GEV"])
    work = work.sort_values("k").reset_index(drop=True)

    mode = selection_info["GEV_elbow_mode"]
    threshold = float(selection_info["GEV_elbow_threshold"])
    delta_col = "GEV_delta_relative" if mode == "relative" else "GEV_delta_absolute"
    delta_label = (
        "Relative ΔGEV"
        if mode == "relative"
        else "Absolute ΔGEV"
    )

    fig, axes = plt.subplots(
        nrows=2,
        ncols=1,
        figsize=(9, 9),
        sharex=True,
        gridspec_kw={"height_ratios": [2, 1]},
    )

    ax_gev, ax_delta = axes

    ax_gev.plot(
        work["k"],
        work["GEV"],
        marker="o",
        linewidth=2.5,
        label="GEV",
    )

    selected_gev = float(
        work.loc[work["k"].astype(int) == int(selected_k), "GEV"].iloc[0]
    )

    ax_gev.scatter(
        [selected_k],
        [selected_gev],
        s=140,
        zorder=5,
        label=f"Selected k={selected_k}",
    )

    ax_gev.axvline(
        selected_k,
        linestyle="--",
        linewidth=2,
    )

    ax_gev.set_ylabel("GEV", fontsize=14)
    ax_gev.set_title(
        f"{prefix.replace('_', ' ')}: GEV 5% elbow selection",
        fontsize=18,
        fontweight="bold",
    )
    ax_gev.tick_params(axis="both", labelsize=12)
    ax_gev.grid(alpha=0.25)
    ax_gev.legend(frameon=False, fontsize=11)

    ax_delta.plot(
        work["k"],
        work[delta_col],
        marker="o",
        linewidth=2.2,
        label=delta_label,
    )

    ax_delta.axhline(
        threshold,
        linestyle=":",
        linewidth=2,
        label=f"Threshold = {threshold:.2f}",
    )

    ax_delta.axvline(
        selected_k,
        linestyle="--",
        linewidth=2,
    )

    ax_delta.set_xlabel("Number of clusters (k)", fontsize=18)
    ax_delta.set_ylabel(delta_label, fontsize=18)
    ax_delta.set_xticks(work["k"].astype(int))
    ax_delta.tick_params(axis="both", labelsize=12)
    ax_delta.grid(alpha=0.25)
    ax_delta.legend(frameon=False, fontsize=14)

    fig.tight_layout()

    figure_path = output_dir / f"{prefix}_GEV_elbow_selection.svg"
    fig.savefig(
        figure_path,
        format="svg",
        dpi=600,
        bbox_inches="tight",
        transparent=True,
    )

    if report is not None:
        report.add_figure(
            fig,
            title=f"{prefix}: GEV 5% elbow selection",
        )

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

def run_group_level_microstates(group_data, derivpath, group_name):
    """
    Run group-level clustering for one independent group or pooled dataset.

    For every k=2,...,10:
    - fit 200 seeds;
    - select the best seed by maximum GEV;
    - save all seed metrics;
    - save the best model, centers, and topographic plot;
    - save GEV selection plus raw and normalized quality metrics.

    Group-level k is selected by the 5% GEV-elbow rule.
    """
    group = group_name
    group_results = []
    cluster_numbers = K_RANGE

    group_report = Report(
        verbose=False,
        title="Group-level Microstate Report"
    )

    X = group_data.get_data()

    for k in cluster_numbers:

        with tqdm_joblib(tqdm(total=200, desc=f"{group} k={k} seeds", leave=False)):
            run_results = Parallel(n_jobs=6)(
                delayed(_fit_microstate_seed)(group_data, X, k, seed)
                for seed in range(200)
            )

        for r in run_results:
            r["k"] = int(k)

        run_df = pd.DataFrame(run_results)

        # Save all 200 seed results for this k, excluding model objects.
        run_df.drop(columns=["model"]).to_csv(
            opj(derivpath, f"group_all_seed_results_k{k}.csv"),
            index=False
        )

        # For each k, retain the best seed according to maximum GEV.
        best_idx = run_df["GEV"].idxmax()
        best_row = run_df.loc[best_idx]
        best_model = best_row["model"]
        centers_best = best_model.cluster_centers_.T

        np.save(
            opj(derivpath, f"group_microstates_k{k}.npy"),
            centers_best
        )
        np.savetxt(
            opj(derivpath, f"group_microstates_k{k}.csv"),
            centers_best,
            delimiter="," 
        )
        joblib.dump(
            best_model,
            opj(derivpath, f"group_model_k{k}.joblib")
        )

        # Plot every group-level microstate solution from k=2 to k=8.
        fig_k = best_model.plot(sensors=False)
        fig_k.suptitle(
            f"{group} group microstates | k={k} | best seed by max GEV",
            fontsize=20
        )
        group_report.add_figure(fig_k, title=f"Group Microstates k={k}")
        fig_k.savefig(
            opj(derivpath, f"group_microstates_k{k}.svg"),
            format="svg",
            dpi=600,
            bbox_inches="tight",
            transparent=True
        )
        plt.close(fig_k)

        group_results.append({
            "k": int(k),
            "Best_Seed": int(best_row["Seed"]),
            "GEV": float(best_row["GEV"]),
            "Silhouette": float(best_row["Silhouette"]),
            "Calinski-Harabasz": float(best_row["Calinski-Harabasz"]),
            "Dunn": float(best_row["Dunn"]),
            "Davies-Bouldin": float(best_row["Davies-Bouldin"])
        })

    group_df = pd.DataFrame(group_results).sort_values("k").reset_index(drop=True)

    scored_group_df = save_quality_metric_outputs(
        metrics_df=group_df,
        output_dir=derivpath,
        prefix="group",
        report=group_report,
    )
    
    # Select the group maps based on the gev_elbow <5%
    selected_group_k, group_selection_table = select_k_by_gev_elbow(
        gev_df=group_df,
        threshold=GEV_ELBOW_THRESHOLD,
        mode=GEV_ELBOW_MODE,
    )

    group_selection_info = summarize_gev_elbow_selection(
        selected_k=selected_group_k,
        selection_table=group_selection_table,
    )

    pd.DataFrame([group_selection_info]).to_csv(
        opj(derivpath, "group_GEV_elbow_selection_summary.csv"),
        index=False,
    )

    group_selection_table.to_csv(
        opj(derivpath, "group_GEV_elbow_selection_table.csv"),
        index=False,
    )

    plot_gev_selection(
        selection_table=group_selection_table,
        selected_k=selected_group_k,
        selection_info=group_selection_info,
        output_dir=derivpath,
        prefix="group",
        report=group_report,
    )

    if selected_group_k is not None:
        selected_group_model = joblib.load(
            opj(derivpath, f"group_model_k{selected_group_k}.joblib")
        )
        selected_group_centers = selected_group_model.cluster_centers_.T

        np.save(
            opj(
                derivpath,
                f"group_microstates_SELECTED_k{selected_group_k}.npy",
            ),
            selected_group_centers,
        )
        np.savetxt(
            opj(
                derivpath,
                f"group_microstates_SELECTED_k{selected_group_k}.csv",
            ),
            selected_group_centers,
            delimiter=",",
        )
        joblib.dump(
            selected_group_model,
            opj(
                derivpath,
                f"group_model_SELECTED_k{selected_group_k}.joblib",
            ),
        )

    group_report.save(
        opj(derivpath, "group_microstate_report.html"),
        overwrite=True,
        open_browser=False
    )

    print(
        f"\nGroup-level analysis completed. All k=2..10 solutions were saved to: "
        f"{derivpath}"
    )

    return {
        "group": group_name,
        "selected_k": selected_group_k,
        "selection_info": group_selection_info,
        "quality_table": scored_group_df,
    }
    

# %%
K_RANGE = range(3, 9)
GEV_ELBOW_THRESHOLD = 0.05
GEV_ELBOW_MODE = "relative"  # "relative" or "absolute"

basepath = Path(__file__).resolve().parent

# cap= capsaicin pain, ncbp= non-chronic back pain, cbp= chronic back pain, mc= matched control
group_list = [ "cap", "capmc", "ncbp", "ncbpmc", "cbp", "cbpmc" ]
cap_groups = {"cap", "capmc"}

# Stores subject-level maps so the paired Cap and Cap-MC conditions can be pooled later.
subject_maps_by_group = {}
info_by_group = {}

# When False, subjects whose outputs already exist on disk are skipped
# instead of being re-clustered from scratch.
OVERWRITE = False

# %%
for group_idx, group in enumerate(group_list, start=1):
    print(f"\nGroup {group_idx}/{len(group_list)}: {group}")

    derivpath = basepath / "derivatives" /  f"microstate_{group}"
    derivpath.mkdir(parents=True, exist_ok=True)

    # Path to the preprocessed data
    datapath = basepath / "derivatives" / f"preprocess_{group}"

    # Inspect the subject in the datapath
    sub_ids = sorted(
        d.name for d in datapath.iterdir()
        if d.is_dir() and d.name.startswith("sub-")
    )
    
    # -------------- Subject-level microstate analysis -------------------
    matplotlib.use("Agg")

    subject_clusters = []
    subject_optimal_k = []
    cluster_numbers = K_RANGE
    process_stats = pd.read_csv(datapath / f"process_stats_{group}.csv")

    # Keep only good subjects: include subjects with 10 or fewer bad channels extrcated from preprocessing steep
    sub_ids = process_stats.loc[
        process_stats["n_bad_chans"] <= 10,
        "subject"
    ].astype(str).tolist()

    removed_subjects = process_stats.loc[
        process_stats["n_bad_chans"] > 10,
        "subject"
    ].astype(str).tolist()

    print(f"removed subjects (> 10 bad channels): {len(removed_subjects)} - {removed_subjects}")
    print(f"Included subjects: {len(sub_ids)}")

    # for sub_id in tqdm(sub_ids, desc=f"{group}: subject-level microstates"):
    subject_pbar = tqdm(
        sub_ids,
        desc=f"{group}",
        unit="subject",
        dynamic_ncols=True,
        leave=True
    )
    for subject_number, sub_id in enumerate(subject_pbar, start=1):

        subject_pbar.set_postfix(
            subject=sub_id,
            k="-",
            completed=f"{subject_number - 1}/{len(sub_ids)}"
        )

        sub_out = derivpath / sub_id
        sub_out.mkdir(parents=True, exist_ok=True)

        fname = opj(datapath,  sub_id,  f"{sub_id}_clean_raw.fif")

        quality_csv = sub_out / f"{sub_id}_normalized_quality_metrics.csv"
        gev_selection_csv = sub_out / f"{sub_id}_GEV_elbow_selection_summary.csv"
        expected_centers = [
            sub_out / f"{sub_id}_microstates_k{k}.npy"
            for k in cluster_numbers
        ]
        already_done = (
            quality_csv.exists()
            and gev_selection_csv.exists()
            and all(p.exists() for p in expected_centers)
        )

        if already_done and not OVERWRITE:

            # Lightweight header-only read just to recover the processed
            # channel info needed later for the group-level ChData object.
            raw = mne.io.read_raw_fif(fname, preload=False, verbose="ERROR")
            raw.drop_channels([ch for ch in raw.ch_names if ch not in mne.channels.make_standard_montage("standard_1020").ch_names])
            raw.set_channel_types({ch: "eeg" for ch in raw.ch_names})
            raw.set_montage("standard_1020")
            raw.pick("eeg")

            sub_quality_df = pd.read_csv(quality_csv)
            gev_selection_df = pd.read_csv(gev_selection_csv)

            if gev_selection_df.empty or pd.isna(
                gev_selection_df.loc[0, "selected_k"]
            ):
                raise ValueError(
                    f"{sub_id}: no valid GEV-elbow-selected k "
                    "was saved."
                )

            best_k = int(gev_selection_df.loc[0, "selected_k"])
            best_row = sub_quality_df.loc[
                sub_quality_df["k"].astype(int) == best_k
            ].iloc[0]

            centers_path = sub_out / f"{sub_id}_microstates_k{best_k}.npy"
            centers_optimal = np.load(centers_path)
            subject_clusters.append(centers_optimal)

            subject_optimal_k.append({
                "subject": sub_id,
                "optimal_k": best_k,
                "selection_method": str(gev_selection_df.loc[0, "selection_method"]),
                "GEV": float(best_row["GEV"]),
                "Silhouette": float(best_row["Silhouette"]),
                "Calinski-Harabasz": float(best_row["Calinski-Harabasz"]),
                "Dunn": float(best_row["Dunn"]),
                "Davies-Bouldin": float(best_row["Davies-Bouldin"]),
                "elbow_found": bool(gev_selection_df.loc[0, "elbow_found"]),
                "GEV_elbow_threshold": float(gev_selection_df.loc[0, "GEV_elbow_threshold"]),
                "GEV_elbow_mode": str(gev_selection_df.loc[0, "GEV_elbow_mode"]),
                "GEV_delta_absolute": gev_selection_df.loc[0, "selected_GEV_delta_absolute"],
                "GEV_delta_relative": gev_selection_df.loc[0, "selected_GEV_delta_relative"],
                "best_seed": int(best_row["best_seed"])
                    if not pd.isna(best_row["best_seed"]) else np.nan,
            })

            subject_pbar.set_postfix(
                subject=sub_id,
                k="skipped",
                completed=f"{subject_number}/{len(sub_ids)}",
                refresh=True,
            )
            continue

        sub_report = Report(
            verbose=False,
            subject=sub_id,
            title=f"Microstate_report_{sub_id}"
        )
        
        raw = mne.io.read_raw_fif(fname, preload=False, verbose="ERROR")
        raw.drop_channels([ch for ch in raw.ch_names if ch not in mne.channels.make_standard_montage("easycap-M1").ch_names])
        raw.set_channel_types({ch: "eeg" for ch in raw.ch_names}) # DO this because some participants have all channels as misc
        raw.set_montage("standard_1020")
        raw.pick("eeg")
        raw.filter(l_freq=None, h_freq=40, verbose="ERROR")
        raw.resample(125, verbose="ERROR")

        min_peak_distance = int(np.ceil(0.010 * raw.info["sfreq"]))
        min_peak_distance = max(1, min_peak_distance)

        gfp_peaks = extract_gfp_peaks(
            raw,
            min_peak_distance=min_peak_distance,
            reject_by_annotation=True
        )

        X = gfp_peaks.get_data()

        # Randomly select 1000 GFP peaks
        n_peaks = X.shape[1]
        n_sel = min(1000, n_peaks)

        rng = np.random.default_rng(42)
        idx = rng.choice(n_peaks, size=n_sel, replace=False)

        X_sel = X[:, idx]
        gfp_sel = ChData(X_sel, raw.info)

        results_per_k = []

        # for k in tqdm(cluster_numbers, desc=f"{sub_id} k-values", leave=False):
        for k in cluster_numbers:
            subject_pbar.set_postfix(
                subject=sub_id,
                k=k,
                completed=f"{subject_number - 1}/{len(sub_ids)}",
                refresh=True,
            )

            run_results = Parallel(n_jobs=6)(
                delayed(_fit_microstate_seed)(gfp_sel, X_sel, k, seed)
                for seed in range(100)
                )

            # Select best seed for this k using maximum GEV
            run_df = pd.DataFrame(run_results)
            best_idx = run_df["GEV"].idxmax()
            best_row = run_df.loc[best_idx]
            best_model = best_row["model"]
            centers_k = best_model.cluster_centers_.T

            # Save all 100 seed-level metrics for this subject and k.
            run_df.drop(columns=["model"]).to_csv(
                opj(sub_out, f"{sub_id}_all_seed_results_k{k}.csv"),
                index=False
            )

            # Save the best-seed model and maps for every k=2,...,10.
            np.save(
                opj(sub_out, f"{sub_id}_microstates_k{k}.npy"),
                centers_k
            )
            np.savetxt(
                opj(sub_out, f"{sub_id}_microstates_k{k}.csv"),
                centers_k,
                delimiter=","
            )
            joblib.dump(
                best_model,
                opj(sub_out, f"{sub_id}_model_k{k}.joblib")
            )

            # Plot best-seed solution for this k
            fig_k = best_model.plot(sensors=False)
            fig_k.suptitle(f"{sub_id} | k={k}", fontsize=20)

            sub_report.add_figure(fig_k, title=f"Microstates k={k}")

            fig_k.savefig(
                opj(sub_out, f"{sub_id}_microstates_k{k}.svg"),
                format="svg",
                dpi=600,
                bbox_inches="tight",
                transparent=True
            )

            plt.close(fig_k)

            results_per_k.append({
                "k": int(k),
                "GEV": float(best_row["GEV"]),
                "Silhouette": float(best_row["Silhouette"]),
                "Calinski-Harabasz": float(best_row["Calinski-Harabasz"]),
                "Dunn": float(best_row["Dunn"]),
                "Davies-Bouldin": float(best_row["Davies-Bouldin"]),
                "best_seed": int(best_row["Seed"]),
                "model": best_model
            })
        
        # After all k values have been tested, save raw and normalized
        # quality metrics, then select the subject-specific k using
        # the GEV 5% elbow rule.
        sub_df = pd.DataFrame(results_per_k)
        sub_df = sub_df.sort_values("k").reset_index(drop=True)
        sub_metrics_df = sub_df.drop(columns=["model"]).copy()

        scored_sub_df = save_quality_metric_outputs(
            metrics_df=sub_metrics_df,
            output_dir=sub_out,
            prefix=sub_id,
            report=sub_report,
        )

        best_k, gev_selection_table = select_k_by_gev_elbow(
            gev_df=sub_metrics_df,
            threshold=GEV_ELBOW_THRESHOLD,
            mode=GEV_ELBOW_MODE,
        )

        gev_selection_info = summarize_gev_elbow_selection(
            selected_k=best_k,
            selection_table=gev_selection_table,
        )

        pd.DataFrame([gev_selection_info]).to_csv(
            opj(sub_out, f"{sub_id}_GEV_elbow_selection_summary.csv"),
            index=False,
        )

        gev_selection_table.to_csv(
            opj(sub_out, f"{sub_id}_GEV_elbow_selection_table.csv"),
            index=False,
        )

        plot_gev_selection(
            selection_table=gev_selection_table,
            selected_k=best_k,
            selection_info=gev_selection_info,
            output_dir=sub_out,
            prefix=sub_id,
            report=sub_report,
        )

        if best_k is None:
            subject_optimal_k.append({
                "subject": sub_id,
                "optimal_k": np.nan,
                "selection_method": "no_GEV_elbow_solution",
                "GEV": np.nan,
                "Silhouette": np.nan,
                "Calinski-Harabasz": np.nan,
                "Dunn": np.nan,
                "Davies-Bouldin": np.nan,
                "elbow_found": False,
                "GEV_elbow_threshold": GEV_ELBOW_THRESHOLD,
                "GEV_elbow_mode": GEV_ELBOW_MODE,
                "GEV_delta_absolute": np.nan,
                "GEV_delta_relative": np.nan,
                "best_seed": np.nan,
            })

            subject_pbar.set_postfix(
                subject=sub_id,
                k="no solution",
                completed=f"{subject_number}/{len(sub_ids)}",
                refresh=True,
            )
            continue
        
        best_k_row = scored_sub_df.loc[
            scored_sub_df["k"].astype(int) == int(best_k)
        ].iloc[0]

        best_model_optimal = sub_df.loc[sub_df["k"] == best_k, "model"].iloc[0]
        centers_optimal = best_model_optimal.cluster_centers_.T
        subject_clusters.append(centers_optimal)

        # Save an explicit optimal-k alias, while retaining every k=2,...,10 output.
        np.save(
            opj(sub_out, f"{sub_id}_optimal_centers_k{best_k}.npy"),
            centers_optimal,
        )
        np.savetxt(
            opj(sub_out, f"{sub_id}_optimal_centers_k{best_k}.csv"),
            centers_optimal,
            delimiter=",",
        )
        joblib.dump(
            best_model_optimal,
            opj(sub_out, f"{sub_id}_optimal_model_k{best_k}.joblib"),
        )

        subject_optimal_k.append({
            "subject": sub_id,
            "optimal_k": best_k,
            "selection_method": gev_selection_info["selection_method"],
            "GEV": float(best_k_row["GEV"]),
            "Silhouette": float(best_k_row["Silhouette"]),
            "Calinski-Harabasz": float(best_k_row["Calinski-Harabasz"]),
            "Dunn": float(best_k_row["Dunn"]),
            "Davies-Bouldin": float(best_k_row["Davies-Bouldin"]),
            "elbow_found": bool(gev_selection_info["elbow_found"]),
            "GEV_elbow_threshold": float(gev_selection_info["GEV_elbow_threshold"]),
            "GEV_elbow_mode": str(gev_selection_info["GEV_elbow_mode"]),
            "GEV_delta_absolute": gev_selection_info["selected_GEV_delta_absolute"],
            "GEV_delta_relative": gev_selection_info["selected_GEV_delta_relative"],
            "best_seed": int(best_k_row["best_seed"])
                if not pd.isna(best_k_row["best_seed"]) else np.nan,
        })

        # Save subject report inside the subject loop
        sub_report.save(
            opj(sub_out, f"{sub_id}_microstate_report.html"),
            overwrite=True,
            open_browser=False
        )

        subject_pbar.set_postfix(
            subject=sub_id,
            k="done",
            completed=f"{subject_number}/{len(sub_ids)}",
            refresh=True,
        )

    # Save per-subject optimal-k summary after all subjects
    optimal_df = pd.DataFrame(subject_optimal_k)

    optimal_df = optimal_df.sort_values(
        by=["optimal_k", "GEV"],
        ascending=[True, False]
    )

    optimal_df.to_csv(
        opj(derivpath, "subject_optimal_k_summary.csv"),
        index=False
    )

    # Create group-level input from all optimal subject-level maps.
    group_cluster_centers = np.hstack(subject_clusters)

    subject_maps_by_group[group] = group_cluster_centers.copy()
    info_by_group[group] = raw.info.copy()

    print(f"{group}: group-level input shape = {group_cluster_centers.shape}")

    np.save(
        opj(derivpath, "group_level_microstate_data.npy"),
        group_cluster_centers
    )

    joblib.dump(
        raw.info,
        opj(derivpath, "group_level_info.joblib")
    )

    # The paired Cap and Cap-MC conditions are not clustered separately at group level.
    # Their subject-level maps are pooled after all six groups finish.
    if group in cap_groups:
        print(
            f"{group}: subject-level maps saved; separate group-level "
            "clustering skipped because Cap and Cap-MC will be pooled."
        )
    else:
        group_data = ChData(group_cluster_centers, raw.info)
        print("Group-level GFP shape:", group_data.get_data().shape)
        
#################################################################################################
# -------------- Group-level microstate analysis using the group-level funtion-------------------
        run_group_level_microstates(
            group_data=group_data,
            derivpath=derivpath,
            group_name=group,
        )
#################################################################################################
# Pooled Cap + Cap-MC group-level analysis
required_cap_groups = {"cap", "capmc"}
missing_cap_groups = required_cap_groups - set(subject_maps_by_group)

if missing_cap_groups:
    raise KeyError(
        f"Missing subject-level maps for: {sorted(missing_cap_groups)}"
    )

cap_maps = subject_maps_by_group["cap"]
capmc_maps = subject_maps_by_group["capmc"]
cap_info = info_by_group["cap"]
capmc_info = info_by_group["capmc"]

if cap_info["ch_names"] != capmc_info["ch_names"]:
    raise ValueError(
        "Cap and Cap-MC channel names/order differ; they cannot be pooled safely."
    )

pooled_cap_maps = np.hstack([cap_maps, capmc_maps])

print("Cap maps shape:", cap_maps.shape)
print("Cap-MC maps shape:", capmc_maps.shape)
print("Pooled Cap/Cap-MC maps shape:", pooled_cap_maps.shape)

pooled_derivpath = (
    basepath
    / "derivatives"
    / "microstate_cap_capmc_pooled"
)
pooled_derivpath.mkdir(parents=True, exist_ok=True)

np.save(
    opj(pooled_derivpath, "group_level_microstate_data.npy"),
    pooled_cap_maps
)

joblib.dump(
    cap_info,
    opj(pooled_derivpath, "group_level_info.joblib")
)

pooled_group_data = ChData(pooled_cap_maps, cap_info)

#################################################################################################
# -------------- Group-level microstate analysis using the group-level funtion-------------------
run_group_level_microstates(
    group_data=pooled_group_data,
    derivpath=pooled_derivpath,
    group_name="cap_capmc_pooled",
)
#################################################################################################

# %%
# -------------- Microstate transition analysis for both groups -------------------
basepath = Path.cwd()
comparison_dir = basepath / "derivatives" / "MICROSTATE_COMPARISON_5K" 
comparison_dir.mkdir(parents=True, exist_ok=True)

matplotlib.use("Agg")
# Paths to group-level microstate models (templates) for both groups
derivpath_ncbp = basepath / "derivatives" / "microstate_ncbp"
derivpath_ncbpmc = basepath / "derivatives" / "microstate_ncbpmc"

derivpath_cap = basepath / "derivatives" / "microstate_cap"
derivpath_capmc = basepath / "derivatives" / "microstate_capmc"

derivpath_cap_pooled = basepath / "derivatives" / "microstate_cap_capmc_pooled"

derivpath_cbp = basepath / "derivatives" / "microstate_cbp"
derivpath_cbpmc = basepath / "derivatives" / "microstate_cbpmc"

# Paths to preprocessed data for all groups
datapath_ncbp = basepath / "derivatives" / "preprocess_ncbp"
datapath_ncbpmc = basepath / "derivatives" / "preprocess_ncbpmc"

datapath_cap = basepath / "derivatives" / "preprocess_cap"
datapath_capmc = basepath / "derivatives" / "preprocess_capmc"

datapath_cbp = basepath / "derivatives" / "preprocess_cbp"
datapath_cbpmc = basepath / "derivatives" / "preprocess_cbpmc"

# Load group-level microstate models (templates) for all groups
model_ncbp  = joblib.load(opj(derivpath_ncbp, "group_model_k5.joblib"))
model_ncbpmc = joblib.load(opj(derivpath_ncbpmc, "group_model_k5.joblib"))

# model_cap  = joblib.load(opj(derivpath_cap, "group_model_k5.joblib"))
# model_capmc = joblib.load(opj(derivpath_capmc, "group_model_k5.joblib"))
model_cap_pooled = joblib.load(
    opj(derivpath_cap_pooled, "group_model_k5.joblib")
)

model_cbp  = joblib.load(opj(derivpath_cbp, "group_model_k5.joblib"))
model_cbpmc = joblib.load(opj(derivpath_cbpmc, "group_model_k5.joblib"))

"""
    ⚠ WARNING ⚠
    
    The orders below are determined by spatial correlation matching
    between the discovered microstate maps and canonical A-f maps.
    They MUST be re-evaluated manually ANY time:
    DO NOT assume these remain stable across analyses.

"""

order_cap =            [ 1,  2,  4,  3,  0 ]
order_capmc =          [ 1,  2,  4,  3,  0 ]

order_ncbp =           [ 0,  4,  1,  3,  2 ]
order_ncbpmc =         [ 0,  1,  2,  3,  4 ]

order_cbp =            [ 0,  1,  4,  2,  3 ]
order_cbpmc =          [ 3,  4,  2,  1,  0 ]

cluster_names_target = ["A","B","C","D","E",] 
microstates = cluster_names_target[:]

# Reorder & rename 
try:
    model_ncbp.reorder_clusters(order=order_ncbp)
    model_ncbp.rename_clusters(new_names=cluster_names_target)
    joblib.dump(model_ncbp, opj(derivpath_ncbp, "group_model_k5_final.joblib"))
    print("ncbp: applied reorder/rename = saved group_model_k5_final.joblib")
except Exception as e:
    print(f"[WARN] ncbp reorder/rename failed: {e}")

try:
    model_ncbpmc.reorder_clusters(order=order_ncbpmc)
    model_ncbpmc.rename_clusters(new_names=cluster_names_target)
    joblib.dump(model_ncbpmc, opj(derivpath_ncbpmc, "group_model_k5_final.joblib"))
    print("ncbpmc: applied reorder/rename = saved group_model_k5_final.joblib")
except Exception as e:
    print(f"[WARN] ncbpmc reorder/rename failed: {e}")
     
try:
    model_cap_pooled.reorder_clusters(order=order_cap)
    model_cap_pooled.rename_clusters(new_names=cluster_names_target)
    joblib.dump(model_cap_pooled, opj(derivpath_cap_pooled, "pooled_group_model_k5_final.joblib"))
    print("cap-pooled: applied reorder/rename = saved pooled_group_model_k5_final.joblib")
except Exception as e:
    print(f"[WARN] cap-pooled reorder/rename failed: {e}")
    
try:
    model_cbp.reorder_clusters(order=order_cbp)
    model_cbp.rename_clusters(new_names=cluster_names_target)
    joblib.dump(model_cbp, opj(derivpath_cbp, "group_model_k5_final.joblib"))
    print("cbp: applied reorder/rename = saved group_model_k5_final.joblib")
except Exception as e:
    print(f"[WARN] cbp reorder/rename failed: {e}") 
    
try:
    model_cbpmc.reorder_clusters(order=order_cbpmc)
    model_cbpmc.rename_clusters(new_names=cluster_names_target)
    joblib.dump(model_cbpmc, opj(derivpath_cbpmc, "group_model_k5_final.joblib"))
    print("cbpmc: applied reorder/rename = saved group_model_k5_final.joblib")
except Exception as e:
    print(f"[WARN] cbpmc reorder/rename failed: {e}")
    
# Extract final cluster names (after potential renaming)
cluster_names_ncbp  = list(getattr(model_ncbp,  "cluster_names", cluster_names_target))
cluster_names_ncbpmc = list(getattr(model_ncbpmc, "cluster_names", cluster_names_target))

cluster_names_cap = list(getattr(model_cap_pooled, "cluster_names", cluster_names_target))
cluster_names_capmc = list(getattr(model_cap_pooled, "cluster_names", cluster_names_target))

cluster_names_cbp  = list(getattr(model_cbp,  "cluster_names", cluster_names_target))
cluster_names_cbpmc = list(getattr(model_cbpmc, "cluster_names", cluster_names_target))

# Plot both templates separately
fig_ncbp = model_ncbp.plot(sensors=False, contours=0,show=False)
fig_ncbp.suptitle("ncbp group microstates", fontsize=20)
out_svg_ncbp = opj(comparison_dir, "ncbp_group_microstates_k5.svg")
fig_ncbp.savefig(out_svg_ncbp, format="svg", dpi=600,
                bbox_inches="tight", transparent=True)
plt.close(fig_ncbp)

fig_ncbpmc = model_ncbpmc.plot(sensors=False, contours=0,show=False)
fig_ncbpmc.suptitle("ncbpmc group microstates", fontsize=20)
out_svg_ncbpmc = opj(comparison_dir, "ncbpmc_group_microstates_k5.svg")
fig_ncbpmc.savefig(out_svg_ncbpmc, format="svg", dpi=600,
                bbox_inches="tight", transparent=True)
plt.close(fig_ncbpmc)

fig_cap = model_cap_pooled.plot(sensors=False, contours=0,show=False)
fig_cap.suptitle("cap group microstates", fontsize=20)
out_svg_cap = opj(comparison_dir, "cap_group_microstates_k5.svg")
fig_cap.savefig(out_svg_cap, format="svg", dpi=600,
                bbox_inches="tight", transparent=True)
plt.close(fig_cap)

fig_capmc = model_cap_pooled.plot(sensors=False, contours=0,show=False)
fig_capmc.suptitle("capmc group microstates", fontsize=20)
out_svg_capmc = opj(comparison_dir, "capmc_group_microstates_k5.svg")
fig_capmc.savefig(out_svg_capmc, format="svg", dpi=600,
                bbox_inches="tight", transparent=True)
plt.close(fig_capmc)

fig_cbp = model_cbp.plot(sensors=False, contours=0,show=False)
fig_cbp.suptitle("cbp group microstates", fontsize=20)
out_svg_cbp = opj(comparison_dir, "cbp_group_microstates_k5.svg")
fig_cbp.savefig(out_svg_cbp, format="svg", dpi=600,
                bbox_inches="tight", transparent=True)
plt.close(fig_cbp)

fig_cbpmc = model_cbpmc.plot(sensors=False, contours=0,show=False)
fig_cbpmc.suptitle("cbpmc group microstates", fontsize=20)
out_svg_cbpmc = opj(comparison_dir, "cbpmc_group_microstates_k5.svg")
fig_cbpmc.savefig(out_svg_cbpmc, format="svg", dpi=600,
                bbox_inches="tight", transparent=True)
plt.close(fig_cbpmc)

# Plot all maps in 1 figure for easier visual comparison
models = {

    "Cap": model_cap_pooled,
    "Cap-MC": model_cap_pooled,
    "nCBP": model_ncbp,
    "nCBP-MC": model_ncbpmc,
    "CBP": model_cbp,
    "CBP-MC": model_cbpmc,
}

state_names = ["A", "B", "C", "D", "E"]

n_rows = len(models)
n_cols = 5

fig, axes = plt.subplots(
    n_rows,
    n_cols,
    figsize=(3.0 * n_cols, 2.6 * n_rows),
    constrained_layout=True
)

for row_idx, (group_name, model) in enumerate(models.items()):

    # Pycrostates usually stores maps as (n_clusters, n_channels)
    maps = model.cluster_centers_

    # Get MNE info from model
    info = model.info

    for col_idx in range(n_cols):
        ax = axes[row_idx, col_idx]

        mne.viz.plot_topomap(
            maps[col_idx],
            info,
            axes=ax,
            show=False,
            sensors=False,
            contours=0,
        )

        if row_idx == 0:
            ax.set_title(state_names[col_idx], fontsize=30, fontweight="bold")

        if col_idx == 0:
            ax.set_ylabel(group_name, fontsize=30, rotation=0, fontweight="bold")

fig.suptitle("Group microstate maps,", fontsize=40, fontweight="bold")

out_svg_all = opj(comparison_dir, "all_group_microstates_k5_A-E.svg")
fig.savefig(
    out_svg_all,
    format="svg",
    dpi=600,
    bbox_inches="tight",
    transparent=True
)

plt.close(fig)

# %%
def list_subjects_from_microstate_summary(datapath, derivpath_group):
    """
    Return subjects that:
    1. exist in the preprocessing folder
    2. are listed in subject_optimal_k_summary.csv from microstate analysis
    """
    summary_file = Path(derivpath_group) / "subject_optimal_k_summary.csv"

    if not summary_file.exists():
        raise FileNotFoundError(f"Missing microstate summary file: {summary_file}")

    summary_df = pd.read_csv(summary_file)
    microstate_subs = summary_df["subject"].astype(str).tolist()

    folder_subs = [
        s for s in os.listdir(datapath)
        if s.startswith("sub-") and Path(datapath, s).is_dir()
    ]

    valid_subs = sorted([s for s in microstate_subs if s in folder_subs])
    skipped_subs = sorted(set(folder_subs) - set(valid_subs))

    print(f"Subjects in preprocessing folder: {len(folder_subs)}")
    print(f"Subjects included from microstate summary: {len(valid_subs)}")
    print(f"Subjects excluded from microstate summary: {len(skipped_subs)}")

    return valid_subs

# -------------- Backfittings -------------------
all_long = []
all_P = []

# Useful for later paired alignment
P_by_group = {}
subjects_by_group = {}

# Containers for TANOVA maps
maps_cap = {ms: [] for ms in microstates}
maps_capmc = {ms: [] for ms in microstates}

maps_ncbp = {ms: [] for ms in microstates}
maps_ncbpmc = {ms: [] for ms in microstates}

maps_cbp = {ms: [] for ms in microstates}
maps_cbpmc = {ms: [] for ms in microstates}


backfit_specs = [
        # IMPORTANT: 
    # Cap and Cap-MC now use the SAME pooled template.
    ("Cap", datapath_cap, derivpath_cap, model_cap_pooled, cluster_names_cap, "cap_capmc_pooled"),
    ("Cap-MC", datapath_capmc, derivpath_capmc, model_cap_pooled, cluster_names_capmc, "cap_capmc_pooled"),
    
    ("nCBP", datapath_ncbp, derivpath_ncbp, model_ncbp, cluster_names_ncbp, "group_specific"),
    ("nCBP-MC", datapath_ncbpmc, derivpath_ncbpmc, model_ncbpmc, cluster_names_ncbpmc, "group_specific"),

    ("CBP", datapath_cbp, derivpath_cbp, model_cbp, cluster_names_cbp, "group_specific"),
    ("CBP-MC", datapath_cbpmc, derivpath_cbpmc, model_cbpmc, cluster_names_cbpmc, "group_specific"),
]

for group_name, datapath, derivpath_group, model_group, cluster_names, template_type in backfit_specs:

    print(f"\n=== Preparing backfitting: {group_name} ===")
    print(f"Template type: {template_type}")

    sub_ids = list_subjects_from_microstate_summary(
        datapath=datapath,
        derivpath_group=derivpath_group
    )

    subjects_by_group[group_name] = sub_ids

    print(f"=== Backfitting {group_name}: n={len(sub_ids)} ===")

    temporal_all = []
    P_list = []

    for sub_id in sub_ids:
        sub_out = Path(derivpath_group) / sub_id
        sub_out.mkdir(parents=True, exist_ok=True)

        raw = mne.io.read_raw_fif(
            opj(datapath, sub_id, f"{sub_id}_clean_raw.fif"),
            preload=True,
            verbose="ERROR"
        )

        raw.pick_types(eeg=True)
        raw.filter(l_freq=None, h_freq=40, verbose="ERROR")
        raw.resample(125, verbose="ERROR")
        
        segmentation = model_group.predict(
            raw,    
            factor=5,
            half_window_size=3,
            min_segment_length=5,
            reject_by_annotation=True,
            reject_edges=True
        )
            
        data = raw.get_data(picks="eeg")
        labels_attr = "labels_" if hasattr(segmentation, "labels_") else "labels"
        labels = getattr(segmentation, labels_attr)

        for state_idx, ms_name in enumerate(cluster_names_target):
            mask = labels == state_idx

            if mask.sum() == 0:
                continue

            topo = data[:, mask].mean(axis=1)

            if group_name == "Cap":
                maps_cap[ms_name].append(topo)
            elif group_name == "Cap-MC":
                maps_capmc[ms_name].append(topo)
            elif group_name == "nCBP":
                maps_ncbp[ms_name].append(topo)
            elif group_name == "nCBP-MC":
                maps_ncbpmc[ms_name].append(topo)
            elif group_name == "CBP":
                maps_cbp[ms_name].append(topo)
            elif group_name == "CBP-MC":
                maps_cbpmc[ms_name].append(topo)

        # Temporal metrics
        metrics = segmentation.compute_parameters()
        metrics["subject"] = sub_id
        metrics["Group"] = group_name
        metrics["Template"] = template_type

        temporal_all.append(pd.DataFrame([metrics]))

        # Save subject-level metrics.
        metrics_filename = "combined_microstate_metrics.csv"
        segmentation_filename = "combined_segmentation.svg"

        pd.DataFrame([metrics]).to_csv(
            opj(sub_out, metrics_filename),
            index=False
        )

        fig = segmentation.plot(tmin=1, tmax=5)
        fig.suptitle(
            f"{group_name} {sub_id} - Microstate Segmentation | {template_type}",
            fontsize=16
        )
        fig.savefig(
            opj(sub_out, segmentation_filename),
            dpi=600,
            bbox_inches="tight",
            transparent=True
        )
        plt.close(fig)

        # Transition matrix
        P_i = segmentation.compute_transition_matrix(
            stat="probability",
            ignore_repetitions=True
        )

        P_list.append(P_i)

    temporal_df = pd.concat(temporal_all, ignore_index=True)

    # Save group-level temporal metrics.
    temporal_filename = "temporal_microstate_metrics.csv"
    long_filename = "temporal_microstate_metrics_long.csv"

    temporal_df.to_csv(
        opj(derivpath_group, temporal_filename),
        index=False
    )

    # Build long-format per group
    long_df = []

    for name in cluster_names:
        cols_needed = [
            f"{name}_meandurs",
            f"{name}_timecov",
            f"{name}_occurrences",
            f"{name}_gev",
            f"{name}_mean_corr",
            "subject",
        ]

        missing_cols = [c for c in cols_needed if c not in temporal_df.columns]
        if missing_cols:
            raise KeyError(
                f"Missing columns for {group_name}, microstate {name}: {missing_cols}"
            )

        sub = temporal_df[cols_needed].copy()

        sub["Mean Duration (ms)"] = sub[f"{name}_meandurs"] * 1000.0
        sub["Time Coverage (%)"] = sub[f"{name}_timecov"] * 100.0
        sub["Occurrence (per s)"] = sub[f"{name}_occurrences"]
        sub["GEV (proportion)"] = sub[f"{name}_gev"]
        sub["Mean Correlation"] = sub[f"{name}_mean_corr"]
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
                "Mean Correlation",
                "subject",
            ]
        ]

        long_df.append(sub)

    temporal_long_group = pd.concat(long_df, ignore_index=True)

    temporal_long_group.to_csv(
        opj(derivpath_group, long_filename),
        index=False
    )

    P_array = np.stack(P_list, axis=0)

    all_long.append(temporal_long_group)
    all_P.append(P_array)

    P_by_group[group_name] = P_array

    if template_type == "cap_capmc_pooled":
        p_filename = f"P_{group_name.replace('-', '')}_pooled_cap_capmc.npy"
    else:
        p_filename = f"P_{group_name.replace('-', '')}_group_specific.npy"

    np.save(
        opj(derivpath_group, p_filename),
        P_array
    )

    print(f"{group_name}: P matrix shape = {P_array.shape}")
    
# Save combined outputs
temporal_long_all = pd.concat(all_long, ignore_index=True)

temporal_long_all .to_csv(
    opj(comparison_dir, "temporal_long_all_groups.csv"),
    index=False
)

print("\nBackfitting completed.")
print("P_by_group keys and shapes:")
for group_name, P in P_by_group.items():
    print(group_name, P.shape)

print("\nSubjects by group:")
for group_name, subs in subjects_by_group.items():
    print(group_name, len(subs))
    
# %%
# -------------- Plot transition heatmaps via Pycorstate -------------------
group_order = ["Cap", "Cap-MC", "nCBP", "nCBP-MC", "CBP", "CBP-MC", ]

# Save transition matrices
P_by_group = {
    group_name: all_P[i]
    for i, group_name in enumerate(group_order)
}

np.savez(
    opj(comparison_dir, "all_transition_matrices.npz"),
    **P_by_group,
    cluster_names=np.array(cluster_names_target)
)

# Mean transition matrices
mean_P_by_group = {}

for group_name, P in P_by_group.items():
    mean_P = np.mean(P, axis=0)
    mean_P_by_group[group_name] = mean_P

    pd.DataFrame(
        mean_P,
        index=cluster_names_target,
        columns=cluster_names_target
    ).to_csv(
        opj(comparison_dir, f"mean_transition_matrix_{group_name}.csv")
    )

    print(f"{group_name}: transition matrix shape = {P.shape}")
    print(f"{group_name}: mean transition row sums = {np.round(mean_P.sum(axis=1), 3)}")
    
# TANOVA map conversion
maps_by_group = {
    "Cap": maps_cap,
    "Cap-MC": maps_capmc,
    
    "nCBP": maps_ncbp,
    "nCBP-MC": maps_ncbpmc,

    "CBP": maps_cbp,
    "CBP-MC": maps_cbpmc,
}

# Convert lists to arrays
for group_name, maps_dict in maps_by_group.items():
    for ms in microstates:
        if len(maps_dict[ms]) > 0:
            maps_dict[ms] = np.vstack(maps_dict[ms])
        else:
            raise ValueError(f"No maps found for group={group_name}, microstate={ms}")

# Save all maps
maps_to_save = {}

for group_name, maps_dict in maps_by_group.items():
    for ms in microstates:
        maps_to_save[f"{group_name}_{ms}"] = maps_dict[ms]

np.savez(
    opj(comparison_dir, "subject_level_microstate_maps_for_TANOVA.npz"),
    **maps_to_save,
    microstates=np.array(microstates),
    groups=np.array(group_order)
)

# Plot mean transition matrix for each group 
all_values = np.concatenate([
    mean_P_by_group[group_name].ravel()
    for group_name in group_order
])

vmin = np.min(all_values)
vmax = np.max(all_values)

n_groups = len(group_order)
n_cols = 4
n_rows = int(np.ceil(n_groups / n_cols))

fig, axes = plt.subplots(
    n_rows,
    n_cols,
    figsize=(4 * n_cols, 4 * n_rows),
    sharex=True,
    sharey=True
)

axes = np.asarray(axes).flatten()

for i, group_name in enumerate(group_order):
    ax = axes[i]

    sns.heatmap(
        mean_P_by_group[group_name],
        ax=ax,
        annot=True,
        annot_kws={"size": 12},
        fmt=".2f",
        cmap="viridis",
        vmin=vmin,
        vmax=vmax,
        square=True,
        xticklabels=cluster_names_target,
        yticklabels=cluster_names_target,
        cbar=True
    )

    ax.set_title(f"{group_name} transition probabilities", fontsize=20)
    ax.set_xlabel("To", fontsize=18)
    ax.set_ylabel("From", fontsize=18)
    ax.tick_params(axis="both", labelsize=16)

# Hide empty subplot
for j in range(i + 1, len(axes)):
    axes[j].axis("off")

plt.tight_layout()

fig.savefig(
    opj(comparison_dir, "transition_heatmaps_all_groups.svg"),
    dpi=600,
    bbox_inches="tight",
    transparent=True
)

plt.close(fig)

# Plot requested transition difference heatmaps between group and hc pairs
comparison_pairs = [
    ("Cap", "Cap-MC"),
    ("nCBP", "nCBP-MC"),
    ("CBP", "CBP-MC"),
]

diff_by_pair = {}

for g1, g2 in comparison_pairs:
    if g1 not in mean_P_by_group:
        raise KeyError(f"{g1} not found in mean_P_by_group.")
    if g2 not in mean_P_by_group:
        raise KeyError(f"{g2} not found in mean_P_by_group.")

    diff = mean_P_by_group[g1] - mean_P_by_group[g2]
    diff_by_pair[(g1, g2)] = diff

    pd.DataFrame(
        diff,
        index=cluster_names_target,
        columns=cluster_names_target
    ).to_csv(
        opj(
            comparison_dir,
            f"mean_transition_matrix_difference_{g1}_minus_{g2}.csv"
        )
    )

max_abs_diff = max(
    np.max(np.abs(diff))
    for diff in diff_by_pair.values()
)

n_pairs = len(diff_by_pair)
n_cols = 3
n_rows = int(np.ceil(n_pairs / n_cols))

fig, axes = plt.subplots(
    n_rows,
    n_cols,
    figsize=(4.5 * n_cols, 4 * n_rows),
    sharex=True,
    sharey=True
)

axes = axes.flatten()

for i, ((g1, g2), diff) in enumerate(diff_by_pair.items()):
    ax = axes[i]

    sns.heatmap(
        diff,
        ax=ax,
        annot=True,
        annot_kws={"size": 12},
        fmt=".2f",
        cmap="coolwarm",
        center=0,
        vmin=-max_abs_diff,
        vmax=max_abs_diff,
        square=True,
        xticklabels=cluster_names_target,
        yticklabels=cluster_names_target,
        cbar=True
    )

    ax.set_title(f"{g1} vs {g2}", fontsize=20)
    ax.set_xlabel("To", fontsize=18)
    ax.set_ylabel("From", fontsize=18)
    ax.tick_params(axis="both", labelsize=16)

plt.tight_layout()

fig.savefig(
    opj(comparison_dir, "transition_difference_heatmaps_requested_pairs.svg"),
    dpi=600,
    bbox_inches="tight",
    transparent=True
)

plt.close(fig)

#%% # -------------- KDE plots for temporal metrics, by group and microstate --------------

microstate_order = ["A", "B", "C", "D", "E"]
comparison_dict = {
    "Cap vs Cap-MC": ["Cap", "Cap-MC"],
    "nCBP vs nCBP-MC": ["nCBP", "nCBP-MC"],
    "CBP vs CBP-MC": ["CBP", "CBP-MC"],
}

metrics_to_plot = [
    "GEV (proportion)",
    "Mean Duration (ms)",
    "Occurrence (per s)",
    "Time Coverage (%)",
]

microstate_order = sorted(temporal_long_all["Microstate"].dropna().unique().tolist())

palette = {
    "Cap": "#7b61c9",
    "Cap-MC": "#c6b7eb",
    "nCBP": "#c95a5a",
    "nCBP-MC": "#e89a9a",
    "CBP": "#4f8fc7",
    "CBP-MC": "#a9cbe8",
}

plot_df = temporal_long_all.copy()

plot_df["Comparison"] = np.nan

for comp_name, groups in comparison_dict.items():
    mask = plot_df["Group"].isin(groups)
    plot_df.loc[mask, "Comparison"] = comp_name

plot_df = plot_df.dropna(subset=["Comparison"]).copy()

plot_df["Microstate"] = pd.Categorical(
    plot_df["Microstate"],
    categories=microstate_order,
    ordered=True
)

plot_df["Comparison"] = pd.Categorical(
    plot_df["Comparison"],
    categories=list(comparison_dict.keys()),
    ordered=True
)

for metric in metrics_to_plot:

    df_metric = plot_df[
        ["Comparison", "Group", "Microstate", "subject", metric]
    ].copy()

    df_metric[metric] = pd.to_numeric(df_metric[metric], errors="coerce")
    df_metric = df_metric.dropna(subset=[metric])

    g = sns.displot(
        data=df_metric,
        x=metric,
        hue="Group",
        row="Comparison",
        col="Microstate",
        kind="kde",
        fill=True,              
        common_norm=False,
        facet_kws={
            "sharex": False,
            "sharey": False,
            "margin_titles": True,
        },
        palette=palette,
        linewidth=1.8,
        height=2.6,
        aspect=1.15,
    )

    g.set_axis_labels(metric, "Density", fontsize=18)
    g.set_titles(
    row_template="{row_name}",
    col_template="Microstate {col_name}"
)

    for ax in g.axes.flat:
        ax.set_title(ax.get_title(), fontsize=18, fontweight="bold")

    for ax in g.axes.flat:
        ax.grid(axis="y")
        ax.tick_params(axis="both", labelsize=16)

    g.fig.suptitle(
        f"{metric}",
        fontsize=20,
        fontweight="bold",
        y=1.07
    )
    
    for text in g._margin_titles_texts:
        text.set_fontsize(16)
        
    if g.legend is not None:
        g.legend.set_title("Group", prop={"size": 16})

    for text in g.legend.texts:
        text.set_fontsize(16)

    safe_metric = (
        metric.replace(" ", "_")
              .replace("(", "")
              .replace(")", "")
              .replace("/", "_")
              .replace("%", "percent")
    )

    g.fig.savefig(
        opj(comparison_dir, f"temporal_metrics_kde_displot_{safe_metric}.svg"),
        dpi=600,
        bbox_inches="tight",
        transparent=True
    )
    
    plt.close(g.fig)
    
# %%
# -------------- Group comparison analysis for all microstates' maps using TANOVA -------------------
def _normalize_map(m):
    """Center and normalize a map to unit norm."""
    m = np.asarray(m, float)
    m = m - m.mean()
    norm = np.linalg.norm(m)
    if norm == 0:
        return m
    return m / norm

def spatial_correlation(m1, m2, ignore_polarity=True):
    """Spatial correlation between two maps."""
    m1 = _normalize_map(m1)
    m2 = _normalize_map(m2)

    if ignore_polarity and np.dot(m1, m2) < 0:
        m2 = -m2

    corr = pg.corr(m1, m2, method="pearson")
    r = corr["r"].iloc[0]
    
    return r

def global_map_dissimilarity(m1, m2, ignore_polarity=True):
    """
    Global Map Dissimilarity (GMD) between two maps.

    If maps are normalized to unit norm, GMD is proportional to sqrt(1 - r),
    where r is spatial correlation. We use a standard formulation:

        GMD = sqrt( mean( (m1 - m2)^2 ) / 2 )

    Polarity can be ignored by flipping the second map if correlation < 0.
    """
    m1 = _normalize_map(m1)
    m2 = _normalize_map(m2)

    if ignore_polarity and np.dot(m1, m2) < 0:
        m2 = -m2
        
    diff2 = (m1 - m2) ** 2
    gmd = np.sqrt(np.mean(diff2) / 2.0)
    
    return gmd

def tanova_gmd_pair(maps_g1, maps_g2, n_perm=5000, random_state=42):
    """
    TANOVA-style permutation test based on Global Map Dissimilarity.

    maps_g1: array, shape n_subjects_group1 × n_channels
    maps_g2: array, shape n_subjects_group2 × n_channels
    """

    rng = np.random.default_rng(random_state)

    maps_g1 = np.asarray(maps_g1, dtype=float)
    maps_g2 = np.asarray(maps_g2, dtype=float)

    n_g1 = maps_g1.shape[0]
    n_g2 = maps_g2.shape[0]

    # Observed group-average maps
    mean_g1 = maps_g1.mean(axis=0)
    mean_g2 = maps_g2.mean(axis=0)

    GMD_obs = global_map_dissimilarity(
        mean_g1,
        mean_g2,
        ignore_polarity=True
    )

    r_obs = spatial_correlation(
        mean_g1,
        mean_g2,
        ignore_polarity=True
    )

    # Permutation
    all_maps = np.vstack([maps_g1, maps_g2])
    n_total = all_maps.shape[0]

    count = 0

    for _ in range(n_perm):
        perm_idx = rng.permutation(n_total)

        perm_g1 = all_maps[perm_idx[:n_g1], :]
        perm_g2 = all_maps[perm_idx[n_g1:], :]

        mean_perm_g1 = perm_g1.mean(axis=0)
        mean_perm_g2 = perm_g2.mean(axis=0)

        GMD_perm = global_map_dissimilarity(
            mean_perm_g1,
            mean_perm_g2,
            ignore_polarity=True
        )

        # Larger GMD = stronger topographic difference
        if GMD_perm >= GMD_obs:
            count += 1

    # Add-one correction avoids p=0
    p_perm = (count + 1) / (n_perm + 1)

    return {
        "GMD_obs": GMD_obs,
        "r_obs": r_obs,
        "p_perm": p_perm,
        "n_group1": n_g1,
        "n_group2": n_g2,
    }

microstates = temporal_long_all["Microstate"].unique()
tanova_results = []

tanova_results = []

comparison_pairs = [
    ("Cap", "Cap-MC"),
    ("nCBP", "nCBP-MC"),
    ("CBP", "CBP-MC"),
]

maps_by_group = {
    "nCBP": maps_ncbp,
    "nCBP-MC": maps_ncbpmc,
    "Cap": maps_cap,
    "Cap-MC": maps_capmc,
    "CBP": maps_cbp,
    "CBP-MC": maps_cbpmc,
}

for g1, g2 in comparison_pairs:
    print(f"\nRunning TANOVA: {g1} vs {g2}")

    for ms in microstates:
        maps_g1 = maps_by_group[g1][ms]
        maps_g2 = maps_by_group[g2][ms]
        
        res = tanova_gmd_pair(
            maps_g1=maps_g1,
            maps_g2=maps_g2,
            n_perm=5000,
            random_state=42
        )

        tanova_results.append({
            "Group1": g1,
            "Group2": g2,
            "Comparison": f"{g1}_vs_{g2}",
            "Microstate": ms,
            "n_Group1": res["n_group1"],
            "n_Group2": res["n_group2"],
            "GMD_obs": res["GMD_obs"],
            "r_obs": res["r_obs"],
            "p_perm": res["p_perm"],
        })

tanova_df = pd.DataFrame(tanova_results)

tanova_df["p_raw"] = tanova_df["p_perm"].astype(float)

# correction within each planned group comparison
tanova_df["p_corrected"] = np.nan
tanova_df["sig_corrected"] = 0

for comparison, idx in tanova_df.groupby("Comparison").groups.items():
    pvals = tanova_df.loc[idx, "p_raw"].values

    reject, p_corrected = pg.multicomp(
        pvals,
        alpha=0.05,
        method="fdr_bh"
    )

    tanova_df.loc[idx, "p_corrected"] = p_corrected
    tanova_df.loc[idx, "sig_corrected"] = reject.astype(int)

tanova_df["Significant"] = np.where(
    tanova_df["sig_corrected"] == 1,
    "Yes (corrected)",
    "No"
)

tanova_df.to_csv(
    opj(comparison_dir, "TANOVA_GMD_results_comparison_pairs.csv"),
    index=False
)
print("Saved TANOVA results to:", comparison_dir)

# %%
# -------------- Group comsparion analysis for transation using Independent and paired t-test (NHST) -------------------

def subject_number(sub_id):
    match = re.search(r"(\d+)$", str(sub_id))
    if match is None:
        raise ValueError(f"Cannot extract numeric ID from {sub_id}")
    return match.group(1)

def align_cap_pair(P_cap, cap_ids, P_capmc, capmc_ids):
    cap_map = {
        subject_number(sub_id): idx
        for idx, sub_id in enumerate(cap_ids)
    }

    capmc_map = {
        subject_number(sub_id): idx
        for idx, sub_id in enumerate(capmc_ids)
    }

    common_ids = sorted(set(cap_map) & set(capmc_map))

    print(f"Cap paired alignment: {len(common_ids)} matched subjects")
    print(f"Cap only excluded: {sorted(set(cap_map) - set(capmc_map))}")
    print(f"Cap-MC only excluded: {sorted(set(capmc_map) - set(cap_map))}")

    idx_cap = [cap_map[sid] for sid in common_ids]
    idx_capmc = [capmc_map[sid] for sid in common_ids]

    P_cap_aligned = P_cap[idx_cap, :, :]
    P_capmc_aligned = P_capmc[idx_capmc, :, :]

    print("Cap aligned shape:", P_cap_aligned.shape)
    print("Cap-MC aligned shape:", P_capmc_aligned.shape)

    return P_cap_aligned, P_capmc_aligned, common_ids

comparison_pairs = [
    ("Cap", "Cap-MC"),
    ("nCBP", "nCBP-MC"),
    ("CBP", "CBP-MC"),
]

transition_results = []

for g1, g2 in comparison_pairs:

    comparison_name = f"{g1}_vs_{g2}"

    P_g1 = P_by_group[g1]
    P_g2 = P_by_group[g2]

    paired = comparison_name == "Cap_vs_Cap-MC"

    if paired:
        P_g1, P_g2, matched_ids = align_cap_pair(
            P_g1,
            subjects_by_group[g1],
            P_g2,
            subjects_by_group[g2]
        )
        test_name = "paired_ttest"

    else:
        matched_ids = None
        test_name = "independent_ttest"

        print(
            f"{comparison_name}: independent test, "
            f"n1={P_g1.shape[0]}, n2={P_g2.shape[0]}"
        )

    for i, from_state in enumerate(cluster_names_target):
        for j, to_state in enumerate(cluster_names_target):

            if from_state == to_state:
                continue

            x = P_g1[:, i, j]
            y = P_g2[:, i, j]

            if paired:
                valid = np.isfinite(x) & np.isfinite(y)
                x_test = x[valid]
                y_test = y[valid]

                if len(x_test) != len(y_test):
                    raise ValueError(
                        f"Paired vectors unequal for {comparison_name}, "
                        f"{from_state}_to_{to_state}: "
                        f"{len(x_test)} vs {len(y_test)}"
                    )

            else:
                x_test = x[np.isfinite(x)]
                y_test = y[np.isfinite(y)]

            if len(x_test) < 2 or len(y_test) < 2:
                t_value = np.nan
                dof = np.nan
                p_value = np.nan
                cohen_d = np.nan
                ci95 = np.nan

            else:
                if paired:
                    stats = pg.ttest(
                        x_test,
                        y_test,
                        paired=True,
                        alternative="two-sided"
                    )
                else:
                    stats = pg.ttest(
                        x_test,
                        y_test,
                        paired=False,
                        alternative="two-sided"
                    )

            transition_results.append({
                "Group1": g1,
                "Group2": g2,
                "Comparison": comparison_name,
                "Test": test_name,
                "From": from_state,
                "To": to_state,
                "Transition": f"{from_state}_to_{to_state}",
                "n_Group1": len(x_test),
                "n_Group2": len(y_test),
                "n_Paired": len(x_test) if paired else np.nan,
                f"mean_{g1}": np.nanmean(x_test),
                f"mean_{g2}": np.nanmean(y_test),
                "mean_diff_Group1_minus_Group2": np.nanmean(x_test) - np.nanmean(y_test),
                "t_value": stats["T"].iloc[0],
                "dof": stats["dof"].iloc[0],
                "p_value": stats["p_val"].iloc[0],
                "cohen_d": stats["cohen_d"].iloc[0],
                "CI95%": stats["CI95"].iloc[0]
            })

transition_df = pd.DataFrame(transition_results)

# correction within each planned group comparison
transition_df["p_corrected"] = np.nan
transition_df["significant_corrected"] = 0

for comparison, idx in transition_df.groupby("Comparison").groups.items():

    pvals = transition_df.loc[idx, "p_value"].to_numpy()
    valid = np.isfinite(pvals)

    if valid.sum() == 0:
        continue

    reject, p_corrected = pg.multicomp(
        pvals[valid],
        alpha=0.05,
        method="fdr_bh"
    )

    valid_indices = transition_df.loc[idx].index[valid]

    transition_df.loc[valid_indices, "p_corrected"] = p_corrected
    transition_df.loc[valid_indices, "significant_corrected"] = reject.astype(int)

transition_df.to_csv(
    opj(comparison_dir, "NHST_transition_probability_stats.csv"),
    index=False
)

print(transition_df)
print("Saved NHST transition probability comparison results.")

# %%
# -------------- Plot the heatmap for each group comparison -------------------

cluster_names_target = ["A", "B", "C", "D", "E"]

comparison_order = [
    "Cap_vs_Cap-MC",
    "nCBP_vs_nCBP-MC",
    "CBP_vs_CBP-MC",
]

comparison_titles = {
    "Cap_vs_Cap-MC": "Cap vs Cap-MC",
    "nCBP_vs_nCBP-MC": "nCBP vs nCBP-MC",
    "CBP_vs_CBP-MC": "CBP vs CBP-MC",
}

def pcorr_star(p):
    if pd.isna(p):
        return ""
    elif p < 0.001:
        return "***"
    elif p < 0.01:
        return "**"
    elif p < 0.05:
        return "*"
    else:
        return ""
    
t_mats = {}
p_mats = {}

for comparison in comparison_order:

    df_comp = transition_df.loc[
        transition_df["Comparison"] == comparison
    ].copy()

    t_mat = pd.DataFrame(
        np.nan,
        index=cluster_names_target,
        columns=cluster_names_target
    )
    
    p_mat = pd.DataFrame(
        np.nan,
        index=cluster_names_target,
        columns=cluster_names_target
    )

    for _, row in df_comp.iterrows():
        from_state = row["From"]
        to_state = row["To"]
        
        t_mat.loc[
            from_state,
            to_state
        ] = row["t_value"]

        p_mat.loc[
            from_state,
            to_state
        ] = row["p_corrected"]


    # Keep diagonal empty
    for state in cluster_names_target:
        t_mat.loc[state, state] = np.nan
        p_mat.loc[state, state] = np.nan
        
    t_mats[comparison] = t_mat
    p_mats[comparison] = p_mat

all_t_values = np.concatenate([
    mat.to_numpy(dtype=float).ravel()
    for mat in t_mats.values()
])

all_t_values = all_t_values[
    np.isfinite(all_t_values)
]

max_abs_t = np.nanmax(np.abs(all_t_values))

# Plot heatmaps
sns.set_theme(
    style="white",
    context="paper"
)

fig, axes = plt.subplots(
    nrows=1,
    ncols=len(comparison_order),
    figsize=(18, 6),
    sharex=True,
    sharey=True
)

if len(comparison_order) == 1:
    axes = [axes]


# Reserve space for one common colorbar
fig.subplots_adjust(
    left=0.14,
    right=0.90,
    bottom=0.15,
    top=0.82,
    wspace=0.12
)

cbar_ax = fig.add_axes([
    0.92,
    0.20,
    0.018,
    0.55
])

for i, comparison in enumerate(
    comparison_order
):

    ax = axes[i]

    t_mat = t_mats[comparison]
    p_mat = p_mats[comparison]

    t_values = t_mat.to_numpy(
        dtype=float
    )

    p_values = p_mat.to_numpy(
        dtype=float
    )

    mask = ~np.isfinite(
        t_values
    )

    # Only the final panel creates the common colorbar
    show_colorbar = (
        i == len(comparison_order) - 1
    )
    
    norm = TwoSlopeNorm(
    vmin=-5,
    vcenter=0,
    vmax=5
)

    heat = sns.heatmap(
        t_mat,
        ax=ax,
        norm=norm,
        mask=mask,
        cmap="RdBu_r",
        annot=False,
        xticklabels=cluster_names_target,
        yticklabels=cluster_names_target,
        linewidths=1.0,
        linecolor="white",
        cbar=show_colorbar,
        cbar_ax=(
            cbar_ax
            if show_colorbar
            else None
        ),
        cbar_kws={
            "label": "t statistic"
        }
    )

    for row in range(
        len(cluster_names_target)
    ):
        for col in range(
            len(cluster_names_target)
        ):

            # Diagonal/self-transition
            if row == col:

                ax.add_patch(
                    Rectangle(
                        (col, row),
                        1,
                        1,
                        facecolor="#E8E8E8",
                        edgecolor="white",
                        linewidth=1.0,
                        zorder=3
                    )
                )

                ax.text(
                    col + 0.5,
                    row + 0.5,
                    "—",
                    ha="center",
                    va="center",
                    fontsize=18,
                    color="#777777",
                    zorder=4
                )

                continue


            t_value = t_values[
                row,
                col
            ]

            p_corrected = p_values[
                row,
                col
            ]

            if not np.isfinite(t_value):
                continue
            # Select text color based on cell intensity
            text_color = (
                "white"
                if abs(t_value)
                >= 0.60 * max_abs_t
                else "black"
            )
            # Main t-statistic annotation
            ax.text(
                col + 0.5,
                row + 0.53,
                f"{t_value:+.2f}",
                ha="center",
                va="center",
                fontsize=16,
                color=text_color,
                zorder=4
            )


            star = pcorr_star(
                p_corrected
            )

            if star:

                # Put stars in upper-right corner
                ax.text(
                    col + 0.91,
                    row + 0.08,
                    star,
                    ha="right",
                    va="top",
                    fontsize=20,
                    fontweight="bold",
                    color=text_color,
                    zorder=5
                )

                ax.add_patch(
                    Rectangle(
                        (col, row),
                        1,
                        1,
                        fill=False,
                        edgecolor="black",
                        linewidth=1.8,
                        zorder=5
                    )
                )

    ax.set_title(
        comparison_titles.get(
            comparison,
            comparison
        ),
        fontsize=22,
        pad=14,
        fontweight="bold"
    )

    ax.set_xlabel(
        "To",
        fontsize=22
    )

    if i == 0:
        ax.set_ylabel(
            "From",
            fontsize=22
        )
    else:
        ax.set_ylabel("")
        ax.tick_params(
            axis="y",
            labelleft=False
        )

    ax.tick_params(
        axis="both",
        labelsize=20,
        length=4
    )

    ax.set_xticklabels(
        cluster_names_target,
        rotation=0
    )

    ax.set_yticklabels(
        cluster_names_target,
        rotation=0
    )

cbar = axes[-1].collections[0].colorbar

cbar.set_label(
    "t statistic",
    fontsize=22,
    labelpad=12
)

cbar.ax.tick_params(
    labelsize=20
    
)
fig.suptitle(
    "Transition probability differences between pain and matched control",
    fontsize=22,
    fontweight="bold",
    y=0.96
)

fig.savefig(
    opj(
    comparison_dir,
    "transition_probability_heatmap.svg"
),
    dpi=600,
    format="svg",
    bbox_inches="tight",
    transparent=False
)

plt.close(fig)


# %%
# -------------------Across-pair comparison of transition-probability differences-------------------
# GEE difference-of-differences analysis
#
# Outcomes:
#   20 directed non-self transitions among microstates A-E
#
# Contrasts:
#   (nCBP - nCBP-MC) - (Cap - Cap-MC)
#   (CBP - CBP-MC) - (Cap - Cap-MC)
#   (nCBP - nCBP-MC) - (CBP - CBP-MC)

cluster_names_target = ["A", "B", "C", "D", "E"]

group_order = [
    "Cap",
    "Cap-MC",
    "nCBP",
    "nCBP-MC",
    "CBP",
    "CBP-MC",
]

# Helper functions
def subject_number(sub_id):
    """
    Extract trailing numeric subject identifier.

    Examples
    --------
    sub-cap001   -> 001
    sub-capmc017 -> 017
    """
    match = re.search(r"(\d+)$", str(sub_id))

    if match is None:
        raise ValueError(
            f"Cannot extract numeric ID from subject: {sub_id}"
        )
    return match.group(1)


def scalar(x):
    """
    Safely convert scalar-like statsmodels output to float.
    """
    return float(np.asarray(x).reshape(-1)[0])

# Validate transition arrays
for group in group_order:

    if group not in P_by_group:
        raise KeyError(
            f"{group} not found in P_by_group."
        )

    if group not in subjects_by_group:
        raise KeyError(
            f"{group} not found in subjects_by_group."
        )

    P_group = np.asarray(P_by_group[group])
    subjects_group = list(subjects_by_group[group])

    if P_group.ndim != 3:
        raise ValueError(
            f"{group}: transition array must have shape "
            f"(subjects, states, states), found {P_group.shape}"
        )

    if P_group.shape[1:] != (
        len(cluster_names_target),
        len(cluster_names_target),
    ):
        raise ValueError(
            f"{group}: expected transition matrices of shape "
            f"(5, 5), found {P_group.shape[1:]}"
        )

    if P_group.shape[0] != len(subjects_group):
        raise ValueError(
            f"{group}: number of transition matrices "
            f"({P_group.shape[0]}) does not match number of "
            f"subject IDs ({len(subjects_group)})."
        )

# Convert P_by_group to long format
# One row per:
# subject × group × directed transition
transition_long_rows = []

for group in group_order:

    P_group = np.asarray(
        P_by_group[group],
        dtype=float
    )

    subject_ids = list(
        subjects_by_group[group]
    )

    for subject_idx, subject_id in enumerate(subject_ids):

        subject_num = subject_number(subject_id)

        for i, from_state in enumerate(cluster_names_target):
            for j, to_state in enumerate(cluster_names_target):

                # Exclude self-transitions
                if i == j:
                    continue

                transition_long_rows.append({
                    "subject": str(subject_id),
                    "Subject_Num": subject_num,
                    "Group": group,
                    "From": from_state,
                    "To": to_state,
                    "Transition": f"{from_state}_to_{to_state}",
                    "TransitionProbability": P_group[
                        subject_idx,
                        i,
                        j
                    ],
                })


transition_long = pd.DataFrame(
    transition_long_rows
)

transition_long["From"] = pd.Categorical(
    transition_long["From"],
    categories=cluster_names_target,
    ordered=True
)

transition_long["To"] = pd.Categorical(
    transition_long["To"],
    categories=cluster_names_target,
    ordered=True
)

# Adding sex and age to the df
demographics_df = pd.read_csv(comparison_dir, "demographic_data_all_groups.csv")
covariates_df = demographics_df[
    [
        "Group",
        "subject",
        "Age",
        "Sex",
    ]
].copy()

# Merge age and sex into transition df
transition_long = transition_long.merge(
    covariates_df,
    on=["Group", "subject"],
    how="left",
    validate="many_to_one"
)

# Check missing covariates
missing_covariates = transition_long.loc[
    transition_long[["Age", "Sex"]].isna().any(axis=1),
    ["Group", "subject", "Age", "Sex"]
].drop_duplicates()

if not missing_covariates.empty:
    print("Subjects with missing Age/Sex after merge:")
    print(missing_covariates)

    raise ValueError(
        "Some subjects are missing Age or Sex after merging covariates."
    )
    
# Treat sex as categorical
transition_long["Sex"] = transition_long["Sex"].astype("category")


# Define Pair and Condition
pair_map = {
    "Cap": "Cap",
    "Cap-MC": "Cap",
    
    "nCBP": "nCBP",
    "nCBP-MC": "nCBP",
    
    "CBP": "CBP",
    "CBP-MC": "CBP",
}

condition_map = {
    "Cap": "Pain",
    "Cap-MC": "Control",
    
    "nCBP": "Pain",
    "nCBP-MC": "Control",
    
    "CBP": "Pain",
    "CBP-MC": "Control",
}

transition_long["Pair"] = (
    transition_long["Group"]
    .map(pair_map)
)

transition_long["Condition"] = (
    transition_long["Group"]
    .map(condition_map)
)

transition_long = transition_long.dropna(
    subset=[
        "Pair",
        "Condition",
        "TransitionProbability",
    ]
).copy()

transition_long["Pair"] = pd.Categorical(
    transition_long["Pair"],
    categories=["Cap", "nCBP", "CBP"],
    ordered=True
)

transition_long["Condition"] = pd.Categorical(
    transition_long["Condition"],
    categories=["Control", "Pain"],
    ordered=True
)

# Identify matched Cap/Cap-MC participants
cap_rows = transition_long.loc[
    transition_long["Pair"] == "Cap"
].copy()

cap_ids = set(
    cap_rows.loc[
        cap_rows["Group"] == "Cap",
        "Subject_Num"
    ]
)

capmc_ids = set(
    cap_rows.loc[
        cap_rows["Group"] == "Cap-MC",
        "Subject_Num"
    ]
)

common_cap_ids = sorted(
    cap_ids & capmc_ids
)

print(
    f"Matched Cap subjects: {len(common_cap_ids)}"
)

print(
    f"Cap only excluded: "
    f"{sorted(cap_ids - capmc_ids)}"
)

print(
    f"Cap-MC only excluded: "
    f"{sorted(capmc_ids - cap_ids)}"
)

# Keep all independent observations,
# but only matched Cap/Cap-MC participants
transition_long = transition_long.loc[
    (transition_long["Pair"] != "Cap")
    |
    (
        (transition_long["Pair"] == "Cap")
        &
        transition_long["Subject_Num"].isin(
            common_cap_ids
        )
    )
].copy()

# ------------------------------------------------------------
# Create subject-clustering ID
#
# Cap:
#   same ID across pain and control conditions
#
# ncbp and CBP:
#   unique IDs across independent groups
# ------------------------------------------------------------
transition_long["Subject_Model"] = np.where(
    transition_long["Pair"] == "Cap",

    "Cap_"
    + transition_long["Subject_Num"].astype(str),

    transition_long["Pair"].astype(str)
    + "_"
    + transition_long["Group"].astype(str)
    + "_"
    + transition_long["subject"].astype(str)
)

# %%
# Fit one GEE model per directed transition
transition_difference_results = []

for from_state in cluster_names_target:
    for to_state in cluster_names_target:

        if from_state == to_state:
            continue

        transition_name = f"{from_state}_to_{to_state}"

        data_transition = transition_long.loc[
            transition_long["Transition"] == transition_name,
            [
                "Subject_Model",
                "Pair",
                "Condition",
                "TransitionProbability",
                "Age_c",
                "Sex",
            ]
        ].dropna().copy()

        formula = (
            "TransitionProbability ~ "
            'C(Pair, Treatment(reference="Cap")) * '
            'C(Condition, Treatment(reference="Control")) + '
            "Age_c + C(Sex)"
        )

        try:
            gee_model = smf.gee(
                formula=formula,
                groups="Subject_Model",
                data=data_transition,
                family=sm.families.Gaussian(),
                cov_struct=sm.cov_struct.Exchangeable()
            )

            res = gee_model.fit()

            params = res.params.index.tolist()

            ncbp_interaction_candidates = [
                parameter
                for parameter in params
                if (
                    'C(Pair, Treatment(reference="Cap"))'
                    "[T.nCBP]"
                    in parameter
                )
                and (
                    'C(Condition, Treatment(reference="Control"))'
                    "[T.Pain]"
                    in parameter
                )
                and ":" in parameter
            ]

            cbp_interaction_candidates = [
                parameter
                for parameter in params
                if (
                    'C(Pair, Treatment(reference="Cap"))'
                    "[T.CBP]"
                    in parameter
                )
                and (
                    'C(Condition, Treatment(reference="Control"))'
                    "[T.Pain]"
                    in parameter
                )
                and ":" in parameter
            ]

            if (
                len(ncbp_interaction_candidates) != 1
                or
                len(cbp_interaction_candidates) != 1
            ):
                raise ValueError(
                    "Could not identify interaction terms. "
                    f"nCBP candidates={ncbp_interaction_candidates}; "
                    f"CBP candidates={cbp_interaction_candidates}; "
                    f"all params={params}"
                )

            ncbp_interaction_name = ncbp_interaction_candidates[0]
            cbp_interaction_name = cbp_interaction_candidates[0]

            def run_transition_contrast(
                weights_dict,
                contrast_label,
            ):
                """
                Test one linear contrast of adjusted GEE coefficients.
                """
                L = np.zeros(
                    len(params),
                    dtype=float
                )

                for parameter_name, weight in weights_dict.items():

                    parameter_idx = params.index(
                        parameter_name
                    )

                    L[parameter_idx] = weight

                test = res.t_test(L)

                estimate = scalar(
                    test.effect
                )

                se = scalar(
                    test.sd
                )

                z_value = scalar(
                    test.tvalue
                )

                p_value = scalar(
                    test.pvalue
                )

                ci_low = estimate - 1.96 * se
                ci_high = estimate + 1.96 * se

                return {
                    "From": from_state,
                    "To": to_state,
                    "Transition": transition_name,
                    "Contrast": contrast_label,
                    "estimate_difference_of_differences": estimate,
                    "SE": se,
                    "CI95_low": ci_low,
                    "CI95_high": ci_high,
                    "z_value": z_value,
                    "p_value": p_value,
                    "n_rows": len(data_transition),
                    "n_subjects": data_transition[
                        "Subject_Model"
                    ].nunique(),
                    "Adjusted_for_age": True,
                    "Adjusted_for_sex": True,
                    "Model": formula,
                    "Converged": True,
                }

            transition_difference_results.append(
                run_transition_contrast(
                    {
                        ncbp_interaction_name: 1
                    },
                    "nCBP_minus_Cap_difference"
                )
            )

            transition_difference_results.append(
                run_transition_contrast(
                    {
                        cbp_interaction_name: 1
                    },
                    "CBP_minus_Cap_difference"
                )
            )

            transition_difference_results.append(
                run_transition_contrast(
                    {
                        ncbp_interaction_name: 1,
                        cbp_interaction_name: -1,
                    },
                    "nCBP_minus_CBP_difference"
                )
            )

        except Exception as error:

            print(
                f"[WARN] Failed transition "
                f"{transition_name}: {error}"
            )

            for failed_contrast in [
                "nCBP_minus_Cap_difference",
                "CBP_minus_Cap_difference",
                "nCBP_minus_CBP_difference",
            ]:
                transition_difference_results.append({
                    "From": from_state,
                    "To": to_state,
                    "Transition": transition_name,
                    "Contrast": failed_contrast,
                    "estimate_difference_of_differences": np.nan,
                    "SE": np.nan,
                    "CI95_low": np.nan,
                    "CI95_high": np.nan,
                    "z_value": np.nan,
                    "p_value": np.nan,
                    "n_rows": len(data_transition),
                    "n_subjects": data_transition[
                        "Subject_Model"
                    ].nunique()
                    if "Subject_Model" in data_transition.columns
                    else np.nan,
                    "Adjusted_for_age": True,
                    "Adjusted_for_sex": True,
                    "Model": formula,
                    "Converged": False,
                    "Error": str(error),
                })

transition_difference_df = pd.DataFrame(
    transition_difference_results
)

transition_difference_df["p_corrected"] = np.nan
transition_difference_df["sig_corrected"] = 0

for contrast, idx in transition_difference_df.groupby("Contrast").groups.items():

    pvals = transition_difference_df.loc[idx, "p_value"].to_numpy(dtype=float)
    valid = np.isfinite(pvals)

    if valid.sum() == 0:
        continue

    reject, p_corrected, _, _ = multipletests(
        pvals[valid],
        alpha=0.05,
        method="fdr_bh"
    )

    valid_indices = transition_difference_df.loc[idx].index[valid]

    transition_difference_df.loc[
        valid_indices, "p_corrected"
    ] = p_corrected

    transition_difference_df.loc[
        valid_indices, "sig_corrected"
    ] = reject.astype(int)
    

transition_difference_df["Significant"] = np.where(
    transition_difference_df[
        "sig_corrected"
    ] == 1,
    "Yes (corrected)",
    "No"
)

contrast_order = [
    "nCBP_minus_Cap_difference",
    "CBP_minus_Cap_difference",
    "nCBP_minus_CBP_difference",
]

transition_difference_df["From"] = pd.Categorical(
    transition_difference_df["From"],
    categories=cluster_names_target,
    ordered=True
)

transition_difference_df["To"] = pd.Categorical(
    transition_difference_df["To"],
    categories=cluster_names_target,
    ordered=True
)

transition_difference_df["Contrast"] = pd.Categorical(
    transition_difference_df["Contrast"],
    categories=contrast_order,
    ordered=True
)

transition_difference_df = (
    transition_difference_df
    .sort_values(
        [
            "Contrast",
            "From",
            "To",
        ]
    )
    .reset_index(drop=True)
)

transition_long.to_csv(
    opj(
        comparison_dir,
        "GEE_transition_probability_long.csv"
    ),
    index=False
)

transition_difference_df.to_csv(
    opj(
        comparison_dir,
        "GEE_transition_across_pair_difference_contrasts.csv"
    ),
    index=False
)

# %%
# -------------------Plot heatmaps of GEE difference-of-differences contrasts-------------------

# Significance stars
def pcorr_star(p):
    if pd.isna(p):
        return ""
    elif p < 0.001:
        return "***"
    elif p < 0.01:
        return "**"
    elif p < 0.05:
        return "*"
    return ""

gee_transition_heat_df = transition_difference_df.copy()

if "Converged" in gee_transition_heat_df.columns:
    gee_transition_heat_df = gee_transition_heat_df.loc[
        gee_transition_heat_df["Converged"] != False
    ].copy()

gee_transition_heat_df = gee_transition_heat_df.loc[
    gee_transition_heat_df["Contrast"].notna()
].copy()


required_columns = [
    "From",
    "To",
    "Contrast",
    "estimate_difference_of_differences",
    "z_value",
    "p_corrected",
]

missing_columns = [
    col
    for col in required_columns
    if col not in gee_transition_heat_df.columns
]

if missing_columns:
    raise KeyError(
        f"Missing required columns: {missing_columns}"
    )

contrast_labels = {
    "nCBP_minus_Cap_difference":
        "nCBP difference − Cap difference",

    "CBP_minus_Cap_difference":
        "CBP difference − Cap difference",

    "nCBP_minus_CBP_difference":
        "nCBP difference − CBP difference",
}

gee_transition_heat_df["Contrast_label"] = (
    gee_transition_heat_df["Contrast"]
    .astype(str)
    .map(contrast_labels)
    .fillna(
        gee_transition_heat_df["Contrast"].astype(str)
    )
)

contrast_order = [
    "nCBP difference − Cap difference",
    "CBP difference − Cap difference",
    "nCBP difference − CBP difference",
]

microstate_order = ["A", "B", "C", "D", "E"]

gee_transition_heat_df["From"] = pd.Categorical(
    gee_transition_heat_df["From"],
    categories=microstate_order,
    ordered=True
)

gee_transition_heat_df["To"] = pd.Categorical(
    gee_transition_heat_df["To"],
    categories=microstate_order,
    ordered=True
)

z_mats = {}
# estimate_mats = {}
p_mats = {}

for contrast_label in contrast_order:

    contrast_df = gee_transition_heat_df.loc[
        gee_transition_heat_df["Contrast_label"] == contrast_label
    ].copy()

    z_mat = (
        contrast_df.pivot(
            index="From",
            columns="To",
            values="z_value"
        )
        .reindex(
            index=microstate_order,
            columns=microstate_order
        )
    )

    estimate_mat = (
        contrast_df.pivot(
            index="From",
            columns="To",
            values="estimate_difference_of_differences"
        )
        .reindex(
            index=microstate_order,
            columns=microstate_order
        )
    )

    p_mat = (
        contrast_df.pivot(
            index="From",
            columns="To",
            values="p_corrected"
        )
        .reindex(
            index=microstate_order,
            columns=microstate_order
        )
    )

    for state in microstate_order:
        z_mat.loc[state, state] = np.nan
        # estimate_mat.loc[state, state] = np.nan
        p_mat.loc[state, state] = np.nan

    z_mats[contrast_label] = z_mat
    # estimate_mats[contrast_label] = estimate_mat
    p_mats[contrast_label] = p_mat

all_z_values = np.concatenate([
    mat.to_numpy(dtype=float).ravel()
    for mat in z_mats.values()
])

all_z_values = all_z_values[
    np.isfinite(all_z_values)
]

if len(all_z_values) == 0:
    raise ValueError(
        "No finite GEE z statistics were found."
    )

max_abs_z = np.nanmax(
    np.abs(all_z_values)
)

norm = TwoSlopeNorm(
    vmin=-5,
    vcenter=0,
    vmax=5
)

sns.set_theme(
    style="white",
    context="paper"
)

fig, axes = plt.subplots(
    nrows=1,
    ncols=len(contrast_order),
    figsize=(18, 6),
    sharex=True,
    sharey=True
)

if len(contrast_order) == 1:
    axes = [axes]


fig.subplots_adjust(
    left=0.14,
    right=0.90,
    bottom=0.15,
    top=0.82,
    wspace=0.12
)

cbar_ax = fig.add_axes([
    0.92,
    0.20,
    0.018,
    0.55
])

for i, contrast_label in enumerate(
    contrast_order
):

    ax = axes[i]

    z_mat = z_mats[contrast_label]
    # estimate_mat = estimate_mats[contrast_label]
    p_mat = p_mats[contrast_label]

    z_values = z_mat.to_numpy(
        dtype=float
    )

    # estimate_values = estimate_mat.to_numpy(
    #     dtype=float
    # )

    p_values = p_mat.to_numpy(
        dtype=float
    )

    mask = ~np.isfinite(
        z_values
    )

    show_colorbar = (
        i == len(contrast_order) - 1
    )

    heat = sns.heatmap(
        z_mat,
        ax=ax,
        norm=norm,
        mask=mask,
        cmap="RdBu_r",
        annot=False,
        xticklabels=microstate_order,
        yticklabels=microstate_order,
        linewidths=1.0,
        linecolor="white",
        cbar=show_colorbar,
        cbar_ax=(
            cbar_ax
            if show_colorbar
            else None
        ),
        cbar_kws={
            "label": "Signed GEE z statistic"
        }
    )

    for row in range(
        len(microstate_order)
    ):
        for col in range(
            len(microstate_order)
        ):

            if row == col:

                ax.add_patch(
                    Rectangle(
                        (col, row),
                        1,
                        1,
                        facecolor="#E8E8E8",
                        edgecolor="white",
                        linewidth=1.0,
                        zorder=3
                    )
                )

                ax.text(
                    col + 0.5,
                    row + 0.5,
                    "—",
                    ha="center",
                    va="center",
                    fontsize=18,
                    color="#777777",
                    zorder=4
                )

                continue


            z_value = z_values[
                row,
                col
            ]

            # estimate = estimate_values[
            #     row,
            #     col
            # ]

            p_corrected = p_values[
                row,
                col
            ]


            if not np.isfinite(z_value):
                continue


            text_color = (
                "white"
                if abs(z_value)
                >= 0.60 * 5
                else "black"
            )

            # Raw difference-of-differences estimate
            ax.text(
                col + 0.5,
                row + 0.53,
                f"{z_value:+.2f}",
                ha="center",
                va="center",
                fontsize=18,
                color=text_color,
                zorder=4
            )


            star = pcorr_star(
                p_corrected
            )

            if star:

                ax.text(
                    col + 0.91,
                    row + 0.08,
                    star,
                    ha="right",
                    va="top",
                    fontsize=20,
                    fontweight="bold",
                    color=text_color,
                    zorder=5
                )

                ax.add_patch(
                    Rectangle(
                        (col, row),
                        1,
                        1,
                        fill=False,
                        edgecolor="black",
                        linewidth=1.8,
                        zorder=5
                    )
                )

    ax.set_title(
        contrast_label,
        fontsize=20,
        pad=14,
        fontweight="bold"
    )

    ax.set_xlabel(
        "To",
        fontsize=22
    )

    if i == 0:
        ax.set_ylabel(
            "From",
            fontsize=22
        )
    else:
        ax.set_ylabel("")
        ax.tick_params(
            axis="y",
            labelleft=False
        )

    ax.tick_params(
        axis="both",
        labelsize=20,
        length=4
    )

    ax.set_xticklabels(
        microstate_order,
        rotation=0
    )

    ax.set_yticklabels(
        microstate_order,
        rotation=0
    )

cbar = axes[-1].collections[0].colorbar

cbar.set_label(
    "Signed GEE z statistic",
    fontsize=22,
    labelpad=12
)

cbar.ax.tick_params(
    labelsize=20
)

fig.suptitle(
    (
        "Across-pain-type differences in "
        "transition probability"
    ),
    fontsize=22,
    fontweight="bold",
    y=0.96
)

fig.savefig(
    opj(
        comparison_dir,
        "GEE_transition_across_pair_difference_heatmap.svg"
    ),
    dpi=600,
    format="svg",
    bbox_inches="tight",
    transparent=False
)

plt.close(fig)

# %%
# -------------- Group comsparion analysis for temporal metrics using NHST -------------------
# Temporal microstate metric analysis
# Omnibus + post-hoc models
cluster_names_target = ["A", "B", "C", "D", "E"]

metrics = [
    "Mean Duration (ms)",
    "Time Coverage (%)",
    "Occurrence (per s)",
    "GEV (proportion)",
]

df= temporal_long_all.copy()

df["Microstate"] = pd.Categorical(
    df["Microstate"],
    categories=cluster_names_target,
    ordered=True
)

def subject_number(sub_id):
    match = re.search(r"(\d+)$", str(sub_id))
    if match is None:
        raise ValueError(f"Cannot extract numeric ID from {sub_id}")
    return match.group(1)

df["Subject_Num"] = df["subject"].astype(str).apply(subject_number)

# For independent comparisons, make subject IDs unique across groups
df["Subject_Model"] = df["Group"].astype(str) + "_" + df["subject"].astype(str)

# For Cap paired comparison, use common numeric subject ID
is_cap = df["Group"].isin(["Cap", "Cap-MC"])
df.loc[is_cap, "Subject_Model"] = df.loc[is_cap, "Subject_Num"]

# Create condition label
df["Condition"] = np.where(
    df["Group"].isin(["nCBP", "Cap", "CBP"]),
    "Pain",
    "Control"
)

df["Condition"] = pd.Categorical(
    df["Condition"],
    categories=["Control", "Pain"],
    ordered=True
)

df.to_csv(
    opj(comparison_dir, "temporal_long_all_for_stats.csv"),
    index=False
)

# Run omnibus mixed ANOVA for each metric in independent_pairs (nCBP vs nCBP-MC, CBP vs CBP-MC)
omnibus_results = []

independent_pairs = {
    "nCBP_vs_nCBP-MC": ["nCBP", "nCBP-MC"],
    "CBP_vs_CBP-MC": ["CBP", "CBP-MC"],
}

for comparison, groups in independent_pairs.items():

    pair_df = df.loc[df["Group"].isin(groups)].copy()

    print(f"\n=== Omnibus mixed ANOVA: {comparison} ===")
    print(pair_df["Group"].value_counts())

    for metric in metrics:

        data_metric = pair_df[
            ["Subject_Model", "Group", "Microstate", metric]
        ].dropna().copy()

        try:
            anov = pg.mixed_anova(
                data=data_metric,
                dv=metric,
                within="Microstate",
                between="Group",
                subject="Subject_Model",
                correction=True
            )

            anov ["Comparison"] = comparison
            anov ["Metric"] = metric
            anov ["Model"] = "mixed_anova: Group between × Microstate within"

            omnibus_results.append(anov )

        except Exception as e:
            omnibus_results.append(pd.DataFrame([{
                "Comparison": comparison,
                "Metric": metric,
                "Source": "FAILED",
                "p_unc": np.nan,
                "Error": str(e)
            }]))
            print(f"[WARN] failed {comparison}, {metric}: {e}")
            
# Run omnibus mixed ANOVA for each metric in paired comparison (Cap vs Cap-MC)
cap_df = df.loc[df["Group"].isin(["Cap", "Cap-MC"])].copy()

cap_ids = set(cap_df.loc[cap_df["Group"] == "Cap", "Subject_Num"])
capmc_ids = set(cap_df.loc[cap_df["Group"] == "Cap-MC", "Subject_Num"])
common_ids = sorted(cap_ids & capmc_ids)

print(f"\nMatched Cap subjects: {len(common_ids)}")
print(f"Cap only excluded: {sorted(cap_ids - capmc_ids)}")
print(f"Cap-MC only excluded: {sorted(capmc_ids - cap_ids)}")

cap_df = cap_df.loc[cap_df["Subject_Num"].isin(common_ids)].copy()

cap_df["Condition"] = np.where(
    cap_df["Group"] == "Cap",
    "Pain",
    "Control"
)

cap_df["Condition"] = pd.Categorical(
    cap_df["Condition"],
    categories=["Control", "Pain"],
    ordered=True
)

for metric in metrics:

    data_metric = cap_df[
        ["Subject_Num", "Condition", "Microstate", metric]
    ].dropna().copy()

    try:
        anov_paired = pg.rm_anova(
            data=data_metric,
            dv=metric,
            within=["Condition", "Microstate"],
            subject="Subject_Num",
            detailed=True,
            correction=True
        )

        anov_paired["Comparison"] = "Cap_vs_Cap-MC"
        anov_paired["Metric"] = metric
        anov_paired["Model"] = "rm_anova: Condition within × Microstate within"

        omnibus_results.append(anov_paired)

    except Exception as e:
        omnibus_results.append(pd.DataFrame([{
            "Comparison": "Cap_vs_Cap-MC",
            "Metric": metric,
            "Source": "FAILED",
            "p_unc": np.nan,
            "Error": str(e)
        }]))
        print(f"[WARN] failed Cap, {metric}: {e}")
        
        
omnibus_df = pd.concat(omnibus_results, ignore_index=True)

# Useing corrected p if available; otherwise p_unc
if "p_GG_corr" in omnibus_df.columns:
    omnibus_df["p_value_for_corr"] = omnibus_df["p_GG_corr"].fillna(omnibus_df["p_unc"])
else:
    omnibus_df["p_value_for_corr"] = omnibus_df["p_unc"]

omnibus_df["p_corrected"] = np.nan
omnibus_df["sig_corrected"] = 0

# Only correct group/condition-relevant omnibus effects
group_related_sources = [
    "Group",
    "Interaction",
    "Condition",
    "Condition * Microstate",
]

omnibus_df["group_related_test"] = omnibus_df["Source"].isin(group_related_sources)

for comparison, idx in omnibus_df.groupby("Comparison").groups.items():

    idx = omnibus_df.loc[idx].index
    idx_group_related = idx[omnibus_df.loc[idx, "group_related_test"]]

    pvals = omnibus_df.loc[idx_group_related, "p_value_for_corr"].to_numpy()
    valid = np.isfinite(pvals)

    if valid.sum() == 0:
        continue

    reject, p_corrected = pg.multicomp(
        pvals[valid],
        alpha=0.05,
        method="fdr_bh"
    )

    valid_idx = idx_group_related[valid]

    omnibus_df.loc[valid_idx, "p_corrected"] = p_corrected
    omnibus_df.loc[valid_idx, "sig_corrected"] = reject.astype(int)

omnibus_df["Significant"] = np.where(
    omnibus_df["sig_corrected"] == 1,
    "Yes (corrected)",
    "No"
)

omnibus_df.to_csv(
    opj(comparison_dir, "NHST_temporal_omnibus.csv"),
    index=False
)

# Post-hoc pairwise comparisons 
posthoc_results = []

comparison_specs = {
    "nCBP_vs_nCBP-MC": {
        "groups": ["nCBP", "nCBP-MC"],
        "pain": "nCBP",
        "control": "nCBP-MC",
        "paired": False,
    },
    "Cap_vs_Cap-MC": {
        "groups": ["Cap", "Cap-MC"],
        "pain": "Cap",
        "control": "Cap-MC",
        "paired": True, # IMPORTANT: Paired comparison 
    },
    "CBP_vs_CBP-MC": {
        "groups": ["CBP", "CBP-MC"],
        "pain": "CBP",
        "control": "CBP-MC",
        "paired": False,
    },
}

for comparison, spec in comparison_specs.items():

    pair_df = df.loc[df["Group"].isin(spec["groups"])].copy()

    if spec["paired"]:
        pair_df = pair_df.loc[pair_df["Subject_Num"].isin(common_ids)].copy()

    for metric in metrics:
        for microstate in cluster_names_target:

            data_ms = pair_df.loc[
                pair_df["Microstate"] == microstate
            ].copy()

            if spec["paired"]:
                wide = data_ms.pivot(
                    index="Subject_Num",
                    columns="Group",
                    values=metric
                )

                wide = wide[[spec["pain"], spec["control"]]].dropna()

                x = wide[spec["pain"]].to_numpy()
                y = wide[spec["control"]].to_numpy()

                paired = True
                n_paired = len(wide)

            else:
                x = data_ms.loc[
                    data_ms["Group"] == spec["pain"],
                    metric
                ].dropna().to_numpy()

                y = data_ms.loc[
                    data_ms["Group"] == spec["control"],
                    metric
                ].dropna().to_numpy()

                paired = False
                n_paired = np.nan

            if len(x) < 2 or len(y) < 2:
                continue

            stats = pg.ttest(
                x,
                y,
                paired=paired,
                alternative="two-sided"
            )

            posthoc_results.append({
                "Comparison": comparison,
                "Metric": metric,
                "Microstate": microstate,
                "Test": "paired_ttest" if paired else "independent_ttest",
                "n_pain": len(x),
                "n_control": len(y),
                "n_paired": n_paired,
                "mean_pain": np.mean(x),
                "mean_control": np.mean(y),
                "mean_diff_pain_minus_control": np.mean(x) - np.mean(y),
                "t_value": stats["T"].iloc[0],
                "dof": stats["dof"].iloc[0],
                "p_value": stats["p_val"].iloc[0],
                "cohen_d": stats["cohen_d"].iloc[0],
                "CI95%": stats["CI95"].iloc[0],
            })

posthoc_df = pd.DataFrame(posthoc_results)

posthoc_df["p_corrected"] = np.nan
posthoc_df["sig_corrected"] = 0

# correction within each comparison across metrics × microstates
for comparison, idx in posthoc_df.groupby("Comparison").groups.items():

    pvals = posthoc_df.loc[idx, "p_value"].to_numpy()
    valid = np.isfinite(pvals)

    if valid.sum() == 0:
        continue

    reject, p_corrected = pg.multicomp(
        pvals[valid],
        alpha=0.05,
        method="fdr_bh"
    )

    valid_idx = posthoc_df.loc[idx].index[valid]
    posthoc_df.loc[valid_idx, "p_corrected"] = p_corrected
    posthoc_df.loc[valid_idx, "sig_corrected"] = reject.astype(int)

posthoc_df["Significant"] = np.where(
    posthoc_df["sig_corrected"] == 1,
    "Yes (corrected)",
    "No"
)

posthoc_df.to_csv(
    opj(comparison_dir, "NHST_temporal_posthoc.csv"),
    index=False
)

print(posthoc_df)

# %%
# -------------------Plot the heatmap for each group comparison-------------------

# Standardized temporal microstate heatmap
heat_df = posthoc_df.copy()

def pcorr_star(p):
    if pd.isna(p):
        return ""
    elif p < 0.001:
        return "***"
    elif p < 0.01:
        return "**"
    elif p < 0.05:
        return "*"
    return ""

heat_df["signed_cohen_d"] = (
    np.sign(
        heat_df["mean_diff_pain_minus_control"]
    )
    * np.abs(
        heat_df["cohen_d"]
    )
)

comparison_labels = {
    "Cap_vs_Cap-MC": "Cap − Cap-MC",
    "nCBP_vs_nCBP-MC": "nCBP − nCBP-MC",
    "CBP_vs_CBP-MC": "CBP − CBP-MC",
}

heat_df["Comparison_label"] = (
    heat_df["Comparison"]
    .map(comparison_labels)
    .fillna(
        heat_df["Comparison"]
    )
)

comparison_order = [
    "Cap − Cap-MC",
    "nCBP − nCBP-MC",
    "CBP − CBP-MC",
]

microstate_order = ["A", "B", "C", "D", "E"]

metric_specs = [
    ("GEV (proportion)", "GEV"),
    ("Mean Duration (ms)", "Mean duration"),
    ("Occurrence (per s)", "Occurrence"),
    ("Time Coverage (%)", "Time coverage"),
]

effect_mats = {}
p_mats = {}

for metric_name, _ in metric_specs:

    metric_df = heat_df.loc[
        heat_df["Metric"] == metric_name
    ].copy()

    effect_mat = (
        metric_df.pivot(
            index="Comparison_label",
            columns="Microstate",
            values="signed_cohen_d"
        )
        .reindex(
            index=comparison_order,
            columns=microstate_order
        )
    )

    p_mat = (
        metric_df.pivot(
            index="Comparison_label",
            columns="Microstate",
            values="p_corrected"
        )
        .reindex(
            index=comparison_order,
            columns=microstate_order
        )
    )

    effect_mats[metric_name] = effect_mat
    p_mats[metric_name] = p_mat

norm = TwoSlopeNorm(
    vmin=-1,
    vcenter=0,
    vmax=1
)

sns.set_theme(
    style="white",
    context="paper"
)

fig, axes = plt.subplots(
    nrows=1,
    ncols=len(metric_specs),
    figsize=(20, 6),
    sharex=True,
    sharey=True
)

if len(metric_specs) == 1:
    axes = [axes]


fig.subplots_adjust(
    left=0.14,
    right=0.90,
    bottom=0.15,
    top=0.82,
    wspace=0.12
)

cbar_ax = fig.add_axes([
    0.92,
    0.20,
    0.018,
    0.55
])

for i, (metric_name, metric_title) in enumerate(
    metric_specs
):

    ax = axes[i]

    effect_mat = effect_mats[
        metric_name
    ]

    p_mat = p_mats[
        metric_name
    ]

    effect_values = effect_mat.to_numpy(
        dtype=float
    )

    p_values = p_mat.to_numpy(
        dtype=float
    )

    mask = ~np.isfinite(
        effect_values
    )

    show_colorbar = (
        i == len(metric_specs) - 1
    )

    sns.heatmap(
        effect_mat,
        ax=ax,
        norm=norm,
        mask=mask,
        cmap="BrBG_r",
        annot=False,
        xticklabels=microstate_order,
        yticklabels=comparison_order,
        linewidths=1.0,
        linecolor="white",
        cbar=show_colorbar,
        cbar_ax=(
            cbar_ax
            if show_colorbar
            else None
        ),
        cbar_kws={
            "label": "Signed Cohen's d"
        }
    )

    for row in range(
        len(comparison_order)
    ):
        for col in range(
            len(microstate_order)
        ):

            effect = effect_values[
                row,
                col
            ]

            p_corrected = p_values[
                row,
                col
            ]

            if not np.isfinite(effect):
                continue


            text_color = (
                "white"
                if abs(effect) >= 0.60
                else "black"
            )


            # Signed Cohen's d annotation
            ax.text(
                col + 0.5,
                row + 0.53,
                f"{effect:+.2f}",
                ha="center",
                va="center",
                fontsize=16,
                color=text_color,
                zorder=4
            )


            star = pcorr_star(
                p_corrected
            )

            if star:

                ax.text(
                    col + 0.91,
                    row + 0.08,
                    star,
                    ha="right",
                    va="top",
                    fontsize=20,
                    fontweight="bold",
                    color=text_color,
                    zorder=5
                )

                ax.add_patch(
                    Rectangle(
                        (col, row),
                        1,
                        1,
                        fill=False,
                        edgecolor="black",
                        linewidth=1.0,
                        zorder=3
                    )
                )

    ax.set_title(
        metric_title,
        fontsize=22,
        pad=14,
        fontweight="bold"
    )

    ax.set_xlabel(
        "Microstate",
        fontsize=22
    )

    if i == 0:
        ax.set_ylabel("")
        ax.set_yticklabels(
            comparison_order,
            rotation=0,
            fontsize=22
        )
    else:
        ax.set_ylabel("")
        ax.tick_params(
            axis="y",
            labelleft=False
        )

    ax.tick_params(
        axis="both",
        labelsize=20,
        length=4
    )

    ax.set_xticklabels(
        microstate_order,
        rotation=0
    )

cbar = axes[-1].collections[0].colorbar

cbar.set_label(
    "Signed Cohen's d",
    fontsize=22,
    labelpad=12
)

cbar.ax.tick_params(
    labelsize=20
)

fig.suptitle(
    "Temporal microstate differences between pain and matched control",
    fontsize=22,
    fontweight="bold",
    y=0.96
)

fig.savefig(
    opj(
        comparison_dir,
        "temporal_microstate_standardized_effect_heatmap.svg"
    ),
    dpi=600,
    format="svg",
    bbox_inches="tight",
    transparent=False
)

plt.close(fig)

# %%
#-------------------Across-pair comparison of pain-control differences-------------------
# GEE difference-of-differences analysis
temporal_long_all= pd.read_csv(
    opj(
        comparison_dir,
        "temporal_long_all_for_stats.csv"
    )
)

# Merge age and sex into transition df
temporal_long_all = temporal_long_all.merge(
    covariates_df,
    on=["Group", "subject"],
    how="left",
    validate="many_to_one"
)

# Check missing covariates
missing_covariates = temporal_long_all.loc[
    temporal_long_all[["Age", "Sex"]].isna().any(axis=1),
    ["Group", "subject", "Age", "Sex"]
].drop_duplicates()

if not missing_covariates.empty:
    print("Subjects with missing Age/Sex after merge:")
    print(missing_covariates)

    raise ValueError(
        "Some subjects are missing Age or Sex after merging covariates."
    )
    
# Treat sex as categorical
temporal_long_all["Sex"] = temporal_long_all["Sex"].astype("category")

cluster_names_target = ["A", "B", "C", "D", "E"]

metrics = [
    "Mean Duration (ms)",
    "Time Coverage (%)",
    "Occurrence (per s)",
    "GEV (proportion)",
]

df_alt = temporal_long_all.copy()

df_alt["Microstate"] = pd.Categorical(
    df_alt["Microstate"],
    categories=cluster_names_target,
    ordered=True
)

def subject_number(sub_id):
    match = re.search(r"(\d+)$", str(sub_id))
    if match is None:
        raise ValueError(f"Cannot extract numeric ID from {sub_id}")
    return match.group(1)

def qvar(col):
    return f'Q("{col}")'

def scalar(x):
    """
    Safely extract scalar from statsmodels contrast outputs.
    Works whether x is scalar, list, or array.
    """
    return float(np.asarray(x).reshape(-1)[0])

# Define Pair and Condition
pair_map = {
    "Cap": "Cap",
    "Cap-MC": "Cap",
    "nCBP": "nCBP",
    "nCBP-MC": "nCBP",
    "CBP": "CBP",
    "CBP-MC": "CBP",
}

condition_map = {
    "Cap": "Pain",
    "Cap-MC": "Control",
    "nCBP": "Pain",
    "nCBP-MC": "Control",
    "CBP": "Pain",
    "CBP-MC": "Control",
}

df_alt["Pair"] = df_alt["Group"].map(pair_map)
df_alt["Condition"] = df_alt["Group"].map(condition_map)

df_alt = df_alt.dropna(subset=["Pair", "Condition"]).copy()

df_alt["Pair"] = pd.Categorical(
    df_alt["Pair"],
    categories=["Cap", "nCBP", "CBP"],  # Cap is reference
    ordered=True
)

df_alt["Condition"] = pd.Categorical(
    df_alt["Condition"],
    categories=["Control", "Pain"],
    ordered=True
)

df_alt["Subject_Num"] = df_alt["subject"].astype(str).apply(subject_number)

# Remove unmatched Cap-MC subject 017
cap_df = df_alt.loc[df_alt["Pair"] == "Cap"].copy()

cap_ids = set(cap_df.loc[cap_df["Group"] == "Cap", "Subject_Num"])
capmc_ids = set(cap_df.loc[cap_df["Group"] == "Cap-MC", "Subject_Num"])
common_cap_ids = sorted(cap_ids & capmc_ids)

print(f"Matched Cap subjects: {len(common_cap_ids)}")
print(f"Cap only excluded: {sorted(cap_ids - capmc_ids)}")
print(f"Cap-MC only excluded: {sorted(capmc_ids - cap_ids)}")

df_alt = df_alt.loc[
    (df_alt["Pair"] != "Cap") |
    ((df_alt["Pair"] == "Cap") & df_alt["Subject_Num"].isin(common_cap_ids))
].copy()


# Subject IDs
# Cap: same subject ID for Pain/Control
# ncbp/CBP: unique IDs because groups are independent
df_alt["Subject_Model"] = np.where(
    df_alt["Pair"] == "Cap",
    "Cap_" + df_alt["Subject_Num"].astype(str),
    df_alt["Pair"].astype(str)
    + "_"
    + df_alt["Group"].astype(str)
    + "_"
    + df_alt["subject"].astype(str)
)

# Fit GEE models and extract difference-of-differences contrasts
difference_results = []

for metric in metrics:
    for microstate in cluster_names_target:

        data_ms = df_alt.loc[
            df_alt["Microstate"] == microstate,
            [
                "Subject_Model",
                "Pair",
                "Condition",
                metric,
                "Age_c",
                "Sex",
            ]
        ].dropna().copy()

        print(
            f"\nRunning adjusted GEE: {metric}, "
            f"microstate {microstate}, n={len(data_ms)}"
        )

        formula = (
            f'{qvar(metric)} ~ '
            'C(Pair, Treatment(reference="Cap")) * '
            'C(Condition, Treatment(reference="Control")) + '
            'Age_c + C(Sex)'
        )

        try:
            gee_model = smf.gee(
                formula=formula,
                groups="Subject_Model",
                data=data_ms,
                family=sm.families.Gaussian(),
                cov_struct=sm.cov_struct.Exchangeable()
            )

            res = gee_model.fit()

            params = res.params.index.tolist()

            print("Model parameters:")
            for p in params:
                print("   ", p)

            ncbp_int_candidates = [
                p for p in params
                if 'C(Pair, Treatment(reference="Cap"))[T.nCBP]' in p
                and 'C(Condition, Treatment(reference="Control"))[T.Pain]' in p
                and ":" in p
            ]

            cbp_int_candidates = [
                p for p in params
                if 'C(Pair, Treatment(reference="Cap"))[T.CBP]' in p
                and 'C(Condition, Treatment(reference="Control"))[T.Pain]' in p
                and ":" in p
            ]

            if (
                len(ncbp_int_candidates) != 1
                or
                len(cbp_int_candidates) != 1
            ):
                raise ValueError(
                    f"Could not identify interaction terms. "
                    f"nCBP candidates={ncbp_int_candidates}, "
                    f"CBP candidates={cbp_int_candidates}, "
                    f"all params={params}"
                )

            ncbp_int_name = ncbp_int_candidates[0]
            cbp_int_name = cbp_int_candidates[0]

            def run_contrast(weights_dict, label):
                L = np.zeros(
                    len(params),
                    dtype=float
                )

                for name, weight in weights_dict.items():
                    idx = params.index(name)
                    L[idx] = weight

                test = res.t_test(L)

                estimate = scalar(test.effect)
                se = scalar(test.sd)
                z_or_t_value = scalar(test.tvalue)
                p_value = scalar(test.pvalue)

                ci_low = estimate - 1.96 * se
                ci_high = estimate + 1.96 * se

                return {
                    "Metric": metric,
                    "Microstate": microstate,
                    "Contrast": label,
                    "estimate_difference_of_differences": estimate,
                    "SE": se,
                    "CI95_low": ci_low,
                    "CI95_high": ci_high,
                    "z_or_t_value": z_or_t_value,
                    "p_value": p_value,
                    "Adjusted_for_age": True,
                    "Adjusted_for_sex": True,
                    "Model": formula,
                    "n_rows": len(data_ms),
                    "n_subjects": data_ms[
                        "Subject_Model"
                    ].nunique(),
                    "Converged": True,
                }

            # Since Cap is reference:
            # nCBP_minus_Cap = nCBP interaction
            # CBP_minus_Cap = CBP interaction
            # nCBP_minus_CBP = nCBP interaction - CBP interaction

            difference_results.append(
                run_contrast(
                    {
                        ncbp_int_name: 1
                    },
                    "nCBP_minus_Cap_difference"
                )
            )

            difference_results.append(
                run_contrast(
                    {
                        cbp_int_name: 1
                    },
                    "CBP_minus_Cap_difference"
                )
            )

            difference_results.append(
                run_contrast(
                    {
                        ncbp_int_name: 1,
                        cbp_int_name: -1,
                    },
                    "nCBP_minus_CBP_difference"
                )
            )

        except Exception as e:
            print(
                f"[WARN] failed: {metric}, "
                f"{microstate}: {e}"
            )

            difference_results.append({
                "Metric": metric,
                "Microstate": microstate,
                "Contrast": "FAILED",
                "estimate_difference_of_differences": np.nan,
                "SE": np.nan,
                "CI95_low": np.nan,
                "CI95_high": np.nan,
                "z_or_t_value": np.nan,
                "p_value": np.nan,
                "Adjusted_for_age": True,
                "Adjusted_for_sex": True,
                "Model": formula,
                "n_rows": len(data_ms),
                "n_subjects": data_ms[
                    "Subject_Model"
                ].nunique()
                if "Subject_Model" in data_ms.columns
                else np.nan,
                "Converged": False,
                "Error": str(e),
            })

difference_df = pd.DataFrame(difference_results)
difference_df["p_corrected"] = np.nan
difference_df["sig_corrected"] = 0

for contrast, idx in difference_df.groupby("Contrast").groups.items():

    if contrast == "FAILED":
        continue

    pvals = difference_df.loc[idx, "p_value"].to_numpy(dtype=float)
    valid = np.isfinite(pvals)

    if valid.sum() == 0:
        print(f"[WARN] No valid p-values for contrast: {contrast}")
        continue

    reject, p_corrected, _, _ = multipletests(
        pvals[valid],
        alpha=0.05,
        method="fdr_bh"
    )

    valid_indices = difference_df.loc[idx].index[valid]

    difference_df.loc[
        valid_indices,
        "p_corrected"
    ] = p_corrected

    difference_df.loc[
        valid_indices,
        "sig_corrected"
    ] = reject.astype(int)

difference_df["Significant"] = np.where(
    difference_df["sig_corrected"] == 1,
    "Yes (corrected)",
    "No"
)

difference_df.to_csv(
    opj(comparison_dir, "GEE_temporal_across_pair_difference_contrasts.csv"),
    index=False
)

# %%
# -------------------Heatmap of across-pair GEE difference-of-differences results-------------------

def pcorr_star(p):
    if pd.isna(p):
        return ""
    elif p < 0.001:
        return "***"
    elif p < 0.01:
        return "**"
    elif p < 0.05:
        return "*"
    return ""

gee_heat_df = difference_df.copy()

gee_heat_df = gee_heat_df.loc[
    gee_heat_df["Contrast"] != "FAILED"
].copy()

if "Converged" in gee_heat_df.columns:
    gee_heat_df = gee_heat_df.loc[
        gee_heat_df["Converged"] != False
    ].copy()

required_columns = [
    "Metric",
    "Microstate",
    "Contrast",
    "estimate_difference_of_differences",
    "z_or_t_value",
    "p_corrected",
]

missing_columns = [
    col
    for col in required_columns
    if col not in gee_heat_df.columns
]

if missing_columns:
    raise KeyError(
        f"Missing required columns: {missing_columns}"
    )

contrast_labels = {
    "nCBP_minus_Cap_difference":
        "nCBP difference − Cap difference",

    "CBP_minus_Cap_difference":
        "CBP difference − Cap difference",

    "nCBP_minus_CBP_difference":
        "nCBP difference − CBP difference",
}

gee_heat_df["Contrast_label"] = (
    gee_heat_df["Contrast"]
    .map(contrast_labels)
    .fillna(gee_heat_df["Contrast"])
)

contrast_order = [
    "nCBP difference − Cap difference",
    "CBP difference − Cap difference",
    "nCBP difference − CBP difference",
]

microstate_order = ["A", "B", "C", "D", "E"]

metric_specs = [
    ("GEV (proportion)", "GEV"),
    ("Mean Duration (ms)", "Mean duration"),
    ("Occurrence (per s)", "Occurrence"),
    ("Time Coverage (%)", "Time coverage"),
]

z_mats = {}
estimate_mats = {}
p_mats = {}

for metric_name, _ in metric_specs:

    metric_df = gee_heat_df.loc[
        gee_heat_df["Metric"] == metric_name
    ].copy()

    z_mat = (
        metric_df.pivot(
            index="Contrast_label",
            columns="Microstate",
            values="z_or_t_value"
        )
        .reindex(
            index=contrast_order,
            columns=microstate_order
        )
    )

    estimate_mat = (
        metric_df.pivot(
            index="Contrast_label",
            columns="Microstate",
            values="estimate_difference_of_differences"
        )
        .reindex(
            index=contrast_order,
            columns=microstate_order
        )
    )

    p_mat = (
        metric_df.pivot(
            index="Contrast_label",
            columns="Microstate",
            values="p_corrected"
        )
        .reindex(
            index=contrast_order,
            columns=microstate_order
        )
    )

    z_mats[metric_name] = z_mat
    estimate_mats[metric_name] = estimate_mat
    p_mats[metric_name] = p_mat

all_z_values = np.concatenate([
    mat.to_numpy(dtype=float).ravel()
    for mat in z_mats.values()
])

all_z_values = all_z_values[
    np.isfinite(all_z_values)
]

if len(all_z_values) == 0:
    raise ValueError(
        "No finite GEE z statistics were found."
    )

max_abs_z = np.nanmax(
    np.abs(all_z_values)
)

z_limit = 5.0

norm = TwoSlopeNorm(
    vmin=-z_limit,
    vcenter=0,
    vmax=z_limit
)

sns.set_theme(
    style="white",
    context="paper"
)

fig, axes = plt.subplots(
    nrows=1,
    ncols=len(metric_specs),
    figsize=(20, 6),
    sharex=True,
    sharey=True
)

if len(metric_specs) == 1:
    axes = [axes]

fig.subplots_adjust(
    left=0.14,
    right=0.90,
    bottom=0.15,
    top=0.82,
    wspace=0.12
)

cbar_ax = fig.add_axes([
    0.92,
    0.20,
    0.018,
    0.55
])

for i, (metric_name, metric_title) in enumerate(
    metric_specs
):

    ax = axes[i]

    z_mat = z_mats[
        metric_name
    ]

    p_mat = p_mats[
        metric_name
    ]

    z_values = z_mat.to_numpy(
        dtype=float
    )

    p_values = p_mat.to_numpy(
        dtype=float
    )

    mask = ~np.isfinite(
        z_values
    )

    show_colorbar = (
        i == len(metric_specs) - 1
    )

    sns.heatmap(
        z_mat,
        ax=ax,
        norm=norm,
        mask=mask,
        cmap="BrBG_r",
        annot=False,
        xticklabels=microstate_order,
        yticklabels=contrast_order,
        linewidths=1.0,
        linecolor="white",
        cbar=show_colorbar,
        cbar_ax=(
            cbar_ax
            if show_colorbar
            else None
        ),
        cbar_kws={
            "label": "Signed GEE z statistic"
        }
    )

    for row in range(
        len(contrast_order)
    ):
        for col in range(
            len(microstate_order)
        ):

            z_value = round(z_values[row, col], 2)

            p_corrected = p_values[
                row,
                col
            ]

            if not np.isfinite(z_value):
                continue

            text_color = (
                "white"
                if abs(z_value) >= 0.60 * z_limit
                else "black"
            )

            # Raw difference-of-differences estimate
            ax.text(
                col + 0.5,
                row + 0.53,
                z_value,
                ha="center",
                va="center",
                fontsize=16,
                color=text_color,
                zorder=4
            )

            star = pcorr_star(
                p_corrected
            )

            if star:

                ax.text(
                    col + 0.91,
                    row + 0.08,
                    star,
                    ha="right",
                    va="top",
                    fontsize=20,
                    fontweight="bold",
                    color=text_color,
                    zorder=5
                )

                ax.add_patch(
                    Rectangle(
                        (col, row),
                        1,
                        1,
                        fill=False,
                        edgecolor="black",
                        linewidth=1.8,
                        zorder=5
                    )
                )

    ax.set_title(
        metric_title,
        fontsize=20,
        pad=14,
        fontweight="bold"
    )

    ax.set_xlabel(
        "Microstate",
        fontsize=22
    )

    if i == 0:
        ax.set_ylabel("")
        ax.set_yticklabels(
            contrast_order,
            rotation=0,
            fontsize=22
        )
    else:
        ax.set_ylabel("")
        ax.tick_params(
            axis="y",
            labelleft=False
        )

    ax.tick_params(
        axis="both",
        labelsize=20,
        length=4
    )

    ax.set_xticklabels(
        microstate_order,
        rotation=0
    )

cbar = axes[-1].collections[0].colorbar

cbar.set_label(
    "Signed GEE z statistic",
    fontsize=22,
    labelpad=12
)

cbar.ax.tick_params(
    labelsize=20
)

fig.suptitle(
    (
        "Across-pain-type differences in "
        "temporal microstate metrics"
    ),
    fontsize=22,
    fontweight="bold",
    y=0.96
)

fig.savefig(
    opj(
        comparison_dir,
        "GEE_across_pair_difference_heatmap.svg"
    ),
    dpi=600,
    format="svg",
    bbox_inches="tight",
    transparent=False
)
plt.close(fig)

# %%
# -------------------Regression analysis of microstate differences vs. pain intensity-------------------

# Derivative paths for each group
group_dirs = {
    "ncbp": "microstate_ncbp",
    "cap": "microstate_cap",
    "cbp": "microstate_cbp",
}

df_metrics_cap = pd.read_csv(opj(basepath, "derivatives", "microstate_cap", "temporal_microstate_metrics_long.csv"))
df_metrics_ncbp= pd.read_csv(opj(basepath, "derivatives", "microstate_ncbp", "temporal_microstate_metrics_long.csv"))
df_metrics_cbp = pd.read_csv(opj(basepath, "derivatives", "microstate_cbp", "temporal_microstate_metrics_long.csv"))

# Prepare data for stats for aim 1 by adding pain rate info from demographics
demo_cap = pd.read_csv(opj(basepath, "raw_data_cap", "included_subjects_capact.csv"))
demo_ncbp = pd.read_csv(opj(basepath, "raw_data_ncbp", "demo_ncbp.csv"))
demo_cbp = pd.read_csv(opj(basepath, "raw_data_cbp", "demo_cbp.csv"))


df_metrics_pain_cap = df_metrics_cap.merge(
    demo_cap[["subject", "pain"]],
    on="subject",
    how="left"
)
df_metrics_pain_cap.to_csv(
    opj(basepath, "derivatives", "microstate_cap", "temporal_metrics_with_pain_cap.csv"),
    index=False
)

df_metrics_pain_ncbp = df_metrics_ncbp.merge(
    demo_ncbp[["subject", "pain"]],
    on="subject",
    how="left"
)
df_metrics_pain_ncbp.to_csv(
    opj(basepath, "derivatives", "microstate_ncbp", "temporal_metrics_with_pain_ncbp.csv"),
    index=False
)

df_metrics_pain_cbp = df_metrics_cbp.merge(
    demo_cbp[["subject", "pain"]],
    on="subject",
    how="left"
)
df_metrics_pain_cbp.to_csv(
    opj(basepath, "derivatives", "microstate_cbp", "temporal_metrics_with_pain_cbp.csv"),
    index=False
)

cluster_names_target = ["A", "B", "C", "D", "E"]

metrics = [
    "Mean Duration (ms)",
    "Time Coverage (%)",
    "Occurrence (per s)",
    "GEV (proportion)",
]

datasets = {
    "Cap": {
        "data": df_metrics_pain_cap.copy(),
        "pain_col": "pain",
    },
    "nCBP": {
        "data": df_metrics_pain_ncbp.copy(),
        "pain_col": "pain",
    },
    "CBP": {
        "data": df_metrics_pain_cbp.copy(),
        "pain_col": "pain",
    },
}
# Helpers for regression analysis
def qvar(column_name):
    """Quote dataframe column names for statsmodels formulas."""
    return f'Q("{column_name}")'

def standardize(series):
    """Sample-standardize a numeric pandas Series."""
    sd = series.std(ddof=1)

    if not np.isfinite(sd) or sd == 0:
        return pd.Series(
            np.nan,
            index=series.index,
            dtype=float
        )
    return (series - series.mean()) / sd

# Run regressions
regression_results = []

for pain_model, spec in datasets.items():

    data_group = spec["data"].copy()
    pain_col = spec["pain_col"]

    data_group[pain_col] = pd.to_numeric(
        data_group[pain_col],
        errors="coerce"
    )

    data_group["Microstate"] = pd.Categorical(
        data_group["Microstate"],
        categories=cluster_names_target,
        ordered=True
    )

    for metric in metrics:
        for microstate in cluster_names_target:

            model_df = data_group.loc[
                data_group["Microstate"] == microstate,
                ["subject", pain_col, metric]
            ].dropna().copy()

            n_subjects = model_df["subject"].nunique()

            formula = (
                f'{qvar(metric)} ~ {qvar(pain_col)}'
            )

            # OLS coefficients
            model = smf.ols(
                formula=formula,
                data=model_df
            ).fit()

            predictor_name = qvar(pain_col)

            raw_slope = model.params[predictor_name]
            raw_se = model.bse[predictor_name]
            t_value = model.tvalues[predictor_name]
            p_value = model.pvalues[predictor_name]

            ci = model.conf_int().loc[predictor_name]
            ci_low = ci.iloc[0]
            ci_high = ci.iloc[1]

            # Standardized beta:
            # fit the same model after standardizing x and y
            standardized_df = model_df.copy()

            standardized_df["pain_z"] = standardize(
                standardized_df[pain_col]
            )

            standardized_df["metric_z"] = standardize(
                standardized_df[metric]
            )

            standardized_df = standardized_df.dropna(
                subset=["pain_z", "metric_z"]
            )

            standardized_model = smf.ols(
                "metric_z ~ pain_z",
                data=standardized_df
            ).fit()

            standardized_beta = standardized_model.params["pain_z"]

            regression_results.append({
                "PainModel": pain_model,
                "Metric": metric,
                "Microstate": microstate,
                "PainPredictor": pain_col,
                "n_subjects": n_subjects,
                "pain_mean": model_df[pain_col].mean(),
                "pain_sd": model_df[pain_col].std(ddof=1),
                "pain_min": model_df[pain_col].min(),
                "pain_max": model_df[pain_col].max(),
                "metric_mean": model_df[metric].mean(),
                "metric_sd": model_df[metric].std(ddof=1),
                "intercept": model.params["Intercept"],
                "B": raw_slope,
                "SE": raw_se,
                "beta_standardized": standardized_beta,
                "t_value": t_value,
                "p_value": p_value,
                "CI95_low": ci_low,
                "CI95_high": ci_high,
                "R_squared": model.rsquared,
                "R_squared_adjusted": model.rsquared_adj,
            })

pain_regression_df = pd.DataFrame(regression_results)

# correction within each pain model
pain_regression_df["p_corrected"] = np.nan
pain_regression_df["sig_corrected"] = 0

for pain_model, idx in pain_regression_df.groupby("PainModel").groups.items():

    idx = pd.Index(idx)

    pvals = pain_regression_df.loc[
        idx,
        "p_value"
    ].to_numpy(dtype=float)

    valid = np.isfinite(pvals)

    if valid.sum() == 0:
        print(
            f"[WARN] No valid p_values for correction: "
            f"{pain_model}"
        )
        continue

    reject, p_corrected, _, _ = multipletests(
        pvals[valid],
        alpha=0.05,
        method="fdr_bh"
    )

    valid_idx = idx[valid]

    pain_regression_df.loc[
        valid_idx,
        "p_corrected"
    ] = p_corrected

    pain_regression_df.loc[
        valid_idx,
        "sig_corrected"
    ] = reject.astype(int)


pain_regression_df["Significant"] = np.where(
    pain_regression_df["sig_corrected"] == 1,
    "Yes (corrected)",
    "No"
)

pain_model_order = ["nCBP", "Cap", "CBP"]

pain_regression_df["PainModel"] = pd.Categorical(
    pain_regression_df["PainModel"],
    categories=pain_model_order,
    ordered=True
)

pain_regression_df["Microstate"] = pd.Categorical(
    pain_regression_df["Microstate"],
    categories=cluster_names_target,
    ordered=True
)

pain_regression_df = pain_regression_df.sort_values(
    ["PainModel", "Metric", "Microstate"]
).reset_index(drop=True)


pain_regression_df.to_csv(
    opj(
    comparison_dir,
    "OLS_metrics_pain_regressions.csv"
),
    index=False
)

print(f"\nSaved regression results:\n{comparison_dir}/OLS_metrics_pain_regressions.csv")

# %%
# -------------------Plot regression results for each pain model and microstate-------------------
basepath = Path.cwd()

# Make safe copies
cap_df = df_metrics_pain_cap.copy()
ncbp_df = df_metrics_pain_ncbp.copy()
cbp_df = df_metrics_pain_cbp.copy()


# Add group labels
cap_df["Group"] = "Cap"
ncbp_df["Group"] = "nCBP"
cbp_df["Group"] = "CBP"

# Put in dict for plotting order
group_dfs = {
    "Cap": cap_df,
    "nCBP": ncbp_df,
    "CBP": cbp_df,
}

metrics = [
    "GEV (proportion)",
    "Mean Duration (ms)",
    "Occurrence (per s)",
    "Time Coverage (%)",
]

microstates = ["A", "B", "C", "D", "E"]

group_colors = {
    "Cap": "#7b61c9",
    "nCBP": "#c95a5a",
    "CBP": "#4f8fc7",
}

# Optional: collect regression summaries
regression_summary = []

def safe_filename(text):
    return (
        text.replace(" ", "_")
            .replace("(", "")
            .replace(")", "")
            .replace("%", "pct")
            .replace("/", "_per_")
    )

for metric in metrics:

    fig, axes = plt.subplots(
        nrows=3,
        ncols=6,
        figsize=(22, 12),
        sharex=False,
        sharey=False
    )

    for row_idx, (group, df_group) in enumerate(group_dfs.items()):
        for col_idx, microstate in enumerate(microstates):

            ax = axes[row_idx, col_idx]

            sub = df_group.loc[
                df_group["Microstate"] == microstate,
                ["pain", metric]
            ].copy()

            sub["pain"] = pd.to_numeric(sub["pain"], errors="coerce")
            sub[metric] = pd.to_numeric(sub[metric], errors="coerce")
            sub = sub.dropna()

            # Need at least 3 points and >1 unique x value
            if len(sub) < 3 or sub["pain"].nunique() < 2:
                ax.text(
                    0.5, 0.5,
                    "Insufficient\ndata",
                    ha="center", va="center",
                    fontsize=12,
                    transform=ax.transAxes
                )
                ax.set_xticks([])
                ax.set_yticks([])
                continue

            x = sub["pain"].to_numpy(dtype=float)
            y = sub[metric].to_numpy(dtype=float)

            # OLS with HC3 robust SE
            X = sm.add_constant(x)
            model = sm.OLS(y, X).fit()

            # Prediction grid
            x_grid = np.linspace(x.min(), x.max(), 100)
            X_grid = sm.add_constant(x_grid)
            pred = model.get_prediction(X_grid).summary_frame(alpha=0.05)

            # Scatter
            ax.scatter(
                x, y,
                s=30,
                alpha=0.70,
                color=group_colors[group],
                edgecolors="black",
                linewidths=0.3,
                zorder=3
            )

            # Regression line
            ax.plot(
                x_grid,
                pred["mean"].to_numpy(),
                linewidth=2.5,
                color=group_colors[group],
                zorder=4
            )

            # 95% CI around mean fit
            ax.fill_between(
                x_grid,
                pred["mean_ci_lower"].to_numpy(),
                pred["mean_ci_upper"].to_numpy(),
                color=group_colors[group],
                alpha=0.20,
                zorder=2
            )

            beta = model.params[1]
            pval = model.pvalues[1]
            r2 = model.rsquared
            n = len(sub)

            regression_summary.append({
                "Group": group,
                "Metric": metric,
                "Microstate": microstate,
                "n": n,
                "beta": beta,
                "p_value": pval,
                "r_squared": r2,
            })

            # Annotation
            if pval < 0.001:
                p_txt = "p<0.001"
            else:
                p_txt = f"P={pval:.3f}"

            ax.text(
                0.03, 0.99,
                f"\nB={beta:.3f}\nR²={r2:.2f}\n{p_txt}",
                transform=ax.transAxes,
                va="top",
                ha="left",
                fontsize=14,
            )

            # Titles
            if row_idx == 0:
                ax.set_title(f"Microstate {microstate}", fontsize=20)

            if col_idx == 0:
                ax.set_ylabel(f"{group}\n{metric}", fontsize=16,)
            else:
                ax.set_ylabel("")

            if row_idx == 2:
                ax.set_xlabel("Pain intensity", fontsize=16)
            else:
                ax.set_xlabel("")

            ax.grid(alpha=0.25)
            ax.tick_params(axis="both", labelsize=14)

    fig.suptitle(
        f"{metric}",
        fontsize=20,
        y=1.02
    )

    plt.tight_layout()

    fig.savefig(
        opj(
        comparison_dir,
        f"regression_grid_{safe_filename(metric)}.svg"
    ),
        dpi=600,
        bbox_inches="tight",
        transparent=True
    )

    plt.close(fig)
