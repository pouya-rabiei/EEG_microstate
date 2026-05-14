# %%
import os 
import math
import joblib
import matplotlib
from pathlib import Path
from os.path import join as opj
import pandas as pd
import numpy as np
from glob import glob
import matplotlib as rc
import matplotlib.pyplot as plt
import seaborn as sns
import mne
from mne import Report

from pycrostates.preprocessing import extract_gfp_peaks, resample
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

# %%
basepath = Path.cwd()  

derivpath = basepath / "derivatives" / "microstate_abphc"
derivpath.mkdir(parents=True, exist_ok=True)

# Path to the preprocessed data
datapath= basepath / "derivatives" / "preprocess_abphc"

# %%
# Inspect the subjcet in the datapath
sub_ids = sorted(
    d.name for d in datapath.iterdir()
    if d.is_dir() and d.name.startswith("sub-abphc")
)

print(sub_ids)
print(f"\nNumber of subjects found: {len(sub_ids)}")

# %%
def compute_cv_criterion(X, A, labels):
    """
    How well the cluster centroids explain the assigned EEG maps.
    It shows how much variance the model failed to explain.

    Higher CV_criterion = worse clustering
    Lower CV_criterion = better clustering (more stable, lower residual variance)
    
    If maps match their cluster centroid well = low residual = CV small
    If maps are scattered or misassigned = residual high = CV large
  
    Pascual-Marqui cross-validation criterion.
    X: (n_channels, n_samples)
    A: (n_channels, n_clusters)
    labels: (n_samples,)
    
    """
    C, N = X.shape
    K = A.shape[1]
    
    # Filter out unassigned samples (Cartool threshold < 0.5)
    valid_idx = labels != -1
    X = X[:, valid_idx]
    labels = labels[valid_idx]
    N = X.shape[1]

    if N == 0:
        # In case all samples were unassigned (extremely rare)
        return np.inf, np.inf
    
    # Isolate normalization to copies (does NOT alter originals)
    X = X - X.mean(axis=0, keepdims=True)
    A = A - A.mean(axis=0, keepdims=True)
    A = A / np.linalg.norm(A, axis=0, keepdims=True)

    # Vectorized residual variance ---
    # Compute squared norm of each sample (||x_n||^2)
    x_norm2 = np.sum(X ** 2, axis=0)

    # Get the template assigned to each sample
    A_sel = A[:, labels]  # (C, N)

    # Compute projection (a^T x) for each sample
    proj = np.sum(A_sel * X, axis=0)

    # Residual variance = ||x||^2 - (a^T x)^2
    resid = x_norm2 - proj**2

    # CV criterion
    sigma2 = np.sum(resid) / (N * (C - 1))
    cv = sigma2 * ((C - 1) / (C - K - 1))**2
    
    return cv, sigma2

# %%
def _second_derivative_discrete(values: np.ndarray) -> np.ndarray:
    """
    Cartool-style second derivative on a 1D array of metric values.

    values: array ordered by k (ascending).
    Returns: array of same length with second derivative at each index.
    """
    n = len(values)
    d2 = np.empty(n, dtype=float)

    for i in range(n):
        # clamp indices at the boundaries (Cartool's AtLeast/NoMore)
        i_prev = max(0, i - 1)
        i_next = min(n - 1, i + 1)

        vm1 = values[i_prev]
        v0  = values[i]
        vp1 = values[i_next]

        d2[i] = vm1 + vp1 - 2.0 * v0

    return d2

# %%
def compute_meta_criterion(df):
    """
Compute the MetaCriterion (Custo et al., 2017) combining multiple clustering metrics.

For each number of clusters (k), metric values are ranked across all k.
The MetaCriterion is defined as:

    MetaCriterion(k) = IQM(ranks_k)** 2 / IQR(ranks_k)
    
Where:
    IQM = Interquartile Mean of the metric ranks (central tendency)
    IQR = Interquartile Range of the metric ranks (dispersion)

A higher MetaCriterion indicates high overall performance and strong agreement
among metrics, suggesting the most stable and reliable cluster solution.

   """
    data = df.copy().sort_values("k").reset_index(drop=True)

    # Convert metrics to numeric safely
    for col in ["Silhouette", "Calinski-Harabasz", "Dunn",
                "Davies-Bouldin", "CV"]:
        if col in data.columns:
            data[col] = pd.to_numeric(data[col], errors="coerce")

    # Invert DB index = higher DB_inv is better
    if "Davies-Bouldin" in data.columns:
        data["DB_inv"] = 1.0 / (1.0 + data["Davies-Bouldin"])

    # Pouya: Second derivative of CV
    if "CV" in data.columns and data["CV"].notna().any():
        cv_vals = data["CV"].to_numpy()
        data["CV_d2"] = _second_derivative_discrete(cv_vals)
    else:
        data["CV_d2"] = np.nan

    # Select metrics to feed into MetaCriterion
    metrics = []
    for m in ["Silhouette", "Calinski-Harabasz", "Dunn", "DB_inv", "CV_d2"]:
        if m in data.columns and data[m].notna().any():
            metrics.append(m)

    if len(metrics) == 0:
        raise ValueError("No valid metrics available for MetaCriterion.")

    # Rank each metric across k (higher rank = better)
    ranks = np.vstack([
        rankdata(data[m], method="average")
        for m in metrics
    ]).T  # shape: (n_k, n_metrics)

    # Compute IQM and IQR of ranks (Custo et al., 2017)
    iqm, iqr_vals = [], []
    for row in ranks:
        sorted_r = np.sort(row)
        q1, q3 = np.percentile(sorted_r, [25, 75])

        in_iqr = sorted_r[(sorted_r >= q1) & (sorted_r <= q3)]
        iqm.append(np.mean(in_iqr))

        iqr_vals.append(
            iqr(sorted_r, rng=(25, 75), nan_policy="omit")
        )

    iqm = np.array(iqm)
    iqr_vals = np.array(iqr_vals)

    # Avoid division by zero in degenerate cases
    iqr_safe = np.where(iqr_vals == 0, np.nan, iqr_vals)

    # Compute MetaCriterion exactly as defined
    data["MetaCriterion"] = (iqm ** 2) / iqr_safe

    return data

# %%
# -------------- Subjcet-level microstate analysis -------------------
matplotlib.use("Agg")

subject_clusters = []
subject_optimal_k = []
cluster_numbers = range(3, 9)

process_stats = pd.read_csv(datapath / "process_stats_abphc.csv")

# Keep only good subjects: include subjects with 10 or fewer bad channels
sub_ids = process_stats.loc[
    process_stats["n_bad_chans"] <= 10,
    "subject"
].astype(str).tolist()

removed_subjects = process_stats.loc[
    process_stats["n_bad_chans"] > 10,
    "subject"
].astype(str).tolist()

print(f"removed subjects (> 10 bad channels): {len(removed_subjects)} - {removed_subjects}")
print(f"n of included subjects: {len(sub_ids)}")

for sub_id in sub_ids:
    sub_out = derivpath / sub_id
    sub_out.mkdir(parents=True, exist_ok=True)

    print(f"\nProcessing {sub_id}")

    sub_report = Report(
        verbose=False,
        subject=sub_id,
        title=f"Microstate_report_{sub_id}"
    )

    fname = opj(datapath, sub_id, f"{sub_id}_clean_raw.fif")

    raw = mne.io.read_raw_fif(fname, preload=True, verbose="ERROR")
    raw.pick_types(eeg=True)
    raw.filter(l_freq=None, h_freq=40)
    raw.resample(125)

    min_peak_distance = int(np.ceil(0.010 * raw.info["sfreq"]))
    min_peak_distance = max(1, min_peak_distance)

    gfp_peaks = extract_gfp_peaks(
        raw,
        min_peak_distance=min_peak_distance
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

    for k in cluster_numbers:
        print(f" {k} clusters")
        run_results = []

        for seed in range(100):
            model = ModKMeans(
                n_clusters=k,
                tol=1e-6,
                max_iter=1000,
                random_state=seed
            )

            model.fit(gfp_sel, n_jobs=1)

            centers = model.cluster_centers_.T

            # Normalize topographies to unit norm
            X_norm = np.linalg.norm(X_sel, axis=0, keepdims=True)
            C_norm = np.linalg.norm(centers, axis=0, keepdims=True)

            Xn = X_sel / np.maximum(X_norm, np.finfo(float).eps)
            Cn = centers / np.maximum(C_norm, np.finfo(float).eps)

            # Absolute spatial correlation
            corr_matrix = np.abs(Cn.T @ Xn)

            labels = np.argmax(corr_matrix, axis=0)
            max_corr = corr_matrix[labels, np.arange(corr_matrix.shape[1])]

            # Apply 0.5 correlation threshold
            labels[max_corr < 0.5] = -1

            cv_score, sigma2 = compute_cv_criterion(X_sel, centers, labels)

            run_results.append({
                "Seed": seed,
                "CV": cv_score,
                "Sigma2": sigma2,
                "GEV": model.GEV_,
                "Silhouette": silhouette_score(model),
                "Calinski-Harabasz": calinski_harabasz_score(model),
                "Dunn": dunn_score(model),
                "Davies-Bouldin": davies_bouldin_score(model),
                "model": model
            })

        # Select best seed for this k using minimum CV
        run_df = pd.DataFrame(run_results)
        best_idx = run_df["CV"].idxmin()
        best_row = run_df.loc[best_idx]
        best_model = best_row["model"]

        # Plot best-seed solution for this k
        fig_k = best_model.plot(sensors=False)
        fig_k.suptitle(f"{sub_id} | k={k}", fontsize=18)

        sub_report.add_figure(fig_k, title=f"Microstates k={k}")

        fig_k.savefig(
            opj(sub_out, f"{sub_id}_microstates_k{k}.svg"),
            format="svg",
            dpi=900,
            bbox_inches="tight",
            transparent=True
        )

        plt.close(fig_k)

        results_per_k.append({
            "k": k,
            "CV": best_row["CV"],
            "Sigma2": best_row["Sigma2"],
            "GEV": best_row["GEV"],
            "Silhouette": best_row["Silhouette"],
            "Calinski-Harabasz": best_row["Calinski-Harabasz"],
            "Dunn": best_row["Dunn"],
            "Davies-Bouldin": best_row["Davies-Bouldin"],
            "model": best_model
        })

    # After all k tested for this subject: select optimal k using MetaCriterion
    sub_df = pd.DataFrame(results_per_k)

    sub_meta_df = compute_meta_criterion(
        sub_df.drop(columns=["model"])
    )

    sub_meta_df["model"] = [r["model"] for r in results_per_k]

    sub_meta_df.to_csv(
        opj(sub_out, f"{sub_id}_meta_criterion_results.csv"),
        index=False
    )

    best_k_idx = sub_meta_df["MetaCriterion"].idxmax()
    best_k_row = sub_meta_df.loc[best_k_idx]

    best_k = int(best_k_row["k"])

    best_model_optimal = best_k_row["model"]
    centers_optimal = best_model_optimal.cluster_centers_.T

    # Append only the optimal-k solution for this subject
    subject_clusters.append(centers_optimal)

    np.save(
        opj(sub_out, f"{sub_id}_optimal_centers_k{best_k}.npy"),
        centers_optimal
    )

    np.savetxt(
        opj(sub_out, f"{sub_id}_optimal_centers_k{best_k}.csv"),
        centers_optimal,
        delimiter=","
    )

    subject_optimal_k.append({
        "subject": sub_id,
        "optimal_k": best_k,
        "MetaCriterion": float(best_k_row["MetaCriterion"]),
        "CV": float(best_k_row["CV"]),
        "GEV": float(best_k_row["GEV"]),
        "Silhouette": float(best_k_row["Silhouette"]),
        "Calinski-Harabasz": float(best_k_row["Calinski-Harabasz"]),
        "Dunn": float(best_k_row["Dunn"]),
        "Davies-Bouldin": float(best_k_row["Davies-Bouldin"])
    })

    # Save subject report inside the subject loop
    sub_report.save(
        opj(sub_out, f"{sub_id}_microstate_report.html"),
        overwrite=True,
        open_browser=False
    )

# Save per-subject optimal-k summary after all subjects
optimal_df = pd.DataFrame(subject_optimal_k)
optimal_df = optimal_df.sort_values(by="MetaCriterion", ascending=False)

optimal_df.to_csv(
    opj(derivpath, "subject_optimal_k_summary.csv"),
    index=False
)

# Create group-level microstate data after all subjects
group_cluster_centers = np.hstack(subject_clusters)
group_data = ChData(group_cluster_centers, raw.info)

print("Group-level GFP shape:", group_data.get_data().shape)

np.save(
    opj(derivpath, "group_level_microstate_data.npy"),
    group_data.get_data()
)

joblib.dump(
    raw.info,
    opj(derivpath, "group_level_info.joblib")
)
# %%
# -------------- Group-level microstate analysis -------------------
# #####################################
example_id = sub_ids[0] 
group_matrix = np.load(opj(derivpath, "group_level_microstate_data.npy"))

fname = opj(datapath, example_id, f"{example_id}_clean_raw.fif")
raw = mne.io.read_raw_fif(fname, preload=False)

info = raw.info

# Rebuild ChData
group_data = ChData(group_matrix, info)
print("Group-level data shape:", group_data.get_data().shape)
# #####################################

group_results = []
cluster_numbers = range(3, 9)

group_report = Report(
    verbose=False,
    title="Group-level Microstate Report"
)

# Make sure group_data exists from subject-level selected maps
X = group_data.get_data()

for k in cluster_numbers:
    print(f"\n=== Group-level clustering: k={k} ===")

    run_results = []

    for seed in range(200):
        model = ModKMeans(
            n_clusters=k,
            tol=1e-6,
            max_iter=1000,
            random_state=seed
        )

        model.fit(
            group_data,
            n_jobs=4,
            verbose="ERROR"
        )

        centers = model.cluster_centers_.T

        # Normalize maps safely
        X_norm = np.linalg.norm(X, axis=0, keepdims=True)
        C_norm = np.linalg.norm(centers, axis=0, keepdims=True)

        Xn = X / np.maximum(X_norm, np.finfo(float).eps)
        Cn = centers / np.maximum(C_norm, np.finfo(float).eps)

        # Compute absolute spatial correlation
        corr_matrix = np.abs(Cn.T @ Xn)

        # Assign each map to the cluster with highest correlation
        labels = np.argmax(corr_matrix, axis=0)
        max_corr = corr_matrix[labels, np.arange(corr_matrix.shape[1])]

        # Apply 0.5 correlation threshold
        labels[max_corr < 0.5] = -1

        cv_score, sigma2 = compute_cv_criterion(
            X,
            centers,
            labels
        )

        run_results.append({
            "k": k,
            "Seed": seed,
            "CV": cv_score,
            "Sigma2": sigma2,
            "GEV": model.GEV_,
            "Silhouette": silhouette_score(model),
            "Calinski-Harabasz": calinski_harabasz_score(model),
            "Dunn": dunn_score(model),
            "Davies-Bouldin": davies_bouldin_score(model),
            "model": model
        })

    # -------------------------------------------------
    # Select best seed for this k using minimum CV
    # -------------------------------------------------
    run_df = pd.DataFrame(run_results)

    best_idx = run_df["CV"].idxmin()
    best_row = run_df.loc[best_idx]
    best_model = best_row["model"]

    centers_best = best_model.cluster_centers_.T

    # Save centers only for the best seed of this k
    np.save(
        opj(derivpath, f"group_microstates_k{k}.npy"),
        centers_best
    )

    np.savetxt(
        opj(derivpath, f"group_microstates_k{k}.csv"),
        centers_best,
        delimiter=","
    )

    # Save fitted best model for this k
    joblib.dump(
        best_model,
        opj(derivpath, f"group_model_k{k}.joblib")
    )

    # Save visualization for best model of this k
    fig_k = best_model.plot(sensors=False)

    fig_k.suptitle(
        f"Group microstates | k={k}",
        fontsize=20
    )

    group_report.add_figure(
        fig_k,
        title=f"Group Microstates k={k}"
    )

    fig_k.savefig(
        opj(derivpath, f"group_microstates_k{k}.svg"),
        format="svg",
        dpi=900,
        bbox_inches="tight",
        transparent=True
    )

    plt.close(fig_k)

    # Store one row per k: best seed only
    group_results.append({
        "k": k,
        "Best_Seed": int(best_row["Seed"]),
        "CV": float(best_row["CV"]),
        "Sigma2": float(best_row["Sigma2"]),
        "GEV": float(best_row["GEV"]),
        "Silhouette": float(best_row["Silhouette"]),
        "Calinski-Harabasz": float(best_row["Calinski-Harabasz"]),
        "Dunn": float(best_row["Dunn"]),
        "Davies-Bouldin": float(best_row["Davies-Bouldin"])
    })


# -------------------------------------------------
# Group-level quality indices and MetaCriterion
# -------------------------------------------------
group_df = pd.DataFrame(group_results)

group_meta_df = compute_meta_criterion(group_df)

# Add inverted Davies-Bouldin for plotting/reporting
group_meta_df["DB_inv"] = 1.0 / (
    1.0 + group_meta_df["Davies-Bouldin"].astype(float)
)

group_meta_df.to_csv(
    opj(derivpath, "group_microstate_quality_indices.csv"),
    index=False
)

print("\nGroup-level quality indices:")
print(group_meta_df)


# Plots of raw scores
cluster_numbers_arr = group_meta_df["k"].values

scores = {
    "CV": group_meta_df["CV"].values,
    "Silhouette": group_meta_df["Silhouette"].values,
    "Calinski-Harabasz": group_meta_df["Calinski-Harabasz"].values,
    "Dunn": group_meta_df["Dunn"].values,
    "DB_inv": group_meta_df["DB_inv"].values,
    "MetaCriterion": group_meta_df["MetaCriterion"].values,
}

n_metrics = len(scores)
n_cols = 3
n_rows = math.ceil(n_metrics / n_cols)

fig_raw, axes = plt.subplots(
    n_rows,
    n_cols,
    sharex=True,
    figsize=(9, 6)
)

axes = axes.flatten()

for i, (metric, values) in enumerate(scores.items()):
    axes[i].bar(
        x=cluster_numbers_arr,
        height=values
    )
    axes[i].set_title(metric, fontsize=12)
    axes[i].tick_params(axis="both", labelsize=10)

for j in range(i + 1, len(axes)):
    axes[j].axis("off")

fig_raw.text(
    0.03,
    0.5,
    "Score",
    ha="center",
    va="center",
    rotation=90,
    fontsize=16
)

fig_raw.text(
    0.5,
    0.03,
    "Number of clusters",
    ha="center",
    va="center",
    fontsize=16
)

fig_raw.tight_layout(rect=[0.05, 0.05, 1, 1])

group_report.add_figure(
    fig_raw,
    title="Group-level raw clustering metrics"
)

fig_raw.savefig(
    opj(derivpath, "group_raw_metrics.svg"),
    format="svg",
    dpi=900,
    bbox_inches="tight",
    transparent=True
)

plt.close(fig_raw)

# Normalizing scores to unit norm for grouped bar plot
normalized_scores = {}

for metric, values in scores.items():
    values = np.asarray(values, dtype=float)

    values = np.nan_to_num(
        values,
        nan=0.0,
        posinf=0.0,
        neginf=0.0
    )

    if np.all(values == 0):
        normalized_scores[metric] = values
    else:
        normalized_scores[metric] = normalize(
            values.reshape(-1, 1),
            axis=0
        ).ravel()

metrics = list(normalized_scores.keys())
n_metrics = len(metrics)

bar_width = 0.13
x = np.arange(len(cluster_numbers_arr))

fig_norm, ax = plt.subplots(figsize=(10, 6))

for i, metric in enumerate(metrics):
    ax.bar(
        x + i * bar_width,
        normalized_scores[metric],
        width=bar_width,
        label=metric
    )

ax.set_xticks(
    x + bar_width * (n_metrics - 1) / 2
)

ax.set_xticklabels(
    [str(k) for k in cluster_numbers_arr],
    fontsize=16
)

ax.set_title(
    "Group-level normalized clustering metrics and MetaCriterion",
    fontsize=20
)

ax.set_xlabel(
    "Number of clusters",
    fontsize=18
)

ax.set_ylabel(
    "Normalized score",
    fontsize=18
)

ax.tick_params(
    axis="both",
    labelsize=16
)

ax.legend(
    frameon=False,
    fontsize=16,
    ncol=2
)

fig_norm.tight_layout()

group_report.add_figure(
    fig_norm,
    title="Group-level normalized metrics and MetaCriterion"
)

fig_norm.savefig(
    opj(derivpath, "group_normalized_metrics.svg"),
    format="svg",
    dpi=900,
    bbox_inches="tight",
    transparent=True
)

plt.close(fig_norm)

# Save group-level report
group_report.save(
    opj(derivpath, "group_microstate_report.html"),
    overwrite=True,
    open_browser=False
)

print(f"\nGroup-level analysis completed successfully and saved to: {derivpath}")

# %%
# -------------- Microstate transition analysis for both groups -------------------
matplotlib.use('Agg')  
basepath = Path.cwd()  
comparison_dir = basepath /  "derivatives" / "group_comparison"/ "microstate"                             
comparison_dir.mkdir(parents=True, exist_ok=True)

# Paths to group-level microstate models (templates) for both groups
derivpath_abp = basepath / "derivatives" / "microstate_abp"
derivpath_abphc = basepath / "derivatives" / "microstate_abphc"
derivpath_exthc = basepath / "derivatives" / "microstate_exthc"

derivpath_caps = basepath / "derivatives" / "microstate_caps"
derivpath_capshc = basepath / "derivatives" / "microstate_capshc"

derivpath_cbp = basepath / "derivatives" / "microstate_cbp"
derivpath_cbphc = basepath / "derivatives" / "microstate_cbphc"

# Paths to preprocessed data for all groups
datapath_abp = basepath / "derivatives" / "preprocess_abp"
datapath_abphc = basepath / "derivatives" / "preprocess_abphc"
datapath_exthc = basepath / "derivatives" / "preprocess_exthc"

datapath_caps = basepath / "derivatives" / "preprocess_caps"
datapath_capshc = basepath / "derivatives" / "preprocess_capshc"

datapath_cbp = basepath / "derivatives" / "preprocess_cbp"
datapath_cbphc = basepath / "derivatives" / "preprocess_cbphc"

# Load group-level microstate models (templates) for all groups
model_abp  = joblib.load(opj(derivpath_abp, "group_model_k5.joblib"))
model_abphc = joblib.load(opj(derivpath_abphc, "group_model_k5.joblib"))
model_exthc = joblib.load(opj(derivpath_exthc, "group_model_k5.joblib"))

model_caps  = joblib.load(opj(derivpath_caps, "group_model_k5.joblib"))
model_capshc = joblib.load(opj(derivpath_capshc, "group_model_k5.joblib"))

model_cbp  = joblib.load(opj(derivpath_cbp, "group_model_k5.joblib"))
model_cbphc = joblib.load(opj(derivpath_cbphc, "group_model_k5.joblib"))

"""
    ⚠ WARNING ⚠
    
    The orders below are determined by spatial correlation matching
    between the discovered microstate maps and canonical A-E maps.
    They MUST be re-evaluated manually ANY time:
    DO NOT assume these remain stable across analyses.

"""

group_comparison_report = Report(verbose=False,
                                 title="Group Comparison Microstates")

order_abp =            [ 2,  0,  1,  3,  4 ]
order_abphc =          [ 3,  0,  1,  4,  2 ]
order_exthc =          [ 4,  3,  2,  0,  1 ]
order_caps =           [ 1,  3,  0,  2,  4 ]
order_capshc =         [ 4,  2,  0,  1,  3 ]
order_cbp =            [ 3,  2,  0,  4,  1 ]
order_cbphc =          [ 2,  0,  4,  1,  3 ]
cluster_names_target = ["A","B","C","D","E"]
microstates = cluster_names_target[:]

# Reorder & rename 
try:
    model_abp.reorder_clusters(order=order_abp)
    model_abp.rename_clusters(new_names=cluster_names_target)
    joblib.dump(model_abp, opj(derivpath_abp, "group_model_k5_final.joblib"))
    print("abp: applied reorder/rename = saved group_model_k5_final.joblib")
except Exception as e:
    print(f"[WARN] abp reorder/rename failed: {e}")

try:
    model_abphc.reorder_clusters(order=order_abphc)
    model_abphc.rename_clusters(new_names=cluster_names_target)
    joblib.dump(model_abphc, opj(derivpath_abphc, "group_model_k5_final.joblib"))
    print("abphc: applied reorder/rename = saved group_model_k5_final.joblib")
except Exception as e:
    print(f"[WARN] abphc reorder/rename failed: {e}")
    
try:
    model_exthc.reorder_clusters(order=order_exthc)
    model_exthc.rename_clusters(new_names=cluster_names_target)
    joblib.dump(model_exthc, opj(derivpath_exthc, "group_model_k5_final.joblib"))
    print("exthc: applied reorder/rename = saved group_model_k5_final.joblib")
except Exception as e:
    print(f"[WARN] exthc reorder/rename failed: {e}")
    
try:
    model_caps.reorder_clusters(order=order_caps)
    model_caps.rename_clusters(new_names=cluster_names_target)
    joblib.dump(model_caps, opj(derivpath_caps, "group_model_k5_final.joblib"))
    print("caps: applied reorder/rename = saved group_model_k5_final.joblib")
except Exception as e:
    print(f"[WARN] caps reorder/rename failed: {e}")
    
try:
    model_capshc.reorder_clusters(order=order_capshc)
    model_capshc.rename_clusters(new_names=cluster_names_target)
    joblib.dump(model_capshc, opj(derivpath_capshc, "group_model_k5_final.joblib"))
    print("capshc: applied reorder/rename = saved group_model_k5_final.joblib")
except Exception as e:
    print(f"[WARN] capshc reorder/rename failed: {e}")
    
try:
    model_cbp.reorder_clusters(order=order_cbp)
    model_cbp.rename_clusters(new_names=cluster_names_target)
    joblib.dump(model_cbp, opj(derivpath_cbp, "group_model_k5_final.joblib"))
    print("cbp: applied reorder/rename = saved group_model_k5_final.joblib")
except Exception as e:
    print(f"[WARN] cbp reorder/rename failed: {e}") 
    
try:
    model_cbphc.reorder_clusters(order=order_cbphc)
    model_cbphc.rename_clusters(new_names=cluster_names_target)
    joblib.dump(model_cbphc, opj(derivpath_cbphc, "group_model_k5_final.joblib"))
    print("cbphc: applied reorder/rename = saved group_model_k5_final.joblib")
except Exception as e:
    print(f"[WARN] cbphc reorder/rename failed: {e}")
    
# Extract final cluster names (after potential renaming)
cluster_names_abp  = list(getattr(model_abp,  "cluster_names", cluster_names_target))
cluster_names_abphc = list(getattr(model_abphc, "cluster_names", cluster_names_target))
cluster_names_exthc = list(getattr(model_exthc, "cluster_names", cluster_names_target))

cluster_names_caps  = list(getattr(model_caps,  "cluster_names", cluster_names_target))
cluster_names_capshc = list(getattr(model_capshc, "cluster_names", cluster_names_target))

cluster_names_cbp  = list(getattr(model_cbp,  "cluster_names", cluster_names_target))
cluster_names_cbphc = list(getattr(model_cbphc, "cluster_names", cluster_names_target))

# Plot both templates separately
fig_abp = model_abp.plot(sensors=False)
fig_abp.suptitle("abp group microstates (k=5, A-E)", fontsize=20)
out_svg_abp = opj(comparison_dir, "abp_group_microstates_k5_labeled_A-E.svg")
group_comparison_report.add_figure(fig_abp, title="abp Microstates k=5 Labeled")
fig_abp.savefig(out_svg_abp, format="svg", dpi=900,
                bbox_inches="tight", transparent=True)
plt.close(fig_abp)

fig_abphc = model_abphc.plot(sensors=False)
fig_abphc.suptitle("abphc group microstates (k=5, A-E)", fontsize=20)
out_svg_abphc = opj(comparison_dir, "abphc_group_microstates_k5_labeled_A-E.svg")
group_comparison_report.add_figure(fig_abphc, title="abphc Microstates k=5 Labeled")
fig_abphc.savefig(out_svg_abphc, format="svg", dpi=900,
                bbox_inches="tight", transparent=True)
plt.close(fig_abphc)

fig_exthc = model_exthc.plot(sensors=False)
fig_exthc.suptitle("exthc group microstates (k=5, A-E)", fontsize=20)
out_svg_exthc = opj(comparison_dir, "exthc_group_microstates_k5_labeled_A-E.svg")
group_comparison_report.add_figure(fig_exthc, title="exthc Microstates k=5 Labeled")
fig_exthc.savefig(out_svg_exthc, format="svg", dpi=900,
                bbox_inches="tight", transparent=True)
plt.close(fig_exthc)

fig_caps = model_caps.plot(sensors=False)
fig_caps.suptitle("caps group microstates (k=5, A-E)", fontsize=20)
out_svg_caps = opj(comparison_dir, "caps_group_microstates_k5_labeled_A-E.svg")
group_comparison_report.add_figure(fig_caps, title="caps Microstates k=5 Labeled")
fig_caps.savefig(out_svg_caps, format="svg", dpi=900,
                bbox_inches="tight", transparent=True)
plt.close(fig_caps)

fig_capshc = model_capshc.plot(sensors=False)
fig_capshc.suptitle("capshc group microstates (k=5, A-E)", fontsize=20)
out_svg_capshc = opj(comparison_dir, "capshc_group_microstates_k5_labeled_A-E.svg")
group_comparison_report.add_figure(fig_capshc, title="capshc Microstates k=5 Labeled")
fig_capshc.savefig(out_svg_capshc, format="svg", dpi=900,
                bbox_inches="tight", transparent=True)
plt.close(fig_capshc)

fig_cbp = model_cbp.plot(sensors=False)
fig_cbp.suptitle("cbp group microstates (k=5, A-E)", fontsize=20)
out_svg_cbp = opj(comparison_dir, "cbp_group_microstates_k5_labeled_A-E.svg")
group_comparison_report.add_figure(fig_cbp, title="cbp Microstates k=5 Labeled")
fig_cbp.savefig(out_svg_cbp, format="svg", dpi=900,
                bbox_inches="tight", transparent=True)
plt.close(fig_cbp)

fig_cbphc = model_cbphc.plot(sensors=False)
fig_cbphc.suptitle("cbphc group microstates (k=5, A-E)", fontsize=20)
out_svg_cbphc = opj(comparison_dir, "cbphc_group_microstates_k5_labeled_A-E.svg")
group_comparison_report.add_figure(fig_cbphc, title="cbphc Microstates k=5 Labeled")
fig_cbphc.savefig(out_svg_cbphc, format="svg", dpi=900,
                bbox_inches="tight", transparent=True)
plt.close(fig_cbphc)

# Segmentation hyperparameters
SEG_KW = dict(
    factor=5,
    half_window_size=3,
    reject_edges=True,
)

def list_subjects_from_microstate_summary(datapath, derivpath_group):
    """
    Return subjects that:
    1. exist in the preprocessing folder and also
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
    print(f"Skipped because not in microstate summary: {len(skipped_subs)}")
    print(f"Skipped IDs: {skipped_subs}")

    return valid_subs

# Backfitting for BOTH groups (use the correct model per group)
all_long = []
all_P = []

# containers for TANOVA maps
maps_abp = {ms: [] for ms in microstates}
maps_abphc = {ms: [] for ms in microstates}
maps_exthc = {ms: [] for ms in microstates}

maps_caps = {ms: [] for ms in microstates}
maps_capshc = {ms: [] for ms in microstates}

maps_cbp = {ms: [] for ms in microstates}
maps_cbphc = {ms: [] for ms in microstates}

for group_name, datapath, derivpath_group, model_group, cluster_names in [
    ("ABP", datapath_abp, derivpath_abp, model_abp, cluster_names_abp),
    ("ABP-HC", datapath_abphc, derivpath_abphc, model_abphc, cluster_names_abphc),
    ("Ext-HC", datapath_exthc, derivpath_exthc, model_exthc, cluster_names_exthc),
    ("Cap", datapath_caps, derivpath_caps, model_caps, cluster_names_caps),
    ("Cap-HC", datapath_capshc, derivpath_capshc, model_capshc, cluster_names_capshc),
    ("CBP", datapath_cbp, derivpath_cbp, model_cbp, cluster_names_cbp),
    ("CBP-HC", datapath_cbphc, derivpath_cbphc, model_cbphc, cluster_names_cbphc),

]:
    sub_ids = list_subjects_from_microstate_summary(
        datapath=datapath,
        derivpath_group=derivpath_group
    )
    print(f"\n=== Backfitting {group_name}: n={len(sub_ids)} ===")

    temporal_all = []
    P_list       = []

    for sub_id in sub_ids:
        sub_out = Path(derivpath_group) / sub_id
        assert Path(derivpath_group).exists(), f"Missing deriv_group: {derivpath_group}"

        raw = mne.io.read_raw_fif(
            opj(datapath, sub_id, f"{sub_id}_clean_raw.fif"),
            preload=True, verbose="ERROR"
        )
        raw.pick_types(eeg=True)
        raw.filter(l_freq=None, h_freq=40)
        raw.resample(125)

        segmentation = model_group.predict(raw, **SEG_KW)
        
        data = raw.get_data(picks="eeg") 
        labels_attr = "labels_" if hasattr(segmentation, "labels_") else "labels"
        labels = getattr(segmentation, labels_attr)

        for state_idx, ms_name in enumerate(cluster_names_target):
            mask = (labels == state_idx)
            if mask.sum() == 0:
                continue

            topo = data[:, mask].mean(axis=1) 
            if group_name == "ABP":
                maps_abp[ms_name].append(topo)
            elif group_name == "ABP-HC":
                maps_abphc[ms_name].append(topo)
            elif group_name == "Ext-HC":
                maps_exthc[ms_name].append(topo)
            elif group_name == "Cap":
                maps_caps[ms_name].append(topo)
            elif group_name == "Cap-HC":
                maps_capshc[ms_name].append(topo)
            elif group_name == "CBP":
                maps_cbp[ms_name].append(topo)
            elif group_name == "CBP-HC":
                maps_cbphc[ms_name].append(topo)
        
        # Temporal metrics
        metrics = segmentation.compute_parameters()
        metrics["subject"] = sub_id
        temporal_all.append(pd.DataFrame([metrics]))
        pd.DataFrame([metrics]).to_csv(
            opj(sub_out, "combined_microstate_metrics.csv"),
            index=False
        )

        fig = segmentation.plot(tmin=1, tmax=5)
        fig.suptitle(f"{group_name} {sub_id} - Microstate Segmentation",
                        fontsize=16)
        fig.savefig(opj(sub_out, "combined_segmentation.svg"),
                    dpi=900, bbox_inches="tight", transparent=True)
        plt.close(fig)
            
        # Transition matrix
        P_i = segmentation.compute_transition_matrix(
                stat="probability",
                ignore_repetitions=True
        )
        P_list.append(P_i)

    temporal_df = pd.concat(temporal_all, ignore_index=True)
    temporal_df.to_csv(
        opj(derivpath_group, "combined_temporal_microstate_metrics.csv"),
        index=False
    )

    # Build long-format per group, using actual cluster_names from the model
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

        sub = temporal_df[cols_needed].copy()

        sub["Mean Duration (ms)"] = sub[f"{name}_meandurs"] * 1000.0
        sub["Time Coverage (%)"] = sub[f"{name}_timecov"] * 100.0
        sub["Occurrence (per s)"]  = sub[f"{name}_occurrences"]
        sub["GEV (proportion)"] = sub[f"{name}_gev"]
        sub["Mean Correlation"] = sub[f"{name}_mean_corr"]
        sub["Microstate"] = name
        sub["Group"] = group_name

        sub = sub[
            [
                "Group",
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
        opj(derivpath_group, "compared_temporal_microstate_metrics_long.csv"),
        index=False
    )

    all_long.append(temporal_long_group)
    all_P.append(np.stack(P_list, axis=0))
    
# %%
# -------------- Save outputs + plot transition heatmaps -------------------
group_order = ["ABP", "ABP-HC", "Ext-HC", "Cap", "Cap-HC", "CBP", "CBP-HC", ]

if len(all_P) != len(group_order):
    raise ValueError(
        f"Mismatch: all_P has {len(all_P)} groups, "
        f"but group_order has {len(group_order)} groups."
    )

# Save combined temporal metrics
temporal_long_all = pd.concat(all_long, ignore_index=True)

temporal_long_all.to_csv(
    opj(comparison_dir, "compared_temporal_microstate_metrics_long_ALL.csv"),
    index=False
)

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
    "ABP": maps_abp,
    "ABP-HC": maps_abphc,
    "Ext-HC": maps_exthc,
    "Cap": maps_caps,
    "Cap-HC": maps_capshc,
    "CBP": maps_cbp,
    "CBP-HC": maps_cbphc,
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

group_comparison_report.add_figure(
    fig,
    title="Mean transition probability heatmaps: all groups"
)

fig.savefig(
    opj(comparison_dir, "transition_heatmaps_all_groups.svg"),
    dpi=900,
    bbox_inches="tight",
    transparent=True
)

plt.close(fig)

# Plot requested transition difference heatmaps between group and hc pairs
comparison_pairs = [
    ("ABP", "ABP-HC"),
    ("ABP", "Ext-HC"),
    ("Cap", "Cap-HC"),
    ("CBP", "CBP-HC"),
    ("CBP", "Ext-HC")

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

group_comparison_report.add_figure(
    fig,
    title="Transition probability difference heatmaps"
)

fig.savefig(
    opj(comparison_dir, "transition_difference_heatmaps_requested_pairs.svg"),
    dpi=900,
    bbox_inches="tight",
    transparent=True
)

plt.close(fig)

# %%
# --------------Plotting temporal metrics for both groups--------------
# read tthe csv file
comparison_dir = basepath / "derivatives" / "group_comparison" / "microstate"
temporal_long_all = pd.read_csv(
    opj(comparison_dir, "compared_temporal_microstate_metrics_long_ALL.csv")
)
group_order = ["ABP", "ABP-HC", "Ext-HC", "Cap", "Cap-HC", "CBP", "CBP-HC", ]
# Temporal boxplots
metrics_to_plot = [
    "Mean Duration (ms)",
    "Time Coverage (%)",
    "Occurrence (per s)",
    "GEV (proportion)",
]

microstate_order = sorted(temporal_long_all["Microstate"].dropna().unique().tolist())
palette = {
    "ABP":    '#c95a5a',
    "ABP-HC":  '#e89a9a',
    "Ext-HC": "#2f2f2f",
    "Cap":   '#7b61c9',
    "Cap-HC": '#c6b7eb',
    "CBP":    '#4f8fc7',
    "CBP-HC":  '#a9cbe8'

}

for metric in metrics_to_plot:
    fig, ax = plt.subplots(figsize=(15, 5))
    
    sns.boxplot(
        data=temporal_long_all,
        x="Microstate",
        y=metric,
        hue="Group",
        order=microstate_order,
        hue_order=group_order,
        palette=palette,
        showfliers=False,
        notch=True,
        ax=ax
    )

    sns.stripplot(
        data=temporal_long_all,
        x="Microstate",
        y=metric,
        hue="Group",
        order=microstate_order,
        hue_order=group_order,
        alpha=0.3,
        dodge=True,
        color="grey",
        marker="o",
        size=4,
        legend=False,
        ax=ax
    )

    ax.set_title(f"{metric}", fontsize=20, pad=10)
    ax.set_xlabel("Microstate", fontsize=18)
    ax.set_ylabel(metric, fontsize=18)
    ax.tick_params(axis="both", labelsize=16)
    ax.xaxis.grid(False)
    ax.yaxis.grid(True)

    handles, labels = ax.get_legend_handles_labels()

    ax.legend(
        handles[:len(group_order)],
        labels[:len(group_order)],
        title="Group",
        frameon=False,
        fontsize=18,
        title_fontsize=20,
        loc="upper left",
        bbox_to_anchor=(1.01, 1)
    )

    plt.tight_layout(rect=[0, 0, 0.85, 1])

    fig.savefig(
        opj(
            comparison_dir,
            f"k5_boxplot_{metric.replace(' ', '_').replace('/', '-')}_by.svg"
        ),
        dpi=900,
        bbox_inches="tight",
        transparent=True,
    )

    # group_comparison_report.add_figure(
    #     fig,
    #     title=f"{metric} by group"
    # )

    plt.close(fig)

# group_comparison_report.save(
#     opj(comparison_dir, "group_comparison_report.html"),
#     overwrite=True,
#     open_browser=False
# )

# %%
# -------------- Group  comparison analysis for A to E microstates' maps using TANOVA -------------------

"""
    Analysis is based on May et al (2021) https://doi.org/10.1097/j.pain.0000000000002281
     
"""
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

# FDR correction within each planned group comparison
tanova_df["p_fdr"] = np.nan
tanova_df["significant_fdr"] = 0

for comparison, idx in tanova_df.groupby("Comparison").groups.items():
    pvals = tanova_df.loc[idx, "p_raw"].values

    reject, p_fdr = pg.multicomp(
        pvals,
        alpha=0.05,
        method="fdr_bh"
    )

    tanova_df.loc[idx, "p_fdr"] = p_fdr
    tanova_df.loc[idx, "significant_fdr"] = reject.astype(int)

tanova_df["Significant"] = np.where(
    tanova_df["significant_fdr"] == 1,
    "Yes (FDR)",
    "No"
)

tanova_df.to_csv(
    opj(comparison_dir, "TANOVA_GMD_results_comparison_pairs.csv"),
    index=False
)
print("Saved TANOVA results to:", comparison_dir)

# %%
# -------------- Group comsparion analysis for transation using Bayesian t-test -------------------

transition_results = []

for g1, g2 in comparison_pairs:

    if g1 not in P_by_group:
        raise KeyError(f"{g1} not found in P_by_group.")
    if g2 not in P_by_group:
        raise KeyError(f"{g2} not found in P_by_group.")

    P_g1 = P_by_group[g1]  
    P_g2 = P_by_group[g2]

    for i, from_state in enumerate(cluster_names_target):
        for j, to_state in enumerate(cluster_names_target):

            if i == j:
                continue

            x = P_g1[:, i, j]
            y = P_g2[:, i, j]

            stats = pg.ttest(
                x,
                y,
                paired=False,
                alternative="two-sided"
            )

            bf10 = stats["BF10"].values[0]

            transition_results.append({
                "Group1": g1,
                "Group2": g2,
                "Comparison": f"{g1}_vs_{g2}",
                "From": from_state,
                "To": to_state,
                "Transition": f"{from_state}_to_{to_state}",
                "n_Group1": len(x),
                "n_Group2": len(y),
                f"mean_{g1}": np.mean(x),
                f"mean_{g2}": np.mean(y),
                "mean_diff_Group1_minus_Group2": np.mean(x) - np.mean(y),
                "BF10": bf10,
                "BF01": 1 / float(bf10) if float(bf10) != 0 else np.nan,
                "t_value": stats["T"].values[0],
                "p_value": stats["p-val"].values[0],
                "cohen_d": stats["cohen-d"].values[0],
                "CI95%": stats["CI95%"].values[0],
            })

transition_df = pd.DataFrame(transition_results)

# FDR correction within each planned group comparison
transition_df["p_fdr"] = np.nan
transition_df["significant_fdr"] = 0

for comparison, idx in transition_df.groupby("Comparison").groups.items():
    pvals = transition_df.loc[idx, "p_value"].values

    reject, p_fdr = pg.multicomp(
        pvals,
        alpha=0.05,
        method="fdr_bh"
    )

    transition_df.loc[idx, "p_fdr"] = p_fdr
    transition_df.loc[idx, "significant_fdr"] = reject.astype(int)

transition_df["Significant"] = np.where(
    transition_df["significant_fdr"] == 1,
    "Yes (FDR)",
    "No"
)

transition_df.to_csv(
    opj(comparison_dir, "BF_transition_probability_stats.csv"),
    index=False
)

print(transition_df)
print("Saved transition comparison results.")

# %%
# -------------- Group comsparion analysis for metrics using Bayesian t-test -------------------
all_results = []

metrics_to_test = [
    "Mean Duration (ms)",
    "Time Coverage (%)",
    "Occurrence (per s)",
    "GEV (proportion)",
    "Mean Correlation",
]

temporal_test_results = []

for g1, g2 in comparison_pairs:
    print(f"\nRunning temporal metric comparison: {g1} vs {g2}")

    for ms in microstates:
        df_ms = temporal_long_all[temporal_long_all["Microstate"] == ms]

        for metric in metrics_to_test:
            x = pd.to_numeric(
                df_ms[df_ms["Group"] == g1][metric],
                errors="coerce"
            ).dropna().values

            y = pd.to_numeric(
                df_ms[df_ms["Group"] == g2][metric],
                errors="coerce"
            ).dropna().values

            nx, ny = len(x), len(y)

            if nx < 2 or ny < 2:
                print(f"Not enough data for {g1} vs {g2} | {ms} | {metric}, skipping.")
                continue

            t_val = p_val = cohen_d = ci = bf10 = bf01 = dof = power = np.nan
            alternative = "two-sided"

            try:
                stats = pg.ttest(
                    x,
                    y,
                    paired=False,
                    alternative="two-sided",
                    confidence=0.95,
                )

                bf10 = float(stats["BF10"].values[0])
                bf01 = 1.0 / bf10 if bf10 != 0 else np.nan
                t_val = float(stats["T"].values[0])
                p_val = float(stats["p-val"].values[0])
                cohen_d = float(stats["cohen-d"].values[0])
                ci = stats["CI95%"].values[0]
                dof = float(stats["dof"].values[0])
                alternative = stats["alternative"].values[0]
                power = float(stats["power"].values[0])

            except Exception as e:
                print(f"Error with BF/t-test for {g1} vs {g2} | {ms} | {metric}: {e}")

            temporal_test_results.append({
                "Group1": g1,
                "Group2": g2,
                "Comparison": f"{g1}_vs_{g2}",
                "Microstate": ms,
                "Metric": metric,
                "n_Group1": nx,
                "n_Group2": ny,
                "mean_Group1": float(np.mean(x)),
                "mean_Group2": float(np.mean(y)),
                "std_Group1": float(np.std(x, ddof=1)),
                "std_Group2": float(np.std(y, ddof=1)),
                "mean_diff_Group1_minus_Group2": float(np.mean(x) - np.mean(y)),
                "t_value": t_val,
                "p_value": p_val,
                "cohen_d": cohen_d,
                "CI95%": ci,
                "BF10": bf10,
                "BF01": bf01,
                "DOF": dof,
                "alternative": alternative,
                "power": power,
            })

temporal_stats_df = pd.DataFrame(temporal_test_results)

temporal_stats_df["p_fdr"] = np.nan
temporal_stats_df["significant_fdr"] = 0

for (comparison, metric), idx in temporal_stats_df.groupby(["Comparison", "Metric"]).groups.items():
    pvals = temporal_stats_df.loc[idx, "p_value"].values

    # Skip if all NaN
    if np.all(pd.isna(pvals)):
        continue

    valid_mask = ~pd.isna(pvals)
    valid_idx = np.array(list(idx))[valid_mask]
    valid_pvals = pvals[valid_mask]

    reject, p_fdr = pg.multicomp(
        valid_pvals,
        alpha=0.05,
        method="fdr_bh"
    )

    temporal_stats_df.loc[valid_idx, "p_fdr"] = p_fdr
    temporal_stats_df.loc[valid_idx, "significant_fdr"] = reject.astype(int)

temporal_stats_df["Significant"] = np.where(
    temporal_stats_df["significant_fdr"] == 1,
    "Yes (FDR)",
    "No"
)

temporal_stats_df.to_csv(
    opj(comparison_dir, "BF_temporal_metric_stats.csv"),
    index=False
)
print(temporal_stats_df)
print("Saved temporal metric comparison results.")


# %%
