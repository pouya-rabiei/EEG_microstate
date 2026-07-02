# %%
import re
import os 
import math
import joblib
import matplotlib
from pathlib import Path
from os.path import join as opj
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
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
import neurokit2 as nk

from sklearn.preprocessing import normalize

from scipy.stats import rankdata
from scipy.stats import iqr

import pingouin as pg
import statsmodels.formula.api as smf
import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests


# %%
basepath = Path.cwd()  

derivpath = basepath / "derivatives" / "microstate_cbp"
derivpath.mkdir(parents=True, exist_ok=True)

# Path to the preprocessed data
datapath= basepath / "derivatives" / "preprocess_cbp"

# %%
# Inspect the subjcet in the datapath
sub_ids = sorted(
    d.name for d in datapath.iterdir()
    if d.is_dir() and d.name.startswith("sub-cbp")
)

print(sub_ids)
print(f"\nNumber of subjects found: {len(sub_ids)}")


#%%
# -------------- Subjcet-level microstate analysis -------------------
matplotlib.use("Agg")

subject_clusters = []
subject_optimal_k = []
cluster_numbers = range(3, 9)
process_stats = pd.read_csv(datapath / "process_stats_cbp_5s.csv")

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
    raw.pick("eeg")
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

            run_results.append({
                "Seed": seed,
                "GEV": model.GEV_,
                "Silhouette": silhouette_score(model),
                "Calinski-Harabasz": calinski_harabasz_score(model),
                "Dunn": dunn_score(model),
                "Davies-Bouldin": davies_bouldin_score(model),
                "model": model
            })

        # Select best seed for this k using maximum GEV
        run_df = pd.DataFrame(run_results)
        best_idx = run_df["GEV"].idxmax()
        best_row = run_df.loc[best_idx]
        best_model = best_row["model"]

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

    # After all k tested for this subject: select optimal k using knee in GEV
    sub_df = pd.DataFrame(results_per_k)
    sub_df = sub_df.sort_values("k").reset_index(drop=True)

    k_values = pd.to_numeric(sub_df["k"], errors="coerce").to_numpy()
    gev_values = pd.to_numeric(sub_df["GEV"], errors="coerce").to_numpy()

    valid = ~np.isnan(k_values) & ~np.isnan(gev_values)
    k_values_valid = k_values[valid]
    gev_values_valid = gev_values[valid]
    
    if len(gev_values_valid) < 6:
        raise ValueError(
        f"{sub_id} has only {len(gev_values_valid)} valid GEV values. "
        "NeuroKit find_knee requires at least 6 values."
    )

    knee_k = nk.find_knee(
        y=gev_values_valid,
        x=k_values_valid,
        S=1.0,
        show=False,
        verbose=True
    )

    knee_k = int(knee_k)

    print(f"  Optimal k by GEV knee: {knee_k}")
    
    # Select the row corresponding to the knee k
    matching_rows = sub_df[sub_df["k"] == knee_k]

    if matching_rows.empty:
        raise ValueError(
            f"Detected knee k={knee_k}, but this k is not present in sub_df for {sub_id}. "
            f"Available k values: {sub_df['k'].tolist()}"
        )

    best_k_row = matching_rows.iloc[0]
    best_k = int(best_k_row["k"])
    best_model_optimal = best_k_row["model"]

    centers_optimal = best_model_optimal.cluster_centers_.T
    
    sub_quality_df = sub_df.drop(columns=["model"]).copy()

    sub_quality_df.to_csv(
        opj(sub_out, f"{sub_id}_quality_indices_best_seed_by_GEV.csv"),
        index=False
    )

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
        "selection_method": "GEV_knee",
        "GEV": float(best_k_row["GEV"]),
        "Silhouette": float(best_k_row["Silhouette"]),
        "Calinski-Harabasz": float(best_k_row["Calinski-Harabasz"]),
        "Dunn": float(best_k_row["Dunn"]),
        "Davies-Bouldin": float(best_k_row["Davies-Bouldin"]),
        "best_seed": int(best_k_row["best_seed"]) if not pd.isna(best_k_row["best_seed"]) else np.nan
    })

    # Save subject report inside the subject loop
    sub_report.save(
        opj(sub_out, f"{sub_id}_microstate_report.html"),
        overwrite=True,
        open_browser=False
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

# ######################################
# example_id = sub_ids[0] 
# group_matrix = np.load(opj(derivpath, "group_level_microstate_data.npy"))

# fname = opj(datapath, example_id, f"{example_id}_clean_raw.fif")
# raw = mne.io.read_raw_fif(fname, preload=False)

# info = raw.info

# # Rebuild ChData
# group_data = ChData(group_matrix, info)
# print("Group-level data shape:", group_data.get_data().shape)
# ######################################

group_results = []
cluster_numbers = range(3, 9)

group_report = Report(
    verbose=False,
    title="Group-level Microstate Report"
)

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
        # X: channels × maps
        # centers: channels × clusters
        X_norm = np.linalg.norm(X, axis=0, keepdims=True)
        C_norm = np.linalg.norm(centers, axis=0, keepdims=True)

        Xn = X / np.maximum(X_norm, np.finfo(float).eps)
        Cn = centers / np.maximum(C_norm, np.finfo(float).eps)

        # Absolute spatial correlation between cluster centers and maps
        corr_matrix = np.abs(Cn.T @ Xn)

        # Assign each map to the cluster with highest correlation
        labels = np.argmax(corr_matrix, axis=0)
        max_corr = corr_matrix[labels, np.arange(corr_matrix.shape[1])]

        # Apply 0.5 spatial-correlation threshold
        labels[max_corr < 0.5] = -1

        run_results.append({
            "k": int(k),
            "Seed": int(seed),
            "GEV": float(model.GEV_),
            "Silhouette": float(silhouette_score(model)),
            "Calinski-Harabasz": float(calinski_harabasz_score(model)),
            "Dunn": float(dunn_score(model)),
            "Davies-Bouldin": float(davies_bouldin_score(model)),
            "model": model
        })

    # Select best seed for this k using maximum GEV
    run_df = pd.DataFrame(run_results)

    # Save all seed results for this k, excluding the model object
    run_df.drop(columns=["model"]).to_csv(
        opj(derivpath, f"group_all_seed_results_k{k}.csv"),
        index=False
    )

    best_idx = run_df["GEV"].idxmax()
    best_row = run_df.loc[best_idx]
    best_model = best_row["model"]

    centers_best = best_model.cluster_centers_.T

    print(
        f"Best seed for k={k}: seed={int(best_row['Seed'])}, "
        f"GEV={float(best_row['GEV']):.6f}"
    )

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
        f"Group microstates | k={k} | best seed by max GEV",
        fontsize=20
    )

    group_report.add_figure(
        fig_k,
        title=f"Group Microstates k={k}"
    )

    fig_k.savefig(
        opj(derivpath, f"group_microstates_k{k}.svg"),
        format="svg",
        dpi=600,
        bbox_inches="tight",
        transparent=True
    )

    plt.close(fig_k)

    # Store one row per k: best seed only
    group_results.append({
        "k": int(k),
        "Best_Seed": int(best_row["Seed"]),
        "GEV": float(best_row["GEV"]),
        "Silhouette": float(best_row["Silhouette"]),
        "Calinski-Harabasz": float(best_row["Calinski-Harabasz"]),
        "Dunn": float(best_row["Dunn"]),
        "Davies-Bouldin": float(best_row["Davies-Bouldin"])
    })

# After all k values tested:
# compute group-level quality indices
group_df = pd.DataFrame(group_results)
group_df = group_df.sort_values("k").reset_index(drop=True)

# Select optimal group-level k using GEV knee / elbow
k_values = pd.to_numeric(group_df["k"], errors="coerce").to_numpy()
gev_values = pd.to_numeric(group_df["GEV"], errors="coerce").to_numpy()

valid = ~np.isnan(k_values) & ~np.isnan(gev_values)
k_values_valid = k_values[valid]
gev_values_valid = gev_values[valid]

if len(gev_values_valid) < 6:
    raise ValueError(
        f"Only {len(gev_values_valid)} valid GEV values available. "
        "NeuroKit find_knee requires at least 6 values."
    )

gev_knee_k = nk.find_knee(
    y=gev_values_valid,
    x=k_values_valid,
    S=1.0,
    show=False,
    verbose=True
)

gev_knee_k = int(gev_knee_k)

print(f"\nOptimal group-level k by GEV knee: {gev_knee_k}")

matching_rows = group_df[group_df["k"] == gev_knee_k]

if matching_rows.empty:
    raise ValueError(
        f"Detected GEV knee k={gev_knee_k}, but this k is not present in group_df. "
        f"Available k values: {group_df['k'].tolist()}"
    )

optimal_group_row = matching_rows.iloc[0]

# Save optimal-k summary
optimal_group_summary = pd.DataFrame([{
    "optimal_k": int(optimal_group_row["k"]),
    "selection_method": "GEV_knee",
    "Best_Seed": int(optimal_group_row["Best_Seed"]),
    "GEV": float(optimal_group_row["GEV"]),
    "Silhouette": float(optimal_group_row["Silhouette"]),
    "Calinski-Harabasz": float(optimal_group_row["Calinski-Harabasz"]),
    "Dunn": float(optimal_group_row["Dunn"]),
    "Davies-Bouldin": float(optimal_group_row["Davies-Bouldin"]),
}])

optimal_group_summary.to_csv(
    opj(derivpath, "group_optimal_k_summary_GEV_knee.csv"),
    index=False
)

# Save/copy optimal group model and centers
optimal_model = joblib.load(
    opj(derivpath, f"group_model_k{gev_knee_k}.joblib")
)

optimal_centers = optimal_model.cluster_centers_.T

np.save(
    opj(derivpath, f"group_microstates_OPTIMAL_k{gev_knee_k}_GEV_knee.npy"),
    optimal_centers
)

np.savetxt(
    opj(derivpath, f"group_microstates_OPTIMAL_k{gev_knee_k}_GEV_knee.csv"),
    optimal_centers,
    delimiter=","
)

joblib.dump(
    optimal_model,
    opj(derivpath, f"group_model_OPTIMAL_k{gev_knee_k}_GEV_knee.joblib")
)

# Plot GEV knee / elbow for this group-level solution
fig_gev, ax = plt.subplots(figsize=(8, 6))
ax.plot(
    group_df["k"],
    group_df["GEV"],
    marker="o",
    linewidth=2
)
ax.axvline(
    gev_knee_k,
    linestyle="--",
    color="red",
    linewidth=2,
    label=f"GEV elbow k={gev_knee_k}"
)

ax.set_title(
    f"Group-level GEV elbow detection | optimal k={gev_knee_k}",
    fontsize=20,
    fontweight="bold"
)

ax.set_xlabel("Number of clusters (k)", fontsize=18)
ax.set_ylabel("GEV", fontsize=18)
ax.set_xticks(group_df["k"])
ax.tick_params(axis="both", labelsize=16)
ax.grid(alpha=0.25)
ax.legend(frameon=False, fontsize=16)

plt.tight_layout()

group_report.add_figure(
    fig_gev,
    title=f"Group-level GEV elbow selection | optimal k={gev_knee_k}"
)

fig_gev.savefig(
    opj(derivpath, "group_GEV_knee_selection.svg"),
    format="svg",
    dpi=600,
    bbox_inches="tight",
    transparent=True
)

plt.close(fig_gev)

# Raw metric plots
cluster_numbers_arr = group_df["k"].values

raw_scores = {
    "GEV": group_df["GEV"].values,
    "Silhouette": group_df["Silhouette"].values,
    "Calinski-Harabasz": group_df["Calinski-Harabasz"].values,
    "Dunn": group_df["Dunn"].values,
    "Davies-Bouldin": group_df["Davies-Bouldin"].values,
}

n_metrics = len(raw_scores)
n_cols = 3
n_rows = math.ceil(n_metrics / n_cols)

fig_raw, axes = plt.subplots(
    n_rows,
    n_cols,
    sharex=True,
    figsize=(12, 8)
)

axes = axes.flatten()

for i, (metric, values) in enumerate(raw_scores.items()):
    axes[i].bar(
        x=cluster_numbers_arr,
        height=values
    )

    axes[i].axvline(
        gev_knee_k,
        linestyle="--",
        color="red",
        linewidth=1.5
    )

    axes[i].set_title(metric, fontsize=20, fontweight="bold")
    axes[i].tick_params(axis="both", labelsize=16)
    axes[i].grid(axis="y", alpha=0.25)

for j in range(i + 1, len(axes)):
    axes[j].axis("off")

fig_raw.suptitle(
    f"Group-level raw clustering metrics | GEV knee k={gev_knee_k}",
    fontsize=20,
    fontweight="bold",
    y=1.02
)

fig_raw.text(
    0.03,
    0.5,
    "Raw score",
    ha="center",
    va="center",
    rotation=90,
    fontsize=18
)

fig_raw.text(
    0.5,
    0.03,
    "Number of clusters",
    ha="center",
    va="center",
    fontsize=18
)

fig_raw.tight_layout(rect=[0.05, 0.05, 1, 0.96])

group_report.add_figure(
    fig_raw,
    title="Group-level raw clustering metrics"
)

fig_raw.savefig(
    opj(derivpath, "group_raw_metrics.svg"),
    format="svg",
    dpi=600,
    bbox_inches="tight",
    transparent=True
)

plt.close(fig_raw)

# Normalized metrics:
# direction-aware normalization
# Higher normalized score = better for all metrics
def minmax_score(values, higher_is_better=True):
    values = np.asarray(values, dtype=float)
    values = np.where(
        np.isfinite(values),
        values,
        np.nan
    )

    if not higher_is_better:
        values = -values
    vmin = np.nanmin(values)
    vmax = np.nanmax(values)
    if np.isclose(vmin, vmax):
        return np.zeros_like(values)
    return (values - vmin) / (vmax - vmin)

normalized_scores = {
    "GEV": minmax_score(
        group_df["GEV"].values,
        higher_is_better=True
    ),
    "Silhouette": minmax_score(
        group_df["Silhouette"].values,
        higher_is_better=True
    ),
    "Calinski-Harabasz": minmax_score(
        group_df["Calinski-Harabasz"].values,
        higher_is_better=True
    ),
    "Dunn": minmax_score(
        group_df["Dunn"].values,
        higher_is_better=True
    ),
    "DB_inv": minmax_score(
        group_df["Davies-Bouldin"].values,
        higher_is_better=False
    ),
}

normalized_scores_df = pd.DataFrame(
    normalized_scores,
    index=cluster_numbers_arr
)

normalized_scores_df.index.name = "k"
normalized_scores_df = normalized_scores_df.reset_index()

normalized_scores_df.to_csv(
    opj(derivpath, "group_normalized_quality_indices.csv"),
    index=False
)

metrics = list(normalized_scores.keys())
n_metrics = len(metrics)

bar_width = 0.11
x = np.arange(len(cluster_numbers_arr))

fig_norm, ax = plt.subplots(figsize=(12, 7))

for i, metric in enumerate(metrics):
    ax.bar(
        x + i * bar_width,
        normalized_scores[metric],
        width=bar_width,
        label=metric
    )

# Mark GEV-knee k
knee_position = np.where(cluster_numbers_arr == gev_knee_k)[0]

if len(knee_position) > 0:
    knee_x = knee_position[0] + bar_width * (n_metrics - 1) / 2

    ax.axvline(
        knee_x,
        linestyle="--",
        color="red",
        linewidth=2,
        label=f"GEV elbow k={gev_knee_k}"
    )
ax.set_xticks(
    x + bar_width * (n_metrics - 1) / 2
)
ax.set_xticklabels(
    [str(k) for k in cluster_numbers_arr],
    fontsize=16
)
ax.set_title(
    "Group-level normalized clustering metrics",
    fontsize=20,
    fontweight="bold"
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
    fontsize=14,
    ncol=2
)
ax.grid(axis="y", alpha=0.25)
fig_norm.tight_layout()

group_report.add_figure(
    fig_norm,
    title="Group-level normalized metrics"
)
fig_norm.savefig(
    opj(derivpath, "group_normalized_metrics.svg"),
    format="svg",
    dpi=600,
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
print(f"Optimal group-level k by GEV knee: {gev_knee_k}")

# %%
# -------------- Group-level GEV knee detection using NeuroKit2 find_knee -------------------
matplotlib.use('Agg')  
basepath = Path.cwd()  
comparison_dir = basepath /  "derivatives" / "GROUP_COMPARISION"/ "microstate"                             
comparison_dir.mkdir(parents=True, exist_ok=True)

metric_abp = pd.read_csv(
    r"E:\Pouya\Cohort study\EEG_projects\derivatives\microstate_abp\group_normalized_quality_indices.csv"
)
metric_abphc = pd.read_csv(
    r"E:\Pouya\Cohort study\EEG_projects\derivatives\microstate_abphc\group_normalized_quality_indices.csv"
)

metric_cap = pd.read_csv(
    r"E:\Pouya\Cohort study\EEG_projects\derivatives\microstate_cap\group_normalized_quality_indices.csv"
)
metric_caphc = pd.read_csv(
    r"E:\Pouya\Cohort study\EEG_projects\derivatives\microstate_caphc\group_normalized_quality_indices.csv"
)

metric_cbp = pd.read_csv(
    r"E:\Pouya\Cohort study\EEG_projects\derivatives\microstate_cbp\group_normalized_quality_indices.csv"
)
metric_cbphc = pd.read_csv(
    r"E:\Pouya\Cohort study\EEG_projects\derivatives\microstate_cbphc\group_normalized_quality_indices.csv"
)

metric_dfs = {
    "ABP": metric_abp,
    "ABP-MC": metric_abphc,
    "Cap": metric_cap,
    "Cap-MC": metric_caphc,
    "CBP": metric_cbp,
    "CBP-MC": metric_cbphc,
}

# Find GEV knee / elbow for each group
fig, axes = plt.subplots(2, 3, figsize=(14, 8), sharex=True)
axes = axes.ravel()

gev_knee_results = []

for ax, (group, df) in zip(axes, metric_dfs.items()):

    df = df.copy()
    df.columns = df.columns.str.strip()
    df = df.sort_values("k")

    k_values = pd.to_numeric(df["k"], errors="coerce").to_numpy()
    gev_values = pd.to_numeric(df["GEV"], errors="coerce").to_numpy()

    valid = ~np.isnan(k_values) & ~np.isnan(gev_values)
    k_values = k_values[valid]
    gev_values = gev_values[valid]

    if len(gev_values) < 6:
        raise ValueError(
            f"{group} has only {len(gev_values)} valid GEV values. "
            "NeuroKit find_knee requires at least 6 values."
        )

    knee_k = nk.find_knee(
        y=gev_values,
        x=k_values,
        S=1.0
    )

    knee_k = int(knee_k)

    gev_knee_results.append({
        "Group": group,
        "GEV_knee_k": knee_k
    })

    ax.plot(k_values, gev_values, marker="o", linewidth=2)
    ax.axvline(knee_k, linestyle="--", color="red", label=f"Knee k={knee_k}", linewidth=2)

    ax.set_title(f"{group}: GEV knee k={knee_k}", fontweight="bold", fontsize=18)
    ax.set_xlabel("Number of clusters (k)", fontsize=18)
    ax.set_ylabel("GEV", fontsize=18)
    ax.set_xticks(k_values)
    ax.tick_params(axis="both", labelsize=18)
    ax.grid(alpha=0.25)
    ax.legend(frameon=False, fontsize=18)

fig.suptitle(
    "GEV elbow detection across groups",
    fontsize=20,
    fontweight="bold",
    y=1.04
)

plt.tight_layout()

plt.savefig (opj (comparison_dir, "GEV_kne.svg"),
    format="svg",
    dpi=600,
    bbox_inches="tight",
    transparent=True
)
plt.show()

gev_knee_results = pd.DataFrame(gev_knee_results)

gev_knee_results.to_csv(opj (comparison_dir, "GEV_knee.csv"), index=False)

print(gev_knee_results)

# %%
# -------------- Microstate transition analysis for both groups -------------------

matplotlib.use("Agg")
# Paths to group-level microstate models (templates) for both groups
derivpath_abp = basepath / "derivatives" / "microstate_abp"
derivpath_abphc = basepath / "derivatives" / "microstate_abphc"

derivpath_cap = basepath / "derivatives" / "microstate_cap"
derivpath_caphc = basepath / "derivatives" / "microstate_caphc"

derivpath_cap_pooled = basepath / "derivatives" / "microstate_cap_caphc_pooled"

derivpath_cbp = basepath / "derivatives" / "microstate_cbp"
derivpath_cbphc = basepath / "derivatives" / "microstate_cbphc"

# Paths to preprocessed data for all groups
datapath_abp = basepath / "derivatives" / "preprocess_abp"
datapath_abphc = basepath / "derivatives" / "preprocess_abphc"

datapath_cap = basepath / "derivatives" / "preprocess_cap"
datapath_caphc = basepath / "derivatives" / "preprocess_caphc"

datapath_cbp = basepath / "derivatives" / "preprocess_cbp"
datapath_cbphc = basepath / "derivatives" / "preprocess_cbphc"

# Load group-level microstate models (templates) for all groups
model_abp  = joblib.load(opj(derivpath_abp, "group_model_k5.joblib"))
model_abphc = joblib.load(opj(derivpath_abphc, "group_model_k5.joblib"))

# model_cap  = joblib.load(opj(derivpath_cap, "group_model_k5.joblib"))
# model_caphc = joblib.load(opj(derivpath_caphc, "group_model_k5.joblib"))
model_cap_pooled = joblib.load(
    opj(derivpath_cap_pooled, "group_model_k5.joblib")
)

model_cbp  = joblib.load(opj(derivpath_cbp, "group_model_k5.joblib"))
model_cbphc = joblib.load(opj(derivpath_cbphc, "group_model_k5.joblib"))

"""
    ⚠ WARNING ⚠
    
    The orders below are determined by spatial correlation matching
    between the discovered microstate maps and canonical A-E maps.
    They MUST be re-evaluated manually ANY time:
    DO NOT assume these remain stable across analyses.

"""
order_abp =            [ 0,  4,  3,  2,  1 ]
order_abphc =          [ 4,  2,  1,  3,  0 ]

order_cap =            [ 0,  1,  3,  2,  4 ]
order_caphc =          [ 0,  1,  3,  2,  4 ]

order_cbp =            [ 4,  1,  3,  2,  0 ]
order_cbphc =          [ 0,  1,  4,  2,  3 ]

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
    model_cbphc.reorder_clusters(order=order_cbphc)
    model_cbphc.rename_clusters(new_names=cluster_names_target)
    joblib.dump(model_cbphc, opj(derivpath_cbphc, "group_model_k5_final.joblib"))
    print("cbphc: applied reorder/rename = saved group_model_k5_final.joblib")
except Exception as e:
    print(f"[WARN] cbphc reorder/rename failed: {e}")
    
# Extract final cluster names (after potential renaming)
cluster_names_abp  = list(getattr(model_abp,  "cluster_names", cluster_names_target))
cluster_names_abphc = list(getattr(model_abphc, "cluster_names", cluster_names_target))

cluster_names_cap = list(getattr(model_cap_pooled, "cluster_names", cluster_names_target))
cluster_names_caphc = list(getattr(model_cap_pooled, "cluster_names", cluster_names_target))

cluster_names_cbp  = list(getattr(model_cbp,  "cluster_names", cluster_names_target))
cluster_names_cbphc = list(getattr(model_cbphc, "cluster_names", cluster_names_target))

# Plot both templates separately
fig_abp = model_abp.plot(sensors=False)
fig_abp.suptitle("abp group microstates (k=5, A-E)", fontsize=20)
out_svg_abp = opj(comparison_dir, "abp_group_microstates_k5_labeled_A-E.svg")
fig_abp.savefig(out_svg_abp, format="svg", dpi=600,
                bbox_inches="tight", transparent=True)
plt.close(fig_abp)

fig_abphc = model_abphc.plot(sensors=False)
fig_abphc.suptitle("abphc group microstates (k=5, A-E)", fontsize=20)
out_svg_abphc = opj(comparison_dir, "abphc_group_microstates_k5_labeled_A-E.svg")
fig_abphc.savefig(out_svg_abphc, format="svg", dpi=600,
                bbox_inches="tight", transparent=True)
plt.close(fig_abphc)

fig_cap = model_cap_pooled.plot(sensors=False)
fig_cap.suptitle("cap group microstates (k=5, A-E)", fontsize=20)
out_svg_cap = opj(comparison_dir, "cap_group_microstates_k5_labeled_A-E.svg")
fig_cap.savefig(out_svg_cap, format="svg", dpi=600,
                bbox_inches="tight", transparent=True)
plt.close(fig_cap)

fig_caphc = model_cap_pooled.plot(sensors=False)
fig_caphc.suptitle("caphc group microstates (k=5, A-E)", fontsize=20)
out_svg_caphc = opj(comparison_dir, "caphc_group_microstates_k5_labeled_A-E.svg")
fig_caphc.savefig(out_svg_caphc, format="svg", dpi=600,
                bbox_inches="tight", transparent=True)
plt.close(fig_caphc)

fig_cbp = model_cbp.plot(sensors=False)
fig_cbp.suptitle("cbp group microstates (k=5, A-E)", fontsize=20)
out_svg_cbp = opj(comparison_dir, "cbp_group_microstates_k5_labeled_A-E.svg")
fig_cbp.savefig(out_svg_cbp, format="svg", dpi=600,
                bbox_inches="tight", transparent=True)
plt.close(fig_cbp)

fig_cbphc = model_cbphc.plot(sensors=False)
fig_cbphc.suptitle("cbphc group microstates (k=5, A-E)", fontsize=20)
out_svg_cbphc = opj(comparison_dir, "cbphc_group_microstates_k5_labeled_A-E.svg")
fig_cbphc.savefig(out_svg_cbphc, format="svg", dpi=600,
                bbox_inches="tight", transparent=True)
plt.close(fig_cbphc)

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

# Backfitting
all_long = []
all_P = []

# Useful for later paired alignment
P_by_group = {}
subjects_by_group = {}

SEG_KW = dict(
    factor=5,
    half_window_size=3,
    reject_edges=True,
)

# Containers for TANOVA maps
maps_abp = {ms: [] for ms in microstates}
maps_abphc = {ms: [] for ms in microstates}

maps_cap = {ms: [] for ms in microstates}
maps_caphc = {ms: [] for ms in microstates}

maps_cbp = {ms: [] for ms in microstates}
maps_cbphc = {ms: [] for ms in microstates}

# IMPORTANT:
# Cap and Cap-MC now use the SAME pooled template.
backfit_specs = [
    ("ABP", datapath_abp, derivpath_abp, model_abp, cluster_names_abp, "group_specific"),
    ("ABP-MC", datapath_abphc, derivpath_abphc, model_abphc, cluster_names_abphc, "group_specific"),

    # IMPORTANT: 
    # Cap and Cap-MC now use the SAME pooled template.
    ("Cap", datapath_cap, derivpath_cap, model_cap_pooled, cluster_names_cap, "cap_capmc_pooled"),
    ("Cap-MC", datapath_caphc, derivpath_caphc, model_cap_pooled, cluster_names_caphc, "cap_capmc_pooled"),

    ("CBP", datapath_cbp, derivpath_cbp, model_cbp, cluster_names_cbp, "group_specific"),
    ("CBP-MC", datapath_cbphc, derivpath_cbphc, model_cbphc, cluster_names_cbphc, "group_specific"),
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

        segmentation = model_group.predict(raw, **SEG_KW)

        data = raw.get_data(picks="eeg")
        labels_attr = "labels_" if hasattr(segmentation, "labels_") else "labels"
        labels = getattr(segmentation, labels_attr)

        for state_idx, ms_name in enumerate(cluster_names_target):
            mask = labels == state_idx

            if mask.sum() == 0:
                continue

            topo = data[:, mask].mean(axis=1)

            if group_name == "ABP":
                maps_abp[ms_name].append(topo)
            elif group_name == "ABP-MC":
                maps_abphc[ms_name].append(topo)
            elif group_name == "Cap":
                maps_cap[ms_name].append(topo)
            elif group_name == "Cap-MC":
                maps_caphc[ms_name].append(topo)
            elif group_name == "CBP":
                maps_cbp[ms_name].append(topo)
            elif group_name == "CBP-MC":
                maps_cbphc[ms_name].append(topo)

        # Temporal metrics
        metrics = segmentation.compute_parameters()
        metrics["subject"] = sub_id
        metrics["Group"] = group_name
        metrics["Template"] = template_type

        temporal_all.append(pd.DataFrame([metrics]))

        # Save subject-level metrics.
        if template_type == "cap_capmc_pooled":
            metrics_filename = "combined_microstate_metrics_pooled_cap_capmc_template.csv"
            segmentation_filename = "combined_segmentation_pooled_cap_capmc_template.svg"
        else:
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
    if template_type == "cap_capmc_pooled":
        temporal_filename = "temporal_microstate_metrics_pooled_cap_capmc.csv"
        long_filename = "temporal_microstate_metrics_long_pooled_cap_capmc.csv"
    else:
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
group_order = ["Cap", "Cap-MC", "ABP", "ABP-MC", "CBP", "CBP-MC", ]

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
    "ABP-MC": maps_abphc,
    "Cap": maps_cap,
    "Cap-MC": maps_caphc,
    "CBP": maps_cbp,
    "CBP-MC": maps_cbphc,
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
    ("ABP", "ABP-MC"),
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

temporal_long_all= pd.read_csv(opj(comparison_dir, "temporal_long_all_groups.csv"))

microstate_order = ["A", "B", "C", "D", "E"]
comparison_dict = {
    "Cap vs Cap-MC": ["Cap", "Cap-MC"],
    "ABP vs ABP-MC": ["ABP", "ABP-MC"],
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
    "ABP": "#c95a5a",
    "ABP-MC": "#e89a9a",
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
        ax.set_title(ax.get_title(), fontsize=18)

    for ax in g.axes.flat:
        ax.grid(axis="y")
        ax.tick_params(axis="both", labelsize=14)

    g.fig.suptitle(
        f"{metric}",
        fontsize=20,
        y=1.07
    )
    
    for text in g._margin_titles_texts:
        text.set_fontsize(18)
        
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
# -------------- Group comparison analysis for A to E microstates' maps using TANOVA -------------------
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
# -------------- Group comsparion analysis for transation using Independent and paired t-test (NHST) -------------------

def subject_number(sub_id):
    match = re.search(r"(\d+)$", str(sub_id))
    if match is None:
        raise ValueError(f"Cannot extract numeric ID from {sub_id}")
    return match.group(1)

def align_cap_pair(P_cap, cap_ids, P_caphc, caphc_ids):
    cap_map = {
        subject_number(sub_id): idx
        for idx, sub_id in enumerate(cap_ids)
    }

    caphc_map = {
        subject_number(sub_id): idx
        for idx, sub_id in enumerate(caphc_ids)
    }

    common_ids = sorted(set(cap_map) & set(caphc_map))

    print(f"Cap paired alignment: {len(common_ids)} matched subjects")
    print(f"Cap only excluded: {sorted(set(cap_map) - set(caphc_map))}")
    print(f"Cap-MC only excluded: {sorted(set(caphc_map) - set(cap_map))}")

    idx_cap = [cap_map[sid] for sid in common_ids]
    idx_caphc = [caphc_map[sid] for sid in common_ids]

    P_cap_aligned = P_cap[idx_cap, :, :]
    P_caphc_aligned = P_caphc[idx_caphc, :, :]

    print("Cap aligned shape:", P_cap_aligned.shape)
    print("Cap-MC aligned shape:", P_caphc_aligned.shape)

    return P_cap_aligned, P_caphc_aligned, common_ids

comparison_pairs = [
    ("Cap", "Cap-MC"),
    ("ABP", "ABP-MC"),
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

                t_value = stats["T"].iloc[0]
                dof = stats["dof"].iloc[0]
                p_value = stats["p-val"].iloc[0]
                cohen_d = stats["cohen-d"].iloc[0]
                ci95 = stats["CI95%"].iloc[0]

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
                "t_value": t_value,
                "dof": dof,
                "p_value": p_value,
                "cohen_d": cohen_d,
                "CI95%": ci95,
            })

transition_df = pd.DataFrame(transition_results)

# FDR correction within each planned group comparison
transition_df["p_fdr"] = np.nan
transition_df["significant_fdr"] = 0

for comparison, idx in transition_df.groupby("Comparison").groups.items():

    pvals = transition_df.loc[idx, "p_value"].to_numpy()
    valid = np.isfinite(pvals)

    if valid.sum() == 0:
        continue

    reject, p_fdr = pg.multicomp(
        pvals[valid],
        alpha=0.05,
        method="fdr_bh"
    )

    valid_indices = transition_df.loc[idx].index[valid]

    transition_df.loc[valid_indices, "p_fdr"] = p_fdr
    transition_df.loc[valid_indices, "significant_fdr"] = reject.astype(int)

transition_df.to_csv(
    opj(comparison_dir, "NHST_transition_probability_stats.csv"),
    index=False
)

print(transition_df)
print("Saved NHST transition probability comparison results.")

# %%
from matplotlib.colors import TwoSlopeNorm
# -------------- Plot the heatmap for each group comparison -------------------
transition_df= pd.read_csv(
    opj(comparison_dir, "NHST_transition_probability_stats.csv")
)
cluster_names_target = ["A", "B", "C", "D", "E"]

comparison_order = [
    "Cap_vs_Cap-MC",
    "ABP_vs_ABP-MC",
    "CBP_vs_CBP-MC",
]

comparison_titles = {
    "Cap_vs_Cap-MC": "Cap vs Cap-MC",
    "ABP_vs_ABP-MC": "ABP vs ABP-MC",
    "CBP_vs_CBP-MC": "CBP vs CBP-MC",
}

def fdr_star(p):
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
        ] = row["p_fdr"]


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
    figsize=(18, 6.5),
    sharex=True,
    sharey=True
)

if len(comparison_order) == 1:
    axes = [axes]


# Reserve space for one common colorbar
fig.subplots_adjust(
    left=0.07,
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
                    fontsize=16,
                    color="#777777",
                    zorder=4
                )

                continue


            t_value = t_values[
                row,
                col
            ]

            p_fdr = p_values[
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


            star = fdr_star(
                p_fdr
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
        fontsize=20,
        pad=14
    )

    ax.set_xlabel(
        "To",
        fontsize=20
    )

    if i == 0:
        ax.set_ylabel(
            "From",
            fontsize=20
        )
    else:
        ax.set_ylabel("")
        ax.tick_params(
            axis="y",
            labelleft=False
        )

    ax.tick_params(
        axis="both",
        labelsize=18,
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
    fontsize=20,
    labelpad=12
)

cbar.ax.tick_params(
    labelsize=18
    
)
fig.suptitle(
    "Transition probability differences between pain groups and matched control group",
    fontsize=20,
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
# -------------------Across-pair comparison of transition-probability alterations-------------------
# GEE difference-of-differences analysis
#
# Outcomes:
#   20 directed non-self transitions among microstates A-E
#
# Contrasts:
#   (ABP - ABP-MC) - (Cap - Cap-MC)
#   (CBP - CBP-MC) - (Cap - Cap-MC)
#   (ABP - ABP-MC) - (CBP - CBP-MC)

cluster_names_target = ["A", "B", "C", "D", "E"]

group_order = [
    "Cap",
    "Cap-MC",
    "ABP",
    "ABP-MC",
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
    sub-caphc017 -> 017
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


transition_long_df = pd.DataFrame(
    transition_long_rows
)

transition_long_df["From"] = pd.Categorical(
    transition_long_df["From"],
    categories=cluster_names_target,
    ordered=True
)

transition_long_df["To"] = pd.Categorical(
    transition_long_df["To"],
    categories=cluster_names_target,
    ordered=True
)

# Define Pair and Condition
pair_map = {
    "Cap": "Cap",
    "Cap-MC": "Cap",
    
    "ABP": "ABP",
    "ABP-MC": "ABP",
    "CBP": "CBP",
    "CBP-MC": "CBP",
}

condition_map = {
    "Cap": "Cap",
    "Cap-MC": "Cap",
    "ABP": "Pain",
    
    "ABP-MC": "Control",
    "Cap": "Pain",
    
    "Cap-MC": "Control",
    "CBP": "Pain",
    "CBP-MC": "Control",
}

transition_long_df["Pair"] = (
    transition_long_df["Group"]
    .map(pair_map)
)

transition_long_df["Condition"] = (
    transition_long_df["Group"]
    .map(condition_map)
)

transition_long_df = transition_long_df.dropna(
    subset=[
        "Pair",
        "Condition",
        "TransitionProbability",
    ]
).copy()

transition_long_df["Pair"] = pd.Categorical(
    transition_long_df["Pair"],
    categories=["Cap", "ABP", "CBP"],
    ordered=True
)

transition_long_df["Condition"] = pd.Categorical(
    transition_long_df["Condition"],
    categories=["Control", "Pain"],
    ordered=True
)

# Identify matched Cap/Cap-MC participants
cap_rows = transition_long_df.loc[
    transition_long_df["Pair"] == "Cap"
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
transition_long_df = transition_long_df.loc[
    (transition_long_df["Pair"] != "Cap")
    |
    (
        (transition_long_df["Pair"] == "Cap")
        &
        transition_long_df["Subject_Num"].isin(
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
# ABP and CBP:
#   unique IDs across independent groups
# ------------------------------------------------------------
transition_long_df["Subject_Model"] = np.where(
    transition_long_df["Pair"] == "Cap",

    "Cap_"
    + transition_long_df["Subject_Num"].astype(str),

    transition_long_df["Pair"].astype(str)
    + "_"
    + transition_long_df["Group"].astype(str)
    + "_"
    + transition_long_df["subject"].astype(str)
)

# Fit one GEE model per directed transition
transition_alteration_results = []

for from_state in cluster_names_target:
    for to_state in cluster_names_target:

        if from_state == to_state:
            continue

        transition_name = (
            f"{from_state}_to_{to_state}"
        )

        data_transition = transition_long_df.loc[
            transition_long_df["Transition"]
            == transition_name,
            [
                "Subject_Model",
                "Pair",
                "Condition",
                "TransitionProbability",
            ]
        ].dropna().copy()

        formula = (
            "TransitionProbability ~ "
            'C(Pair, Treatment(reference="Cap")) * '
            'C(Condition, Treatment(reference="Control"))'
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

            abp_interaction_candidates = [
                parameter
                for parameter in params
                if (
                    'C(Pair, Treatment(reference="Cap"))'
                    "[T.ABP]"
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
                len(abp_interaction_candidates) != 1
                or
                len(cbp_interaction_candidates) != 1
            ):
                raise ValueError(
                    "Could not identify interaction terms. "
                    f"ABP candidates="
                    f"{abp_interaction_candidates}; "
                    f"CBP candidates="
                    f"{cbp_interaction_candidates}"
                )

            abp_interaction_name = (
                abp_interaction_candidates[0]
            )

            cbp_interaction_name = (
                cbp_interaction_candidates[0]
            )

            def run_transition_contrast(
                weights_dict,
                contrast_label,
            ):
                """
                Test one linear contrast of GEE coefficients.
                """
                L = np.zeros(
                    len(params),
                    dtype=float
                )

                for parameter_name, weight in (
                    weights_dict.items()
                ):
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

                ci_low = (
                    estimate - 1.96 * se
                )

                ci_high = (
                    estimate + 1.96 * se
                )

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
                    "n_subjects": (
                        data_transition[
                            "Subject_Model"
                        ].nunique()
                    ),
                    "Model": formula,
                    "Converged": True,
                }

            transition_alteration_results.append(
                run_transition_contrast(
                    {
                        abp_interaction_name: 1
                    },
                    "ABP_minus_Cap_alteration"
                )
            )

            transition_alteration_results.append(
                run_transition_contrast(
                    {
                        cbp_interaction_name: 1
                    },
                    "CBP_minus_Cap_alteration"
                )
            )

            transition_alteration_results.append(
                run_transition_contrast(
                    {
                        abp_interaction_name: 1,
                        cbp_interaction_name: -1,
                    },
                    "ABP_minus_CBP_alteration"
                )
            )

        except Exception as error:

            print(
                f"[WARN] Failed transition "
                f"{transition_name}: {error}"
            )

            for failed_contrast in [
                "ABP_minus_Cap_alteration",
                "CBP_minus_Cap_alteration",
                "ABP_minus_CBP_alteration",
            ]:
                transition_alteration_results.append({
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
                    "n_rows": len(
                        data_transition
                    ),
                    "n_subjects": (
                        data_transition[
                            "Subject_Model"
                        ].nunique()
                    ),
                    "Model": formula,
                    "Converged": False,
                    "Error": str(error),
                })

transition_alteration_df = pd.DataFrame(
    transition_alteration_results
)

# FDR correction across all 60 transition contrasts
transition_alteration_df["p_fdr"] = np.nan
transition_alteration_df["significant_fdr"] = 0

valid = np.isfinite(
    transition_alteration_df[
        "p_value"
    ].to_numpy(dtype=float)
)

if valid.sum() > 0:

    reject, p_fdr, _, _ = multipletests(
        transition_alteration_df.loc[
            valid,
            "p_value"
        ],
        alpha=0.05,
        method="fdr_bh"
    )

    transition_alteration_df.loc[
        valid,
        "p_fdr"
    ] = p_fdr

    transition_alteration_df.loc[
        valid,
        "significant_fdr"
    ] = reject.astype(int)

else:
    print(
        "[WARN] No valid p-values available "
        "for FDR correction."
    )

transition_alteration_df["Significant"] = np.where(
    transition_alteration_df[
        "significant_fdr"
    ] == 1,
    "Yes (FDR)",
    "No"
)

contrast_order = [
    "ABP_minus_Cap_alteration",
    "CBP_minus_Cap_alteration",
    "ABP_minus_CBP_alteration",
]

transition_alteration_df["From"] = pd.Categorical(
    transition_alteration_df["From"],
    categories=cluster_names_target,
    ordered=True
)

transition_alteration_df["To"] = pd.Categorical(
    transition_alteration_df["To"],
    categories=cluster_names_target,
    ordered=True
)

transition_alteration_df["Contrast"] = pd.Categorical(
    transition_alteration_df["Contrast"],
    categories=contrast_order,
    ordered=True
)

transition_alteration_df = (
    transition_alteration_df
    .sort_values(
        [
            "Contrast",
            "From",
            "To",
        ]
    )
    .reset_index(drop=True)
)

transition_long_df.to_csv(
    opj(
        comparison_dir,
        "GEE_transition_probability_long.csv"
    ),
    index=False
)

transition_alteration_df.to_csv(
    opj(
        comparison_dir,
        "GEE_transition_across_pair_alteration_contrasts.csv"
    ),
    index=False
)

# %%
# -------------------Plot heatmaps of GEE difference-of-differences contrasts-------------------

# Significance stars
def fdr_star(p):
    if pd.isna(p):
        return ""
    elif p < 0.001:
        return "***"
    elif p < 0.01:
        return "**"
    elif p < 0.05:
        return "*"
    return ""

gee_transition_heat_df = transition_alteration_df.copy()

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
    "p_fdr",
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
    "ABP_minus_Cap_alteration":
        "ABP alteration − Cap alteration",

    "CBP_minus_Cap_alteration":
        "CBP alteration − Cap alteration",

    "ABP_minus_CBP_alteration":
        "ABP alteration − CBP alteration",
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
    "ABP alteration − Cap alteration",
    "CBP alteration − Cap alteration",
    "ABP alteration − CBP alteration",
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
            values="p_fdr"
        )
        .reindex(
            index=microstate_order,
            columns=microstate_order
        )
    )

    for state in microstate_order:
        z_mat.loc[state, state] = np.nan
        estimate_mat.loc[state, state] = np.nan
        p_mat.loc[state, state] = np.nan

    z_mats[contrast_label] = z_mat
    estimate_mats[contrast_label] = estimate_mat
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
    figsize=(18, 6.5),
    sharex=True,
    sharey=True
)

if len(contrast_order) == 1:
    axes = [axes]


fig.subplots_adjust(
    left=0.07,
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
                    fontsize=16,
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

            p_fdr = p_values[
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
                f"{z_value:+.3f}",
                ha="center",
                va="center",
                fontsize=16,
                color=text_color,
                zorder=4
            )


            star = fdr_star(
                p_fdr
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
        pad=14
    )

    ax.set_xlabel(
        "To",
        fontsize=20
    )

    if i == 0:
        ax.set_ylabel(
            "From",
            fontsize=20
        )
    else:
        ax.set_ylabel("")
        ax.tick_params(
            axis="y",
            labelleft=False
        )

    ax.tick_params(
        axis="both",
        labelsize=18,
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
    fontsize=20,
    labelpad=12
)

cbar.ax.tick_params(
    labelsize=18
)

fig.suptitle(
    (
        "Across-pain-model differences in "
        "transition-probability alterations"
    ),
    fontsize=20,
    fontweight="bold",
    y=0.96
)

fig.savefig(
    opj(
        comparison_dir,
        "GEE_transition_across_pair_alteration_heatmap.svg"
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
    df["Group"].isin(["ABP", "Cap", "CBP"]),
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

# Run omnibus mixed ANOVA for each metric in independent_pairs (ABP vs ABP-MC, CBP vs CBP-MC)
omnibus_results = []

independent_pairs = {
    "ABP_vs_ABP-MC": ["ABP", "ABP-MC"],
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
                "p-unc": np.nan,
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
            "p-unc": np.nan,
            "Error": str(e)
        }]))
        print(f"[WARN] failed Cap, {metric}: {e}")
        
        
omnibus_df = pd.concat(omnibus_results, ignore_index=True)

# Useing corrected p if available; otherwise p-unc
if "p-GG-corr" in omnibus_df.columns:
    omnibus_df["p_value_for_fdr"] = omnibus_df["p-GG-corr"].fillna(omnibus_df["p-unc"])
else:
    omnibus_df["p_value_for_fdr"] = omnibus_df["p-unc"]

omnibus_df["p_fdr"] = np.nan
omnibus_df["significant_fdr"] = 0

# Only FDR-correct group/condition-relevant omnibus effects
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

    pvals = omnibus_df.loc[idx_group_related, "p_value_for_fdr"].to_numpy()
    valid = np.isfinite(pvals)

    if valid.sum() == 0:
        continue

    reject, p_fdr = pg.multicomp(
        pvals[valid],
        alpha=0.05,
        method="fdr_bh"
    )

    valid_idx = idx_group_related[valid]

    omnibus_df.loc[valid_idx, "p_fdr"] = p_fdr
    omnibus_df.loc[valid_idx, "significant_fdr"] = reject.astype(int)

omnibus_df["Significant"] = np.where(
    omnibus_df["significant_fdr"] == 1,
    "Yes (FDR)",
    "No"
)

omnibus_df.to_csv(
    opj(comparison_dir, "NHST_temporal_omnibus.csv"),
    index=False
)

# Post-hoc pairwise comparisons 
posthoc_results = []

comparison_specs = {
    "ABP_vs_ABP-MC": {
        "groups": ["ABP", "ABP-MC"],
        "pain": "ABP",
        "control": "ABP-MC",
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
                "p_value": stats["p-val"].iloc[0],
                "cohen_d": stats["cohen-d"].iloc[0],
                "CI95%": stats["CI95%"].iloc[0],
            })

posthoc_df = pd.DataFrame(posthoc_results)

posthoc_df["p_fdr"] = np.nan
posthoc_df["significant_fdr"] = 0

# FDR within each comparison across metrics × microstates
for comparison, idx in posthoc_df.groupby("Comparison").groups.items():

    pvals = posthoc_df.loc[idx, "p_value"].to_numpy()
    valid = np.isfinite(pvals)

    if valid.sum() == 0:
        continue

    reject, p_fdr = pg.multicomp(
        pvals[valid],
        alpha=0.05,
        method="fdr_bh"
    )

    valid_idx = posthoc_df.loc[idx].index[valid]
    posthoc_df.loc[valid_idx, "p_fdr"] = p_fdr
    posthoc_df.loc[valid_idx, "significant_fdr"] = reject.astype(int)

posthoc_df["Significant"] = np.where(
    posthoc_df["significant_fdr"] == 1,
    "Yes (FDR)",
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
from matplotlib.patches import Rectangle
posthoc_df = pd.read_csv(
    opj(comparison_dir, "NHST_temporal_posthoc.csv")
)
heat_df = posthoc_df.copy()

def fdr_star(p):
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
    "ABP_vs_ABP-MC": "ABP − ABP-MC",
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
    "ABP − ABP-MC",
    "CBP − CBP-MC",
]

microstate_order = [
    "A",
    "B",
    "C",
    "D",
    "E",
]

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
            values="p_fdr"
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
    figsize=(20, 6.5),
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

            p_fdr = p_values[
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


            star = fdr_star(
                p_fdr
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
        pad=14
    )

    ax.set_xlabel(
        "Microstate",
        fontsize=20
    )

    if i == 0:
        ax.set_ylabel("")
        ax.set_yticklabels(
            comparison_order,
            rotation=0,
            fontsize=18
        )
    else:
        ax.set_ylabel("")
        ax.tick_params(
            axis="y",
            labelleft=False
        )

    ax.tick_params(
        axis="both",
        labelsize=18,
        length=4
    )

    ax.set_xticklabels(
        microstate_order,
        rotation=0
    )

cbar = axes[-1].collections[0].colorbar

cbar.set_label(
    "Signed Cohen's d",
    fontsize=20,
    labelpad=12
)

cbar.ax.tick_params(
    labelsize=18
)

fig.suptitle(
    "Temporal microstate alterations across pain models",
    fontsize=20,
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
#-------------------Across-pair comparison of pain-control alterations-------------------
# GEE difference-of-differences analysis
temporal_long_all= pd.read_csv(
    opj(
        comparison_dir,
        "temporal_long_all_for_stats.csv"
    )
)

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
    "ABP": "ABP",
    "ABP-MC": "ABP",
    "CBP": "CBP",
    "CBP-MC": "CBP",
}

condition_map = {
    "Cap": "Pain",
    "Cap-MC": "Control",
    "ABP": "Pain",
    "ABP-MC": "Control",
    "CBP": "Pain",
    "CBP-MC": "Control",
}

df_alt["Pair"] = df_alt["Group"].map(pair_map)
df_alt["Condition"] = df_alt["Group"].map(condition_map)

df_alt = df_alt.dropna(subset=["Pair", "Condition"]).copy()

df_alt["Pair"] = pd.Categorical(
    df_alt["Pair"],
    categories=["Cap", "ABP", "CBP"],  # Cap is reference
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
# ABP/CBP: unique IDs because groups are independent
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
alteration_results = []

for metric in metrics:
    for microstate in cluster_names_target:

        data_ms = df_alt.loc[
            df_alt["Microstate"] == microstate,
            ["Subject_Model", "Pair", "Condition", metric]
        ].dropna().copy()

        print(f"\nRunning: {metric}, microstate {microstate}, n={len(data_ms)}")

        formula = (
            f'{qvar(metric)} ~ '
            'C(Pair, Treatment(reference="Cap")) * '
            'C(Condition, Treatment(reference="Control"))'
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

            abp_int_candidates = [
                p for p in params
                if 'C(Pair, Treatment(reference="Cap"))[T.ABP]' in p
                and 'C(Condition, Treatment(reference="Control"))[T.Pain]' in p
                and ":" in p
            ]

            cbp_int_candidates = [
                p for p in params
                if 'C(Pair, Treatment(reference="Cap"))[T.CBP]' in p
                and 'C(Condition, Treatment(reference="Control"))[T.Pain]' in p
                and ":" in p
            ]

            if len(abp_int_candidates) != 1 or len(cbp_int_candidates) != 1:
                raise ValueError(
                    f"Could not identify interaction terms. "
                    f"ABP candidates={abp_int_candidates}, "
                    f"CBP candidates={cbp_int_candidates}"
                )

            abp_int_name = abp_int_candidates[0]
            cbp_int_name = cbp_int_candidates[0]

            def run_contrast(weights_dict, label):
                L = np.zeros(len(params))

                for name, weight in weights_dict.items():
                    idx = params.index(name)
                    L[idx] = weight

                test = res.t_test(L)

                return {
                    "Metric": metric,
                    "Microstate": microstate,
                    "Contrast": label,
                    "estimate_difference_of_differences": scalar(test.effect),
                    "SE": scalar(test.sd),
                    "z_or_t_value": scalar(test.tvalue),
                    "p_value": scalar(test.pvalue),
                    "Model": formula,
                    "n_rows": len(data_ms),
                    "n_subjects": data_ms["Subject_Model"].nunique(),
                }

            # Since Cap is reference:
            # ABP_minus_Cap = ABP interaction
            # CBP_minus_Cap = CBP interaction
            # ABP_minus_CBP = ABP interaction - CBP interaction

            alteration_results.append(
                run_contrast(
                    {abp_int_name: 1},
                    "ABP_minus_Cap_alteration"
                )
            )

            alteration_results.append(
                run_contrast(
                    {cbp_int_name: 1},
                    "CBP_minus_Cap_alteration"
                )
            )

            alteration_results.append(
                run_contrast(
                    {abp_int_name: 1, cbp_int_name: -1},
                    "ABP_minus_CBP_alteration"
                )
            )

        except Exception as e:
            print(f"[WARN] failed: {metric}, {microstate}: {e}")

            alteration_results.append({
                "Metric": metric,
                "Microstate": microstate,
                "Contrast": "FAILED",
                "estimate_difference_of_differences": np.nan,
                "SE": np.nan,
                "z_or_t_value": np.nan,
                "p_value": np.nan,
                "Model": formula,
                "n_rows": len(data_ms),
                "n_subjects": data_ms["Subject_Model"].nunique(),
                "Error": str(e),
            })


alteration_df = pd.DataFrame(alteration_results)

# FDR correction
alteration_df["p_fdr"] = np.nan
alteration_df["significant_fdr"] = 0

valid = np.isfinite(alteration_df["p_value"].to_numpy())

if valid.sum() > 0:
    reject, p_fdr, _, _ = multipletests(
        alteration_df.loc[valid, "p_value"],
        alpha=0.05,
        method="fdr_bh"
    )

    alteration_df.loc[valid, "p_fdr"] = p_fdr
    alteration_df.loc[valid, "significant_fdr"] = reject.astype(int)
else:
    print("[WARN] No valid p-values available for FDR correction.")

alteration_df["Significant"] = np.where(
    alteration_df["significant_fdr"] == 1,
    "Yes (FDR)",
    "No"
)

alteration_df.to_csv(
    opj(comparison_dir, "GEE_temporal_across_pair_alteration_contrasts.csv"),
    index=False
)

# %%
# -------------------Heatmap of across-pair GEE difference-of-differences results-------------------

basepath = Path.cwd()

comparison_dir = (
    basepath
    / "derivatives"
    / "GROUP_COMPARISION"
    / "microstate_new"
)

alteration_df = pd.read_csv(
    opj(
        comparison_dir,
        "GEE_temporal_across_pair_alteration_contrasts.csv"
    )
)

def fdr_star(p):
    if pd.isna(p):
        return ""
    elif p < 0.001:
        return "***"
    elif p < 0.01:
        return "**"
    elif p < 0.05:
        return "*"
    return ""

gee_heat_df = alteration_df.copy()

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
    "p_fdr",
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
    "ABP_minus_Cap_alteration":
        "ABP alteration − Cap alteration",

    "CBP_minus_Cap_alteration":
        "CBP alteration − Cap alteration",

    "ABP_minus_CBP_alteration":
        "ABP alteration − CBP alteration",
}

gee_heat_df["Contrast_label"] = (
    gee_heat_df["Contrast"]
    .map(contrast_labels)
    .fillna(gee_heat_df["Contrast"])
)

contrast_order = [
    "ABP alteration − Cap alteration",
    "CBP alteration − Cap alteration",
    "ABP alteration − CBP alteration",
]

microstate_order = [
    "A",
    "B",
    "C",
    "D",
    "E",
]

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
            values="p_fdr"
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
    figsize=(20, 6.4),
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

            z_value = z_values[
                row,
                col
            ]

            p_fdr = p_values[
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

            star = fdr_star(
                p_fdr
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
        pad=14
    )

    ax.set_xlabel(
        "Microstate",
        fontsize=20
    )

    if i == 0:
        ax.set_ylabel("")
        ax.set_yticklabels(
            contrast_order,
            rotation=0,
            fontsize=18
        )
    else:
        ax.set_ylabel("")
        ax.tick_params(
            axis="y",
            labelleft=False
        )

    ax.tick_params(
        axis="both",
        labelsize=18,
        length=4
    )

    ax.set_xticklabels(
        microstate_order,
        rotation=0
    )

cbar = axes[-1].collections[0].colorbar

cbar.set_label(
    "Signed GEE z statistic",
    fontsize=20,
    labelpad=12
)

cbar.ax.tick_params(
    labelsize=18
)

fig.suptitle(
    (
        "Across-pain-model differences in "
        "temporal microstate alterations"
    ),
    fontsize=20,
    fontweight="bold",
    y=0.96
)

fig.savefig(
    opj(
        comparison_dir,
        "GEE_across_pair_alteration_heatmap.svg"
    ),
    dpi=600,
    format="svg",
    bbox_inches="tight",
    transparent=False
)
plt.close(fig)

# %%
# -------------------Regression analysis of microstate alterations vs. pain intensity-------------------

# Derivative paths for each group
group_dirs = {
    "abp": "microstate_abp",
    "cap": "microstate_cap",
    "cbp": "microstate_cbp",
}

derivpath = {
    group: basepath / "derivatives" / folder
    for group, folder in group_dirs.items()
}

df_metrics_abp= pd.read_csv(opj(derivpath["abp"], "temporal_microstate_metrics_long.csv"))
df_metrics_cap = pd.read_csv(opj(derivpath["cap"], "temporal_microstate_metrics_long_pooled.csv"))
df_metrics_cbp = pd.read_csv(opj(derivpath["cbp"], "temporal_microstate_metrics_long.csv"))

# Prepare data for stats for aim 1 by adding pain rate info from demographics
demo_abp = pd.read_csv(opj(basepath, "raw_data_abp", "demo_abp.csv"))
demo_cap = pd.read_csv(opj(basepath, "raw_data_cap", "included_subjects_capact.csv"))
demo_cbp = pd.read_csv(opj(basepath, "raw_data_cbp", "demo_cbp.csv"))

df_metrics_pain_abp = df_metrics_abp.merge(
    demo_abp[["subject", "pain"]],
    on="subject",
    how="left"
)
df_metrics_pain_abp.to_csv(
    opj(derivpath["abp"], "temporal_metrics_with_pain_abp.csv"),
    index=False
)

df_metrics_pain_cap = df_metrics_cap.merge(
    demo_cap[["subject", "pain"]],
    on="subject",
    how="left"
)
df_metrics_pain_cap.to_csv(
    opj(derivpath["cap"], "temporal_metrics_with_pain_cap.csv"),
    index=False
)

df_metrics_pain_cbp = df_metrics_cbp.merge(
    demo_cbp[["subject", "pain"]],
    on="subject",
    how="left"
)
df_metrics_pain_cbp.to_csv(
    opj(derivpath["cbp"], "temporal_metrics_with_pain_cbp.csv"),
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
    "ABP": {
        "data": df_metrics_pain_abp.copy(),
        "pain_col": "pain_x",
    },
    "Cap": {
        "data": df_metrics_pain_cap.copy(),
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

# FDR correction within each pain model
pain_regression_df["p_fdr"] = np.nan
pain_regression_df["significant_fdr"] = 0

for pain_model, idx in pain_regression_df.groupby("PainModel").groups.items():

    idx = pd.Index(idx)

    pvals = pain_regression_df.loc[
        idx,
        "p_value"
    ].to_numpy(dtype=float)

    valid = np.isfinite(pvals)

    if valid.sum() == 0:
        print(
            f"[WARN] No valid p-values for FDR correction: "
            f"{pain_model}"
        )
        continue

    reject, p_fdr, _, _ = multipletests(
        pvals[valid],
        alpha=0.05,
        method="fdr_bh"
    )

    valid_idx = idx[valid]

    pain_regression_df.loc[
        valid_idx,
        "p_fdr"
    ] = p_fdr

    pain_regression_df.loc[
        valid_idx,
        "significant_fdr"
    ] = reject.astype(int)


pain_regression_df["Significant"] = np.where(
    pain_regression_df["significant_fdr"] == 1,
    "Yes (FDR)",
    "No"
)

pain_model_order = ["ABP", "Cap", "CBP"]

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
comparison_dir = basepath / "derivatives" / "GROUP_COMPARISION" / "microstate_new"
group_dirs = {
    "cap": "microstate_cap",
    "abp": "microstate_abp",
    "cbp": "microstate_cbp",
}

derivpath = {
    group: basepath / "derivatives" / folder
    for group, folder in group_dirs.items()
}

df_metrics_pain_cap= pd.read_csv(
    opj(derivpath["cap"], "temporal_metrics_with_pain_cap.csv"),
)

df_metrics_pain_abp= pd.read_csv(
    opj(derivpath["abp"], "temporal_metrics_with_pain_abp.csv"),
)

df_metrics_pain_cbp= pd.read_csv(
    opj(derivpath["cbp"], "temporal_metrics_with_pain_cbp.csv"),
)

# Make safe copies
cap_df = df_metrics_pain_cap.copy()
abp_df = df_metrics_pain_abp.copy()
cbp_df = df_metrics_pain_cbp.copy()


# Add group labels
cap_df["Group"] = "Cap"
abp_df["Group"] = "ABP"
cbp_df["Group"] = "CBP"

# Put in dict for plotting order
group_dfs = {
    "Cap": cap_df,
    "ABP": abp_df,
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
    "ABP": "#c95a5a",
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
        ncols=5,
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
