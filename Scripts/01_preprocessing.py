# %%
import traceback
import numpy as np
import pandas as pd
from pathlib import Path
from joblib import Parallel, delayed

import seaborn as sns
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

import mne
from mne_bids import BIDSPath, read_raw_bids
from mne.preprocessing import ICA
from mne_icalabel import label_components
from mne.preprocessing import annotate_amplitude

from pyprep.find_noisy_channels import NoisyChannels

import pingouin as pg

from scipy.stats import mannwhitneyu

# %%
basepath = Path.cwd()
# Group metrics
GROUPS = {
    "cap": {
        "display_name": "Cap",
        "data_folder": "raw_data_cap",
        "task": "chemicalpassive",
        "session": None,
        "notch_hz": 60,
        "crop_mode": "annotation",
        "crop_trigger": "t01/start",
        "additional_drop_channels": ["rating", "stim", "thermode"],
    },
    "capmc": {
        "display_name": "Cap-MC",
        "data_folder": "raw_data_capmc",
        "task": "restingopen",
        "session": None,
        "notch_hz": 60,
        "crop_mode": "fixed",
        "additional_drop_channels": ["rating", "stim", "thermode"],
    },
    "ncbp": {
        "display_name": "nCBP",
        "data_folder": "raw_data_ncbp",
        "task": "rest",
        "session": "pre",
        "notch_hz": 60,
        "crop_mode": "fixed",
    },
    "ncbpmc": {
        "display_name": "nCBP-MC",
        "data_folder": "raw_data_ncbpmc",
        "task": "restingclose",
        "session": None,
        "notch_hz": 60,
        "crop_mode": "fixed",
        "additional_drop_channels": ["rating", "stim", "thermode"],
    },
    "cbp": {
        "display_name": "CBP",
        "data_folder": "raw_data_cbp",
        "task": "closed",
        "session": None,
        "notch_hz": 50,
        "crop_mode": "fixed",
    },
    "cbpmc": {
        "display_name": "CBP-MC",
        "data_folder": "raw_data_cbpmc",
        "task": "closed",
        "session": None,
        "notch_hz": 50,
        "crop_mode": "fixed" 
    },
}

COMMON_DROP_CHANNELS = [
    "HEOG", "VEOG", "HEOGL", "ECG", "GSR", "HEOGR", "VEOGL", "VEOGR",
    "GSR", "ECG", "LE", "RE", "Ne", "Ma",
    "DIN1", "RSTR", "STRT", "t001", "t002", "t003",
    "t004", "t005", "END+",

PROCESS_COLUMNS = [
    "n_bad_chans",
    "n_removed_icas_total",
    "ica_muscle_artifact",
    "ica_eye_blink",
    "ica_heart_beat",
    "ica_channel_noise",
    "ica_line_noise",
    "n_amplitude_bad_segments",
    "n_amplitude_bad_channels",
    "n_epochs_kept",
    "n_epochs_dropped",
    "n_epochs_total",
]

mne.set_log_level("ERROR")

def crop_recording(raw, group_info):
    """Crop to 300 seconds when possible; otherwise keep all available data."""
    if group_info["crop_mode"] == "fixed":
        start_sec = 0.0

    else:
        descriptions = np.asarray(
            raw.annotations.description,
            dtype=str,
        )

        trigger_idx = np.where(
            descriptions == group_info["crop_trigger"]
        )[0][0]

        start_sec = float(
            raw.annotations.onset[trigger_idx]
        )

    available_duration = (
        raw.times[-1] - start_sec
    )

    if available_duration > 300:
        end_sec = start_sec + 300
    else:
        end_sec = raw.times[-1]

    return raw.copy().crop(
        tmin=start_sec,
        tmax=end_sec,
    )

def all_subjects_have_iz(sub_ids, group_info, datapath):
    """Return True only when Iz exists in every subject of the group."""
    for sub_id in sub_ids:
        bids_path = BIDSPath(
            subject=sub_id.replace("sub-", ""),
            task=group_info["task"],
            session=group_info["session"],
            datatype="eeg",
            root=datapath,
        )
        raw = read_raw_bids(bids_path=bids_path, verbose="ERROR")
        if "Iz" not in raw.ch_names:
            return False
    return True

def preprocess_subject(sub_id, group_key, group_info, datapath, derivpath, keep_iz):
    """Preprocess one subject and return one row of processing statistics."""
    sub_out = derivpath / sub_id
    sub_out.mkdir(parents=True, exist_ok=True)

    bids_path = BIDSPath(
        subject=sub_id.replace("sub-", ""),
        task=group_info["task"],
        session=group_info["session"],
        datatype="eeg",
        root=datapath,
    )

    raw = read_raw_bids(bids_path=bids_path, verbose="ERROR")
    raw = crop_recording(raw, group_info)

    drop_channels = COMMON_DROP_CHANNELS + group_info.get(
        "additional_drop_channels", []
    )

    if not keep_iz:
        drop_channels.append("Iz")

    drop_channels = [ch for ch in drop_channels if ch in raw.ch_names]
    raw.drop_channels(drop_channels, on_missing="ignore")
    raw.pick("eeg")

    montage = mne.channels.make_standard_montage("standard_1020")
    raw.set_montage(montage, on_missing="warn")

    raw.load_data()
    raw.notch_filter(freqs=group_info["notch_hz"], verbose="ERROR")
    raw.filter(l_freq=1, h_freq=100, verbose="ERROR")
    raw.resample(250, verbose="ERROR")

    # PyPREP bad-channel detection
    noisy_detector = NoisyChannels(raw)
    noisy_detector.find_all_bads(
        ransac=True
    )

    raw.info["bads"] = sorted(
        set(
            raw.info["bads"]
            + noisy_detector.get_bads()
        )
    )

    # Restore the original FCz reference channel
    if "FCz" not in raw.ch_names:
        raw = mne.add_reference_channels(
            raw,
            ref_channels=["FCz"],
            copy=False,
        )

    # Assign the standard FCz position
    raw.set_montage(
        montage,
        on_missing="warn",
    )

    # Re-reference including reconstructed FCz
    raw.set_eeg_reference(
        ref_channels="average",
        projection=False,
        verbose="ERROR",
    )

    stats = {
        column: np.nan
        for column in PROCESS_COLUMNS
    }

    stats["n_bad_chans"] = len(
        raw.info["bads"]
    )

    ica_events = mne.make_fixed_length_events(raw, id=1, duration=5)
    ica_epochs = mne.Epochs(
        raw,
        ica_events,
        tmin=0,
        tmax=5 - 1 / raw.info["sfreq"],
        baseline=None,
        reject=dict(eeg=300e-6),
        flat=dict(eeg=1e-6),
        preload=True,
        verbose=False,
    )

    ica = ICA(
        method="infomax",
        fit_params=dict(extended=True),
        random_state=42,
    )
    
    ica_picks = mne.pick_types(
        ica_epochs.info,
        eeg=True,
        exclude="bads",
    )

    ica.fit(
        ica_epochs,
        picks=ica_picks,
        verbose="ERROR",
    )

    ica_labels = label_components(
        ica_epochs,
        ica,
        method="iclabel",
    )

    ica_df = pd.DataFrame({
        "component": np.arange(len(ica_labels["labels"])),
        "label": ica_labels["labels"],
        "probability": ica_labels["y_pred_proba"],
    })

    artifact_classes = {
        "muscle artifact",
        "eye blink",
        "heart beat",
        "channel noise",
        "line noise",
    }

    ica_df["rejected"] = (
        ica_df["label"].isin(artifact_classes)
        & (ica_df["probability"] > 0.70)
    )

    ica.exclude = ica_df.loc[
        ica_df["rejected"],
        "component",
    ].tolist()

    stats["n_removed_icas_total"] = int(ica_df["rejected"].sum())

    label_to_column = {
        "muscle artifact": "ica_muscle_artifact",
        "eye blink": "ica_eye_blink",
        "heart beat": "ica_heart_beat",
        "channel noise": "ica_channel_noise",
        "line noise": "ica_line_noise",
    }

    for label, column in label_to_column.items():
        stats[column] = int(
            ((ica_df["label"] == label) & ica_df["rejected"]).sum()
        )
    ica.apply(raw, verbose="ERROR")

    stats["n_interp_bads"] = len(raw.info["bads"])
    
    raw.interpolate_bads(reset_bads=True, verbose="ERROR")

    bad_annotations, bad_channels = annotate_amplitude(
        raw,
        peak=dict(eeg=100e-6),
        flat=None,
        bad_percent=5,
        min_duration=0.005,
        picks="eeg",
        verbose="ERROR",
    )

    raw.set_annotations(raw.annotations + bad_annotations)

    stats["n_amplitude_bad_segments"] = len(bad_annotations)
    stats["n_amplitude_bad_channels"] = len(bad_channels)

    raw.save(
        sub_out / f"{sub_id}_clean_raw.fif",
        overwrite=True,
    )
    
    raw_psd = raw.compute_psd(
        method="welch",
        fmin=1,
        fmax=100,
        picks="eeg",
        exclude="bads",
        reject_by_annotation=True,
        n_jobs=1,
        verbose="ERROR",
    )
    psd_fig = raw_psd.plot(show=False)
    
    psd_fig.savefig(
        sub_out / f"{sub_id}_psd.png",
        dpi=600,
    )

    plt.close(psd_fig)

    events = mne.make_fixed_length_events(
        raw,
        id=1,
        duration=5,
        overlap=2.5,
    )

    epochs = mne.Epochs(
        raw,
        events,
        tmin=0,
        tmax=5 - 1 / raw.info["sfreq"],
        baseline=None,
        reject=dict(eeg=100e-6),
        flat=dict(eeg=1e-6),
        reject_by_annotation=True,
        preload=True,
        verbose=False,
    )

    stats["n_epochs_kept"] = len(epochs)
    stats["n_epochs_total"] = len(epochs.drop_log)
    stats["n_epochs_dropped"] = (
    stats["n_epochs_total"] - stats["n_epochs_kept"]
    )

    drop_fig = mne.viz.plot_drop_log(epochs.drop_log, show=False)
    
    drop_fig.savefig(
        sub_out / f"{sub_id}_drop_log.png",
        dpi=600,
    )

    plt.close(drop_fig)

    epochs.save(
        sub_out / f"{sub_id}_5s-epo.fif",
        overwrite=True,
    )

    return stats

def process_one_subject(
    sub_id,
    group_key,
    group_info,
    datapath,
    derivpath,
    keep_iz,
):
    """Run one subject and return its statistics or an error."""

    try:
        print(
            f"Processing "
            f"{group_info['display_name']} - {sub_id}"
        )

        stats = preprocess_subject(
            sub_id,
            group_key,
            group_info,
            datapath,
            derivpath,
            keep_iz,
        )

        return sub_id, stats, None

    except Exception as error:
        return (
            sub_id,
            None,
            traceback.format_exc(),
        )

def preprocess_group(group_key, group_info):
    """Run preprocessing for every subject in one group."""
    datapath = basepath / group_info["data_folder"]
    derivpath = basepath / "derivatives" / f"preprocess_{group_key}"
    derivpath.mkdir(parents=True, exist_ok=True)

    sub_ids = sorted(
        path.name
        for path in datapath.iterdir()
        if path.is_dir() and path.name.startswith("sub-")
    )

    keep_iz = all_subjects_have_iz(
        sub_ids,
        group_info,
        datapath,
    )

    process_stats = pd.DataFrame(
        index=sub_ids,
        columns=PROCESS_COLUMNS,
    )
    process_stats.index.name = "subject"

    log_file = derivpath / "preprocessing_log.txt"
    
    print("==="* 10)
    print(f"\nStarting group: {group_info['display_name']}")
    print(f"Number of subjects: {len(sub_ids)}")
    print("==="* 10)

    results = Parallel(
        n_jobs=4,
        backend="loky",
    )(
        delayed(process_one_subject)(
            sub_id,
            group_key,
            group_info,
            datapath,
            derivpath,
            keep_iz,
        )
        for sub_id in sub_ids
    )
    for sub_id, stats, error_text in results:

        if error_text is None:
            process_stats.loc[sub_id] = stats

        else:
            print(
                f"ERROR in "
                f"{group_info['display_name']} - {sub_id}"
            )

            with log_file.open(
                "a",
                encoding="utf-8",
            ) as file:
                file.write(
                    f"\n=== {sub_id} ===\n"
                )
                file.write(error_text)

    process_stats.to_csv(
        derivpath
        / f"process_stats_{group_key}.csv"
    )

    print(f"Finished group: {group_info['display_name']}")

    return process_stats

def run_all_groups():
    """Run the same preprocessing workflow for all six groups."""
    all_stats = {}

    for group_key, group_info in GROUPS.items():
        all_stats[group_key] = preprocess_group(
            group_key,
            group_info,
        )

    return all_stats

# -------------- Subject-level prepocessing  -------------------
if __name__ == "__main__":
    all_stats = run_all_groups()

# %%
# -------------- Group comparision -------------------
GROUP_NAMES = {
    "cap": "Cap",
    "capmc": "Cap-MC",
    "abp": "ABP",
    "abpmc": "ABP-MC",
    "cbp": "CBP",
    "cbpmc": "CBP-MC",
}

PALETTE_FOR_MICROSTATE = {
    "Cap": "#7b61c9",
    "Cap-MC": "#c6b7eb",
    
    "ABP": "#c95a5a",
    "ABP-MC": "#e89a9a",
    
    "CBP": "#4f8fc7",
    "CBP-MC": "#a9cbe8",
}

PALETTE_FOR_REORGANIZATION = {
        "ABP": "#D55E00",
        "ABP-MC": "#0072B2",
    
        "CBP": "#E69F00",
        "CBP-MC": "#009E73",
    }

def load_process_stats(group_key):
    """Load one group's subject-level preprocessing statistics."""
    file_path = (
        basepath
        / "derivatives"
        / f"preprocess_{group_key}"
        / f"process_stats_{group_key}.csv"
    )

    data = pd.read_csv(file_path)
    data["group_key"] = group_key
    data["group"] = GROUP_NAMES[group_key]

    # Unique ID for combined tables only.
    data["participant_uid"] = (
        group_key + "_" + data["subject"].astype(str)
    )

    return data

def combine_groups(group_keys):
    """Combine preprocessing statistics from selected groups."""
    tables = [
        load_process_stats(group_key)
        for group_key in group_keys
    ]

    return pd.concat(
        tables,
        ignore_index=True,
    )

def make_boxplots(
    data,
    metrics,
    palette,
    output_dir,
):
    """Create one boxplot for each preprocessing metric."""
    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    for column, label in metrics.items():
        fig, ax = plt.subplots(
            figsize=(5, 3)
        )

        sns.boxplot(
            data=data,
            x="group",
            y=column,
            hue="group",
            palette=palette,
            legend=False,
            showfliers=False,
            notch=True,
            ax=ax,
        )

        sns.stripplot(
            data=data,
            x="group",
            y=column,
            color="black",
            alpha=0.4,
            size=4,
            ax=ax,
        )

        ax.set_title(
            f"{label} (n)",
            fontsize=18,
        )
        ax.set_xlabel(
            "Group",
            fontsize=16,
        )
        ax.set_ylabel(
            label,
            fontsize=16,
        )
        ax.tick_params(
            axis="x",
            rotation=45,
            labelsize=14,
        )
        ax.tick_params(
            axis="y",
            labelsize=14,
        )
        ax.yaxis.set_major_locator(
            MaxNLocator(integer=True)
        )

        fig.savefig(
            output_dir
            / f"Comparison_of_{label}.svg",
            dpi=600,
            bbox_inches="tight",
            transparent=True,
        )

        plt.close(fig)

def run_microstate_group_qc():
    """
    Microstate preprocessing QC:
    - six groups
    - exclude subjects with more than 10 bad channels
    - descriptive plots only
    - no group-comparison statistics
    """
    group_keys = [
        "cap",
        "capmc",
        "abp",
        "abpmc",
        "cbp",
        "cbpmc",
    ]

    data = combine_groups(
        group_keys
    )

    data = data.loc[
        data["n_bad_chans"] <= 10
    ].copy()

    output_dir = (
        basepath
        / "derivatives"
        / "PREPROCESSING_COMPARISON"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    data.to_csv(
        output_dir
        / "preprocessing_microstate_included.csv",
        index=False,
    )

    metrics = {
        "n_bad_chans": "Bad channels",
        "n_removed_icas_total": "Rejected ICAs",
    }

    make_boxplots(
        data=data,
        metrics=metrics,
        palette=PALETTE_FOR_MICROSTATE,
        output_dir=output_dir,
    )
    
def rank_biserial_from_u(
    u_stat,
    n_group1,
    n_group2,
):
    """Rank-biserial correlation for Mann-Whitney U."""
    return (
        (2 * u_stat)
        / (n_group1 * n_group2)
        - 1
    )

def run_reorganization_comparisons(
    data,
    output_dir,
):
    """Run independent comparisons for ABP and CBP pairs."""
    comparison_pairs = [
        ("ABP", "ABP-MC"),
        ("CBP", "CBP-MC"),
    ]

    metrics = {
        "n_bad_chans": "Bad channels",
        "n_removed_icas_total": "Rejected ICAs",
        "n_epochs_dropped": "Removed epochs",
        "n_epochs_kept": "Included epochs",
    }

    results = []

    for group1, group2 in comparison_pairs:
        group1_data = data.loc[
            data["group"] == group1
        ]
        group2_data = data.loc[
            data["group"] == group2
        ]

        for column, label in metrics.items():
            x = pd.to_numeric(
                group1_data[column],
                errors="coerce",
            ).dropna()

            y = pd.to_numeric(
                group2_data[column],
                errors="coerce",
            ).dropna()

            u_stat, p_value = mannwhitneyu(
                x,
                y,
                alternative="two-sided",
                method="auto",
            )

            results.append({
                "comparison": (
                    f"{group1} vs {group2}"
                ),
                "variable": column,
                "label": label,
                "n_group1": len(x),
                "n_group2": len(y),
                "median_group1": np.median(x),
                "median_group2": np.median(y),
                "mean_group1": np.mean(x),
                "mean_group2": np.mean(y),
                "sd_group1": np.std(
                    x,
                    ddof=1,
                ),
                "sd_group2": np.std(
                    y,
                    ddof=1,
                ),
                "u_statistic": u_stat,
                "p_uncorrected": p_value,
                "rank_biserial": (
                    rank_biserial_from_u(
                        u_stat,
                        len(x),
                        len(y),
                    )
                ),
            })

    results = pd.DataFrame(
        results
    )

    results["p_corrected"] = pg.multicomp(
        results["p_uncorrected"],
        method="holm",
    )[1]

    results.to_csv(
        output_dir
        / "qc_reorganization_mannwhitney.csv",
        index=False,
    )
    
def run_reorganization_group_qc():
    """
    Reorganization preprocessing QC:
    - four groups
    - exclude subjects with more than 10 bad channels
    - exclude subjects with fewer than 80 retained epochs
    - create descriptive plots
    - run independent ABP and CBP comparisons
    """
    group_keys = [
        "abp",
        "abpmc",
        "cbp",
        "cbpmc",
    ]

    data = combine_groups(
        group_keys
    )

    data = data.loc[
        (data["n_bad_chans"] <= 10)
        & (data["n_epochs_kept"] >= 80)
    ].copy()

    output_dir = (
        basepath
        / "derivatives"
        / "GROUP_COMPARISON"
        / "preprocessing_reorganization"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    data.to_csv(
        output_dir
        / "preprocessing_reorganization_included.csv",
        index=False,
    )

    metrics = {
        "n_bad_chans": "Bad channels",
        "n_removed_icas_total": "Rejected ICAs",
        "n_epochs_dropped": "Removed epochs",
        "n_epochs_kept": "Included epochs",
    }

    make_boxplots(
        data=data,
        metrics=metrics,
        palette=PALETTE_FOR_REORGANIZATION,
        output_dir=output_dir,
    )

    run_reorganization_comparisons(
        data=data,
        output_dir=output_dir,
    )

run_microstate_group_qc()
run_reorganization_group_qc()
