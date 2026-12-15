"""Process all eligible BIDS recordings and collect per-recording QC."""
import traceback

import mne
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from mne.preprocessing import ICA, annotate_amplitude
from mne_bids import BIDSPath, read_raw_bids
from mne_icalabel import label_components
from pyprep.find_noisy_channels import NoisyChannels

from config import GROUPS, JOBS, PREP, ROOT

COMMON_DROP_CHANNELS = [
    "HEOG", "VEOG", "HEOGL", "ECG", "GSR", "HEOGR", "VEOGL", "VEOGR",
    "GSR", "ECG", "LE", "RE", "Ne", "Ma",
    "DIN1", "RSTR", "STRT", "t001", "t002", "t003",
    "t004", "t005", "END+"
]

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
]


def crop_recording(raw, group_info):
    """Crop to 300 seconds when possible; otherwise keep all available data."""
    if group_info["crop_mode"] == "fixed":
        start_sec = 0.0

    else:
        descriptions = np.asarray(
            raw.annotations.description,
            dtype=str,
        )

        hits = np.flatnonzero(descriptions == group_info["crop_trigger"])
        if not len(hits):
            raise ValueError(f"Missing crop trigger {group_info['crop_trigger']}")
        trigger_idx = hits[0]

        start_sec = float(
            raw.annotations.onset[trigger_idx] - raw.first_time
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
    noisy_detector = NoisyChannels(raw, random_state=42)
    noisy_detector.find_all_bads(
        ransac=True
    )

    raw.info["bads"] = sorted(
        set(
            raw.info["bads"]
            + noisy_detector.get_bads()
        )
    )

    stats = {
        column: np.nan
        for column in PROCESS_COLUMNS
    }

    stats["n_bad_chans"] = len(
        raw.info["bads"]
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

    # Epochs for ICA decomposition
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
        & (ica_df["probability"] > 0.80) # based on DISCOVER-EEG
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

    except Exception:
        return (
            sub_id,
            None,
            traceback.format_exc(),
        )

def preprocess_group(group_key, group_info):
    """Run preprocessing for every subject in one group."""
    datapath = ROOT / "RAW" / group_info["data_folder"]
    derivpath = PREP / f"preprocess_{group_key}"
    derivpath.mkdir(parents=True, exist_ok=True)

    sub_ids = sorted(
        path.name
        for path in datapath.iterdir()
        if path.is_dir() and path.name.startswith("sub-")
    )

    if not sub_ids:
        raise ValueError(f"No BIDS subjects in {datapath}")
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
        n_jobs=JOBS,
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
    """Run the same preprocessing workflow for all eight groups."""
    mne.set_log_level("ERROR")
    all_stats = {}

    for group_key, group_info in GROUPS.items():
        all_stats[group_key] = preprocess_group(
            group_key,
            group_info,
        )

    if any(t.isna().any().any() for t in all_stats.values()):
        raise RuntimeError("Preprocessing failed for some recordings. Check preprocessing logs.")
    return all_stats


if __name__ == "__main__":
    run_all_groups()
