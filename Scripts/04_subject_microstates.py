"""Estimate individual templates from GFP peaks for each included recording."""
import mne
import numpy as np
import pandas as pd
from pycrostates.preprocessing import extract_gfp_peaks

from clustering import fit_level
from config import FOLDERS, RUN, clean_file, model_dir
from records import quality


def peaks(raw):
    allowed = mne.channels.make_standard_montage("easycap-M1").ch_names
    raw.pick([ch for ch in raw.ch_names if ch in allowed])
    raw.set_channel_types({ch: "eeg" for ch in raw.ch_names})
    raw.set_montage("standard_1020")
    raw.filter(None, 40).resample(125)
    data = extract_gfp_peaks(raw, min_peak_distance=int(np.ceil(.010 * raw.info["sfreq"])),
                             reject_by_annotation=True).get_data()
    n_sel = min(1000, data.shape[1])
    rng = np.random.default_rng(42 if RUN == 1 else 42 + RUN)
    return data[:, rng.choice(data.shape[1], n_sel, replace=False)]


def main():
    mne.set_log_level("ERROR")
    qc = quality()
    for group, key in FOLDERS.items():
        folder = model_dir(key)
        rows = []
        for subject in qc.loc[qc.included & qc.Group.eq(group), "subject"]:
            print(f"Run {RUN}, {group}, {subject}", flush=True)
            raw = mne.io.read_raw_fif(clean_file(key, subject), preload=True)
            data = peaks(raw)
            chosen = fit_level(data, raw.info, folder / subject, subject, 100)
            rows.append(dict(subject=subject, optimal_k=chosen))
        if not rows:
            raise ValueError(f"No included subjects for {group}")
        pd.DataFrame(rows).to_csv(folder / "subject_optimal_k_summary.csv", index=False)


if __name__ == "__main__":
    main()
