"""Pool individual maps on shared electrodes across all eight datasets."""
import joblib
import mne
import numpy as np
import pandas as pd

from clustering import fit_level
from config import GROUPS, model_dir


def main():
    infos = {key: joblib.load(model_dir(key) / "group_level_info.joblib") for key in GROUPS}
    first = next(iter(infos.values()))
    common = [ch for ch in first["ch_names"] if all(ch in v["ch_names"] for v in infos.values())]
    if len(common) < 3:
        raise ValueError("Insufficient shared electrodes")
    # ChInfo returned by Pycrostates lacks the full MNE sampling metadata.
    info = mne.create_info(common, 125, "eeg").set_montage("standard_1020")
    arrays = []
    for key, original in infos.items():
        data = np.load(model_dir(key) / "group_level_microstate_data.npy")
        names = original["ch_names"]
        if len(names) != len(data):
            raise ValueError(f"Channel count mismatch for {key}")
        maps = data[[names.index(c) for c in common]]
        arrays.append(maps - maps.mean(axis=0, keepdims=True))
    folder = model_dir("pooled")
    folder.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"channel": common}).to_csv(folder / "pooled_common_channels.csv", index=False)
    chosen = fit_level(np.hstack(arrays), info, folder, "pooled", 200)
    print(f"Relative GEV rule selected k={chosen}")


if __name__ == "__main__":
    main()
