"""Cluster each group's selected individual maps independently."""
import joblib
import numpy as np

from clustering import fit_level, load_model
from config import FOLDERS, model_dir
from records import quality, read


def main():
    qc = quality()
    for group, key in FOLDERS.items():
        folder = model_dir(key)
        selected = read(folder / "subject_optimal_k_summary.csv")
        if selected.subject.tolist() != qc.loc[qc.included & qc.Group.eq(group), "subject"].tolist():
            raise ValueError(f"QC and subject list disagree for {group}")
        arrays = []
        for row in selected.itertuples():
            model = load_model(key, row.optimal_k, subject=row.subject)
            names = list(model.info["ch_names"])
            if not arrays:
                channels = names
                info = model.info.copy()
            if set(names) != set(channels):
                raise ValueError(f"Inconsistent montage within {group}")
            arrays.append(model.cluster_centers_[:, [names.index(c) for c in channels]].T)
        maps = np.hstack(arrays)
        np.save(folder / "group_level_microstate_data.npy", maps)
        joblib.dump(info, folder / "group_level_info.joblib")
        fit_level(maps, info, folder, "group", 200)


if __name__ == "__main__":
    main()
