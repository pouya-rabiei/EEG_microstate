"""Recording tables and preprocessing quality checks."""
import numpy as np
import pandas as pd

from config import FOLDERS, PREP

KEYS = ["Group", "subject"]
QC = ["n_bad_chans", "n_removed_icas_total"]


def read(path):
    return pd.read_csv(path, dtype={"subject": str, "Subject_Model": str})


def quality():
    tables = []
    for name, key in FOLDERS.items():
        path = PREP / f"preprocess_{key}" / f"process_stats_{key}.csv"
        data = read(path)[["subject", *QC]].copy()
        if (data.empty or data.isna().any().any() or data.subject.duplicated().any()
                or not data.subject.str.fullmatch(r"sub-[a-zA-Z0-9]+").all()
                or not np.isfinite(data[QC]).all().all() or (data[QC] < 0).any().any()):
            raise ValueError(f"Check missing, duplicate or invalid QC records in {path}")
        tables.append(data.assign(Group=name, included=data.n_bad_chans.le(10)))
    return pd.concat(tables, ignore_index=True)
