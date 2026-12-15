"""Paths, group definitions and settings shared by the numbered scripts."""
import os
from pathlib import Path

ROOT = Path(os.getenv("EEG_PROJECT_ROOT", Path(__file__).resolve().parent))
OUT = Path(os.getenv("EEG_RESULTS_DIR", ROOT / "derivatives" / "EEG_microstates"))
PREP = Path(os.getenv("EEG_PREPROCESS_DIR", OUT / "PREPROCESS_MICROSTATE"))
METADATA = Path(os.getenv("EEG_METADATA", ROOT / "demographic_data_all_groups.csv"))
RUN = int(os.getenv("EEG_RUN", "1"))
K = 6
RUNS = range(1, 6)
if RUN not in RUNS:
    raise ValueError("Choose EEG_RUN from 1 to 5.")

# Each seeded fit in the archived analysis used 100 internal starts.
JOBS = int(os.getenv("EEG_JOBS", "4"))
STATES = list("ABCDEF"[:K])
RUN_DIR = OUT / f"MICROSTATE_{RUN}_run"
RESULTS = RUN_DIR / f"MICROSTATE_COMPARISON_{K}K"
FIGURES = RESULTS / "figures"
TEMPORAL = RESULTS / "pooled_k6_temporal_long_all_groups.csv"
TRANSITIONS = RESULTS / "transition_probability_long.csv"
FORMATS = ("svg", "png")

METRICS = [
    "GEV (proportion)",
    "Mean Duration (ms)",
    "Occurrence (per s)",
    "Time Coverage (%)",
]
METRIC_SHORT = {
    METRICS[0]: "GEV",
    METRICS[1]: "Mean duration (ms)",
    METRICS[2]: "Occurrence (/s)",
    METRICS[3]: "Time coverage (%)",
}
METRIC_FILE = {METRICS[0]: "GEV", METRICS[1]: "Mean_Duration",
               METRICS[2]: "Occurrence", METRICS[3]: "Time_Coverage"}
# Keep the original recording labels for joins.
PAIRS = [
    ("Cap", "Cap-MC", "eOP vs eOP-MC", True),
    ("nCBP", "nCBP-MC", "nCBP vs nCBP-MC", False),
    ("CBPCE", "CBPCE-MC", "CBPEC vs CBPEC-MC", False),
    ("CBPOE", "CBPOE-MC", "CBPEO vs CBPEO-MC", False),
]
PALETTE = {
    "Cap": "#7B61C9", "Cap-MC": "#C6B7EB",
    "nCBP": "#C95A5A", "nCBP-MC": "#E89A9A",
    "CBPCE": "#4F8FC7", "CBPCE-MC": "#A9CBE8",
    "CBPOE": "#8A4F4F", "CBPOE-MC": "#D9A8A8",
}
LABELS = {"Cap": "eOP", "Cap-MC": "eOP-MC", "nCBP": "nCBP",
          "nCBP-MC": "nCBP-MC", "CBPCE": "CBPEC", "CBPCE-MC": "CBPEC-MC",
          "CBPOE": "CBPEO", "CBPOE-MC": "CBPEO-MC"}
NAMES = [p[0] for p in PAIRS]
PAIR_NAMES = [p[2] for p in PAIRS]
CONTRASTS = [(later, earlier) for j, earlier in enumerate(NAMES)
             for later in NAMES[j + 1:]]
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
        "display_name": "CBPCE",
        "data_folder": "raw_data_cbp",
        "task": "closed",
        "session": None,
        "notch_hz": 50,
        "crop_mode": "fixed",
    },
    "cbpmc": {
        "display_name": "CBPCE-MC",
        "data_folder": "raw_data_cbpmc",
        "task": "closed",
        "session": None,
        "notch_hz": 50,
        "crop_mode": "fixed"
    },
    "cbpoe": {
        "display_name": "CBPOE",
        "data_folder": "raw_data_cbp",
        "task": "open",
        "session": None,
        "notch_hz": 50,
        "crop_mode": "fixed"
    },
    "cbpoemc": {
        "display_name": "CBPOE-MC",
        "data_folder": "raw_data_cbpmc",
        "task": "open",
        "session": None,
        "notch_hz": 50,
        "crop_mode": "fixed"
    }
}


FOLDERS = {info["display_name"]: key for key, info in GROUPS.items()}


def model_dir(key, run=RUN):
    return OUT / f"MICROSTATE_{run}_run" / f"microstate_{key}"


def clean_file(key, subject):
    return PREP / f"preprocess_{key}" / subject / f"{subject}_clean_raw.fif"
