"""Paths, group definitions and settings shared by the analysis scripts."""
import os
from pathlib import Path

import tomllib

# Paths in a project file are relative to that file, wherever it lives.
PROJECT = os.getenv("EEG_CONFIG")
OPTIONS = {}
if PROJECT:
    project = Path(PROJECT).expanduser().resolve()
    OPTIONS = tomllib.loads(project.read_text(encoding="utf-8-sig"))
    ROOT = (project.parent / Path(OPTIONS.get("output", "output")).expanduser()).resolve()
else:
    ROOT = Path(os.getenv("EEG_PROJECT_ROOT", Path(__file__).resolve().parents[2] / "EEG_microstates_data")).expanduser().resolve()


def input_path(key):
    value = OPTIONS.get(key)
    return (project.parent / Path(value).expanduser()).resolve() if value else None


FIG = ROOT / "Figures"
FIG.mkdir(parents=True, exist_ok=True)
OUT = Path(os.getenv("EEG_RESULTS_DIR", ROOT / "Private_data"))
PREP = Path(os.getenv("EEG_PREPROCESS_DIR", OUT / "PREPROCESS_MICROSTATE"))
METADATA = Path(os.getenv("EEG_METADATA", OUT / "demographic_data_all_groups.csv"))
RUN = int(os.getenv("EEG_RUN", "1"))
K = int(os.getenv("EEG_K", "5"))
RUNS = range(1, 6)
if RUN not in RUNS or K not in (4, 5, 6):
    raise ValueError("Choose EEG_RUN from 1 to 5 and EEG_K from 4, 5, 6.")

JOBS = int(os.getenv("EEG_JOBS", "4"))
SEED = 20261205
PERMUTATIONS = 10_000
TANOVA_PERMUTATIONS = 10_000
STATES = list("ABCDEF"[:K])
RUN_DIR = OUT / f"MICROSTATE_{RUN}_run"
RESULTS = RUN_DIR / f"MICROSTATE_COMPARISON_{K}K"
if K != 5:
    if RUN != 1:
        raise ValueError("The k=4 and k=6 analyses require Run 1.")
    RESULTS = OUT / f"k{K}"
PUBLIC = ROOT / "Results" / (f"k{K}" if K != 5 else f"Run_{RUN}")
if not PROJECT:
    PUBLIC.mkdir(parents=True, exist_ok=True)
FIGURES = RESULTS / "figures"
TEMPORAL = RESULTS / "temporal_long_all_for_stats.csv"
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
    ("eOP", "eOP-MC", "eOP vs eOP-MC", True),
    ("nCBP", "nCBP-MC", "nCBP vs nCBP-MC", False),
    ("CBPCE", "CBPCE-MC", "CBPEC vs CBPEC-MC", False),
    ("CBPOE", "CBPOE-MC", "CBPEO vs CBPEO-MC", False),
]
PALETTE = {
    "eOP": "#7B61C9", "eOP-MC": "#C6B7EB",
    "nCBP": "#C95A5A", "nCBP-MC": "#E89A9A",
    "CBPCE": "#4F8FC7", "CBPCE-MC": "#A9CBE8",
    "CBPOE": "#8A4F4F", "CBPOE-MC": "#D9A8A8",
}
LABELS = {"eOP": "eOP", "eOP-MC": "eOP-MC", "nCBP": "nCBP",
          "nCBP-MC": "nCBP-MC", "CBPCE": "CBPEC", "CBPCE-MC": "CBPEC-MC",
          "CBPOE": "CBPEO", "CBPOE-MC": "CBPEO-MC"}
NAMES = [p[0] for p in PAIRS]
PAIR_NAMES = [p[2] for p in PAIRS]
CONTRASTS = [(later, earlier) for j, earlier in enumerate(NAMES)
             for later in NAMES[j + 1:]]
GROUPS = {
    "cap": {
        "display_name": "eOP",
        "data_folder": "raw_data_cap",
        "task": "chemicalpassive",
        "session": None,
        "notch_hz": 60,
        "crop_mode": "annotation",
        "crop_trigger": "t01/start",
        "additional_drop_channels": ["rating", "stim", "thermode"],
    },
    "capmc": {
        "display_name": "eOP-MC",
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

if PROJECT:
    RESULTS = PUBLIC = ROOT / "Results"
    RESULTS.mkdir(exist_ok=True)
    TEMPORAL = input_path("temporal")
    TRANSITIONS = input_path("transitions")
    METADATA = input_path("metadata")
    PERMUTATIONS = int(OPTIONS.get("permutations", 10000))
    STATES = [str(x) for x in OPTIONS["states"]]
    K = len(STATES)
    if K < 3 or len(set(STATES)) != K or PERMUTATIONS < 1:
        raise ValueError("Specify at least three different states and a positive permutation count.")
    PAIRS = []
    for a, b, design in OPTIONS["comparisons"]:
        if design not in ("paired", "independent"):
            raise ValueError("Choose paired or independent for each comparison.")
        PAIRS.append((a, b, f"{a} vs {b}", design == "paired"))
    FOLDERS = {g: g for a, b, _, _ in PAIRS for g in (a, b)}
    if not PAIRS or len(FOLDERS) != 2 * len(PAIRS):
        raise ValueError("Use a distinct group label for every condition.")
    NAMES = [a for a, _, _, _ in PAIRS]
    CONTRASTS = [(b, a) for i, a in enumerate(NAMES) for b in NAMES[i+1:]]
    if input_path("recordings"):
        if TEMPORAL or TRANSITIONS:
            raise ValueError("Supply recordings or existing metrics, not both.")
        TEMPORAL = RESULTS / "temporal.csv"
        TRANSITIONS = RESULTS / "transitions.csv"
    if not TEMPORAL and not TRANSITIONS:
        raise ValueError("Specify temporal, transitions or recordings in the project file.")
