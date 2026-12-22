"""Data paths, microstate labels and study settings."""

import os
import tomllib
from pathlib import Path

# %% Settings for one analysis
DATA_DIR = Path(__file__).resolve().parent / "data"
K = 5
MAP_ORDER = [3, 1, 0, 4, 2]  # Pooled indices for A–E in the paper. Review for new fits.
PERMUTATIONS = 10_000
JOBS = int(os.getenv("EEG_JOBS", "4"))

# %% Your own dataset (python run.py analyze)
# Use a list of preprocessed recordings OR temporal and/or transition measurements.
OPTIONS = {
    "temporal": "temporal.csv",
    # "transitions": "transitions.csv",
    # "recordings": "recordings.csv",
    # "order": [0, 1, 2, 3, 4],  # Optional order for your own pooled maps.
    # "metadata": "participants.csv",
    # "qc": "quality.csv",
    "comparisons": [("Treatment", "Control", "independent")],
    "columns": {
        "participant": "subject",
        "group": "Group",
        "state": "Microstate",
        "gev": "GEV (proportion)",
        "duration_ms": "Mean Duration (ms)",
        "occurrence": "Occurrence (per s)",
        "coverage_pct": "Time Coverage (%)",
    },
}

# A project file is optional for users who keep multiple configurations.
PROJECT = os.getenv("EEG_CONFIG")
DATA_DIR = Path(os.getenv("EEG_PROJECT_ROOT", DATA_DIR)).expanduser().resolve()
if PROJECT and PROJECT != "custom":
    project = Path(PROJECT).expanduser().resolve()
    OPTIONS = tomllib.loads(project.read_text(encoding="utf-8-sig"))
    DATA_DIR = project.parent
ROOT = (DATA_DIR / Path(OPTIONS.get("output", "output")).expanduser()) if PROJECT else DATA_DIR


def input_path(key):
    value = OPTIONS.get(key)
    return (DATA_DIR / Path(value).expanduser()).resolve() if value else None


# %% Analysis paths
if not 3 <= K <= 8:
    raise ValueError("The study fits k from 3 to 8.")
STATES = list("ABCDEFGH"[:K])
FIG = ROOT / "Figures"
OUT = Path(os.getenv("EEG_RESULTS_DIR", ROOT / "Private_data"))
PREP = Path(os.getenv("EEG_PREPROCESS_DIR", OUT / "PREPROCESS_MICROSTATE"))
METADATA = Path(os.getenv("EEG_METADATA", OUT / "demographic_data_all_groups.csv"))
RUN_DIR = OUT / "microstates"
# Existing study data use the original folder name.
if not RUN_DIR.exists() and (OUT / "MICROSTATE_1_run").is_dir():
    RUN_DIR = OUT / "MICROSTATE_1_run"
PUBLIC = ROOT / "Results"
RESULTS = PUBLIC if PROJECT else RUN_DIR / f"MICROSTATE_COMPARISON_{K}K"
TEMPORAL = RESULTS / "temporal_long_all_for_stats.csv"
TRANSITIONS = RESULTS / "transition_probability_long.csv"
FIG.mkdir(parents=True, exist_ok=True)
PUBLIC.mkdir(parents=True, exist_ok=True)

METRICS = [
    "GEV (proportion)",
    "Mean Duration (ms)",
    "Occurrence (per s)",
    "Time Coverage (%)",
]
# %% Original study groups and acquisition settings
PAIRS = [
    ("eOP", "eOP-MC", "eOP vs eOP-MC", True),
    ("nCBP", "nCBP-MC", "nCBP vs nCBP-MC", False),
    ("CBPCE", "CBPCE-MC", "CBPEC vs CBPEC-MC", False),
    ("CBPOE", "CBPOE-MC", "CBPEO vs CBPEO-MC", False),
]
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
        "crop_mode": "fixed",
    },
    "cbpoe": {
        "display_name": "CBPOE",
        "data_folder": "raw_data_cbp",
        "task": "open",
        "session": None,
        "notch_hz": 50,
        "crop_mode": "fixed",
    },
    "cbpoemc": {
        "display_name": "CBPOE-MC",
        "data_folder": "raw_data_cbpmc",
        "task": "open",
        "session": None,
        "notch_hz": 50,
        "crop_mode": "fixed",
    },
}


FOLDERS = {info["display_name"]: key for key, info in GROUPS.items()}


if PROJECT:
    TEMPORAL = input_path("temporal")
    TRANSITIONS = input_path("transitions")
    METADATA = input_path("metadata")
    PERMUTATIONS = int(OPTIONS.get("permutations", PERMUTATIONS))
    STATES = [str(x) for x in OPTIONS.get("states", STATES)]
    K = len(STATES)
    if K < 3 or len(set(STATES)) != K or PERMUTATIONS < 1:
        raise ValueError(
            "Specify at least three different states and a positive permutation count."
        )
    PAIRS = []
    for a, b, design in OPTIONS["comparisons"]:
        if design not in ("paired", "independent"):
            raise ValueError("Choose paired or independent for each comparison.")
        PAIRS.append((a, b, f"{a} vs {b}", design == "paired"))
    FOLDERS = {g: g for a, b, _, _ in PAIRS for g in (a, b)}
    if not PAIRS or len(FOLDERS) != 2 * len(PAIRS):
        raise ValueError("Use a distinct group label for every condition.")
    if input_path("recordings"):
        if TEMPORAL or TRANSITIONS:
            raise ValueError("Supply recordings or existing metrics, not both.")
        TEMPORAL = RESULTS / "temporal.csv"
        TRANSITIONS = RESULTS / "transitions.csv"
    if not TEMPORAL and not TRANSITIONS:
        raise ValueError("Set temporal, transitions or recordings in config.py.")

NAMES = [a for a, _, _, _ in PAIRS]
CONTRASTS = [(later, earlier) for i, earlier in enumerate(NAMES) for later in NAMES[i + 1 :]]


def groupdir(group):
    key = group if group.startswith("eOP") else FOLDERS[group]
    return RUN_DIR / f"microstate_{key}"
