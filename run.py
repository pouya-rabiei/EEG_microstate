"""Run one numbered script or a set of related steps from the repository root."""

import argparse
import os
import subprocess
import sys
from importlib import import_module
from pathlib import Path

ROOT = Path(__file__).resolve().parent
STEPS = {int(p.name[:2]): "Scripts." + p.stem for p in (ROOT / "Scripts").glob("[0-9][0-9]_*.py")}

# The manual labeling step separates clustering from backfitting.
STAGES = {
    "preprocess": [1, 2, 3],
    "cluster": [4, 5, 6, 8],
    "backfit": [9, 13],
    "statistics": [2, 7, 10, 14, 16, 18, 20, 22, 28],
    "figures": [3, 8, 11, 12, 17, 21, 23, 24, 25, 26],
    "overview": [29, 30],
}


def analyze():
    """Run only the tests supported by the supplied recordings or measurements."""
    from config import FIG, METADATA, OPTIONS, PAIRS, RESULTS, TEMPORAL, TRANSITIONS
    from functions.plotting import boxes, transition_heatmap
    from functions.records import temporal, transitions

    def step(number):
        import_module(STEPS[number]).main()

    if OPTIONS.get("recordings"):
        from functions.recording_inputs import extract

        extract()

    if TEMPORAL and TRANSITIONS:
        keys = ["Group", "subject"]
        left = temporal().set_index(keys).index
        right = transitions().set_index(keys).index
        if set(left) != set(right):
            raise ValueError("Temporal and transition files must contain the same recordings.")

    if OPTIONS.get("recordings") or OPTIONS.get("maps"):
        step(10)
        step(12)
    gee = METADATA is not None and len(PAIRS) >= 2
    if TRANSITIONS:
        step(14)
        transition_heatmap(gee=False)
        if gee:
            step(18)
            transition_heatmap(gee=True)
    if TEMPORAL:
        step(16)
        step(17)
        if any(paired for _, _, _, paired in PAIRS):
            step(25)
        boxes()
        if gee:
            step(20)
            step(21)
            if OPTIONS.get("qc"):
                step(22)
                step(23)
    print("Results", RESULTS)
    print("Figures", FIG)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", help="Step number, analyze, reproduce, or " + ", ".join(STAGES))
    parser.add_argument("project", nargs="?", help="Optional settings file for analyze")
    args = parser.parse_args()

    for key in [
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OMP_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ]:
        os.environ[key] = "1"
    os.environ["PYTHONUTF8"] = "1"
    os.environ.setdefault("MPLBACKEND", "Agg")

    if args.stage == "analyze":
        os.environ["EEG_CONFIG"] = args.project or "custom"
        analyze()
        return
    if args.project:
        parser.error("A settings file is only used with analyze.")
    os.environ.pop("EEG_CONFIG", None)

    if args.stage.isdecimal() and int(args.stage) in STEPS:
        numbers = [int(args.stage)]
    elif args.stage == "reproduce":
        numbers = STAGES["statistics"] + STAGES["figures"]
    elif args.stage in STAGES:
        numbers = STAGES[args.stage]
    else:
        parser.error("Choose a step number or a stage listed in --help.")

    for number in numbers:
        module = STEPS[number]
        print("Running", module, flush=True)
        subprocess.run([sys.executable, "-m", module], cwd=ROOT, check=True)
    if args.stage == "cluster":
        print("Inspect pooled maps and set K and MAP_ORDER in config.py before backfitting.")


if __name__ == "__main__":
    main()
