"""Run one EEG microstate analysis. Change the settings in Scripts/config.py."""

import argparse
import os
import subprocess
import sys
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent / "Scripts"


def run(*scripts):
    for script in scripts:
        print(f"Running {script}", flush=True)
        subprocess.run([sys.executable, str(SCRIPTS / f"{script}.py")], check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "stage",
        choices=[
            "analyze",
            "preprocess",
            "cluster",
            "backfit",
            "statistics",
            "figures",
            "reproduce",
            "overview",
        ],
    )
    parser.add_argument("project", nargs="?", help="Optional settings file for your own dataset")
    args = parser.parse_args()

    # Use a single numerical thread per worker during parallel fits.
    for key in [
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OMP_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ]:
        os.environ[key] = "1"
    os.environ["PYTHONUTF8"] = "1"

    if args.stage == "analyze":
        os.environ["EEG_CONFIG"] = args.project or "custom"
        run("analyze")
        return
    if args.project:
        parser.error("A settings file can only be used with analyze.")
    os.environ.pop("EEG_CONFIG", None)

    # Study pipeline. Stop after clustering so pooled labels can be assigned by hand.
    if args.stage == "preprocess":
        run("preprocessing")
    if args.stage == "cluster":
        run("recording_maps", "group_maps", "pooled_maps")
        print("Review pooled maps and set K and MAP_ORDER in Scripts/config.py.")
    if args.stage == "backfit":
        run("label_maps", "subject_topographies", "backfit", "recording_metrics")
    if args.stage in ("statistics", "reproduce"):
        run("permutation_tests", "gee_tests", "balance", "summarize")
    if args.stage in ("figures", "reproduce"):
        run("diagnostics", "effects", "main_figure_2", "main_heatmaps", "export_tiff")
    if args.stage == "overview":
        run("fig1_data", "fig1_overview")


if __name__ == "__main__":
    main()
