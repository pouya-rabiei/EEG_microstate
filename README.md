# EEG microstates

Run 1 with five microstates is the primary analysis. Runs 2–5 measure stability.
The four- and six-state sensitivity analyses use Run 1 only.

## Setup

Use Python 3.14 and Git. From this folder in PowerShell, set the path to your private study folder.

```powershell
python -m pip install -r requirements.txt
$env:EEG_PROJECT_ROOT = "D:\EEG_microstates_data"
$env:EEG_JOBS = "4"
```

See [Data setup](DATA.md) for the folder structure. EEG recordings, participant data and fitted models are private.

## Run the analysis

If you already have the full backfitting outputs for the seven solutions, use `python run.py reproduce` to regenerate the statistics, tables and figures. To start from raw recordings, run these steps in order.

```powershell
python run.py preprocess
python run.py cluster
# Review the pooled map order in Scripts/labels.py before continuing.
python run.py backfit
python run.py statistics
python run.py figures
```

Each fit tests k = 3–8. The first k with a relative GEV gain below 5% from k to k + 1 is selected. If no gain meets the rule, the largest tested k is retained. Selection is separate for each recording, group and pooled fit.

## Find the code

| Analysis | Files in [Scripts](Scripts) |
|---|---|
| Preprocessing, recording, group and pooled maps | 01–04, clustering.py |
| Labeling, individual maps and backfitting | 05–07, labels.py, backfit.py |
| Four- and six-state analyses | backfit_run1.py, topographies.py, collect.py, maps.py |
| Stability and equal-group subsampling | stability.py, balance.py |
| TANOVA, transitions, temporal profiles and follow-up tests | permutation_tests.py |
| GEE and preprocessing QC | gee.py, gee_tests.py |
| Supplementary tables S1–S30 | summarize.py, paper_tables.py |
| Main figures 1–4 | fig1_data.py, fig1_overview.py, main_figure_2.py, reference_heatmaps.py |
| Supplementary figures S1–S16 | diagnostics.py, effects.py, rainclouds.py, maps.py |

The primary eOP comparison is paired. A separate analysis treats the two conditions as independent. Permutation tests use 10,000 permutations. All four temporal outcomes use log-scale GEE. Transition GEE uses probabilities.

## Outputs

- `Results/Tables` contains the numbered supplementary CSVs. Full estimates are in `Results/Run_1` through `Run_5`, `k4` and `k6`.
- `Figures` contains the supplementary figures, including raincloud plots S9–S12. Figures 2–4 are in Main_SVG and Main_TIFF. Heatmap colors show direction and numbers show absolute t or z values. Install Inkscape for heatmap TIFF export.
- Figure 1 uses the original artwork and an example recording. See [Data setup](DATA.md) and run `python run.py overview` separately.
