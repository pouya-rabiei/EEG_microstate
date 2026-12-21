# EEG microstates

The primary analysis uses five states from Run 1. Runs 2–5 assess stability. The four- and six-state sensitivity analyses use Run 1.

## Run in PowerShell

Set the path to your private [study data](DATA.md). Use Python 3.14 and Git.

```powershell
python -m pip install -r requirements.txt
$env:EEG_PROJECT_ROOT = "D:\EEG_microstates_data"
```

If you already have the backfitting results, run `python run.py reproduce` for the analyses and plots. To redraw plots from saved statistics, run `python run.py figures`.

Starting from raw EEG, run these commands in order.

```powershell
python run.py preprocess
python run.py cluster
# Confirm the pooled labels in Scripts/labels.py before backfitting.
python run.py backfit
python run.py reproduce
```

## Analyses and plots

- Scripts 01–07 handle preprocessing, recording, group and pooled maps, labeling and recording metrics.
- `permutation_tests.py` runs TANOVA, temporal and transition tests. `gee_tests.py` runs GEE and preprocessing QC. All four temporal measures use log-scale GEE.
- `stability.py` and `balance.py` assess repeatability and equal group sizes. `verify_export.py` calculates effect sizes and checks the k = 4 and k = 6 results. `validate.py` is an optional check for k = 5.
- `main_figure_2.py` draws the topographies. `reference_heatmaps.py` draws Figures 3 and 4. Install Inkscape for heatmap TIFFs.
- `diagnostics.py` draws S1–S7 and the box plots S9–S12. `effects.py` draws S8 and S13–S14. `maps.py` draws S15–S16.
- Figure 1 requires the original illustrations. See [setup](DATA.md) and run `python run.py overview`.

Statistics are saved in `Results` and plots in `Figures` under your study folder.
