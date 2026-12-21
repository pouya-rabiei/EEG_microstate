# Reproduce the EEG microstate study

Run 1 with five microstates is the primary analysis. Runs 2–5 assess stability. The four- and six-state sensitivity analyses use Run 1.

## Setup

Use Python 3.14 and Git. In PowerShell, set the path to your [private study folder](STUDY_DATA.md).

```powershell
python -m pip install -r requirements.txt
$env:EEG_PROJECT_ROOT = "D:\EEG_microstates_data"
```

## Run the pipeline

Start at the first step you need. With saved backfitting results, start at **statistics**.

| Step | Command |
| --- | --- |
| Preprocess raw EEG | `python run.py preprocess` |
| Fit recording, group and pooled maps | `python run.py cluster` |
| Apply the [manual labels](Scripts/labels.py) and backfit | `python run.py backfit` |
| Run main and sensitivity analyses | `python run.py statistics` |
| Draw Figures 2–4 and S1–S16 | `python run.py figures` |
| Draw Figure 1 with [original artwork](STUDY_DATA.md) | `python run.py overview` |

The clustering stage runs `recording_maps.py`, `group_maps.py` and `pooled_maps.py` in order. Review the pooled map order before backfitting. The first k with a relative GEV gain below 5% from k to k + 1 is selected.

## Heatmaps

Run any panel separately after the statistics step.

| Panel | Command |
| --- | --- |
| 3A · Transition probabilities | `python Scripts/transition_heatmap.py` |
| 3B · Transition GEE | `python Scripts/transition_gee_heatmap.py` |
| 4A · Temporal measures | `python Scripts/temporal_heatmap.py` |
| 4B · Temporal GEE | `python Scripts/temporal_gee_heatmap.py` |

Run `python Scripts/main_heatmaps.py` for all four panels and both combined figures. Editable SVGs go to `Figures/Main_SVG`. Install Inkscape for TIFF export.

## Other scripts

- [Permutation tests](Scripts/permutation_tests.py) cover topographies, transitions and temporal outcomes. The paired eOP comparison is also repeated with independent groups.
- [GEE models](Scripts/gee_tests.py) use log-transformed temporal measures and untransformed transition probabilities. They include the preprocessing QC analyses.
- [Stability](Scripts/stability.py) compares runs. [Balanced sampling](Scripts/balance.py) repeats the pooled fit with equal group contributions.
- [Topographies](Scripts/main_figure_2.py), [diagnostics and box plots](Scripts/diagnostics.py), [effect plots](Scripts/effects.py) and [sensitivity maps](Scripts/maps.py) generate the remaining plots.

Results and figures stay in the private study folder.
