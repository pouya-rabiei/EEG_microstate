# EEG microstates in experimental and clinical pain

This workflow compares experimental oral pain, non-chronic back pain and chronic back pain with eyes closed or open. All eight datasets use the same six pooled templates (A–F) for backfitting.

## Setup

Use a dedicated Python environment with Git installed. From the repository root, run

```powershell
python -m pip install -r requirements.txt
$env:EEG_PROJECT_ROOT = 'D:/path/to/EEG_projects'
python -m Scripts.01_preprocessing
```

Place eligible BIDS recordings under `RAW/` in the project folder. [config.py](config.py) lists the group folders and tasks. Use the same subject ID for both oral conditions.

For GEE, provide `demographic_data_all_groups.csv` at the project root with one row per recording and columns `Group`, `subject`, `Subject_Model`, `Age` and `Sex`. Use the group names in [config.py](config.py) and one verified `Subject_Model` per person across all datasets. Keep EEG and participant data outside Git.

## Run the workflow

Use `python -m Scripts.<filename>` without the `.py` extension. Each plotting script reads saved results.

| Scripts | Purpose |
| --- | --- |
| 01–03 | Preprocess EEG, summarize quality and plot it |
| 04 | Fit individual microstates |
| 05 | Fit group microstates |
| 06 | Fit pooled microstates |
| 07 | Compare five clustering runs, optional |
| 08–10 | Inspect maps, assign A–F labels and plot topographies |
| 11 | Backfit the six pooled templates |
| 12–13 | Test topographies with TANOVA and plot dissimilarity |
| 14–15 | Test and plot transition probabilities |
| 16–18 | Run temporal permutations, draw the heatmap and plot distributions |
| 19–20 | Fit and plot transition GEE contrasts |
| 21–22 | Fit temporal GEE models and draw the original-scale heatmap |
| 23–24 | Check distributions and plot diagnostics |

Run 1 is the default. Skip 07 for a single run. For five runs, set `EEG_RUN` to each value from 1 to 5 and repeat 04–06 before 07.

Scripts 04–06 select the first k where adding one more microstate increases GEV by less than 5% relative to GEV at k. If no gain falls below 5%, they select the largest k tested. In selection tables, `relative_gain` at k refers to the step from k to k+1. The final row has no next gain.

The downstream analysis uses six maps even if the pooled rule selects another k. Check the pooled selection before continuing. Inspect the numbered pooled maps from 08. Give 09 the zero-based indices in A–F order. This example uses the archived Run 1 order. Verify labels again after clustering.

```powershell
python -m Scripts.08_clustering_plots
python -m Scripts.09_align_templates --order 0 4 5 3 1 2
python -m Scripts.10_topography_plots
```

Results go under `derivatives/EEG_microstates/`. Use `EEG_RESULTS_DIR` for a fresh output folder and `EEG_PREPROCESS_DIR` to reuse cleaned recordings. Script 11 recomputes backfitting. Script 16 can start from `pooled_k6_temporal_long_all_groups.csv` in the run's `MICROSTATE_COMPARISON_6K/` folder.

Temporal tests use 10,000 permutations with seed 20261215. Oral tests flip signs of mean-centered paired differences. Clinical tests shuffle participant profiles. BH correction covers four interactions and 24 post hoc tests separately per comparison. Each seeded clustering fit uses 100 internal starts, as in the study code.

Run synthetic checks with `python -m unittest discover -s tests -v`.
