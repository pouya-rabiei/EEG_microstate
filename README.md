# EEG microstates

One run fits, labels and backfits a pooled microstate solution. The default is **k = 5**.

## Quick start

Install Python 3.14 and Git. From this folder, run `python -m pip install -r requirements.txt`.

Open [Scripts/config.py](Scripts/config.py) and set `DATA_DIR`, `K`, group comparisons and column names. Choose one input in `OPTIONS`.

- **Preprocessed EEG** — set `recordings` to a file listing participant, group and EEG file path. Remove `temporal`. Use the same EEG channels across recordings.
- **Existing measurements** — set `temporal` and/or `transitions`. Use one row per participant, group and state or directed transition. CSV, TSV and Excel are supported.

```bash
python run.py analyze
```

Use matching participant IDs for paired comparisons. For across-pair GEE, supply two or more comparisons and metadata with participant, group, Subject_Model, Age and Sex. Results and plots appear in `output` under your data folder.

## Original study

Use the study's BIDS recordings in `RAW` and participant metadata in `Private_data/demographic_data_all_groups.csv`. The scripts run in this order.

| Command | Step |
| --- | --- |
| `python run.py preprocess` | Clean EEG and record QC |
| `python run.py cluster` | Fit recording, group and pooled maps |
| `python run.py backfit` | Apply manual labels and calculate recording measures |
| `python run.py statistics` | Run 10,000-permutation tests, GEE, QC and balanced sampling |
| `python run.py figures` | Draw topographies, heatmaps and supplementary plots |

**Before backfitting**, inspect the pooled maps. Set `MAP_ORDER` to their zero-based indices in A, B, C… order. The published order applies only to the original five-state fit. To analyze another k, change `K` and `MAP_ORDER` and repeat from backfitting in a separate working copy of the data.

The [transition](Scripts/transition_heatmap.py), [transition GEE](Scripts/transition_gee_heatmap.py), [temporal](Scripts/temporal_heatmap.py) and [temporal GEE](Scripts/temporal_gee_heatmap.py) heatmaps also run individually. Inkscape enables TIFF export. For the original Figure 1, set `EEG_ILLUSTRATIONS` and `EEG_EXAMPLE_SUBJECT` before running `python run.py overview`.
