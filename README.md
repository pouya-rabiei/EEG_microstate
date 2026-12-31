# EEG microstates

One run, one pooled model. The study uses **k = 5**, 10,000 permutations and log GEE for temporal measures. Transition GEE uses probabilities.

## Use your own data

Install Python 3.14 and Git. From the repository folder, run `python -m pip install -r requirements.txt`.

Set `DATA_DIR`, `K`, group comparisons and column names in [config.py](config.py). Choose one input in `OPTIONS`, then run `python run.py analyze`.

- **Preprocessed EEG** — set `recordings` to a list of participant, group and file path. Remove `temporal`. Use matching EEG channels.
- **Existing measurements** — supply `temporal` and/or `transitions` as CSV, TSV or Excel. Use one row per participant, group and state or directed transition.

Use matching participant IDs for paired conditions. Across-pair GEE requires at least two comparisons and metadata with participant, group, Subject_Model, Age and Sex. Outputs go to `output/Results` and `output/Figures`.

## Run individual scripts

The numbered scripts in [Scripts](Scripts) import shared code from [functions](functions) automatically. Run commands from the repository root. For example, run `python run.py 14` for transition statistics and `python run.py 15` for the heatmap. You can also use `python -m Scripts.14_transition_statistics`.

| Steps | Analysis |
| --- | --- |
| 01–03 | Preprocessing, quality statistics and plots |
| 04–06 | Subject, group and pooled microstates |
| 07–09 | Balanced sampling, GEV curves and manual labels |
| 10–12 | TANOVA, topographies and map dissimilarity |
| 13 | Backfitting and recording measures |
| 14–15 | Transition permutation tests and heatmap |
| 16–17 | Temporal permutation tests and pain–control differences (Fig. 4) |
| 18–19 | Transition GEE and heatmap |
| 20–21 | Temporal GEE and ratios of geometric mean ratios (Fig. 7) |
| 22–23 | Preprocessing-adjusted GEE and plots |
| 24 | Distributions and box plots |
| 25 | Paired observations and changes for A, C and D (Fig. 5) |
| 26 | Combined transition heatmaps (Fig. 3) |
| 27–28 | Optional clinical inputs and study summaries |
| 29–30 | Study overview using the original artwork and example recording |

## Original study

Use the BIDS folders under `RAW` and metadata in `Private_data/demographic_data_all_groups.csv`. Run the stages in order.

```bash
python run.py preprocess
python run.py cluster
# Inspect the pooled maps and set K and MAP_ORDER in config.py.
python run.py backfit
python run.py statistics
python run.py figures
```

`MAP_ORDER` lists the original zero-based cluster indices in A, B, C… order. The supplied order applies only to the study fit. Use a separate data folder for a different solution. Inkscape enables TIFF export for Figure 3.

With study statistics already saved, run steps 17, 25 and 21 for Figures 4, 5 and 7. Each saves SVG, PDF, PNG and 600 dpi TIFF under `Figures/`. Steps 17 and 25 use 10,000 bootstrap samples. Step 21 uses GEE Wald intervals. For custom paired comparisons, set `paired_states` in `OPTIONS` to select the states shown.
