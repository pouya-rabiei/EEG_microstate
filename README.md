# EEG microstates

Analyze preprocessed EEG recordings or existing microstate measurements. You can keep your own file names, folder structure and group labels.

## Use your own data

1. Install Python 3.14 and Git, then run `python -m pip install -r requirements.txt`.
2. Copy [project.example.toml](project.example.toml) beside your data and name it `project.toml`.
3. Edit the paths, state labels, comparisons and column names. See [input examples](DATA.md).
4. Run this command from the repository folder.

```bash
python run.py analyze "path/to/project.toml"
```

Results and figures go to the output folder you specified. Each project describes one dataset and one state count. Use separate output folders for different runs or state counts.

## What the code does

| Script | Purpose |
| --- | --- |
| [records.py](Scripts/records.py) | Read measurements, match paired IDs and check for missing data |
| [recording_inputs.py](Scripts/recording_inputs.py) | Fit maps and backfit preprocessed EEG |
| [permutation_tests.py](Scripts/permutation_tests.py) | Compare temporal measures, transitions and available maps |
| [gee_tests.py](Scripts/gee_tests.py) | Compare effects across pairs when participant metadata are available |
| [dataset_plots.py](Scripts/dataset_plots.py) | Draw box plots and separate heatmaps for the available analyses |

## Reproduce the paper

Run the stages in the order shown in [the paper workflow](PAPER.md) for preprocessing, five runs, sensitivity analyses and the four individual heatmaps. [summarize.py](Scripts/summarize.py) collects the paper’s results across runs. You can skip it for your own dataset.
