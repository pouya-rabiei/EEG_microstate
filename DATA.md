# Using your own files

Use CSV, TSV or Excel (.xlsx, first sheet). Paths can be absolute or relative to the project file. For a semicolon-delimited CSV, set `delimiter = ";"` before the columns section. Keep identifiers as text to preserve leading zeros.

## Existing measurements

Supply either or both files. Use at least three states. If using both files, include the same recordings in each. The example below uses the column aliases in [project.example.toml](project.example.toml).

**Temporal measures** need one row per group, participant and state. Use GEV as a proportion, duration in milliseconds, occurrence per second and coverage as a percentage.

```csv
participant,group,state,gev,duration_ms,occurrence,coverage_pct
P01,Treatment,A,0.12,80,2.5,20
```

**Transitions** need one row per ordered pair of different states. Exclude self-transitions. Each source state's outgoing probabilities must sum to 1.

```csv
participant,group,From,To,TransitionProbability
P01,Treatment,A,B,0.25
```

These fragments show the layout only. Use your own complete data. For paired tests, give the same participant the same ID in both conditions. Only complete pairs enter paired tests. Use distinct group names across comparisons.

## Preprocessed EEG instead

Remove `temporal` and `transitions` from the project file. Set `recordings = "recordings.csv"`. List one continuous, clean EEG recording per row. File paths are relative to the recording list. FIF, EDF and other continuous formats readable by MNE may be used. Use matching EEG channels and a sampling rate above 80 Hz.

```csv
participant,group,file
P01,Treatment,session1/P01_clean_raw.fif
P02,Control,controls/P02.edf
```

This workflow uses one seed with 100 initializations per fit. Individual maps use the first k with a relative GEV gain below 5% at k + 1. Group and pooled fits use the number of configured states. Review `Results/templates.npz` before interpreting labels. State labels follow pooled cluster order unless you specify a zero-based `order` in the project file. For the exact repeated-seed analysis see [the paper workflow](PAPER.md).

## Optional inputs

- **Metadata** enables across-pair GEE with at least two comparisons. Include group, participant ID, `Subject_Model`, `Age` and `Sex`. The same person must have the same `Subject_Model` across recordings. Temporal values must be positive for log GEE. Transition probabilities stay on their original scale.
- **QC** adds temporal GEE adjustment for `n_bad_chans` and `n_removed_icas_total`. Include group and participant ID for each retained recording.
- **Maps** are generated from recordings. To run TANOVA with existing measurements, supply `maps = "maps.npz"` with arrays `maps_GROUP` (recordings × states × channels) and `subjects_GROUP` (text IDs) for each group. Use the same state order, polarity alignment and channel order throughout.
