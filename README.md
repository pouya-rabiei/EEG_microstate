# EEG Microstate Analysis Pipeline

This repository contains a reproducible Python workflow for EEG preprocessing, microstate clustering, template alignment, backfitting, temporal and transition metrics, topographic comparisons, and group-level statistical analyses across pain cohorts and matched controls.

The pipeline uses **MNE-Python**, **MNE-BIDS**, **PyPREP**, **ICLabel**, **Pycrostates**, **NeuroKit2**, **Pingouin**, and **statsmodels**.

---

## Cohorts

The workflow supports six groups:

- `Cap`: experimentally induced capsaicin pain
- `Cap-MC`: matched controls for Cap
  
- `nCBP`: non-chronic back pain
- `nCBP-MC`: matched controls for nCBP
  
- `CBP`: chronic back pain
- `CBP-MC`: matched controls for CBP

nCBP, nCBP-MC, CBP, and CBP-MC use group-specific templates. Cap and Cap-MC are backfitted using a shared pooled template.

---

## Workflow

### 1. EEG preprocessing

The preprocessing script:

- loads EEG data using MNE-BIDS
- removes non-EEG channels
- crops recordings to a maximum of 5 minutes
- applies notch and 1–100 Hz filtering
- resamples data to 250 Hz
- detects bad channels using PyPREP
- applies average referencing
- performs extended Infomax ICA
- removes artifactual components identified by ICLabel
- annotate bad segments
- interpolates bad channels
- saves cleaned continuous EEG

For microstate analyses, subjects with more than 10 detected bad channels are excluded.

### 2. Subject-level clustering

For each included subject:

- cleaned EEG is low-pass filtered at 40 Hz and resampled to 125 Hz
- GFP peaks are extracted with a minimum distance of 10 ms
- up to 1,000 GFP peaks are randomly selected
- ModKMeans is fitted for `k = 3–8`
- 100 random initializations are tested for each k
- the best initialization is selected using maximum GEV
- optimal k is identified from the knee of the GEV curve

Saved clustering metrics include GEV, silhouette, Calinski–Harabasz, Dunn, and Davies–Bouldin scores.

### 3. Group-level clustering

Optimal subject-level maps are concatenated and clustered at the group level.

For each k from 3 to 8:

- 200 random initializations are tested
- the model with the highest GEV is retained
- group templates, fitted models, quality metrics, and figures are saved
- the optimal number of microstates was selected based on when the increase in GEV for one number of microstates (relative to the previous number of microstates) was <5%.

### 4. Backfitting and metrics

The aligned five-state templates are backfitted to continuous EEG using Pycrostates segmentation.

The following subject-level metrics are extracted for each microstate:

- mean duration
- occurrence rate
- time coverage
- GEV
- transition probabilities

Subject-level topographies are also retained for topographic comparison.

### 5. Statistical analyses

The analysis includes:

- pairwise comparisons between each pain group and its matched control
- FDR correction for multiple testing
- transition-probability comparisons
- permutation-based TANOVA using Global Map Dissimilarity
- mixed/repeated-measures analyses of temporal metrics
- GEE models comparing pain-related differences across cohorts
- OLS regressions testing associations with pain intensity

---

## Main Dependencies

- Python ≥ 3.9
- MNE-Python
- MNE-BIDS
- PyPREP
- MNE-ICLabel
- Pycrostates
- NeuroKit2
- NumPy, pandas, SciPy
- scikit-learn
- Pingouin
- statsmodels
- matplotlib, seaborn
- joblib

---

## Repository Structure

```text
project/
├── raw_data_ncbp/
├── raw_data_ncbpmc/
├── raw_data_cap/
├── raw_data_capmc/
├── raw_data_cbp/
├── raw_data_cbpmc/
│
├── 01_preprocessing.py
├── 02_microstates.py
│
└── derivatives/
    ├── preprocess_ncbp/
    ├── preprocess_ncbpmc/
    ├── preprocess_cap/
    ├── preprocess_capmc/
    ├── preprocess_cbp/
    ├── preprocess_cbpmc/
    │
    ├── microstate_ncbp/
    ├── microstate_ncbpmc/
    ├── microstate_cap/
    ├── microstate_capmc/
    ├── microstate_cap_capmc_pooled/
    ├── microstate_cbp/
    ├── microstate_cbpmc/
    │
    └── GROUP_COMPARISION/
        ├── "PREPOCESSING_COMPARISON"/
        └── "MICROSTATE_COMPARISON"/
```

---

## Main Outputs

- cleaned EEG files and preprocessing reports
- preprocessing QC tables
- subject- and group-level microstate maps
- fitted ModKMeans models
- optimal-k summaries and clustering metrics
- labelled A–E group templates
- subject-level segmentation figures
- temporal microstate metrics
- transition matrices and heatmaps
- TANOVA and group-comparison tables
- GEE and OLS as pain-intensity regression results
-  SVG figures (dpi=600)

