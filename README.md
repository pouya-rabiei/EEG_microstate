# EEG Microstate Analysis Pipeline

This repository contains a **reproducible pipeline** for EEG microstate analysis, including preprocessing, individual- and group-level clustering, template alignment, backfitting, temporal–spatial metrics,  TANOVA-based topographic, and Bayesian statistic comparisons. The workflow is implemented in **Python using MNE-Python, Pycrostates, and pingouin**, and supports analysis across multiple cohorts.

---

## Overview

The pipeline performs:

- EEG preprocessing (filtering, referencing, resampling)  
- GFP peak extraction  
- Microstate clustering with **ModKMeans**
- Stability-based selection of optimal k using a **modified MetaCriterion** (Custo et al., 2017)  
- Construction of group-level microstate templates  
- Spatial alignment of cluster maps across groups (polarity-invariant)  
- Subject-level backfitting using group templates  
- Extraction of microstate temporal parameters  
- Transition matrix computation  
- Statistical group comparisons:
- Topographic ANOVA (**TANOVA**) with FDR correction 
- Independent t-tests (frequentist & Bayesian BF10/BF01) with FDR correction 
- Export of all metrics, maps, and visualizations

## Cohorts

The pipeline is structured to support multiple independent EEG cohorts, including:

- `Acute back pain (ABP)`
- `ABP matched healthy control (ABP-HC)`
- `External healthy control (Ext-HC)`
- `Chronic back pain (CBP)`
- `CBP matched healthy control (CBP-HC)`
- `Experimentally induced Capsaicin pain (Cap)`
- `Cap matched healthy control (Cap-HC)`

Each cohort has its own preprocessing and microstate derivative directory.
---

## Repository Structure

```text
project/
│── data/
│    ├── Preprocess/          # Cleaned EEG per subject
│    └── group_data/          # Group-level cluster inputs
│
│── code/
│    ├── preprocessing.py
│    ├── individual_clustering.py
│    ├── group_clustering.py
│    ├── backfitting.py
│    ├── metrics_and_stats.py
│    └── plotting.py
│
│── derivatives/
│    ├── individual_reports/
│    ├── group_microstates/
│    ├── temporal_metrics/
│    └── transition_matrices/
│
└── README.md
```

---

## Main Dependencies

- Python ≥ 3.9  
- MNE-Python  
- Pycrostates 
- pingouin 
- numpy, scipy, pandas  
- seaborn, matplotlib  
- statsmodels (FDR)  
- joblib  

---

## Processing Steps

### 1. Preprocessing

- EEG loaded in FIF format  
- Bandpass filter (1–40 Hz)  
- Average reference  
- Resample to 125 Hz  
- Extraction of GFP peaks  

### 2. Individual-level clustering

For each subject and k = 2–8:

- 100 random initializations  
- Polarity-invariant ModKMeans  
- Correlation-based assignment with **r ≥ 0.5** threshold  
- Compute clustering metrics:
  - CV criterion  
  - GEV  
  - Silhouette  
  - Calinski–Harabasz  
  - Dunn  
  - Davies–Bouldin  

### 3. Group-level clustering

- Concatenate all individual cluster maps  
- Run ModKMeans for each k with 100 seeds  
- Select best seed by minimum CV  
- Save group microstate maps (A–E) and metrics  

### 5. Group-template alignment

- Match templates by spatial correlation  
- Reorder clusters and assign consistent labels: **A, B, C, D, E**  
- Preserve polarity invariance (maps and their sign-inverted versions are equivalent)  

### 6. Backfitting

For each subject:

- Segment continuous EEG using the aligned group template  
- Extract temporal parameters per microstate:
  - Mean duration  
  - Occurrence rate  
  - Time coverage  
  - GEV  
  - Mean correlation  
- Save subject-level metrics and transitions  

### 7. Statistical analyses

For each microstate and metric:

- **TANOVA**:
- **Welch t-tests** (independent samples)  
- **Cohen’s d** and 95% confidence intervals  
- **Bayesian t-tests** (BF10, BF01)  

  - Global Map Dissimilarity (GMD) between groups  
  - Randomization test (5,000 permutations)  
  - FDR-corrected p-values across microstates  

---

## Outputs

- Group microstate templates (A–E) as SVG/NumPy arrays  
- Subject-level segmentation plots  
- Temporal metrics (CSV) per subject and group  
- Transition matrices saved as `.npz`  
- Statistical tables:
  - t, p, BF10, BF01, Cohen’s d, FDR-corrected p 
  - TANOVA GMD, r, raw p, FDR-corrected p, significance flags  
- High-resolution figures for publication  (900 dpi in .svg format)
