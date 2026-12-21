# Original study inputs

Set EEG_PROJECT_ROOT to an absolute path outside the checkout. Use a new working directory for a fresh analysis. The original analysis used Python 3.14.6. Use only trusted model files.

- RAW contains the original BIDS folders raw_data_cap, raw_data_capmc, raw_data_ncbp, raw_data_ncbpmc, raw_data_cbp and raw_data_cbpmc. The eye conditions share the CBP source folders.
- Private_data contains the demographic CSV and the output of preprocessing, clustering and backfitting. Optionally, to extract clinical.csv from the study source files, run `python Scripts/clinical.py "$env:EEG_PROJECT_ROOT\RAW"` after preprocessing. Supply the participant linkage and demographic file separately.
- To resume after backfitting, keep the five complete MICROSTATE_N_run directories, k4 and k6 directories, preprocessing QC tables and metadata together under Private_data. The statistical scripts use the temporal and transition tables, individual map banks, group and pooled models, GEV tables and channel lists. A folder with only aggregate statistics is insufficient.

- `demographic_data_all_groups.csv` has Group, subject, Subject_Model, Age, Sex and Pain. Subject_Model must consistently link the same person across datasets. The original study retained coded sex as a categorical predictor. Confirm its coding before assigning descriptive labels. Pain may be missing. The paired oral conditions must also share the same recording identifier in subject.
- `clinical.csv` has Group and subject, plus the available clinical measurements rmdq, sbst, phq, painDur, CurrPain, PDQ, BDI and MQS. The adapter uses only the listed variables and the original subject keys. Current and average chronic pain scores in the analysis files are already expressed on 0–10 scales.
- Each `PREPROCESS_MICROSTATE/preprocess_KEY/process_stats_KEY.csv` contains subject, n_bad_chans and n_removed_icas_total. The preprocessing stage generates these tables. Files with more than ten bad channels are excluded.

The eight recording labels are eOP, eOP-MC, nCBP, nCBP-MC, CBPCE, CBPCE-MC, CBPOE and CBPOE-MC. Figures use CBPEC and CBPEO for the two eye conditions. The cap and capmc keys only identify the original acquisition folders.

## Figure 1

After generating the other figures, set EEG_ILLUSTRATIONS to the original Figure 1 PowerPoint path and EEG_EXAMPLE_SUBJECT to the private eOP recording ID used for the illustration. It must have 64 channels and four selected individual maps. The layout uses the original slide assets, Arial on Windows and Inkscape. The overview is specific to the reported sample and findings.

```powershell
$env:EEG_ILLUSTRATIONS = "D:\EEG_microstates_data\fig 1.pptx"
$env:EEG_EXAMPLE_SUBJECT = "sub-REPLACE"
python run.py overview
```
