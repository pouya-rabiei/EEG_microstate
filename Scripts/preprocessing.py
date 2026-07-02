# %%
# Importing the necessary libraries
import os 
from pathlib import Path
from os.path import join as opj
import matplotlib as rc
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import seaborn as sns
import pandas as pd
import numpy as np
import mne
import traceback
from mne_bids import BIDSPath, read_raw_bids
from mne.preprocessing import ICA
from mne.report import Report
import mne_icalabel
from mne_icalabel import label_components
from pyprep.find_noisy_channels import NoisyChannels
import pingouin as pg

# %%
# Define the path to the data and the derivatives
basepath = Path.cwd()  

datapath= basepath / "raw_data_abp"       

derivpath = basepath /  "derivatives" / "preprocess_abp"
derivpath.mkdir(parents=True, exist_ok=True)

# %%
# Inspect the subjects in the basepath 
sub_ids = sorted(
    d.name for d in datapath.iterdir()
    if d.is_dir() and d.name.startswith("sub-")
)

print(sub_ids)
print(f"\nNumber of subjects found: {len(sub_ids)}")

# %%
# Creat data frame to store the processing stats
index = [sub_id.replace('sub-', 'sub-abp') for sub_id in sub_ids]

process_stats = pd.DataFrame(
    index=index,
    columns=[
        'n_bad_chans',
        'n_interp_bads',
        'n_removed_icas_total',
        'ica_muscle_artifact',
        'ica_eye_blink',
        'ica_heart_beat',
        'ica_line_noise',
        'ica_channel_noise'
    ]
)
process_stats = process_stats.rename_axis('subject')

# %%
##### Subject level preprocessing #####
mne.set_log_level("ERROR") 

log_file = opj(derivpath, "preprocessing_log_5s.txt")

def log_message(msg):
    with open(log_file, "a", encoding="utf-8") as f:
        f.write(msg + "\n")

for sub_id in sub_ids:
    try:
        print(f"Processing {sub_id}...")
        log_message(f"\n=== Processing {sub_id} ===")
        
        sub_path = datapath / sub_id
        sub_out = derivpath / sub_id.replace('sub-', 'sub-abp')
        sub_out.mkdir(parents=True, exist_ok=True)
        
        sub_report = Report(
            verbose=False,
            subject=sub_id,
            title=f'RestEEG report for participant {sub_id}'
        )

        bids_path = BIDSPath(
            subject=sub_id.replace('sub-', ''),
            task='rest',
            session='pre',
            datatype='eeg',
            root=datapath
        )

        try:
            raw = read_raw_bids(bids_path=bids_path)
        except FileNotFoundError as e:
            raise FileNotFoundError(f"{sub_id}: no session found") from e\
            
        drop_ch = [
            ch for ch in [
                'HEOG', 'VEOG', 'HEOGL', 'HEOGR', 'VEOGL', 'VEOGR',
                'GSR', 'ECG', 'FCz', 'Iz', 'LE', 'RE', 'Ne', 'Ma',
                'DIN1', 'RSTR', 'STRT', 't001', 't002', 't003', 't004', 't005', 'END+'
            ]
            if ch in raw.ch_names
        ]
        if drop_ch:
            raw.drop_channels(drop_ch, on_missing='ignore')

        raw.crop(tmin=0, tmax=300) if raw.times[-1] > 300 else None
        log_message(f"{sub_id}: duration = {raw.times[-1]:.2f} sec")

        montage = mne.channels.make_standard_montage('standard_1020')
        missing_from_montage = [ch for ch in raw.ch_names if ch not in montage.ch_names]
        if missing_from_montage:
            log_message(f"{sub_id}: channels not in montage: {missing_from_montage}")
        raw.set_montage(montage)

        raw.load_data()
        raw.notch_filter(freqs=[60]) 
        raw.filter(l_freq=1, h_freq=100)
        raw.resample(250)

        noisy_detector = NoisyChannels(raw)
        noisy_detector.find_all_bads(ransac=True)
        raw.info['bads'] = sorted(set(raw.info['bads'] + noisy_detector.get_bads()))

        process_stats.loc[f"{sub_id.replace('sub-', 'sub-abp')}", 'n_bad_chans'] = len(raw.info['bads'])
        log_message(f"{sub_id}: number of bad channels = {len(raw.info['bads'])}")
        sub_report.add_html(
            '<subject_id>Number of bad channels: '
            + str(len(raw.info['bads']))
            + '</subject_id>',
            section='RestEEG',
            title='Bad channels'
        )

        raw.set_eeg_reference('average', projection=False)

        raw_ica = raw.copy()
        trained_events_for_ica = mne.make_fixed_length_events(raw_ica, id=1, duration=5)

        trained_epochs_for_ica = mne.Epochs(
            raw_ica,
            trained_events_for_ica,
            tmin=0,
            tmax=5,
            baseline=None,
            reject=dict(eeg=300e-6),
            flat=dict(eeg=1e-6),
            reject_by_annotation=True,
            preload=True,
            verbose=False
        )
        
        log_message(f"{sub_id}: ICA epochs kept = {len(trained_epochs_for_ica)}")
        
        ica = ICA(method='infomax', fit_params=dict(extended=True), random_state=42)
        ica.fit(trained_epochs_for_ica)
        ica.plot_components(show=False)
        ica_labels = label_components(trained_epochs_for_ica, ica, method='iclabel')

        artifact_classes = {
            'muscle artifact',
            'eye blink',
            'heart beat',
            'line noise',
            'channel noise',
        }

        ica_df = pd.DataFrame({
            'component': np.arange(len(ica_labels['labels'])),
            'label': ica_labels['labels'],
            'probability': ica_labels['y_pred_proba']
        })

        ica_df['rejected'] = (
            ica_df['label'].isin(artifact_classes) &
            (ica_df['probability'] > 0.80)  # Based on DISCOVER-EEG
        )

        ica.exclude = ica_df.loc[ica_df['rejected'], 'component'].tolist()

        process_stats.loc[sub_id.replace('sub-', 'sub-abp'), 'n_removed_icas_total'] = int(ica_df['rejected'].sum())
        log_message(f"{sub_id}: number removed ICAs = {ica_df['rejected'].sum()}")

        label_to_col = {
            'muscle artifact': 'ica_muscle_artifact',
            'eye blink': 'ica_eye_blink',
            'heart beat': 'ica_heart_beat',
            'line noise': 'ica_line_noise',
            'channel noise': 'ica_channel_noise',
        }

        for label, col in label_to_col.items():
            n_label = int(((ica_df['label'] == label) & (ica_df['rejected'])).sum())
            process_stats.loc[sub_id.replace('sub-', 'sub-abp'), col] = n_label

        if len(trained_epochs_for_ica) >= 2:
            sub_report.add_ica(ica=ica, inst=trained_epochs_for_ica, title="ICA components")
        else:
            log_message(f"{sub_id}: skipping ICA report because only {len(trained_epochs_for_ica)} ICA epoch remained.")

        sub_report.add_html(pd.DataFrame(ica_labels).to_html(), "ICLabel - decision cues")
        sub_report.add_html(
            ica_df.to_html(index=False),
            section="RestEEG",
            title="ICLabel - decision cues"
        )
        ica.apply(raw)

        n_bads_before_interp = len(raw.info['bads'])
        process_stats.loc[sub_id.replace('sub-', 'sub-abp'), 'n_interp_bads'] = n_bads_before_interp

        raw.interpolate_bads(reset_bads=True)

        raw.save(opj(sub_out, f"{sub_id.replace('sub-', 'sub-abp')}_clean_raw.fif"), overwrite=True)

        raw_psd = raw.compute_psd(
            method='multitaper',
            fmin=1.0,
            fmax=100.0,
            picks='eeg',
            bandwidth=1.0,
            exclude='bads',
            n_jobs=-1
        )
        raw_psd_plot = raw_psd.plot(show=False)
        sub_report.add_figure(raw_psd_plot, title="PSD after ICA", section="RestEEG")
        
        sub_report.save(
            opj(sub_out, f"{sub_id.replace('sub-', 'sub-abp')}_Individual_RestEEG_report.html"),
            overwrite=True,
            open_browser=False
        )

        log_message(f"{sub_id}: DONE")
        process_stats.loc[sub_id.replace('sub-', 'sub-abp'), 'status'] = 'done'

    except Exception:
        process_stats.loc[sub_id.replace('sub-', 'sub-abp'), 'status'] = 'error'
        log_message(f"\n{sub_id}: ERROR")
        log_message(traceback.format_exc())
        print(f"ERROR in {sub_id} -- check preprocessing_log.txt")
        
    finally:
        process_stats.to_csv(opj(derivpath, "process_stats_abp.csv"))
        log_message(f"{sub_id}: process_stats saved")
        
print(f"\nSubject level preprocessing is DONE and results saved to: {derivpath}")
            
# %%
##### Plot preprocessing outputs for group comparison #####

comparison_dict= basepath / "derivatives" / "group_comparison" / "preprocessing"
if not os.path.exists(comparison_dict):
    os.makedirs(comparison_dict)
    
group_report = Report(verbose=False, title= "group_level_preprocessing")

process_stats_abp = pd.read_csv(basepath / "derivatives" / "preprocess_abp" / "process_stats_abp.csv")
process_stats_abphc = pd.read_csv(basepath / "derivatives" / "preprocess_abphc" / "process_stats_abphc.csv")
process_stats_exthc = pd.read_csv(basepath / "derivatives" / "preprocess_exthc" / "process_stats_exthc.csv")
process_stats_cap = pd.read_csv(basepath / "derivatives" / "preprocess_cap" / "process_stats_cap.csv")
process_stats_caphc = pd.read_csv(basepath / "derivatives" / "preprocess_caphc" / "process_stats_caphc.csv")
process_stats_cbp = pd.read_csv(basepath / "derivatives" / "preprocess_cbp" / "process_stats_cbp.csv")
process_stats_cbphc = pd.read_csv(basepath / "derivatives" / "preprocess_cbphc" / "process_stats_cbphc.csv")


process_stats_abp['group'] = "ABP"
process_stats_abphc['group'] = "ABP-HC"
process_stats_exthc['group'] = "Ext-HC"
process_stats_cap['group'] = "Cap"
process_stats_caphc['group'] = "Cap-HC"
process_stats_cbp['group'] = "CBP"
process_stats_cbphc['group'] = "CBP-HC"


concat_data = pd.concat([
    process_stats_abp,
    process_stats_abphc,
    process_stats_exthc,
    process_stats_cap,
    process_stats_caphc,
    process_stats_cbp,
    process_stats_cbphc,
], ignore_index=True)

concat_data['Bad channels'] = concat_data['n_bad_chans']
concat_data['Interpolated bad channels'] = concat_data['n_interp_bads']
concat_data['Rejected icas'] = concat_data['n_removed_icas_total']
concat_data['Removed epochs'] = concat_data['n_epochs_dropped']
concat_data['Included epochs'] = concat_data['n_epochs_kept']

plot_data = pd.melt(
    concat_data,
    id_vars=['subject', 'group'],
    value_vars=[
        'Bad channels', 
        'Interpolated bad channels', 
        'Rejected icas', 
        'Removed epochs', 
        'Included epochs'
        ],
    var_name='metric',
    value_name='value'
)

metrics = [
    'Bad channels', 
    'Interpolated bad channels',
    'Rejected icas', 
    'Removed epochs', 
    'Included epochs'
    
    ]

palette = {
    "ABP":    '#c95a5a',
    "ABP-HC":  '#e89a9a',
    "Ext-HC": "#2f2f2f",
    "Cap":   '#7b61c9',
    "Cap-HC": '#c6b7eb',
    "CBP":    '#4f8fc7',
    "CBP-HC":  '#a9cbe8',
}

for metric in metrics:
    metric_data = plot_data[plot_data['metric'] == metric]

    fig, ax = plt.subplots(figsize=(5, 3))
    sns.boxplot(
        data=metric_data,
        x='group',
        y='value',
        hue='group',
        palette=palette,
        legend=False,
        showfliers=False,
        notch=True,
        ax=ax

    )
    sns.stripplot(
        data=metric_data,
        x='group',
        y='value',
        color="grey",
        marker="o",
        alpha=0.3,
        dodge=True,
        size=4,
        legend=False,
        ax=ax
    )
    
    ax.set_title(f'{metric} (n)', fontsize= 18)
    ax.set_xlabel('Group', fontsize= 16)
    ax.set_ylabel(metric,fontsize= 16)
    ax.tick_params(axis='x', rotation= 45)
    ax.tick_params(axis='both', labelsize= 14)
    ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    
    group_report.add_figure(fig, title=f'Comparison of {metric}', section='Comparison')

    fig.savefig(
        opj(comparison_dict, f'Comparison_of_{metric}.svg'),
        bbox_inches='tight',
        transparent=True
    )

    plt.close(fig)

group_report.save(opj(comparison_dict, 'group_level_preprocessing.html'), overwrite=True)

# %%
# Preprocessing stats and group comparison: descriptive info + omnibus test (Welch ANOVA + Kruskal-Wallis) with FDR correction
cols = [
    'n_bad_chans', 
    # 'n_interp_bads',
    'n_removed_icas_total', 
    # 'n_epochs_dropped', 
    # 'n_epochs_kept'
    ]

rename_map = {
    'n_bad_chans': 'Bad channels',
    'n_interp_bads': 'Interpolated bad channels',
    'n_removed_icas_total': 'Rejected icas',
}

all_rows = []

# Descriptive info: mean (SD)
tmp = concat_data[cols + ['group']].rename(columns=rename_map)

means = tmp.groupby('group').mean()
sds = tmp.groupby('group').std()

stats_fmt = pd.DataFrame(index=means.index)

for col in means.columns:
    stats_fmt[col] = [
        f"{m:.2f} ({sd:.2f})"
        for m, sd in zip(means[col], sds[col])
    ]
    
stats_fmt.to_csv(opj(comparison_dict, 'group_level_preprocessing_stats.csv'))

print("\nDescriptive preprocessing info: mean (SD)")
print(stats_fmt)

# Group comparisons: Welch ANOVA + Kruskal-Wallis
omnibus_results = []

for col in cols:
    df_test = concat_data[["group", col]].copy()
    df_test[col] = pd.to_numeric(df_test[col], errors="coerce")
    df_test = df_test.dropna(subset=["group", col])

    metric_name = rename_map[col]

    # Welch ANOVA: for to unequal sample sizes / unequal variances
    welch = pg.welch_anova(
        data=df_test,
        dv=col,
        between="group"
    )

    # Kruskal-Wallis: non-parametric sensitivity test
    kruskal = pg.kruskal(
        data=df_test,
        dv=col,
        between="group"
    )

    omnibus_results.append({
        "Metric": metric_name,
        "Original_column": col,
        "Welch_F": welch["F"].iloc[0],
        "Welch_df1": welch["ddof1"].iloc[0],
        "Welch_df2": welch["ddof2"].iloc[0],
        "Welch_p": welch["p-unc"].iloc[0],
        "Kruskal_H": kruskal["H"].iloc[0],
        "Kruskal_p": kruskal["p-unc"].iloc[0],
    })

omnibus_df = pd.DataFrame(omnibus_results)

# FDR correction
reject_welch, p_fdr_welch = pg.multicomp(
    omnibus_df["Welch_p"].values,
    alpha=0.05,
    method="fdr_bh"
)

reject_kruskal, p_fdr_kruskal = pg.multicomp(
    omnibus_df["Kruskal_p"].values,
    alpha=0.05,
    method="fdr_bh"
)

omnibus_df["Welch_p_fdr"] = p_fdr_welch
omnibus_df["Welch_significant_fdr"] = reject_welch.astype(int)

omnibus_df["Kruskal_p_fdr"] = p_fdr_kruskal
omnibus_df["Kruskal_significant_fdr"] = reject_kruskal.astype(int)

round_cols = [
    "Welch_F",
    "Welch_df1",
    "Welch_df2",
    "Welch_p",
    "Welch_p_fdr",
    "Kruskal_H",
    "Kruskal_p",
    "Kruskal_p_fdr",
]

for c in round_cols:
    omnibus_df[c] = omnibus_df[c].astype(float).round(6)

omnibus_df.to_csv(
    opj(comparison_dict, "preprocessing_group_comparison_omnibus.csv"),
    index=False
)

print("\nOmnibus preprocessing group comparisons:")
print(omnibus_df)

# Post-hoc pairwise Games-Howell tests 
posthoc_results = []

for col in cols:
    df_test = concat_data[["group", col]].copy()
    df_test[col] = pd.to_numeric(df_test[col], errors="coerce")
    df_test = df_test.dropna(subset=["group", col])

    gh = pg.pairwise_gameshowell(
        data=df_test,
        dv=col,
        between="group"
    )

    gh["Metric"] = rename_map[col]
    gh["Original_column"] = col

    posthoc_results.append(gh)

posthoc_df = pd.concat(posthoc_results, ignore_index=True)

reject, p_fdr = pg.multicomp(
    posthoc_df["pval"].values,
    alpha=0.05,
    method="fdr_bh"
)

posthoc_df["p_fdr"] = p_fdr
posthoc_df["significant_fdr"] = reject.astype(int)

preferred_cols = [
    "Metric",
    "Original_column",
    "A",
    "B",
    "mean(A)",
    "mean(B)",
    "diff",
    "se",
    "T",
    "df",
    "pval",
    "p_fdr",
    "significant_fdr",
    "hedges",
]

preferred_cols = [c for c in preferred_cols if c in posthoc_df.columns]
other_cols = [c for c in posthoc_df.columns if c not in preferred_cols]
posthoc_df = posthoc_df[preferred_cols + other_cols]

# Sort: metric first, then significant results, then p-value
posthoc_df = posthoc_df.sort_values(
    by=["Metric", "significant_fdr", "p_fdr"],
    ascending=[True, False, True]
).reset_index(drop=True)

# Save
posthoc_df.to_csv(
    opj(comparison_dict, "preprocessing_games_howell_posthoc.csv"),
    index=False
)

print(posthoc_df)

# %%
# compariosn of demographics data (mean(SD) for age and proportion (%) for sex)

comparison_dict= basepath / "derivatives" / "group_comparison_report" / "preprocessing"
if not os.path.exists(comparison_dict):
    os.makedirs(comparison_dict)

demo_abp = pd.read_csv(basepath / "raw_data_abp" / "demo_abp.csv")
demo_abphc = pd.read_csv(basepath / "raw_data_abphc" / "demo_abphc.csv")
demo_exthc = pd.read_csv (basepath / "raw_data_exthc" / "demo_exthc.csv")
demo_cbp = pd.read_csv(basepath / "raw_data_cbp" / "demo_cbp.csv")
demo_cbphc = pd.read_csv(basepath / "raw_data_cbphc" / "demo_cbphc.csv")
demo_cap = pd.read_csv(basepath / "raw_data_cap" / "demo_cap.csv")
demo_caphc = pd.read_csv(basepath / "raw_data_caphc" / "demo_caphc.csv")

demo_abp['group'] = "ABP"
demo_abphc['group'] = "ABP-HC"
demo_exthc['group'] = "Ext-HC"
demo_cbp['group'] = "CBP"
demo_cbphc['group'] = "CBP-HC"
demo_cap['group'] = "Cap"
demo_caphc['group'] = "Cap-HC"

cols = ['age', 'sex']
demo_concat = pd.concat([
    demo_abp[cols + ['group']],
    demo_abphc[cols + ['group']],
    demo_exthc[cols + ['group']],
    demo_cbp[cols + ['group']],
    demo_cbphc[cols + ['group']],
    demo_cap[cols + ['group']],
    demo_caphc[cols + ['group']]
], ignore_index=True)

demo_concat['age'] = pd.to_numeric(demo_concat['age'], errors='coerce')
demo_concat['sex'] = pd.to_numeric(demo_concat['sex'], errors='coerce')

demo_stats = pd.DataFrame(
    index=sorted(demo_concat['group'].unique()),
    columns=['Age (mean (SD))', 'Sex M/F (%)', 'N']
)

for group in demo_stats.index:
    group_data = demo_concat[demo_concat['group'] == group]

    age_mean = group_data['age'].mean()
    age_sd = group_data['age'].std()

    sex_male = (group_data['sex'] == 2).mean() * 100
    sex_female = (group_data['sex'] == 1).mean() * 100

    demo_stats.loc[group, 'Age (mean (SD))'] = f"{age_mean:.2f} ({age_sd:.2f})"
    demo_stats.loc[group, 'Sex M/F (%)'] = f"{sex_male:.1f}/{sex_female:.1f}"
    demo_stats.loc[group, 'N'] = len(group_data)
    
demo_stats.to_csv(opj(comparison_dict, 'group_level_demographics.csv'))
