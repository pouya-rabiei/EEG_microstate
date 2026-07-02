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
process_stats_cap = pd.read_csv(basepath / "derivatives" / "preprocess_cap" / "process_stats_cap.csv")
process_stats_caphc = pd.read_csv(basepath / "derivatives" / "preprocess_caphc" / "process_stats_caphc.csv")
process_stats_cbp = pd.read_csv(basepath / "derivatives" / "preprocess_cbp" / "process_stats_cbp.csv")
process_stats_cbphc = pd.read_csv(basepath / "derivatives" / "preprocess_cbphc" / "process_stats_cbphc.csv")


process_stats_abp['group'] = "ABP"
process_stats_abphc['group'] = "ABP-HC"
process_stats_cap['group'] = "Cap"
process_stats_caphc['group'] = "Cap-HC"
process_stats_cbp['group'] = "CBP"
process_stats_cbphc['group'] = "CBP-HC"


concat_data = pd.concat([
    process_stats_abp,
    process_stats_abphc,
    process_stats_cap,
    process_stats_caphc,
    process_stats_cbp,
    process_stats_cbphc,
], ignore_index=True)

concat_data['Bad channels'] = concat_data['n_bad_chans']
concat_data['Rejected icas'] = concat_data['n_removed_icas_total']

plot_data = pd.melt(
    concat_data,
    id_vars=['subject', 'group'],
    value_vars=[
        'Bad channels', 
        'Rejected icas', 
        ],
    var_name='metric',
    value_name='value'
)

metrics = [
    'Bad channels', 
    'Rejected icas', 
    ]

palette = {
    "ABP":    '#c95a5a',
    "ABP-HC":  '#e89a9a',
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
