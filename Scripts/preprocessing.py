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

datapath= basepath / "raw_data_caphc"       

derivpath = basepath /  "derivatives" / "preprocess_caphc"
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
index = [sub_id.replace('sub-', 'sub-caphc') for sub_id in sub_ids]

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
        'ica_channel_noise',
        'n_epochs_kept',
        'n_epochs_dropped',
        'n_epochs_total',
    ]
)
process_stats = process_stats.rename_axis('subject')

# %%
# Dictionnary to rename electrodes
elec_list = {'E1': 'Fp1',
             'E2': 'Fz',
             'E3': 'F3',
             'E4': 'F7',
             'E5': 'FT9',
             'E6': 'FC5',
             'E7': 'FC1',
             'E8': 'C3',
             'E9': 'T7',
             'E10': 'TP9',
             'E11': 'CP5',
             'E12': 'CP1',
             'E13': 'Pz',
             'E14': 'P3',
             'E15': 'P7',
             'E16': 'O1',
             'E17': 'Oz',
             'E18': 'O2',
             'E19': 'P4',
             'E20': 'P8',
             'E21': 'TP10',
             'E22': 'CP6',
             'E23': 'CP2',
             'E24': 'Cz',
             'E25': 'C4',
             'E26': 'T8',
             'E27': 'FT10',
             'E28': 'FC6',
             'E29': 'FC2',
             'E30': 'F4',
             'E31': 'F8',
             'E32': 'Fp2',
             'E33': 'AF7',
             'E34': 'AF3',
             'E35': 'AFz',
             'E36': 'F1',
             'E37': 'F5',
             'E38': 'FT7',
             'E39': 'FC3',
             'E40': 'C1',
             'E41': 'C5',
             'E42': 'TP7',
             'E43': 'CP3',
             'E44': 'P1',
             'E45': 'P5',
             'E46': 'PO7',
             'E47': 'PO3',
             'E48': 'POz',
             'E49': 'PO4',
             'E50': 'PO8',
             'E51': 'P6',
             'E52': 'P2',
             'E53': 'CPz',
             'E54': 'CP4',
             'E55': 'TP8',
             'E56': 'C6',
             'E57': 'C2',
             'E58': 'FC4',
             'E59': 'FT8',
             'E60': 'F6',
             'E61': 'AF8',
             'E62': 'AF4',
             'E63': 'F2',
             'E64': 'Iz',
             'VREF': 'FCz'}

# %%
##### Subject level preprocessing #####
mne.set_log_level("ERROR") 

log_file = opj(derivpath, "preprocessing_log_5s.txt")

def log_message(msg):
    with open(log_file, "a", encoding="utf-8") as f:
        f.write(msg + "\n")
##################################################
def fix_brainvision_header(vhdr_path: Path):
    folder = vhdr_path.parent

    eeg_files = sorted([f.name for f in folder.glob("*.eeg")])
    vmrk_files = sorted([f.name for f in folder.glob("*.vmrk")])

    if len(eeg_files) != 1 or len(vmrk_files) != 1:
        raise RuntimeError(
            f"{folder.name}: expected exactly 1 .eeg and 1 .vmrk, "
            f"found {len(eeg_files)} .eeg and {len(vmrk_files)} .vmrk"
        )

    with open(vhdr_path, "r", encoding="utf-8", errors="ignore") as f:
        lines = f.readlines()

    new_lines = []
    for ln in lines:
        low = ln.strip().lower()
        if low.startswith("datafile="):
            new_lines.append(f"DataFile={eeg_files[0]}\n")
        elif low.startswith("markerfile="):
            new_lines.append(f"MarkerFile={vmrk_files[0]}\n")
        else:
            new_lines.append(ln)

    with open(vhdr_path, "w", encoding="utf-8") as f:
        f.writelines(new_lines)
##################################################
for sub_id in sub_ids:
    try:
        print(f"Processing {sub_id}...")
        log_message(f"\n=== Processing {sub_id} ===")
        
        sub_path = datapath / sub_id
        sub_out = derivpath / sub_id.replace('sub-', 'sub-caphc')
        sub_out.mkdir(parents=True, exist_ok=True)
        
        sub_report = Report(
            verbose=False,
            subject=sub_id,
            title=f'RestEEG report for participant {sub_id}'
        )

        # bids_path = BIDSPath(
        #     subject=sub_id.replace('sub-', ''),
        #     task='rest',
        #     session='pre',
        #     datatype='eeg',
        #     root=datapath
        # )

        # try:
        #     raw = read_raw_bids(bids_path=bids_path)
        # except FileNotFoundError as e:
        #     raise FileNotFoundError(f"{sub_id}: no session found") from e\
                
        vhdr_files = sorted(sub_path.glob("*.vhdr"))
        mff_dirs = sorted([p for p in sub_path.glob("*.mff") if p.is_dir()])

        if vhdr_files and mff_dirs:
            raise RuntimeError(f"{sub_id}: both BrainVision and MFF found. Clean the folder first.")

        elif vhdr_files:
            if len(vhdr_files) != 1:
                raise RuntimeError(f"{sub_id}: expected 1 .vhdr, found {len(vhdr_files)}")

            vhdr_path = vhdr_files[0]
            fix_brainvision_header(vhdr_path)

            raw = mne.io.read_raw_brainvision(
                vhdr_path,
                preload=True,
                verbose=False
            )

        elif mff_dirs:
            if len(mff_dirs) != 1:
                raise RuntimeError(f"{sub_id}: expected 1 .mff folder, found {len(mff_dirs)}")

            mff_path = mff_dirs[0]

            raw = mne.io.read_raw_egi(
                mff_path,
                preload=True,
                verbose=False
            )
            raw.rename_channels(elec_list)
        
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

        process_stats.loc[f"{sub_id.replace('sub-', 'sub-caphc')}", 'n_bad_chans'] = len(raw.info['bads'])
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
            (ica_df['probability'] > 0.70)
        )

        ica.exclude = ica_df.loc[ica_df['rejected'], 'component'].tolist()

        process_stats.loc[sub_id.replace('sub-', 'sub-caphc'), 'n_removed_icas_total'] = int(ica_df['rejected'].sum())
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
            process_stats.loc[sub_id.replace('sub-', 'sub-caphc'), col] = n_label

        # if len(trained_epochs_for_ica) >= 2:
        #     sub_report.add_ica(ica=ica, inst=trained_epochs_for_ica, title="ICA components")
        # else:
        #     log_message(f"{sub_id}: skipping ICA report because only {len(trained_epochs_for_ica)} ICA epoch remained.")

        # sub_report.add_html(pd.DataFrame(ica_labels).to_html(), "ICLabel - decision cues")
        # sub_report.add_html(
        #     ica_df.to_html(index=False),
        #     section="RestEEG",
        #     title="ICLabel - decision cues"
        # )
        ica.apply(raw)

        n_bads_before_interp = len(raw.info['bads'])
        process_stats.loc[sub_id.replace('sub-', 'sub-caphc'), 'n_interp_bads'] = n_bads_before_interp

        raw.interpolate_bads(reset_bads=True)

        # raw.save(opj(sub_out, f"{sub_id.replace('sub-', 'sub-caphc')}_clean_raw.fif"), overwrite=True)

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

        main_events = mne.make_fixed_length_events(raw, id=1, duration=5, overlap=2.5)

        main_epochs = mne.Epochs(
            raw,
            main_events,
            tmin=0,
            tmax=5,
            baseline=None,
            reject=dict(eeg=150e-6),
            flat=dict(eeg=1e-6),
            reject_by_annotation=True,
            preload=True,
            verbose=False
        )

        rejected_idx = np.array([i for i, dl in enumerate(main_epochs.drop_log) if len(dl)])
        n_rejected = len(rejected_idx)

        main_epochs_log_plot = mne.viz.plot_drop_log(main_epochs.drop_log, show=False)
        sub_report.add_figure(main_epochs_log_plot, title='Drop log', section='RestEEG')
        plt.close(main_epochs_log_plot)

        main_epochs.save(opj(sub_out, f"{sub_id.replace('sub-', 'sub-caphc')}_5s-epo.fif"), overwrite=True)

        process_stats.loc[sub_id.replace('sub-', 'sub-caphc'), 'n_epochs_kept'] = len(main_epochs)
        process_stats.loc[sub_id.replace('sub-', 'sub-caphc'), 'n_epochs_dropped'] = n_rejected
        process_stats.loc[sub_id.replace('sub-', 'sub-caphc'), 'n_epochs_total'] = len(main_epochs.drop_log)
        
        log_message(f"{sub_id}: number droped epochs = {n_rejected}")
        
        sub_report.add_html(
            f"<subject_id>Number of dropped epochs: {n_rejected}</subject_id>",
            section="RestEEG",
            title="Rejected epochs"
        )

        # n_samples_pad = int(main_epochs.info['sfreq'] * 1.5)

        # pad_data = np.pad(
        #     main_epochs.get_data(),
        #     ((0, 0), (0, 0), (n_samples_pad, n_samples_pad)),
        #     mode='constant',
        #     constant_values=0
        # )
        # pad_tmin = main_epochs.tmin - 1.5
        # pad_epochs = mne.EpochsArray(pad_data, main_epochs.info, tmin=pad_tmin)

        # pad_epochs.save(opj(sub_out, f"{sub_id.replace('sub-', 'sub-caphc')}_pad-epo.fif"), overwrite=True)

        sub_report.save(
            opj(sub_out, f"{sub_id.replace('sub-', 'sub-caphc')}_Individual_RestEEG_report_5s.html"),
            overwrite=True,
            open_browser=False
        )

        log_message(f"{sub_id}: DONE")
        process_stats.loc[sub_id.replace('sub-', 'sub-caphc'), 'status'] = 'done'

    except Exception:
        process_stats.loc[sub_id.replace('sub-', 'sub-caphc'), 'status'] = 'error'
        log_message(f"\n{sub_id}: ERROR")
        log_message(traceback.format_exc())
        print(f"ERROR in {sub_id} -- check preprocessing_log.txt")
        
    finally:
        process_stats.to_csv(opj(derivpath, "process_stats_caphc_5s.csv"))
        log_message(f"{sub_id}: process_stats saved")
        
print(f"\nSubject level preprocessing is DONE and results saved to: {derivpath}")
            
        ########### Load raw data of rest_CES of Alyson ############
    # vhdr_path = opj(datapath, sub_id, next(f for f in os.listdir(opj(datapath, sub_id)) if f.lower().endswith(".vhdr")))
    # eeg_files  = [f for f in os.listdir(opj(datapath, sub_id)) if f.lower().endswith(".eeg")]
    # vmrk_files = [f for f in os.listdir(opj(datapath, sub_id)) if f.lower().endswith(".vmrk")]

    # with open(vhdr_path, "r", encoding="utf-8", errors="ignore") as f:
    #     lines = f.readlines()

    # new_lines = []
    # for ln in lines:
    #     if ln.strip().lower().startswith("datafile="):
    #         new_lines.append(f"DataFile={eeg_files[0]}\n")
    #     elif ln.strip().lower().startswith("markerfile="):
    #         new_lines.append(f"MarkerFile={vmrk_files[0]}\n")
    #     else:
    #         new_lines.append(ln)

    # with open(vhdr_path, "w", encoding="utf-8") as f:
    #     f.writelines(new_lines)
    # raw= mne.io.read_raw_brainvision(vhdr_path, preload= True, verbose= False)
    
# #    ############ Selcet 5 minuts out of LEMON data ############
#     # duration = raw.times[-1]  # should be ~480
#     # start = (duration - 300) / 2
#     # stop = start + 300
#     # raw = raw.copy().crop(tmin=start, tmax=stop)
#     # ############ 
    
#     # ########### Select 5 minuts out of Sydney data based on the methods authors used ############
#     # # Extract events and their IDs from annotations
#     # events, event_ids = mne.events_from_annotations(raw)

#     # # Define the trigger name based on the output you provided
#     # trigger_name = 'Comment/Start/End'

#     # # Check for the number of specific triggers and find indices of the start/end events
#     # start_end_events = events[events[:, 2] == event_ids[trigger_name]]

#     # # Loop to crop 5 minutes of data
#     # if len(start_end_events) == 2:
#     #     # There are two 'Comment/Start/End' events, use the first for start and the last for end
#     #     start_sample = start_end_events[0, 0] + int(3 * raw.info['sfreq'])  # 3 seconds after the first trigger
#     #     end_sample = start_sample + int(300 * raw.info['sfreq'])  # 5 minutes segment
#     #     raw.crop(tmin=start_sample/raw.info['sfreq'], tmax=end_sample/raw.info['sfreq'])
#     # else:
#     #     # If the triggers are not properly indicated, select the last 5 minutes of the data
#     #     end_sample = raw.last_samp
#     #     start_sample = end_sample - int(300 * raw.info['sfreq'])  # 300 seconds before the end
#     #     raw.crop(tmin=start_sample/raw.info['sfreq'], tmax=end_sample/raw.info['sfreq'])
#     # ############ 
   ##########################################################################################################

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
    # 'n_interp_bads': 'Interpolated bad channels',
    'n_removed_icas_total': 'Rejected icas',
    # 'n_epochs_dropped': 'Removed epochs',
    # 'n_epochs_kept': 'Included epochs'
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
