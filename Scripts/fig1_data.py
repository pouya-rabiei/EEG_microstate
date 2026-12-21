"""Build an illustrative EEG trace, its peak maps, and the pooled study maps."""

import json
import os

import joblib
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mne
from scipy.signal import find_peaks

mne.set_log_level("ERROR")
from config import OUT, PREP

assets = OUT / "fig1_assets"
assets.mkdir(exist_ok=True)
from config import RUN_DIR

run = RUN_DIR
model = joblib.load(run / "microstate_pooled" / "pooled_model_k5_final.joblib")
assert list(model.cluster_names) == list("ABCDE")
sub = os.environ["EEG_EXAMPLE_SUBJECT"]
folder = run / "microstate_eOP" / sub
source = mne.io.read_raw_fif(
    PREP / "preprocess_cap" / sub / (sub + "_clean_raw.fif"), preload=True, verbose="ERROR"
)
raw = source.copy()
raw.drop_channels(
    [
        ch
        for ch in raw.ch_names
        if ch not in mne.channels.make_standard_montage("easycap-M1").ch_names
    ]
)
raw.set_channel_types({ch: "eeg" for ch in raw.ch_names})
raw.set_montage("standard_1020")
raw.pick("eeg")
raw.filter(None, 40).resample(125)
assert len(raw.ch_names) == 64
peakraw = raw.get_data(reject_by_annotation="NaN")
source.pick("eeg").pick(model.info.ch_names)
source.set_eeg_reference("average", projection=False)
source.filter(None, 40).resample(125)
seg = model.predict(
    source,
    min_corr=0.5,
    factor=5,
    half_window_size=3,
    min_segment_length=5,
    reject_by_annotation=True,
    reject_edges=True,
)
assert np.allclose(
    seg.compute_transition_matrix(stat="probability", ignore_repetitions=True),
    np.load(folder / "pooled_k5_transition_matrix.npy"),
)
labels = seg.labels
# Prefer all five states, then fewer unlabeled samples and longer segments.
duration = 125
options = []
for i in range(1000, len(labels) - duration - 1, 4):
    seq = labels[i : i + duration]
    if not np.isfinite(peakraw[:, i : i + duration]).all():
        continue
    runs = np.diff(np.r_[0, np.where(np.diff(seq))[0] + 1, duration])
    options.append(
        (
            100 * (5 - len(set(seq) - {-1}))
            + int(np.sum(seq < 0)) * 2
            + abs(len(runs) - 11)
            - min(runs),
            i,
        )
    )
start = min(options)[1]
window = slice(start, start + duration)
x = peakraw[:, window]
gfp = x.std(axis=0)
peaks = find_peaks(gfp, distance=2)[0]
pick = np.array([peaks[np.argmax(gfp[peaks])] for peaks in np.array_split(peaks, 6)])
s = source.get_data()[:, window]
traces = s[np.linspace(0, 58, 10).astype(int)]
seq = labels[window]
edges = np.r_[0, np.where(np.diff(seq))[0] + 1, duration]
runs = [[int(a), int(b), int(seq[a])] for a, b in zip(edges[:-1], edges[1:])]
(assets / "trace.json").write_text(
    json.dumps(
        dict(
            gfp=gfp.tolist(),
            peaks=peaks.tolist(),
            chosen=pick.tolist(),
            traces=traces.tolist(),
            runs=runs,
        )
    )
)


def plotmaps(maps, info, name):
    for i, mp in enumerate(maps):
        fig = plt.figure(figsize=(2, 2), dpi=260)
        ax = fig.add_axes([0, 0, 1, 1])
        mne.viz.plot_topomap(mp, info, axes=ax, sensors=False, contours=0, res=480, show=False)
        fig.savefig(assets / (name + str(i) + ".png"), dpi=260, transparent=True)
        plt.close(fig)


centers = np.load(folder / (sub + "_microstates_k4.npy"))
assert pd.read_csv(folder / (sub + "_GEV_elbow_selection_summary.csv")).selected_k.item() == 4
plotmaps(x[:, pick].T, raw.info, "peak")
plotmaps(centers.reshape(4, 64) if centers.shape == (4, 64) else centers.T, raw.info, "individual")
plotmaps(model.cluster_centers_, model.info, "pooled")
print("Saved figure assets")
