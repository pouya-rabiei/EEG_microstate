"""Regenerate the pooled and group topographies with the corresponding TANOVA results."""

import os

import matplotlib

matplotlib.use("Agg")
import joblib
import matplotlib.pyplot as plt
import mne
import numpy as np
import pandas as pd
from config import RESULTS, RUN_DIR, STATES, K
from config import ROOT as root
from matplotlib.lines import Line2D

out = root / "Figures" / "Main_TIFF"
out.mkdir(parents=True, exist_ok=True)
run = RUN_DIR
d = RESULTS
p = run / "microstate_pooled"
ref = joblib.load(p / f"pooled_model_k{K}_final.joblib")
states = ref.cluster_centers_
letters = STATES
match = pd.read_csv(d / f"group_k{K}_pycrostates_matching.csv")
filename = f"TANOVA_independent_subject_k{K}_GMD_results.csv"
t = pd.read_csv(d / filename)
t = t.set_index(["Group1", "Microstate"], verify_integrity=True)
groups = ["Pooled", "eOP", "eOP-MC", "nCBP", "nCBP-MC", "CBPCE", "CBPCE-MC", "CBPOE", "CBPOE-MC"]
folders = ["pooled", "eOP", "eOP-MC", "ncbp", "ncbpmc", "cbp", "cbpmc", "cbpoe", "cbpoemc"]
plt.rcParams.update(
    {"font.family": ["Arial", "DejaVu Sans"], "pdf.fonttype": 42, "savefig.facecolor": "white"}
)
W, H = 7.2 + (K - 5) * 1.055, 10.94
fig = plt.figure(figsize=(W, H), dpi=150)
ink = "#112135"


def text(x, y, s, size=8.6, weight="normal", ha="center", color=ink):
    return fig.text(
        x / W, 1 - y / H, s, fontsize=size, weight=weight, ha=ha, va="center", color=color
    )


def rule(y):
    fig.add_artist(
        Line2D([0.012, 0.988], [1 - y / H] * 2, transform=fig.transFigure, lw=0.48, color="#c9d2d9")
    )


xx = [1.535 + j * 1.055 for j in range(K)]
text(W / 2, 0.139, "Microstate topographies", 11.8, "bold")
for x, letter in zip(xx, letters):
    text(x, 0.394, letter, 9.6, "bold")
text(W - 0.48, 0.394, "GEV (%)", 8.7, "bold")
centers = [0.916] + [2.00 + 2.35 * i + 0.91 * j for i in range(4) for j in range(2)]
rule(1.455)
for b in range(3):
    rule(3.84 + b * 2.35)
for i, (name, folder, y) in enumerate(zip(groups, folders, centers)):
    if not i:
        maps = states
        gev = pd.read_csv(p / "pooled_GEV_elbow_selection_table.csv")
    else:
        prefix = name if name.startswith("eOP") else name.lower().replace("-", "_")
        maps = np.load(d / f"{prefix}_k{K}_common_channels.npy")
        order = (
            match.loc[match.Group == name]
            .set_index("Microstate")
            .loc[letters, "Original_cluster"]
            .to_numpy()
        )
        assert sorted(order) == list(range(K))
        maps = maps[order]
        maps *= np.sign(np.sum(maps * states, axis=1))[:, None]
        gev = pd.read_csv(run / f"microstate_{folder}" / "group_GEV_elbow_selection_table.csv")
    label = name.replace("CBPCE", "CBPEC").replace("CBPOE", "CBPEO")
    text(0.981, y, label, 8.35, "bold", ha="right")
    text(W - 0.48, y, f"{100 * gev.loc[gev.k == K, 'GEV'].item():.2f}", 8.55, "bold")
    for j, x in enumerate(xx):
        size = 0.89
        ax = fig.add_axes([(x - size / 2) / W, 1 - (y + size / 2) / H, size / W, size / H])
        mne.viz.plot_topomap(
            maps[j], ref.info, axes=ax, sensors=False, contours=0, res=384, show=False
        )
        if i and i % 2 == 0:
            a = t.loc[(groups[i - 1], letters[j])]
            assert a.Group2 == name
            for row, line in enumerate(
                [
                    f"GMD = {a.GMD_obs:.3f}",
                    f"r = {a.r_obs:.4f}",
                    f"p-FDR = {a.p_FDR_within_comparison:.3f}",
                ]
            ):
                text(x, y + 0.522 + row * 0.152, line, 7.65)
if os.getenv("EEG_EXPORT_SVG", "1") == "1":
    from editable_maps import export_maps

    export_maps(fig, root, groups, letters)
if os.getenv("EEG_EXPORT_TIFF", "1") == "1":
    fig.savefig(out / "Fig2.tiff", dpi=600, pil_kwargs={"compression": "tiff_lzw"})
    fig.savefig(out / "Fig2.pdf", dpi=600)
    fig.savefig(out / "Fig2.png", dpi=210)
plt.close(fig)
