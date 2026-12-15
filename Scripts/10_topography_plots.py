"""Show pooled and matched group topographies with model GEV."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mne
import numpy as np

from clustering import load_model, normalize
from config import FIGURES, FOLDERS, K, LABELS, RESULTS, STATES
from plotting import save


def main():
    data = np.load(RESULTS / "topographies.npz")
    info = mne.create_info(data["channels"].tolist(), 125, "eeg").set_montage("standard_1020")
    fig, axes = plt.subplots(9, K, figsize=(2 * K, 17))
    fig.subplots_adjust(left=.19, wspace=.04, hspace=.1, top=.96, bottom=.02, right=.99)
    for i, (group, key) in enumerate([("Pooled", "pooled"), *FOLDERS.items()]):
        values = normalize(data["pooled" if i == 0 else f"group_{group}"])
        for j, state in enumerate(STATES):
            ax = axes[i, j]
            mne.viz.plot_topomap(values[j], info, axes=ax, show=False, sensors=False,
                                 contours=0, cmap="RdBu_r", vlim=(-2.5, 2.5))
            if not i:
                ax.set_title(state, fontsize=17)
        axes[i, 0].text(-.08, .5, f"{LABELS.get(group, group)}\nGEV {load_model(key).GEV_:.1%}",
                        ha="right", va="center", transform=axes[i, 0].transAxes, fontsize=13)
    save(fig, FIGURES / "topographies")


if __name__ == "__main__":
    main()
