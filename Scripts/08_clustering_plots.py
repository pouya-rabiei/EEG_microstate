"""Plot GEV across candidate solutions before selecting the pooled map order."""

import matplotlib.pyplot as plt
import pandas as pd

from functions.clustering import group_directory, group_list
from config import RUN_DIR
from functions.plotting import save


def main():
    fig, axes = plt.subplots(3, 3, figsize=(11, 8), layout="constrained", sharex=True)
    for ax, group in zip(axes.flat, ["pooled", *group_list]):
        level = "pooled" if group == "pooled" else "group"
        folder = group_directory(RUN_DIR, group)
        data = pd.read_csv(folder / f"{level}_GEV_elbow_selection_table.csv")
        chosen = data[data.selected]
        ax.plot(data.k, 100 * data.GEV, color="#29628b", marker="o")
        ax.scatter(chosen.k, 100 * chosen.GEV, color="#c34743", s=80, zorder=3)
        ax.set_title(f"{group}   (k = {chosen.k.item()})")
        ax.set_xticks(data.k)
    fig.supxlabel("Number of microstates")
    fig.supylabel("GEV (%)")
    save(fig, "cluster_selection")


if __name__ == "__main__":
    main()
