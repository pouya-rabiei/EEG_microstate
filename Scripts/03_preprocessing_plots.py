"""Plot bad channel counts and rejected ICA components after screening."""

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from config import FOLDERS, OUT
from functions.plotting import save
from functions.records import QC


def main():
    labels = [g.replace("CBPCE", "CBPEC").replace("CBPOE", "CBPEO") for g in FOLDERS]
    data = pd.read_csv(OUT / "recording_qc.csv")
    fig, axes = plt.subplots(1, 2, figsize=(15, 5), layout="constrained")
    for ax, metric, title in zip(axes, QC, ["Bad channels", "Rejected ICA components"]):
        sns.boxplot(
            data[data.included],
            x="Group",
            y=metric,
            hue="Group",
            order=list(FOLDERS),
            palette="Set2",
            legend=False,
            ax=ax,
        )
        ax.set_xticks(range(len(labels)), labels, rotation=30, ha="right")
        ax.set(xlabel="", ylabel=title)
    save(fig, "preprocessing_quality")


if __name__ == "__main__":
    main()
