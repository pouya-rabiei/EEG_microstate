"""Plot bad channel counts and rejected ICA components after screening."""
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from config import OUT, LABELS, PALETTE
from records import QC
from plotting import save


def main():
    data = pd.read_csv(OUT / "recording_qc.csv")
    fig, axes = plt.subplots(1, 2, figsize=(15, 5), layout="constrained")
    for ax, metric, title in zip(axes, QC, ["Bad channels", "Rejected ICA components"]):
        sns.boxplot(data[data.included], x="Group", y=metric, hue="Group", order=list(LABELS),
                    palette=PALETTE, legend=False, ax=ax)
        ax.set_xticks(range(8), LABELS.values(), rotation=30, ha="right")
        ax.set(xlabel="", ylabel=title)
    save(fig, OUT / "preprocessing_quality")


if __name__ == "__main__":
    main()
