"""Plot candidate templates before labeling, GEV curves and optional stability."""
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from clustering import load_model
from config import GROUPS, K, OUT, model_dir
from plotting import save
from records import read


def plot_level(key, subject=None):
    folder = model_dir(key)
    prefix = "pooled" if key == "pooled" else "group"
    if subject:
        folder, prefix = folder / subject, subject
    model = load_model(key, subject=subject)
    fig = model.plot(show=False)
    for i, ax in enumerate(fig.axes[:K]):
        ax.set_title(str(i))
    save(fig, folder / f"{prefix}_numbered_k{K}")
    table = folder / f"{prefix}_selection.csv"
    if table.exists():
        scores = pd.read_csv(table)
        fig, ax = plt.subplots(figsize=(6, 4), layout="constrained")
        ax.plot(scores.k, scores.GEV, "o-")
        best = scores[scores.selected].iloc[0]
        ax.scatter(best.k, best.GEV, color="darkorange", s=80, zorder=3)
        ax.set(xlabel="Number of maps", ylabel="GEV", title=prefix)
        save(fig, folder / f"{prefix}_gev")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--subjects", action="store_true")
    args = parser.parse_args()
    for key in ["pooled", *GROUPS]:
        plot_level(key)
        if args.subjects and key != "pooled":
            for subject in read(model_dir(key) / "subject_optimal_k_summary.csv").subject:
                plot_level(key, subject)
    path = OUT / f"stability_k{K}.csv"
    if path.exists():
        stats = pd.read_csv(path)
        fig, ax = plt.subplots(figsize=(8, 5), layout="constrained")
        for col, label in [("mean_r", "Mean"), ("min_r", "Minimum"), ("medoid_r", "Medoid mean")]:
            ax.scatter(stats[col], stats.group, label=label)
        ax.set(xlim=(0, 1.02), xlabel="Absolute spatial correlation")
        ax.legend(loc="lower left")
        save(fig, OUT / f"stability_k{K}")


if __name__ == "__main__":
    main()
