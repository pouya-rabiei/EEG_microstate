"""Common figure export and BH significance annotations."""
from pathlib import Path
from typing import Iterable

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

from config import FORMATS, STATES


def star(p: float) -> str:
    if not np.isfinite(p):
        return ""
    return "***" if p < .001 else "**" if p < .01 else "*" if p < .05 else ""


def save_fig(fig: plt.Figure, stem: Path, formats: Iterable[str]) -> None:
    stem.parent.mkdir(parents=True, exist_ok=True)
    for fmt in formats:
        fig.savefig(stem.with_suffix("." + fmt), dpi=175 if fmt == "png" else 600,
                    bbox_inches="tight", facecolor="white")
    plt.close(fig)


def style() -> None:
    sns.set_theme(style="white", context="paper")
    plt.rcParams.update({"svg.fonttype": "none", "pdf.fonttype": 42, "font.family": "DejaVu Sans"})


def save(fig, path):
    save_fig(fig, path, FORMATS)


def grid(data, index, order, value, label, path, signed=True):
    values = data.pivot(index=index, columns="Microstate", values=value).loc[order, STATES]
    probs = data.pivot(index=index, columns="Microstate", values="p_corrected").loc[order, STATES]
    labels = np.array([[f"{v:.3f}{star(p)}" for v, p in zip(vrow, prow)]
                       for vrow, prow in zip(values.values, probs.values)])
    fig, ax = plt.subplots(figsize=(10, 4.5), layout="constrained")
    sns.heatmap(values, annot=labels, fmt="", cmap="BrBG_r" if signed else "Blues",
                center=0 if signed else None, linewidths=1, ax=ax)
    ax.set(title=label, ylabel="")
    ax.tick_params(axis="y", rotation=0)
    save(fig, path)
