"""Shared estimates and styling for the temporal figures."""

import os
from itertools import cycle

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import NullLocator, MaxNLocator
from PIL import Image

from config import FIG, METRICS, PAIRS, PROJECT, RESULTS, STATES
from functions.records import samples, temporal

BLUE = "#184FA3"
GRAY = "#465567"
COLORS = [BLUE, "#C05A00", "#087F69", "#7351AB", "#B52B62", "#35798F"]
MARKERS = ["o", "s", "^", "D", "v", "P"]
LABELS = ["GEV (proportion)", "Mean duration (ms)", "Occurrence (per s)", "Time coverage (%)"]


def display(name):
    return name if PROJECT else {"CBPCE": "CBPEC", "CBPOE": "CBPEO"}.get(name, name)


def new_figure(height):
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
        "svg.fonttype": "none", "pdf.fonttype": 42, "axes.spines.top": False,
        "axes.spines.right": False, "axes.edgecolor": GRAY, "axes.linewidth": .78,
        "text.color": "#141D28", "axes.labelcolor": "#141D28",
        "xtick.color": "#141D28", "ytick.color": "#141D28",
    })
    return plt.figure(figsize=(8.55, height), facecolor="white")


def save(fig, name):
    for ext in ("svg", "pdf", "png", "tiff"):
        if ext == "tiff" and os.getenv("EEG_EXPORT_TIFF", "1") != "1":
            continue
        folder = FIG / ("Main_" + ext.upper())
        folder.mkdir(exist_ok=True)
        path = folder / f"{name}.{ext}"
        if ext == "tiff":
            fig.set_dpi(600)
            fig.canvas.draw()
            image = Image.fromarray(np.asarray(fig.canvas.buffer_rgba())).convert("RGB")
            image.save(path, dpi=(600, 600), compression="tiff_lzw")
        else:
            fig.savefig(path, dpi=200)
    plt.close(fig)


def intervals(paired_only=False):
    """Resample whole recordings, keeping each paired participant together."""
    measurements = temporal().set_index(["Group", "subject", "Microstate"])[METRICS].unstack()
    tests = pd.read_csv(RESULTS / "NHST_temporal_posthoc.csv", dtype={"Microstate": str},
                        keep_default_na=False).set_index(["Comparison", "Metric", "Microstate"])
    for i, (pain, control, title, paired) in enumerate(PAIRS):
        if paired_only and not paired:
            continue
        rng = np.random.default_rng(20261219 + i)
        rows = []
        for j, metric in enumerate(METRICS):
            a, b = samples(measurements[metric][STATES], pain, control, paired)
            if j == 0:
                ix = rng.integers(len(a), size=(10000, len(a)))
                iy = ix if paired else rng.integers(len(b), size=(10000, len(b)))
            means = a[ix].mean(axis=1) - b[iy].mean(axis=1)
            low, high = np.quantile(means, [.025, .975], axis=0)
            for s, state in enumerate(STATES):
                test = tests.loc[(f"{pain}_vs_{control}", metric, state)]
                diff = a[:, s].mean() - b[:, s].mean()
                if not np.isclose(diff, test.mean_diff_pain_minus_control):
                    raise ValueError("Measurements have changed. Repeat step 16 before plotting.")
                rows.append([metric, state, diff, low[s], high[s], test.p_corrected, a[:, s], b[:, s]])
        table = pd.DataFrame(rows, columns=["Metric", "Microstate", "estimate", "low", "high",
                                            "p_corrected", "pain", "control"])
        count = f"{len(a)} pairs" if paired else f"n = {len(a) + len(b)}"
        label = title if PROJECT else display(pain)
        yield i, f"{label} ({count})", table.set_index(["Metric", "Microstate"])


def forest(series, title, ticks, bounds, ratio=False):
    """Plot one row of four outcomes with a shared comparison legend."""
    n = len(series)
    height = max(5.15, 2 + len(STATES) * max(4, n) * .135)
    fig = new_figure(height)
    fig.text(.52, .957, title, ha="center", weight="bold", fontsize=12)
    labels = ["GEV", "Mean duration", "Occurrence", "Time coverage"] if ratio else LABELS[:3] + ["Time coverage (pp)"]
    styles = list(zip(series, cycle(COLORS), cycle(MARKERS)))
    legend = [Line2D([], [], color=c, marker=m, ms=5.5, lw=1.3, label=name)
              for (name, _), c, m in styles]
    significance = [Line2D([], [], marker="o", color=GRAY, ls="none", ms=5.1, mfc=fill,
                           mew=1.1, label="FDR-adjusted p " + text)
                    for fill, text in [(GRAY, "< 0.05"), ("white", "≥ 0.05")]]
    combined_legend = ratio and not PROJECT and n == 6
    if combined_legend:
        legend = [legend[i] for i in [0, 3, 1, 4, 2, 5]] + significance
    else:
        fig.legend(handles=significance, loc="lower center", ncol=2, frameon=False, fontsize=9)
    cols = 2 if PROJECT else 4
    rows = (len(legend) + cols - 1) // cols
    bottom = (.42 + .20 * rows + (0 if combined_legend else .38)) / height
    fig.legend(handles=legend, loc="lower center", ncol=cols, frameon=False, fontsize=9,
               handletextpad=.45, handlelength=1.6, bbox_to_anchor=(.52, 0 if combined_legend else .23 / height))

    for j, metric in enumerate(METRICS):
        left = .074 + j * .232
        ax = fig.add_axes([left, bottom, .202, .888 - bottom])
        fig.text(left - .012, .904, "ABCD"[j], weight="bold", fontsize=12)
        if ratio:
            fig.text(left + .101, .904, labels[j], ha="center", weight="bold", fontsize=10)
            ax.set_xscale("log")
            ax.xaxis.set_minor_locator(NullLocator())
        else:
            ax.set_xlabel(labels[j], fontsize=9.5)
        ax.set_ylim(len(STATES) - .5, -.5)
        ax.set_yticks(range(len(STATES)), labels=STATES if j == 0 else [""] * len(STATES))
        ax.tick_params(axis="x", labelsize=8.4, length=3, pad=3)
        ax.tick_params(axis="y", length=0, pad=5)
        if j == 0:
            ax.set_ylabel("Microstate", fontsize=10)
        for s in range(0, len(STATES), 2):
            ax.axhspan(s-.5, s+.5, color="#F1F3F6", lw=0)
        ax.axvline(1 if ratio else 0, color="#7D8790", lw=.95, ls=(0, (2.5, 2)))
        for k, ((_, data), color, marker) in enumerate(styles):
            for i, state in enumerate(STATES):
                row = data.loc[(metric, state)]
                y = i + (k - (n - 1) / 2) * .84 / n
                sig = row.p_corrected < .05
                ax.plot([row.low, row.high], [y, y], color=color, lw=1.65 if sig else 1.05,
                        solid_capstyle="butt")
                ax.plot(row.estimate, y, marker=marker, color=color, ms=5 if sig else 4.6,
                        mfc=color if sig else "white", mew=1.1)
        # Keep the manuscript scales if all estimates and intervals fit.
        lo, hi = ax.dataLim.intervalx
        if not PROJECT and bounds[j][0] < lo and hi < bounds[j][1]:
            ax.set_xlim(bounds[j])
            positions = ticks[j]
        elif ratio:
            positions = np.geomspace(*ax.get_xlim(), 4)
            positions[np.argmin(abs(positions - 1))] = 1
        else:
            ax.xaxis.set_major_locator(MaxNLocator(4))
            continue
        ax.set_xticks(positions, labels=[f"{v:.3g}".replace("-", "−") for v in positions])
    return fig
