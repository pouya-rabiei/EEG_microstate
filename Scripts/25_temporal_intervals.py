"""Figure 5. Paired observations and individual changes in temporal metrics."""

import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

from config import METRICS, OPTIONS, PAIRS, PROJECT, STATES
from functions.temporal_plots import BLUE, GRAY, LABELS, intervals, new_figure, save

# Match the same scale across all states within each outcome.
LEVELS = [(0, .50), (50, 115), (0, 6.2), (0, 60)]
TICKS = [[0, .1, .2, .3, .4, .5], [50, 65, 80, 95, 110], [0, 1.5, 3, 4.5, 6], [0, 15, 30, 45, 60]]
CHANGES = [(-.20, .30), (-23, 44), (-2.3, 2.3), (-17, 26)]
CHANGE_TICKS = [[-.15, 0, .15, .3], [-20, 0, 20, 40], [-2, -1, 0, 1, 2], [-15, 0, 15]]


def scale(ax, axis, values, limits, ticks):
    low, high = values.min(), values.max()
    if axis == "x":
        low, high = min(low, 0), max(high, 0)
    if not PROJECT and limits[0] <= low and high <= limits[1]:
        axis_obj = ax.xaxis if axis == "x" else ax.yaxis
        axis_obj.set_ticks(ticks, labels=[f"{n:g}".replace("-", "−") for n in ticks])
    else:
        margin = (high - low) * .09 or 1
        limits = (low - margin, high + margin)
        (ax.xaxis if axis == "x" else ax.yaxis).set_major_locator(MaxNLocator(4))
    ax.set(**{axis + "lim": limits})


def paired_figure(table, states, pain, control):
    height = .72 + 3.64 * len(states)
    fig = new_figure(height)
    title = f"{pain} and {control}" if PROJECT else "Experimental oral pain and pain-free control"
    fig.text(.055, 1 - .35 / height, title, fontsize=13, weight="bold")
    rng = np.random.default_rng(7305)
    for i, state in enumerate(states):
        base = (height - .60 - (i + 1) * 3.64) / height
        def y(inches):
            return base + inches / height

        fig.text(.055, y(3.49), f"Microstate {state}", fontsize=11.8, weight="bold")
        fig.add_artist(Line2D([.216, .967], [y(3.53)] * 2, transform=fig.transFigure,
                              color="#BFC8D0", lw=.8))
        for j, metric in enumerate(METRICS):
            row = table.loc[(metric, state)]
            a, b = row.pain, row.control
            delta = a - b
            x = .059 + j * .239
            mid = x + .095
            fig.text(mid, y(3.11), LABELS[j], fontsize=9.4, ha="center", weight="bold")
            ax = fig.add_axes([x, y(1.57), .19, 1.38 / height])
            ax.set(xlim=(-.32, 1.32), xticks=[0, 1])
            ax.set_xticklabels([control, pain] if PROJECT else ["Control", "Oral pain"], fontsize=8.7)
            ax.tick_params(axis="x", length=0, pad=4)
            ax.tick_params(axis="y", labelsize=8.2, length=2.5, pad=3)
            ax.set_axisbelow(True)
            ax.grid(axis="y", color="#E3E8ED", lw=.55)
            # Use identical jitter at both ends of each participant's line.
            jitter = rng.uniform(-.087, .087, len(a))
            ax.plot(np.stack([jitter, 1 + jitter]), np.stack([b, a]),
                    lw=.55, color="#607990", alpha=.25, zorder=1)
            for side, values in enumerate([b, a]):
                ax.scatter(side + jitter, values, s=7.5, color="#59738D", edgecolors="none",
                           alpha=.60, zorder=2)
            ax.plot([0, 1], [b.mean(), a.mean()], color=BLUE, lw=2.1, marker="o",
                    ms=6.2, mec="white", mew=.85, zorder=3)
            rows = table.loc[metric].loc[states]
            values = np.concatenate([*rows.pain, *rows.control])
            scale(ax, "y", values, LEVELS[j], TICKS[j])

            dx = fig.add_axes([x, y(.77), .19, .45 / height])
            dx.set(ylim=(-.04, 1.05), yticks=[], facecolor="#F3F6F9")
            dx.spines["left"].set_visible(False)
            dx.tick_params(axis="x", labelsize=7.8, length=2.2, pad=2)
            dx.axvline(0, color="#687786", lw=.95, ls=(0, (2, 2)))
            dx.scatter(delta, rng.uniform(.39, .96, len(delta)), s=7, color="#607B94",
                       edgecolors="none", alpha=.60)
            dx.plot([row.low, row.high], [.155, .155], color=BLUE, lw=2, marker="|", ms=6)
            dx.plot(row.estimate, .155, color=BLUE, marker="o", ms=5.2, mec="white", mew=.6)
            scale(dx, "x", np.concatenate((rows.pain - rows.control).to_list()), CHANGES[j], CHANGE_TICKS[j])

            digits = 3 if j == 0 else 2
            units = ["", " ms", "/s", " pp"][j]
            stars = "*" * sum(row.p_corrected < alpha for alpha in [.05, .01, .001])
            change = f"Change  {row.estimate:+.{digits}f}{units}{stars}"
            ci = f"95% CI  {row.low:.{digits}f} to {row.high:.{digits}f}"
            fig.text(mid, y(.39), change.replace("-", "−"), ha="center", color=BLUE,
                     fontsize=8.8, weight="bold")
            fig.text(mid, y(.16), ci.replace("-", "−"), ha="center", fontsize=8.25, color=GRAY)
    return fig


def main():
    selected = OPTIONS.get("paired_states", STATES) if PROJECT else ["A", "C", "D"]
    states = [s for s in selected if s in STATES]
    if not states:
        raise ValueError("Choose at least one paired state present in the temporal data.")
    for i, _, table in intervals(paired_only=True):
        pain, control = PAIRS[i][:2]
        name = f"Fig5_pair_{i+1}" if PROJECT else "Fig5"
        save(paired_figure(table, states, pain, control), name)


if __name__ == "__main__":
    main()
