"""Figure 4B. GEE contrasts for log-transformed temporal outcomes."""

from config import PROJECT, K
from heatmap_style import Figure, contrasts, label, metrics, names, read, states


def draw(fig):
    data = read("GEE_temporal_across_pair_difference_contrasts")
    data = data[data.Scale == "Log"]
    fig.header(1, 452, "Across-pain-type differences in temporal microstate metrics", 24.5)
    labels = [label(c) for c in contrasts]
    for i, metric in enumerate(metrics):
        rows = data[data.Metric == metric]
        matrix = rows.pivot(
            index="Contrast", columns="Microstate", values=["z_value", "p_corrected"]
        )
        z = matrix["z_value"].loc[contrasts, states].to_numpy()
        q = matrix["p_corrected"].loc[contrasts, states].to_numpy()
        fig.matrix(
            i,
            187 + 335 * i,
            531,
            60,
            50,
            names[i],
            labels,
            z,
            q,
            19,
            22,
            16.3,
            (18, "Difference-of-differences contrast") if i == 0 else None,
            i == 0,
        )
    fig.bar(1511, 537, 288, 20, 17)


if __name__ == "__main__" and (K != 5 or PROJECT):
    from plotting import draw as flexible_heatmap

    flexible_heatmap(temporal=True, gee=True, include_boxes=False)
elif __name__ == "__main__":
    fig = Figure(4, 1600, 900)
    draw(fig)
    fig.save("B")
