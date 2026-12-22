"""Figure 4A. Temporal outcomes, pain versus control."""

from config import PROJECT, K
from heatmap_style import Figure, label, metrics, pairs, read, states


def draw(fig):
    data = read("NHST_temporal_posthoc")
    fig.header(0, 32, "Temporal microstate differences between pain and matched control", 24.5)
    labels = ["GEV", "Mean duration (ms)", "Occurrence (/s)", "Time coverage (%)"]
    for i, pair in enumerate(pairs):
        rows = data[data.Comparison == pair]
        matrix = rows.pivot(index="Metric", columns="Microstate", values=["t_value", "p_corrected"])
        t = matrix["t_value"].loc[metrics, states].to_numpy()
        q = matrix["p_corrected"].loc[metrics, states].to_numpy()
        fig.matrix(
            i,
            187 + 335 * i,
            89,
            60,
            62,
            label(pair),
            labels,
            t,
            q,
            19,
            22,
            16.3,
            (18, "Temporal metric") if i == 0 else None,
            i == 0,
        )
    fig.bar(1511, 95, 236, 20, 17)


if __name__ == "__main__" and (K != 5 or PROJECT):
    from plotting import draw as flexible_heatmap

    flexible_heatmap(temporal=True, gee=False, include_boxes=False)
elif __name__ == "__main__":
    fig = Figure(4, 1600, 900)
    draw(fig)
    fig.save("A")
