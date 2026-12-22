"""Figure 3A. Transition probabilities, pain versus control."""

from config import PROJECT, K
from heatmap_style import Figure, label, pairs, read, states


def draw(fig):
    data = read("NHST_transition_probability_stats_pooled_k5")
    fig.header(
        0,
        40,
        "Microstate transition probability differences between pain and control conditions",
        25.5,
    )
    for i, pair in enumerate(pairs):
        rows = data[data.Comparison == pair]
        matrix = rows.pivot(index="From", columns="To", values=["t_value", "p_corrected"])
        t = matrix["t_value"].loc[states, states].to_numpy()
        q = matrix["p_corrected"].loc[states, states].to_numpy()
        fig.matrix(
            i,
            65 + 295 * i,
            114,
            49,
            49,
            label(pair),
            states,
            t,
            q,
            16.5,
            21.5,
            17,
            (28, "From") if i == 0 else None,
            i == 0,
        )
    fig.bar(1224, 129, 215, 21, 16)


if __name__ == "__main__" and (K != 5 or PROJECT):
    from plotting import draw as flexible_heatmap

    flexible_heatmap(temporal=False, gee=False, include_boxes=False)
elif __name__ == "__main__":
    fig = Figure(3, 1330, 1270)
    draw(fig)
    fig.save("A")
