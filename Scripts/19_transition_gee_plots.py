"""Figure 3B. GEE contrasts for transition probabilities."""

from config import PROJECT, K
from heatmap_style import Figure, contrasts, label, read, states


def draw(fig):
    data = read("GEE_transition_across_pair_difference_contrasts")
    fig.header(1, 462, "Across-pain-type differences in microstate transition probabilities", 25.5)
    for i, contrast in enumerate(contrasts):
        rows = data[data.Contrast == contrast]
        matrix = rows.pivot(index="From", columns="To", values=["z_value", "p_FDR_within20"])
        z = matrix["z_value"].loc[states, states].to_numpy()
        q = matrix["p_FDR_within20"].loc[states, states].to_numpy()
        x = 404 * (i % 3)
        fig.matrix(
            i,
            70 + x,
            527 + 390 * (i // 3),
            58,
            58,
            label(contrast),
            states,
            z,
            q,
            18.6,
            22,
            17,
            (24 + x, "From"),
        )
    fig.bar(1212, 601, 505, 23, 18)


if __name__ == "__main__" and (K != 5 or PROJECT):
    from plotting import draw as flexible_heatmap

    flexible_heatmap(temporal=False, gee=True, include_boxes=False)
elif __name__ == "__main__":
    fig = Figure(3, 1330, 1270)
    draw(fig)
    fig.save("B")
