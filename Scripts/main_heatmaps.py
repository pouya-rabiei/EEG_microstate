"""Save all four panels and the two combined manuscript figures."""

import temporal_gee_heatmap
import temporal_heatmap
import transition_gee_heatmap
import transition_heatmap
from config import K
from heatmap_style import Figure


def export(dimensions, first, second):
    figure = Figure(*dimensions)
    for letter, panel in [("A", first), ("B", second)]:
        single = Figure(*dimensions)
        panel.draw(single)
        single.save(letter)
        panel.draw(figure)
    figure.save()


if __name__ == "__main__" and K != 5:
    # The published two-panel layout has fixed coordinates for five columns.
    from dataset_plots import draw

    for temporal in [False, True]:
        for gee in [False, True]:
            draw(temporal, gee, include_boxes=False)
elif __name__ == "__main__":
    export((3, 1330, 1270), transition_heatmap, transition_gee_heatmap)
    export((4, 1600, 900), temporal_heatmap, temporal_gee_heatmap)
