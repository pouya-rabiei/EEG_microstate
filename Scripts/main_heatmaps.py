"""Save all four panels and the two combined manuscript figures."""
from heatmap_style import Figure
import transition_heatmap
import transition_gee_heatmap
import temporal_heatmap
import temporal_gee_heatmap


def export(dimensions, first, second):
    figure = Figure(*dimensions)
    for letter, panel in [("A", first), ("B", second)]:
        single = Figure(*dimensions)
        panel.draw(single)
        single.save(letter)
        panel.draw(figure)
    figure.save()


if __name__ == "__main__":
    export((3, 1330, 1270), transition_heatmap, transition_gee_heatmap)
    export((4, 1600, 900), temporal_heatmap, temporal_gee_heatmap)
