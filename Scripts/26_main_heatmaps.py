"""Save all four panels and the two combined manuscript figures."""

from importlib import import_module

from config import K
from heatmap_style import Figure


def render_tiffs():

    import os
    import shutil
    import subprocess
    from pathlib import Path

    from PIL import Image

    from config import FIG

    ink = shutil.which("inkscape.com") or shutil.which("inkscape")
    if not ink and Path(r"C:\Program Files\Inkscape\bin\inkscape.com").exists():
        ink = r"C:\Program Files\Inkscape\bin\inkscape.com"
    if K == 5 and os.getenv("EEG_EXPORT_TIFF", "1") == "1":
        if not ink:
            print("Inkscape unavailable. Figures 3 and 4 are saved as SVG only.")
        else:
            dest = FIG / "Main_TIFF"
            dest.mkdir(exist_ok=True)
            for stem in ("Fig3", "Fig4"):
                png = dest / (stem + ".png")
                svg = FIG / "Main_SVG" / (stem + ".svg")
                subprocess.run(
                    [
                        ink,
                        str(svg),
                        f"--export-filename={png}",
                        "--export-width=4320",
                        "--export-background=white",
                    ],
                    check=True,
                )
                with Image.open(png) as im:
                    im.convert("RGB").save(
                        png.with_suffix(".tiff"), compression="tiff_lzw", dpi=(600, 600)
                    )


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
    from plotting import draw

    for temporal in [False, True]:
        for gee in [False, True]:
            draw(temporal, gee, include_boxes=False)
elif __name__ == "__main__":
    export(
        (3, 1330, 1270),
        import_module("Scripts.15_transition_plots"),
        import_module("Scripts.19_transition_gee_plots"),
    )
    export(
        (4, 1600, 900),
        import_module("Scripts.17_temporal_plots"),
        import_module("Scripts.21_temporal_gee_plots"),
    )

    render_tiffs()
