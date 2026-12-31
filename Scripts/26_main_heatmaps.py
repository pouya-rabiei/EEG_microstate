"""Figure 3. Save the transition permutation and GEE heatmaps together and separately."""

import os
import shutil
import subprocess
from importlib import import_module
from pathlib import Path

from PIL import Image

from config import FIG, K
from functions.heatmap_style import Figure


def render_tiff():
    ink = shutil.which("inkscape.com") or shutil.which("inkscape")
    if not ink and Path(r"C:\Program Files\Inkscape\bin\inkscape.com").exists():
        ink = r"C:\Program Files\Inkscape\bin\inkscape.com"
    if not ink:
        print("Inkscape unavailable. Figure 3 is saved as SVG only.")
        return
    dest = FIG / "Main_TIFF"
    dest.mkdir(exist_ok=True)
    png = dest / "Fig3.png"
    subprocess.run([ink, str(FIG / "Main_SVG/Fig3.svg"), f"--export-filename={png}",
                    "--export-width=4320", "--export-background=white"], check=True)
    with Image.open(png) as im:
        im.convert("RGB").save(png.with_suffix(".tiff"), compression="tiff_lzw", dpi=(600, 600))


def main():
    if K != 5:
        from functions.plotting import transition_heatmap

        transition_heatmap(gee=False)
        transition_heatmap(gee=True)
        return
    figure = Figure(3, 1330, 1270)
    for letter, module in [("A", "15_transition_plots"), ("B", "19_transition_gee_plots")]:
        panel = import_module("Scripts." + module)
        single = Figure(3, 1330, 1270)
        panel.draw(single)
        single.save(letter)
        panel.draw(figure)
    figure.save()
    if os.getenv("EEG_EXPORT_TIFF", "1") == "1":
        render_tiff()


if __name__ == "__main__":
    main()
