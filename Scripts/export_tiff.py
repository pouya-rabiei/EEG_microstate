"""Render the editable main heatmaps at 600 dpi when Inkscape is installed."""

import os
import shutil
import subprocess
from pathlib import Path

from config import FIG, K
from PIL import Image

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
