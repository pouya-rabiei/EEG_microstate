"""Shared SVG styling for the four heatmap panels."""

import matplotlib as mpl
import numpy as np
import pandas as pd
from lxml import etree as et
from matplotlib.colors import to_hex

from config import FIG
from config import RESULTS as data

out = FIG / "Main_SVG"
out.mkdir(exist_ok=True)
ns = "http://www.w3.org/2000/svg"
states = list("ABCDE")
pain = ["eOP", "nCBP", "CBPCE", "CBPOE"]
pairs = [p + "_vs_" + p + "-MC" for p in pain]
contrasts = [b + "_minus_" + a + "_difference" for i, a in enumerate(pain) for b in pain[i + 1 :]]


def label(x):
    return (
        x.replace("CBPCE", "CBPEC")
        .replace("CBPOE", "CBPEO")
        .replace("_vs_", " vs ")
        .replace("_minus_", " − ")
        .replace("_difference", "")
    )


metrics = ["GEV (proportion)", "Mean Duration (ms)", "Occurrence (per s)", "Time Coverage (%)"]
names = ["GEV", "Mean duration", "Occurrence", "Time coverage"]


class Figure:
    def __init__(self, n, w, h):
        self.n = n
        self.root = et.Element(
            "{" + ns + "}svg", nsmap={None: ns}, width=str(w), height=str(h), viewBox=f"0 0 {w} {h}"
        )
        self.defs = et.SubElement(self.root, "defs")
        self.cmap = mpl.colormaps["RdBu_r" if n == 3 else "BrBG_r"]
        self.rect(self.root, 0, 0, w, h, "white")

    def group(self, parent, key):
        return et.SubElement(parent, "g", id=key)

    def rect(self, parent, x, y, w, h, color, stroke="none", lw=0):
        return et.SubElement(
            parent,
            "rect",
            {
                "x": str(x),
                "y": str(y),
                "width": str(w),
                "height": str(h),
                "fill": color,
                "stroke": stroke,
                "stroke-width": str(lw),
            },
        )

    def text(self, parent, x, y, txt, fs=17, bold=False, co="#222222", angle=0, anchor="middle"):
        tag = et.SubElement(
            parent,
            "text",
            {
                "x": str(x),
                "y": str(round(y + 0.345 * fs, 3)),
                "font-family": "Arial, Helvetica, sans-serif",
                "font-size": str(fs),
                "font-weight": "700" if bold else "400",
                "fill": co,
                "text-anchor": anchor,
            },
        )
        if angle:
            tag.set("transform", f"rotate({angle} {x} {y})")
        tag.text = txt
        return tag

    def header(self, panel, y, title, fs):
        self.part = "AB"[panel]
        self.panel = self.group(self.root, "Panel-" + self.part)
        self.limit = 4 if panel else 6
        self.text(self.panel, 40, y, "(" + self.part + ")", 30, True, "black")
        self.text(self.panel, float(self.root.get("width")) / 2, y, title, fs, True)

    def bar(self, x, y, h, w, fs):
        g = self.group(self.panel, "Scale-" + self.part)
        key = "scaleGradient" + self.part
        grad = et.SubElement(
            self.defs, "linearGradient", id=key, x1="0%", x2="0%", y1="100%", y2="0%"
        )
        for v in np.linspace(0, 1, 101):
            et.SubElement(grad, "stop", {"offset": f"{v:.2f}", "stop-color": to_hex(self.cmap(v))})
        self.rect(g, x, y, w, h, "url(#" + key + ")")
        limit = self.limit
        for v in range(-limit, limit + 1, 2 if limit == 6 else 1):
            ty = y + h * (1 - v / limit) / 2
            self.rect(g, x + w, ty - 0.6, 5, 1.2, "#222")
            self.text(g, x + w + 9, ty, str(v).replace("-", "−"), fs, anchor="start")
        self.text(
            g,
            x + w + 54,
            y + h / 2,
            "t statistic" if self.part == "A" else "Signed GEE z statistic",
            fs + 2,
            angle=-90,
        )

    def matrix(
        self, idx, x, y, cw, ch, title, ys, arr, q, number, titlefs, tickfs, ylab=None, showy=True
    ):
        g = self.group(self.panel, f"map-{self.part}-{idx + 1}")
        h = len(ys) * ch
        self.text(g, x + cw * 2.5, y - 19, title, titlefs, True)
        for j, state in enumerate(states):
            self.text(g, x + cw * (j + 0.5), y + h + 13, state, tickfs, True)
        self.text(g, x + cw * 2.5, y + h + 37, "To" if self.n == 3 else "Microstate", tickfs + 1)
        if ylab:
            self.text(g, ylab[0], y + h / 2, ylab[1], tickfs + 1, angle=-90)
        edge = self.group(g, f"cells-{self.part}-{idx + 1}")
        for i, row in enumerate(ys):
            if showy:
                self.text(g, x - 9, y + ch * (i + 0.5), row, tickfs, self.n == 3, anchor="end")
            for j, s in enumerate(states):
                box = self.group(edge, f"cell-{self.part}-{idx + 1}-{i + 1}-{s}")
                v = arr[i, j]
                p = q[i, j]
                a, b = x + j * cw, y + i * ch
                if not np.isfinite(v):
                    assert self.n == 3 and i == j
                    self.rect(box, a, b, cw, ch, "#e9e9e9", "white", 0.95)
                    self.text(box, a + cw / 2, b + ch / 2, "—", number, False, "#838383")
                    continue
                assert 0 <= p <= 1
                rgb = self.cmap(float(np.clip(0.5 + 0.5 * v / self.limit, 0, 1)))[:3]
                lin = [u / 12.92 if u <= 0.04045 else ((u + 0.055) / 1.055) ** 2.4 for u in rgb]
                lum = np.dot(lin, [0.2126, 0.7152, 0.0722])
                fg = "#ffffff" if lum < 0.179 else "#000000"
                self.rect(box, a, b, cw, ch, to_hex(rgb), "white", 0.95)
                sig = "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else ""
                val = f"{abs(v):.2f}"
                self.text(box, a + cw / 2, b + ch * 0.52, val, number - 1, True, fg)
                if sig:
                    self.text(
                        box,
                        a + cw - 4,
                        b + ch * 0.20 + (2.6 if ch < 55 else 1.6),
                        sig,
                        number * 1.18,
                        True,
                        fg,
                        anchor="end",
                    )
        for (i, j), p in np.ndenumerate(q):
            if p < 0.05:
                self.rect(
                    g,
                    x + j * cw + 0.45,
                    y + i * ch + 0.45,
                    cw - 0.9,
                    ch - 0.9,
                    "none",
                    "#101010",
                    2.0,
                )

    def save(self, panel=""):
        if panel:
            # Crop the standalone SVG to the same panel bounds as the manuscript.
            top, bottom = {3: (421, 1270), 4: (420, 900)}[self.n]
            y, height = (0, top) if panel == "A" else (top, bottom - top)
            self.root.set("viewBox", f"0 {y} {self.root.get('width')} {height}")
            self.root.set("height", str(height))
        path = out / f"Fig{self.n}{panel}.svg"
        et.ElementTree(self.root).write(
            str(path), encoding="UTF-8", xml_declaration=True, pretty_print=True
        )
        print(path)


def read(name):
    return pd.read_csv(data / (name + ".csv"))
