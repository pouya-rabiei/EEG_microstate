"""Regenerate the pooled and group topographies with the corresponding TANOVA results."""

import os

import matplotlib

matplotlib.use("Agg")
from io import BytesIO

import contourpy
import joblib
import matplotlib as mpl
import matplotlib.pyplot as plt
import mne
import numpy as np
import pandas as pd
from lxml import etree as et
from matplotlib.colors import to_hex
from matplotlib.lines import Line2D
from matplotlib.path import Path

from config import RESULTS, RUN_DIR, STATES, K
from config import ROOT as root

ns = "{http://www.w3.org/2000/svg}"


def export_maps(fig, root, groups, letters):
    target = root / "Figures" / "Main_SVG"
    target.mkdir(exist_ok=True)
    mpl.rcParams.update({"svg.fonttype": "none", "svg.hashsalt": "EEGk5"})
    for i, ax in enumerate(fig.axes):
        group = groups[i // len(letters)].replace("CBPCE", "CBPEC").replace("CBPOE", "CBPEO")
        ax.set_gid("Map-" + group + "-" + letters[i % len(letters)])
    buf = BytesIO()
    fig.savefig(buf, format="svg", dpi=90)
    svg = et.fromstring(buf.getvalue())
    for ax in fig.axes:
        obj = svg.find(".//" + ns + "g[@id='%s']" % ax.get_gid())
        img = obj.find(".//" + ns + "image")
        parent = img.getparent()
        layer = et.Element(ns + "g", id="Field-" + ax.get_gid())
        if "clip-path" in img.attrib:
            layer.set("clip-path", img.get("clip-path"))
        assert layer.get("clip-path") or parent.get("clip-path")
        parent.replace(img, layer)
        im = ax.images[0]
        z = np.ma.asarray(im.norm(im.get_array())).filled(np.nan)
        x0, x1, y0, y1 = im.get_extent()
        xy = im.get_transform().transform([(x0, y0), (x1, y1)]) * 72 / fig.dpi
        left, right = xy[:, 0]
        bottom, top = fig.get_figheight() * 72 - xy[:, 1]
        if im.origin == "upper":
            z = z[::-1]
        z = z[::2, ::2]
        ny, nx = z.shape
        cg = contourpy.contour_generator(
            x=np.linspace(left, right, nx),
            y=np.linspace(top, bottom, ny),
            z=np.flipud(z),
            fill_type="OuterOffset",
        )
        n = im.cmap.N
        base = int(np.clip(np.floor(np.nanmin(z) * n), 0, n - 1))
        end = int(np.clip(np.floor(np.nanmax(z) * n), 0, n - 1))
        for k in range(base, end + 1):
            paths, offsets = cg.filled(-100 if k == base else k / n, 100)
            segments = []
            for arr, offset in zip(paths, offsets):
                for a, b in zip(offset[:-1], offset[1:]):
                    p = Path(arr[a:b])
                    p.simplify_threshold = 0.026
                    line = p.cleaned(simplify=True).vertices[:-1]
                    if len(line) >= 3:
                        segments.append("M" + " ".join("%.3f,%.3f" % (u, v) for u, v in line) + "Z")
            if segments:
                et.SubElement(
                    layer,
                    ns + "path",
                    {"fill": to_hex(im.cmap(k)), "fill-rule": "evenodd", "d": "".join(segments)},
                )
    assert not svg.findall(".//" + ns + "image")
    dst = target / "Fig2.svg"
    et.ElementTree(svg).write(str(dst), encoding="UTF-8", xml_declaration=True)
    print(dst, dst.stat().st_size)


out = root / "Figures" / "Main_TIFF"
out.mkdir(parents=True, exist_ok=True)
run = RUN_DIR
d = RESULTS
p = run / "microstate_pooled"
ref = joblib.load(p / f"pooled_model_k{K}_final.joblib")
states = ref.cluster_centers_
letters = STATES
match = pd.read_csv(d / f"group_k{K}_pycrostates_matching.csv")
filename = f"TANOVA_independent_subject_k{K}_GMD_results.csv"
t = pd.read_csv(d / filename)
t = t.set_index(["Group1", "Microstate"], verify_integrity=True)
groups = ["Pooled", "eOP", "eOP-MC", "nCBP", "nCBP-MC", "CBPCE", "CBPCE-MC", "CBPOE", "CBPOE-MC"]
folders = ["pooled", "eOP", "eOP-MC", "ncbp", "ncbpmc", "cbp", "cbpmc", "cbpoe", "cbpoemc"]
plt.rcParams.update(
    {"font.family": ["Arial", "DejaVu Sans"], "pdf.fonttype": 42, "savefig.facecolor": "white"}
)
W, H = 7.2 + (K - 5) * 1.055, 10.94
fig = plt.figure(figsize=(W, H), dpi=150)
ink = "#112135"


def text(x, y, s, size=8.6, weight="normal", ha="center", color=ink):
    return fig.text(
        x / W, 1 - y / H, s, fontsize=size, weight=weight, ha=ha, va="center", color=color
    )


def rule(y):
    fig.add_artist(
        Line2D([0.012, 0.988], [1 - y / H] * 2, transform=fig.transFigure, lw=0.48, color="#c9d2d9")
    )


xx = [1.535 + j * 1.055 for j in range(K)]
text(W / 2, 0.139, "Microstate topographies", 11.8, "bold")
for x, letter in zip(xx, letters):
    text(x, 0.394, letter, 9.6, "bold")
text(W - 0.48, 0.394, "GEV (%)", 8.7, "bold")
centers = [0.916] + [2.00 + 2.35 * i + 0.91 * j for i in range(4) for j in range(2)]
rule(1.455)
for b in range(3):
    rule(3.84 + b * 2.35)
for i, (name, folder, y) in enumerate(zip(groups, folders, centers)):
    if not i:
        maps = states
        gev = pd.read_csv(p / "pooled_GEV_elbow_selection_table.csv")
    else:
        prefix = name if name.startswith("eOP") else name.lower().replace("-", "_")
        maps = np.load(d / f"{prefix}_k{K}_common_channels.npy")
        order = (
            match.loc[match.Group == name]
            .set_index("Microstate")
            .loc[letters, "Original_cluster"]
            .to_numpy()
        )
        assert sorted(order) == list(range(K))
        maps = maps[order]
        maps *= np.sign(np.sum(maps * states, axis=1))[:, None]
        gev = pd.read_csv(run / f"microstate_{folder}" / "group_GEV_elbow_selection_table.csv")
    label = name.replace("CBPCE", "CBPEC").replace("CBPOE", "CBPEO")
    text(0.981, y, label, 8.35, "bold", ha="right")
    text(W - 0.48, y, f"{100 * gev.loc[gev.k == K, 'GEV'].item():.2f}", 8.55, "bold")
    for j, x in enumerate(xx):
        size = 0.89
        ax = fig.add_axes([(x - size / 2) / W, 1 - (y + size / 2) / H, size / W, size / H])
        mne.viz.plot_topomap(
            maps[j], ref.info, axes=ax, sensors=False, contours=0, res=384, show=False
        )
        if i and i % 2 == 0:
            a = t.loc[(groups[i - 1], letters[j])]
            assert a.Group2 == name
            for row, line in enumerate(
                [
                    f"GMD = {a.GMD_obs:.3f}",
                    f"r = {a.r_obs:.4f}",
                    f"p-FDR = {a.p_FDR_within_comparison:.3f}",
                ]
            ):
                text(x, y + 0.522 + row * 0.152, line, 7.65)
if os.getenv("EEG_EXPORT_SVG", "1") == "1":
    export_maps(fig, root, groups, letters)
if os.getenv("EEG_EXPORT_TIFF", "1") == "1":
    fig.savefig(out / "Fig2.tiff", dpi=600, pil_kwargs={"compression": "tiff_lzw"})
    fig.savefig(out / "Fig2.pdf", dpi=600)
    fig.savefig(out / "Fig2.png", dpi=210)
plt.close(fig)
