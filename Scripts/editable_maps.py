"""Use nested vector contours from MNE's interpolated arrays for each scalp field."""

from io import BytesIO

import contourpy
import matplotlib as mpl
import numpy as np
from lxml import etree as et
from matplotlib.colors import to_hex
from matplotlib.path import Path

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
