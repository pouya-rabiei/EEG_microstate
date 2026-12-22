"""Figure 1. Data-driven overview using original study illustrations and study results."""

import base64
import json
import os
import shutil
import subprocess
from zipfile import ZIP_DEFLATED, ZipFile

import matplotlib as mpl
import numpy as np
import pandas as pd
from lxml import etree as et
from matplotlib.colors import to_hex
from PIL import Image, ImageFont

from config import OUT as B
from config import ROOT as R

A = B / "fig1_assets"
assets = ZipFile(os.environ["EEG_ILLUSTRATIONS"])
data = R / "Results"
out = R / "Figures" / "Figure_1_updated"
out.mkdir(exist_ok=True)
W, H = 2020, 1120
ns = "http://www.w3.org/2000/svg"
xl = "http://www.w3.org/1999/xlink"
svg = et.Element(
    "{" + ns + "}svg",
    nsmap={None: ns, "xlink": xl},
    width=str(W),
    height=str(H),
    viewBox=f"0 0 {W} {H}",
)
navy = "#092a61"
blue = "#095fa4"
dark = "#111923"
line = "#a8c6e0"
red = "#bd2518"
green = "#246a26"
violet = "#703987"
azure = "#005eb1"


def el(p, tag, **attrs):
    return et.SubElement(p, tag, {k.replace("_", "-"): str(v) for k, v in attrs.items()})


def rect(p, x, y, w, h, fc="white", ec="none", sw=0, r=0):
    return el(p, "rect", x=x, y=y, width=w, height=h, rx=r, fill=fc, stroke=ec, stroke_width=sw)


def g(p, key):
    return el(p, "g", id=key)


def stroke(p, x, y, xx, yy, c=line, w=1.8):
    return el(p, "line", x1=x, y1=y, x2=xx, y2=yy, stroke=c, stroke_width=w)


def label(p, x, y, msg, fs=23, bold=False, c=dark, anchor="middle", maxw=None, rotation=None):
    f = ImageFont.truetype(
        "C:/Windows/Fonts/" + ("arialbd.ttf" if bold else "arial.ttf"), round(fs * 10)
    )
    w = f.getlength(str(msg)) / 10
    if maxw and w > maxw:
        print("TEXT CHECK", msg, round(w, 1), maxw)
    tag = el(
        p,
        "text",
        x=x,
        y=round(y + 0.34 * fs, 2),
        font_family="Arial, Helvetica, sans-serif",
        font_size=fs,
        font_weight="700" if bold else "400",
        fill=c,
        text_anchor=anchor,
    )
    tag.text = str(msg)
    if rotation:
        tag.set("transform", f"rotate({rotation} {x} {y})")
    return tag


def picture(p, img, x, y, w, h):
    raw = (
        assets.read(f"ppt/media/image{img}.png")
        if isinstance(img, int)
        else (A / (img + ".png")).read_bytes()
    )
    obj = el(p, "image", x=x, y=y, width=w, height=h, preserveAspectRatio="xMidYMid meet")
    obj.set("{" + xl + "}href", "data:image/png;base64," + base64.b64encode(raw).decode())


def arrow(p, x, y, h=25, c=blue):
    stroke(p, x, y, x, y + h - 6, c, 3.8)
    el(p, "path", d=f"M{x - 9} {y + h - 10} h18 l-9 12Z", fill=c)


def bullet(p, x, y, c=blue):
    el(p, "circle", cx=x, cy=y, r=4.5, fill=c)


rect(svg, 0, 0, W, H)
left = [8, 427, 828, 1293]
width = [407, 389, 453, 719]
a, b, c, d = [x + w / 2 for x, w in zip(left, width)]
panels = []
for i, (x, w, title) in enumerate(
    zip(
        left,
        width,
        ["Included cohorts", "Resting-state EEG", "Microstate analysis", "Main findings (k = 5)"],
    )
):
    part = "ABCD"[i]
    p = g(svg, "Panel-" + part)
    panels.append(p)
    rect(p, x, 9, w, 1102, "white", blue, 2.7, 55)
    stroke(p, x, 103, x + w, 103, blue, 2.7)
    el(p, "circle", cx=x + 53, cy=57, r=33, fill=blue)
    label(p, x + 53, 57, part, 44, True, "white")
    label(p, x + 100, 57, title, [32, 29, 31, 34][i], True, navy, "start", w - 110)
pa, pb, pc, pd_ = panels
# This overview contains study-specific captions. Stop if the source results no longer support them.
counts = pd.read_csv(data / "pooled_input_summary.csv")
assert counts.n_subjects.tolist() == [106, 106, 72, 66, 47, 87, 42, 75]
assert counts.n_maps.sum() == 2348 and counts.n_subjects.sum() == 601
label(pa, a, 137, "601 recordings", 28, True, navy)
label(pa, a, 168, "337 participants", 24, False)
stroke(pa, 27, 192, 396, 192)
for i, (im, tit, condition, col, y) in enumerate(
    [
        (6, "Oral pain", "(eOP)", red, 197),
        (10, "Non-chronic", "back pain (nCBP)", azure, 436),
        (1, "Chronic back pain", "Eyes closed (CBPEC)", green, 660),
        (15, "Chronic back pain", "Eyes open (CBPEO)", violet, 883),
    ]
):
    row = g(pa, "Cohort-" + str(i + 1))
    picture(row, im, a - 122, y + 2, 244, 136)
    if i == 3:
        label(row, a + 6, y + 80, "vs", 20, True)
    xx = 122
    cx = 313
    label(row, xx, y + 152, tit, 22.5, True, col, maxw=226)
    label(row, xx, y + 178, condition, 20.8, True, col, maxw=225)
    label(row, xx, y + 204, f"n = {counts.n_subjects.iloc[2 * i]}", 22, True)
    label(row, cx, y + 152, "Pain-free" if i == 0 else "Matched", 22.5, True)
    label(row, cx, y + 178, "(baseline)" if i == 0 else "control", 21)
    label(row, cx, y + 204, f"n = {counts.n_subjects.iloc[2 * i + 1]}", 22, True)
    if i < 3:
        stroke(pa, 28, [431, 657, 880][i], 395, [431, 657, 880][i])
label(pb, b, 140, "5-minute EEG recordings", 26, True, navy)
for j, (name, txt, asset) in enumerate(
    [("Eyes open", "eOP, CBPEO", 2), ("Eyes closed", "nCBP, CBPEC", 3)]
):
    xx = b - 90 + 180 * j
    picture(pb, asset, xx - 81, 167, 162, 164)
    label(pb, xx, 354, name, 23, True)
    label(pb, xx, 384, txt, 22.5)
label(pb, b, 419, "and their corresponding controls", 22, False, dark, maxw=364)
stroke(pb, 447, 446, 796, 446)
label(pb, b, 480, "EEG preprocessing", 27, True, navy)
for i, l in enumerate(
    [
        "Line noise removal",
        "Bad-channel detection",
        "Average referencing",
        "ICA artifact removal",
        "Bad-channel interpolation",
        "Bad-segment annotation",
    ]
):
    bullet(pb, 465, 522 + 36 * i)
    label(pb, 483, 522 + 36 * i, l, 23.5, False, dark, "start", 317)
screening = pd.read_csv(data / "screening.csv")
assert screening.screened.sum() == 613 and screening.retained.sum() == 601
rect(pb, 447, 732, 349, 106, "#edf5fd", "#a8c6e0", 1.3, 15)
label(pb, b, 761, "12 recordings excluded", 24, True, navy)
label(pb, b, 803, ">10 bad channels per recording", 21.8, maxw=336)
label(pb, b, 877, "Clean continuous EEG", 25, True, navy)
trace = json.loads((A / "trace.json").read_text())
signals = np.array(trace["traces"])
signals = signals - signals.mean(1)[:, None]


def poly(p, x, y, co, w):
    return el(
        p,
        "polyline",
        points=" ".join(f"{u:.2f},{v:.2f}" for u, v in zip(x, y)),
        fill="none",
        stroke=co,
        stroke_width=w,
        stroke_linecap="round",
        stroke_linejoin="round",
    )


for j, s in enumerate(signals):
    poly(
        pb,
        np.linspace(450, 793, len(s)),
        906 + j * 14.5 - s * 12 / np.max(abs(signals)),
        "#203753",
        1.32,
    )
label(pb, b, 1076, "1–40 Hz  •  125 Hz  •  59 electrodes", 21.7, True, navy, maxw=363)


def ctitle(y, s, fs=25):
    label(pc, c, y, s, fs, True, navy, maxw=436)


ctitle(135, "Global field power (GFP) peaks")
gf = np.array(trace["gfp"])
px = np.linspace(853, 1256, len(gf))
py = 239 - 72 * (gf - gf.min()) / (gf.max() - gf.min())
poly(pc, px, py, "#17293d", 2.25)
for pos in trace["peaks"]:
    el(pc, "circle", cx=px[pos], cy=py[pos], r=3.7, fill=red)
ctitle(275, "Topographies at GFP peaks", 23.5)
for j in range(6):
    picture(pc, "peak" + str(j), c - 206 + j * 69, 299, 67, 67)
arrow(pc, c, 373, 22)
ctitle(418, "Cluster each recording separately", 24)
label(pc, c, 448, "Example with four selected maps", 21.6)
for j in range(4):
    picture(pc, "individual" + str(j), c - 177 + j * 90, 468, 84, 84)
arrow(pc, c, 556, 23)
ctitle(608, "Pool maps across all cohorts")
label(pc, c, 640, "2,348 maps from 601 recordings", 22.5, maxw=422)
arrow(pc, c, 663, 23)
ctitle(714, "Five pooled templates")
label(pc, c, 743, "Five pooled templates (k = 5)", 21.5)
for j, state in enumerate("ABCDE"):
    x = c - 166 + j * 83
    label(pc, x, 778, state, 22, True)
    picture(pc, "pooled" + str(j), x - 40, 794, 80, 80)
arrow(pc, c, 880, 21)
ctitle(928, "Backfit to each EEG recording", 24)
palette = ["#0078ae", "#be4b39", "#279364", "#7150a0", "#d09016"]
for start, end, st in trace["runs"]:
    x = 848 + 413 * start / 125
    w = 413 * (end - start) / 125
    rect(pc, x, 953, w, 38, palette[st] if st != -1 else "#dbe1e6", "white", 0.6)
    if st >= 0 and w >= 16:
        label(pc, x + w / 2, 972, "ABCDE"[st], 17, True, "white")
label(pc, c, 1013, "1 s of EEG  •  Gray = unlabeled", 20.5, False, "#40556b")
label(pc, c, 1053, "Temporal metrics and", 24.5, True, navy)
label(pc, c, 1082, "transition probabilities", 24.5, True, navy)


# Numerically verify the directions drawn in the temporal table and transition map.
def read(name):
    return pd.read_csv(data / (name + ".csv"))


t = read("NHST_transition_probability_stats_pooled_k5")
z = read("NHST_temporal_posthoc")
omni = read("NHST_temporal_omnibus")
tan = read("TANOVA_independent_subject_k5_GMD_results")
assert tan.p_FDR_within_comparison.min() > 0.05
for df in [t, z, omni]:
    assert df.loc[df.Design == "Independent", "p_corrected"].min() > 0.05
t = t[t.Design == "Paired"]
z = z[z.Design == "Paired"]
assert (
    len(t) == len(z) == 20
    and t.p_corrected.lt(0.05).sum() == 10
    and z.p_corrected.lt(0.05).sum() == 11
)
assert t.n_Group1.eq(105).all()
tem = read("GEE_temporal_across_pair_difference_contrasts")
trn = read("GEE_transition_across_pair_difference_contrasts")
tem = tem[tem.p_corrected < 0.05]
trn = trn[trn.p_FDR_within20 < 0.05]
assert (
    list(tem.Scale) == ["Log", "Log"]
    and tem.Microstate.eq("A").all()
    and tem.Metric.str.startswith("GEV").all()
)
assert list(tem.exp_beta.round(2)) == [1.40, 1.43]
assert (
    len(trn) == 1
    and trn.Transition.item() == "B_to_E"
    and round(100 * trn.estimate_difference_of_differences.item(), 2) == -3.18
)
label(pd_, d, 142, "Experimental oral pain (eOP)", 30, True, red)
label(
    pd_,
    d,
    179,
    "105 participants with paired pain and pain-free recordings",
    22.5,
    False,
    dark,
    maxw=681,
)
label(pd_, d, 224, "Temporal changes during pain", 25.5, True, navy)
columns = states = "ABCDE"
metrics = ["GEV (proportion)", "Mean Duration (ms)", "Occurrence (per s)", "Time Coverage (%)"]
for j, state in enumerate(states):
    x = 1564 + 94 * j
    label(pd_, x, 261, state, 23.8, True)
    picture(pd_, "pooled" + str(j), x - 38, 276, 76, 76)
for i, met in enumerate(metrics):
    y = 375 + 37 * i
    if i % 2 == 0:
        rect(pd_, 1315, y - 18, 672, 36, "#f1f6fb")
    label(
        pd_,
        1333,
        y,
        ["GEV", "Mean duration", "Occurrence", "Time coverage"][i],
        22.5,
        True,
        navy,
        "start",
    )
    for j, state in enumerate(states):
        x = 1564 + 94 * j
        row = z.loc[(z.Metric == met) & (z.Microstate == state)].iloc[0]
        if row.p_corrected >= 0.05:
            stroke(pd_, x - 8, y, x + 8, y, "#788697", 2.7)
        else:
            sign = 1 if row.mean_diff_pain_minus_control > 0 else -1
            color = "#bd2518" if sign > 0 else "#19723c"
            stroke(pd_, x, y + sign * 12, x, y - sign * 11, color, 4.6)
            el(
                pd_,
                "path",
                d=f"M{x - 10} {y - sign * 2} L{x} {y - sign * 13} L{x + 10} {y - sign * 2}",
                fill="none",
                stroke=color,
                stroke_width=4.4,
                stroke_linejoin="round",
            )
stroke(pd_, 1316, 518, 1988, 518)
label(pd_, 1450, 548, "Transitions", 24, True, navy)
hm = g(pd_, "Oral-transition-t-statistics")
for i, st in enumerate(states):
    label(hm, 1349 + i * 41, 583, st, 20, True)
    label(hm, 1316, 613 + i * 34, st, 20, True)
    for j, end in enumerate(states):
        leftx = 1328.5 + j * 41
        y = 596 + i * 34
        if st == end:
            rect(hm, leftx, y, 41, 34, "#e4e9ee", "white", 1)
            label(hm, leftx + 20.5, y + 17, "–", 20, False, "#516577")
        else:
            rr = t[(t.From == st) & (t.To == end)].iloc[0]
            col = mpl.colormaps["RdBu_r"](float(np.clip(0.5 + rr.t_value / 12, 0, 1)))
            rect(hm, leftx, y, 41, 34, to_hex(col), "white", 1)
            if rr.p_corrected < 0.05:
                label(
                    hm,
                    leftx + 20.5,
                    y + 21,
                    "***" if rr.p_corrected < 0.001 else "**" if rr.p_corrected < 0.01 else "*",
                    20,
                    True,
                    "white" if abs(rr.t_value) > 3.7 else "#000000",
                )
defs = el(svg, "defs")
grad = el(defs, "linearGradient", id="Tscale", x1="0%", y1="100%", x2="0%", y2="0%")
for v in np.linspace(0, 1, 71):
    el(grad, "stop", offset=f"{v:.4f}", stop_color=to_hex(mpl.colormaps["RdBu_r"](v)))
rect(hm, 1546, 596, 14, 170, "url(#Tscale)")
for y, s in [(602, "6"), (681, "0"), (759, "−6")]:
    label(hm, 1565, y, s, 17.5, False, dark, "start")
label(hm, 1553, 581, "t", 19, True)
label(pd_, 1799, 548, "10 of 20 probabilities differed", 24, True, navy, maxw=390)
for y, msg in [
    (597, "Higher probability of entering C"),
    (629, "from B, D and E"),
    (678, "Lower probability of entering"),
    (710, "A from B, C, D and E"),
    (742, "D from A, B and E"),
]:
    label(pd_, 1799, y, msg, 23, y in [597, 678], dark, maxw=387)
stroke(pd_, 1316, 788, 1988, 788)
label(pd_, d, 820, "Back pain (nCBP, CBPEC and CBPEO)", 26.5, True, navy, maxw=675)
label(pd_, d, 859, "No differences in temporal metrics or transition probabilities", 22.7, maxw=683)
label(pd_, d, 888, "survived FDR correction in any clinical comparison.", 22.7)
rect(pd_, 1308, 920, 689, 173, "#edf5fd", "#79a9d4", 1.85, 25)
label(pd_, d, 949, "Across-pair comparisons (GEE)", 25.5, True, navy)
label(pd_, d, 983, "The pain-to-control GEV ratio for A was 40% higher in", 22.4, maxw=669)
label(pd_, d, 1011, "CBPEC and 43% higher in CBPEO than in eOP.", 22.4, maxw=665)
label(pd_, d, 1045, "For B → E, the pain–control difference was 3.18 percentage", 22.4, maxw=665)
label(pd_, d, 1073, "points lower in CBPEO than in CBPEC.", 22.4)
caption = """Fig. 1. Study design, EEG microstate analysis and main findings. (A) Counts refer to recordings retained after quality control. Of the 106 recordings per experimental oral pain condition, 105 participants contributed both recordings. (B) Five-minute resting-state EEG was recorded with eyes open for experimental oral pain (eOP) and eyes closed for non-chronic back pain (nCBP). Chronic back pain was assessed with eyes closed (CBPEC) and eyes open (CBPEO). Controls were recorded under the corresponding eye condition. (C) Topographies at global field power (GFP) peaks were clustered separately for each recording. All 2,348 individual maps were pooled across cohorts on 59 common electrodes. Five templates (A–E) were backfitted to each recording. The four individual maps and one-second EEG segment illustrate a single recording. (D) Arrows indicate higher or lower values during eOP relative to the pain-free condition after false discovery rate (FDR) correction. Dashes in the temporal summary indicate nonsignificant differences. Transition matrix rows indicate the starting state and columns the destination. Colors show signed paired t-statistics, with the scale capped at ±6. Asterisks indicate permutation p-values after FDR correction (*p-FDR < 0.05, **p-FDR < 0.01, ***p-FDR < 0.001). Across-pair contrasts were estimated using generalized estimating equations (GEE). The percentages for global explained variance (GEV) compare pain-to-control geometric mean ratios. ICA, independent component analysis."""
(out / "Fig1.txt").write_text(caption, encoding="utf-8-sig")
file = out / "Fig1.svg"
et.ElementTree(svg).write(str(file), encoding="UTF-8", xml_declaration=True, pretty_print=True)
ink = shutil.which("inkscape.com") or r"C:\Program Files\Inkscape\bin\inkscape.com"


def render(fileout, *args):
    subprocess.run([ink, str(file), "--export-filename=" + str(fileout), *args], check=True)


if os.getenv("PRINT_PAPER", "1") == "1":
    render(out / "Fig1.pdf", "--export-text-to-path")
    render(out / "Fig1.png", "--export-width=4800")
    with Image.open(out / "Fig1.png") as im:
        im = im.convert("RGB")
        im.save(out / "Fig1.tiff", compression="tiff_lzw", dpi=(600, 600))
    with ZipFile(out / "Figure_1.zip", "w", compression=ZIP_DEFLATED) as pack:
        for path in sorted(out.glob("Fig1.*")):
            pack.write(path, path.name)
