"""Show the selected uCO3D pair counts and the designed displacement contrast."""

import json
import sys
from pathlib import Path

import numpy as np


def plot(summary: dict, geometry: dict) -> str:
    ink, gray, blue, orange = "#142d44", "#466078", "#116a82", "#b94919"
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="494" '
           'viewBox="0 0 1000 494" font-family="DejaVu Sans, sans-serif">',
           '<title>Motion in four release-listed scenes and the synthetic benchmark</title>',
           '<rect width="1000" height="494" fill="#f7fafc"/>']

    def text(x, y, label, size=14, color=ink, weight=400, anchor="start"):
        svg.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" '
                   f'font-weight="{weight}" text-anchor="{anchor}">{label}</text>')

    def rect(x, y, w, h, color):
        svg.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{color}"/>')

    text(32, 42, "Camera motion in the data audit and intervention design", 25, weight=700)
    for x, label, color in ((32, "Opposing motion", blue), (232, "Reinforcing motion", orange)):
        rect(x, 68, 14, 14, color)
        text(x+23, 81, label, 15, color, 600)
    text(32, 133, "Four uCO3D scenes", 19, weight=700)
    text(32, 159, "Usable frame pairs by scene", color=gray)
    text(32, 192, "Scene ID", color=gray)
    text(268, 192, "Opp. / usable", color=gray)
    text(475, 192, "Reinforcing", color=gray, anchor="end")
    for i, (key, row) in enumerate(summary["scenes"].items()):
        y = 229+i*45
        text(32, y, key.split("_")[0])
        w = 90*row["opposing"]/row["usable"]
        rect(162, y-11, 90, 11, orange)
        rect(162, y-11, w, 11, blue)
        text(268, y, f'{row["opposing"]} / {row["usable"]}', 15, blue, 600)
        text(475, y, row["reinforcing"], 15, orange, 600, "end")
    text(527, 133, "Synthetic training variants", 19, weight=700)
    text(527, 159, "Range of clip displacement in normalized coordinates", color=gray)
    a = np.array(geometry["train"]).reshape(-1, 4)
    for j in range(5):
        x = 534+j*95
        rect(x, 194, 1, 154, "#d1dde6")
        text(x, 372, f"{j/10:.1f}", color=gray, anchor="middle")
    for j, (sign, color) in enumerate(((-1, blue), (1, orange))):
        z = a[a[:, 0]*sign > 0, 3]
        y = 240+80*j
        x = 534+950*z.min()
        rect(x, y, 950*np.ptp(z), 12, color)
        text(x, y-12, f"{z.min():.3f} – {z.max():.3f}", 15, color, 600)
    rect(32, 401, 934, 1, "#c3d1db")
    text(32, 432, "Scenes were selected by archive size. Pair counts share frames and do not estimate corpus proportions.", color=gray)
    text(32, 461, "The synthetic replacement changes both motion sign and displacement. Their individual effects remain unresolved.", color=gray)
    return "\n".join(svg+["</svg>"])+"\n"


if __name__ == "__main__":
    root = Path(sys.argv[1])
    print(plot(json.loads((root/"uco-29523/summary.json").read_text()),
               json.loads((root/"transfer-v1/geometry.json").read_text())), end="")
