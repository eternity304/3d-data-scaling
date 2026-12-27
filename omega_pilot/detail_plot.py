"""Show the contributions to the paired change in multiview benefit."""

import json
import math
import sys
from pathlib import Path


def plot(result: dict) -> str:
    ink, muted = "#132e43", "#46657c"
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="1060" height="584" '
           'viewBox="0 0 1060 584" font-family="DejaVu Sans, sans-serif">',
           '<title>Change in anchor reconstruction error after reducing image detail</title>',
           '<rect width="1060" height="584" fill="#f9fbfd"/>']

    def label(x, y, value, size=15, color=ink, bold=False, align="start"):
        svg.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" '
                   f'font-weight="{700 if bold else 400}" text-anchor="{align}">{value}</text>')

    def line(x1, y1, x2, y2, color="#d3dfe6", width=1):
        svg.append(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{color}" '
                   f'stroke-width="{width}"/>')

    label(34, 43, "What changes when the same images lose detail?", 26, bold=True)
    label(34, 76, "Frozen VGGT-Ω   /   416 px native versus 416 → 64 → 416 px   /   16 paired layouts", 16, muted)
    panels = []
    for key in ("point", "true_focal"):
        effects = result["effects"][key]
        costs = effects["degraded_minus_native"]
        panels.append((costs["intact"], costs["repeat"], effects["native_gain_minus_degraded"]["repeat"]))
    ends = [x*1000 for rows in panels for row in rows for x in row["ci"]]
    step = max(1, math.ceil((max(0, max(ends))-min(0, min(ends)))/50))*5
    lo = min(-step, math.floor(min(ends)/step)*step)
    hi = max(step, math.ceil(max(ends)/step)*step)

    def pos(value):
        return round(310+488*(value-lo)/(hi-lo), 2)

    for tick in range(lo, hi+1, step):
        line(pos(tick), 146, pos(tick), 470, "#7893a5" if not tick else "#d3dfe6")
        label(pos(tick), 134, str(tick), 13, muted, align="middle")
    label(1020, 134, "Mean [95% interval]", 14, muted, align="end")
    names = ("Error increase, intact", "Error increase, repeated", "Loss of support benefit")
    for j, title in enumerate(("Predicted focal length", "Known focal length")):
        y = 151+175*j
        label(34, y, title, 17, bold=True)
        for k, (name, row) in enumerate(zip(names, panels[j], strict=True)):
            yy = y+36+42*k
            color = "#0b756e" if k == 2 else "#405e7d"
            label(34, yy+5, name, 15, color, k == 2)
            a, b = (v*1000 for v in row["ci"])
            mean = row["mean"]*1000
            line(pos(a), yy, pos(b), yy, color, 3)
            for x in (a, b):
                line(pos(x), yy-5, pos(x), yy+5, color, 1.5)
            svg.append(f'<circle cx="{pos(mean)}" cy="{yy}" r="5" fill="{color}"/>')
            label(1020, yy+5, f"{mean:.1f}  [{a:.1f}, {b:.1f}]", 15, color, k == 2, "end")
    line(34, 487, 1026, 487)
    label(34, 517, "Loss of benefit equals the intact error increase minus the repeated-anchor error increase.", 16, bold=True)
    label(34, 548, "Positive favors native detail. Units are thousandths of scale-aligned point error. Bars resample whole layouts.", 15, muted)
    return "\n".join(svg+["</svg>"])+"\n"


if __name__ == "__main__":
    print(plot(json.loads(Path(sys.argv[1]).read_text())), end="")
